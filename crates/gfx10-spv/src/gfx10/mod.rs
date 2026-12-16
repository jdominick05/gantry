//! GFX10 machine code: instruction boundaries, encodings and opcodes.
//!
//! Instructions are found by following control flow from offset 0, not by a
//! linear sweep: compilers place data (constant tables) in the code region
//! after the end of the program. [`Instruction::fields`] decodes the operand
//! fields and [`Instruction::text`] prints them in AMD's SP3 syntax.
//!
//! Encodings by the top bits of the first dword:
//!
//! ```text
//! 0xxxxxxx  VOP2; 0111111 VOP1; 0111110 VOPC
//! 10        SOP2; 1011 SOPK; 101111101 SOP1; 101111110 SOPC; 101111111 SOPP
//! 110010 VINTRP  110011 VOP3P  110101 VOP3  110110 DS  110111 FLAT/GLOBAL/SCRATCH
//! 111000 MUBUF   111010 MTBUF  111100 MIMG  111101 SMEM  111110 EXP
//! ```

mod fields;
mod opcodes;
mod sp3;

pub(crate) use fields::inline_float;
pub use fields::{Cache, Dpp, Fields, NULL, Operand, Sdwa, Valu};

use std::collections::BTreeMap;

use crate::ShaderError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Encoding {
    Sop2,
    Sopk,
    Sop1,
    Sopc,
    Sopp,
    Smem,
    Vop2,
    Vop1,
    Vopc,
    Vop3,
    Vop3p,
    Vintrp,
    Ds,
    Mubuf,
    Mtbuf,
    Mimg,
    Exp,
    Flat,
    Global,
    Scratch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    /// Byte offset in the program.
    pub offset: usize,
    pub encoding: Encoding,
    pub opcode: u16,
    /// Every dword of the instruction, including literals and extra dwords.
    pub words: Vec<u32>,
    /// [`name`] of `encoding` and `opcode`, resolved once at decode time.
    /// The translator asks about every instruction eight times; the table is
    /// a binary search.
    name: Option<&'static str>,
}

impl Instruction {
    /// An instruction of these words, its name resolved.
    pub fn new(offset: usize, encoding: Encoding, opcode: u16, words: Vec<u32>) -> Self {
        Self { offset, encoding, opcode, words, name: name(encoding, opcode) }
    }

    /// AMD's name for the opcode, if it is in our table.
    pub fn name(&self) -> Option<&'static str> {
        self.name
    }
}

/// Decodes every instruction reachable from offset 0, sorted by offset.
pub fn decode(code: &[u8]) -> Result<Vec<Instruction>, ShaderError> {
    if !code.len().is_multiple_of(4) {
        return Err(isa(code.len(), "code size is not a multiple of 4"));
    }
    let mut found = BTreeMap::new();
    let mut pending = vec![0usize];
    while let Some(mut offset) = pending.pop() {
        while !found.contains_key(&offset) {
            let inst = instruction(code, offset)?;
            let next = offset + 4 * inst.words.len();
            let flow = control(
                &inst,
                code,
                |at| found.range(..at).next_back().map(|(_, i)| i),
                |target| {
                    found
                        .values()
                        .filter(|i| branch_target(i, code.len()) == Some(target))
                        .collect()
                },
            )?;
            found.insert(offset, inst);
            match flow {
                Flow::Next => offset = next,
                Flow::Stop => break,
                Flow::Jump(target) => offset = target,
                Flow::Branch(target) => {
                    pending.push(target);
                    offset = next;
                }
                Flow::Switch(sw) => {
                    for &target in sw.targets.iter().rev() {
                        pending.push(target);
                    }
                    break;
                }
            }
        }
    }
    let list: Vec<Instruction> = found.into_values().collect();
    if let Some(w) = list
        .windows(2)
        .find(|w| w[0].offset + 4 * w[0].words.len() > w[1].offset)
    {
        return Err(isa(w[1].offset, "a branch lands inside an instruction"));
    }
    Ok(list)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SwitchFlow {
    pub targets: Vec<usize>,
    pub cmp_reg: u8,
    pub cmp_scale: u32,
    pub bound_at: usize,
    pub guard: Option<(usize, usize)>,
}

/// Where execution goes after an instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Flow {
    Next,
    /// End of the program, or an indirect jump that is not a far jump.
    Stop,
    Jump(usize),
    /// Conditional: to the target or the next instruction.
    Branch(usize),
    /// Bounded `s_setpc_b64` jump table (`targets[idx]` for `0 <= idx < targets.len()`).
    Switch(SwitchFlow),
}

/// Control flow after `inst`, resolving far jumps and bounded jump tables.
/// `before(at)` returns the decoded instruction with the highest offset below
/// `at`, if any; `branches_to(at)` returns decoded instructions branching to `at`.
pub(crate) fn control<'a>(
    inst: &Instruction,
    code: &[u8],
    before: impl Fn(usize) -> Option<&'a Instruction>,
    branches_to: impl Fn(usize) -> Vec<&'a Instruction>,
) -> Result<Flow, ShaderError> {
    let len = code.len();
    Ok(match flow(inst, inst.offset + 4 * inst.words.len(), len)? {
        Flow::Stop if inst.name() == Some("s_setpc_b64") => {
            if let Some(target) = far_jump(&before, inst, len)? {
                Flow::Jump(target)
            } else if let Some(sw) = jump_table(code, &before, &branches_to, inst)? {
                Flow::Switch(sw)
            } else {
                Flow::Stop
            }
        }
        flow => flow,
    })
}

fn flow(inst: &Instruction, next: usize, len: usize) -> Result<Flow, ShaderError> {
    let target = || {
        let delta = 4 * i64::from(inst.words[0] as u16 as i16);
        usize::try_from(next as i64 + delta)
            .ok()
            .filter(|&t| t < len)
            .ok_or(isa(inst.offset, "branch target outside the code"))
    };
    Ok(match (inst.encoding, inst.name().unwrap_or("")) {
        (
            Encoding::Sopp,
            "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_code_end",
        ) => Flow::Stop,
        (Encoding::Sopp, "s_branch") => Flow::Jump(target()?),
        (Encoding::Sopp, name) if name.starts_with("s_cbranch_") => Flow::Branch(target()?),
        (Encoding::Sopk, "s_call_b64") => Flow::Branch(target()?),
        // Indirect jump; `decode` resolves the compiler's far-jump form.
        (Encoding::Sop1, "s_setpc_b64") => Flow::Stop,
        _ => Flow::Next,
    })
}

/// Resolves the far jump compilers emit beyond the reach of a branch offset:
/// `s_getpc_b64 s[a:a+1]`, `s_add_u32|s_sub_u32 sm, sa, delta_lo` (supporting
/// commuted `s_add_u32`, inline integer constants, and distinct destination
/// pair `s[m:m+1]`), a matching sign-extended carry/borrow `s_addc_u32|s_subb_u32`
/// into `s(m+1)` from `s(a+1)`, and `s_setpc_b64 s[m:m+1]`, looking back up to
/// 8 instructions over the straight-line run with clobber checks on the live
/// registers and SCC. Any other `s_setpc_b64` (e.g. a handover to the next
/// merged stage through registers) gives `None`.
fn far_jump<'a>(
    before: impl Fn(usize) -> Option<&'a Instruction>,
    setpc: &Instruction,
    len: usize,
) -> Result<Option<usize>, ShaderError> {
    let m = setpc.words[0] & 0xFF;
    if m >= 127 {
        return Ok(None);
    }
    let m = m as u8;
    #[derive(Clone, Copy)]
    enum State {
        WaitCarry,
        WaitLow {
            a_hi: u8,
            hi_const: u32,
            is_sub: bool,
        },
        WaitGetpc {
            a: u8,
            delta: i64,
        },
    }
    let mut state = State::WaitCarry;
    let mut at = setpc.offset;
    for _ in 0..8 {
        let Some(prev) = before(at) else {
            break;
        };
        if prev.offset + 4 * prev.words.len() != at {
            break;
        }
        let Some(name) = prev.name() else {
            break;
        };
        if matches!(
            (prev.encoding, name),
            (
                Encoding::Sopp,
                "s_endpgm"
                    | "s_endpgm_saved"
                    | "s_endpgm_ordered_ps_done"
                    | "s_code_end"
                    | "s_branch"
            ) | (Encoding::Sop1, "s_setpc_b64" | "s_rfe_b64")
        ) {
            break;
        }
        let clobbers = |reg: u8, check_scc: bool| -> bool {
            inst_clobbers(prev, name, reg, check_scc)
        };
        match state {
            State::WaitCarry => {
                if prev.encoding == Encoding::Sop2 && matches!(name, "s_addc_u32" | "s_subb_u32") {
                    let w = prev.words[0];
                    let (sdst, ssrc0, ssrc1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
                    if sdst == u32::from(m + 1) {
                        let is_sub = name == "s_subb_u32";
                        let lit = prev.words.get(1).copied();
                        let pair = if !is_sub {
                            sop2_reg_and_const(ssrc0, ssrc1, lit)
                                .or_else(|| sop2_reg_and_const(ssrc1, ssrc0, lit))
                        } else {
                            sop2_reg_and_const(ssrc0, ssrc1, lit)
                        };
                        if let Some((a_hi, hi_const)) = pair
                            && (1..128).contains(&a_hi)
                            && (hi_const == 0 || hi_const == u32::MAX)
                        {
                            state = State::WaitLow {
                                a_hi: a_hi as u8,
                                hi_const,
                                is_sub,
                            };
                            at = prev.offset;
                            continue;
                        }
                        break;
                    }
                }
                if clobbers(m, false) || clobbers(m + 1, false) {
                    break;
                }
            }
            State::WaitLow {
                a_hi,
                hi_const,
                is_sub,
            } => {
                let a = a_hi - 1;
                if prev.encoding == Encoding::Sop2
                    && name == if is_sub { "s_sub_u32" } else { "s_add_u32" }
                {
                    let w = prev.words[0];
                    let (sdst, ssrc0, ssrc1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
                    if sdst == u32::from(m) {
                        if m == a_hi {
                            break;
                        }
                        let lit = prev.words.get(1).copied();
                        let matched = if !is_sub {
                            sop2_reg_and_const(ssrc0, ssrc1, lit)
                                .or_else(|| sop2_reg_and_const(ssrc1, ssrc0, lit))
                        } else {
                            sop2_reg_and_const(ssrc0, ssrc1, lit)
                        };
                        if let Some((src_reg, lo_const)) = matched
                            && src_reg == u32::from(a)
                        {
                            let signed_lo = lo_const as i32;
                            let expected_hi = if signed_lo < 0 { u32::MAX } else { 0 };
                            if hi_const != expected_hi {
                                break;
                            }
                            let delta = if is_sub {
                                -i64::from(signed_lo)
                            } else {
                                i64::from(signed_lo)
                            };
                            state = State::WaitGetpc { a, delta };
                            at = prev.offset;
                            continue;
                        }
                        break;
                    }
                }
                if clobbers(m, true) || clobbers(a_hi, true) {
                    break;
                }
            }
            State::WaitGetpc { a, delta } => {
                if prev.encoding == Encoding::Sop1 && name == "s_getpc_b64" {
                    let sdst = (prev.words[0] >> 16) & 0x7F;
                    if sdst == u32::from(a) {
                        let target = prev.offset as i64 + 4 + delta;
                        return match usize::try_from(target) {
                            Ok(t) if t < len && t.is_multiple_of(4) => Ok(Some(t)),
                            Ok(t) if t < len => {
                                Err(isa(setpc.offset, "a branch lands inside an instruction"))
                            }
                            _ => Err(isa(setpc.offset, "far jump target outside the code")),
                        };
                    }
                    break;
                }
                if clobbers(a, false) || clobbers(a + 1, false) {
                    break;
                }
            }
        }
        at = prev.offset;
    }
    Ok(None)
}

const MAX_SWITCH_CASES: usize = 256;

pub(crate) fn branch_target(inst: &Instruction, len: usize) -> Option<usize> {
    if inst.encoding != Encoding::Sopp {
        return None;
    }
    let name = inst.name()?;
    if name == "s_branch" || name.starts_with("s_cbranch_") {
        let next = inst.offset + 4 * inst.words.len();
        let delta = 4 * i64::from(inst.words[0] as u16 as i16);
        usize::try_from(next as i64 + delta).ok().filter(|&t| t < len)
    } else {
        None
    }
}

fn step_prev<'a>(
    before: &impl Fn(usize) -> Option<&'a Instruction>,
    branches_to: &impl Fn(usize) -> Vec<&'a Instruction>,
    at: usize,
    crossed_guard: &mut Option<(usize, usize, bool)>,
) -> Option<&'a Instruction> {
    let incoming = branches_to(at);
    let fallthrough = before(at).filter(|p| {
        p.offset + 4 * p.words.len() == at
            && !matches!(
                (p.encoding, p.name().unwrap_or("")),
                (
                    Encoding::Sopp,
                    "s_endpgm"
                        | "s_endpgm_saved"
                        | "s_endpgm_ordered_ps_done"
                        | "s_code_end"
                        | "s_branch"
                ) | (Encoding::Sop1, "s_setpc_b64" | "s_rfe_b64")
                    | (Encoding::Sopk, "s_call_b64")
            )
    });
    if let Some(prev) = fallthrough
        && incoming.is_empty()
    {
        if prev.encoding == Encoding::Sopp {
            let pname = prev.name().unwrap_or("");
            if matches!(pname, "s_cbranch_scc0" | "s_cbranch_scc1") {
                if crossed_guard.is_some() {
                    return None;
                }
                *crossed_guard = Some((prev.offset, at, pname == "s_cbranch_scc0"));
                return Some(prev);
            }
            if pname.starts_with("s_cbranch_") {
                return None;
            }
        }
        return Some(prev);
    }
    if fallthrough.is_none() && incoming.len() == 1 {
        let br = incoming[0];
        if br.encoding == Encoding::Sopp {
            let bname = br.name().unwrap_or("");
            if bname == "s_branch" {
                return Some(br);
            }
            if matches!(bname, "s_cbranch_scc0" | "s_cbranch_scc1") && crossed_guard.is_none() {
                *crossed_guard = Some((br.offset, at, bname == "s_cbranch_scc1"));
                return Some(br);
            }
        }
    }
    None
}

fn resolve_pc_const_pair<'a>(
    before: &impl Fn(usize) -> Option<&'a Instruction>,
    branches_to: &impl Fn(usize) -> Vec<&'a Instruction>,
    start_at: usize,
    pair: u8,
) -> Option<i64> {
    if pair >= 127 {
        return None;
    }
    #[derive(Clone, Copy)]
    enum PcState {
        Init(u8),
        WaitLow {
            m: u8,
            a_hi: u8,
            hi_const: u32,
            is_sub: bool,
        },
        WaitGetpc {
            a: u8,
            delta: i64,
        },
    }
    let mut state = PcState::Init(pair);
    let mut at = start_at;
    let mut dummy_guard = None;
    for _ in 0..16 {
        let prev = step_prev(before, branches_to, at, &mut dummy_guard)?;
        let name = prev.name()?;
        let clobbers = |reg: u8, check_scc: bool| inst_clobbers(prev, name, reg, check_scc);
        match state {
            PcState::Init(m) => {
                if prev.encoding == Encoding::Sop1 && name == "s_getpc_b64" {
                    let sdst = (prev.words[0] >> 16) & 0x7F;
                    if sdst == u32::from(m) {
                        return Some(prev.offset as i64 + 4);
                    }
                    return None;
                }
                if prev.encoding == Encoding::Sop1 && name == "s_mov_b64" {
                    let w = prev.words[0];
                    let (sdst, ssrc0) = ((w >> 16) & 0x7F, w & 0xFF);
                    if sdst == u32::from(m) && ssrc0 < 127 {
                        state = PcState::Init(ssrc0 as u8);
                        at = prev.offset;
                        continue;
                    }
                }
                if prev.encoding == Encoding::Sop2 && matches!(name, "s_addc_u32" | "s_subb_u32") {
                    let w = prev.words[0];
                    let (sdst, ssrc0, ssrc1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
                    if sdst == u32::from(m + 1) {
                        let is_sub = name == "s_subb_u32";
                        let lit = prev.words.get(1).copied();
                        let matched = if !is_sub {
                            sop2_reg_and_const(ssrc0, ssrc1, lit)
                                .or_else(|| sop2_reg_and_const(ssrc1, ssrc0, lit))
                        } else {
                            sop2_reg_and_const(ssrc0, ssrc1, lit)
                        };
                        if let Some((a_hi, hi_const)) = matched
                            && (1..128).contains(&a_hi)
                            && (hi_const == 0 || hi_const == u32::MAX)
                        {
                            state = PcState::WaitLow {
                                m,
                                a_hi: a_hi as u8,
                                hi_const,
                                is_sub,
                            };
                            at = prev.offset;
                            continue;
                        }
                        return None;
                    }
                }
                if clobbers(m, false) || clobbers(m + 1, false) {
                    return None;
                }
            }
            PcState::WaitLow {
                m,
                a_hi,
                hi_const,
                is_sub,
            } => {
                let a = a_hi - 1;
                if prev.encoding == Encoding::Sop2
                    && name == if is_sub { "s_sub_u32" } else { "s_add_u32" }
                {
                    let w = prev.words[0];
                    let (sdst, ssrc0, ssrc1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
                    if sdst == u32::from(m) {
                        if m == a_hi {
                            return None;
                        }
                        let lit = prev.words.get(1).copied();
                        let matched = if !is_sub {
                            sop2_reg_and_const(ssrc0, ssrc1, lit)
                                .or_else(|| sop2_reg_and_const(ssrc1, ssrc0, lit))
                        } else {
                            sop2_reg_and_const(ssrc0, ssrc1, lit)
                        };
                        if let Some((src_reg, lo_const)) = matched
                            && src_reg == u32::from(a)
                        {
                            let signed_lo = lo_const as i32;
                            let expected_hi = if signed_lo < 0 { u32::MAX } else { 0 };
                            if hi_const != expected_hi {
                                return None;
                            }
                            let delta = if is_sub {
                                -i64::from(signed_lo)
                            } else {
                                i64::from(signed_lo)
                            };
                            state = PcState::WaitGetpc { a, delta };
                            at = prev.offset;
                            continue;
                        }
                        return None;
                    }
                }
                if clobbers(m, true) || clobbers(a_hi, true) {
                    return None;
                }
            }
            PcState::WaitGetpc { a, delta } => {
                if prev.encoding == Encoding::Sop1 && name == "s_getpc_b64" {
                    let sdst = (prev.words[0] >> 16) & 0x7F;
                    if sdst == u32::from(a) {
                        let addr = prev.offset as i64 + 4 + delta;
                        return (addr >= 0).then_some(addr);
                    }
                    return None;
                }
                if clobbers(a, false) || clobbers(a + 1, false) {
                    return None;
                }
            }
        }
        at = prev.offset;
    }
    None
}

fn check_disp_hi<'a>(
    before: &impl Fn(usize) -> Option<&'a Instruction>,
    branches_to: &impl Fn(usize) -> Vec<&'a Instruction>,
    start_at: usize,
    hr: u8,
    disp_reg: u8,
) -> Option<bool> {
    let mut at = start_at;
    let mut dummy_guard = None;
    let mut disp_clobbered = false;
    for _ in 0..12 {
        let prev = step_prev(before, branches_to, at, &mut dummy_guard)?;
        let name = prev.name()?;
        if !disp_clobbered && prev.encoding == Encoding::Sop2 && name == "s_ashr_i32" {
            let w = prev.words[0];
            let (sdst, ssrc0, ssrc1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
            if sdst == u32::from(hr)
                && ssrc0 == u32::from(disp_reg)
                && sop_const(ssrc1, prev.words.get(1).copied()) == Some(31)
            {
                return Some(false);
            }
        }
        if prev.encoding == Encoding::Sop1 && name == "s_mov_b32" {
            let w = prev.words[0];
            let (sdst, ssrc0) = ((w >> 16) & 0x7F, w & 0xFF);
            if sdst == u32::from(hr) && sop_const(ssrc0, prev.words.get(1).copied()) == Some(0) {
                return Some(true);
            }
        }
        if inst_clobbers(prev, name, hr, false) {
            return None;
        }
        if inst_clobbers(prev, name, disp_reg, false) {
            disp_clobbered = true;
        }
        at = prev.offset;
    }
    None
}

fn parse_u32_bound<'a>(
    before: &impl Fn(usize) -> Option<&'a Instruction>,
    branches_to: &impl Fn(usize) -> Vec<&'a Instruction>,
    br_off: usize,
    target_reg: u8,
    scc_is_one: bool,
) -> Option<(usize, usize)> {
    let mut at = br_off;
    let mut dummy_guard = None;
    for _ in 0..4 {
        let prev = step_prev(before, branches_to, at, &mut dummy_guard)?;
        let name = prev.name()?;
        if prev.encoding == Encoding::Sopc {
            let w = prev.words[0];
            let (s0, s1) = (w & 0xFF, (w >> 8) & 0xFF);
            let lit = prev.words.get(1).copied();
            let reg = u32::from(target_reg);
            let bound = if s0 == reg {
                sop_const(s1, lit).and_then(|k| match (name, scc_is_one) {
                    ("s_cmp_lt_u32", true) | ("s_cmp_ge_u32", false) => Some(k),
                    ("s_cmp_le_u32", true) | ("s_cmp_gt_u32", false) => k.checked_add(1),
                    _ => None,
                })
            } else if s1 == reg {
                sop_const(s0, lit).and_then(|k| match (name, scc_is_one) {
                    ("s_cmp_gt_u32", true) | ("s_cmp_le_u32", false) => Some(k),
                    ("s_cmp_ge_u32", true) | ("s_cmp_lt_u32", false) => k.checked_add(1),
                    _ => None,
                })
            } else {
                None
            };
            if let Some(n) = bound.and_then(|v| usize::try_from(v).ok())
                && (1..=MAX_SWITCH_CASES).contains(&n)
            {
                return Some((n, prev.offset));
            }
        } else if prev.encoding == Encoding::Sopk {
            let w = prev.words[0];
            let (sdst, k) = ((w >> 16) & 0x7F, w & 0xFFFF);
            if sdst == u32::from(target_reg) {
                let bound = match (name, scc_is_one) {
                    ("s_cmpk_lt_u32", true) | ("s_cmpk_ge_u32", false) => Some(k),
                    ("s_cmpk_le_u32", true) | ("s_cmpk_gt_u32", false) => k.checked_add(1),
                    _ => None,
                };
                if let Some(n) = bound.and_then(|v| usize::try_from(v).ok())
                    && (1..=MAX_SWITCH_CASES).contains(&n)
                {
                    return Some((n, prev.offset));
                }
            }
        }
        if inst_clobbers(prev, name, target_reg, true) {
            return None;
        }
        at = prev.offset;
    }
    None
}

/// Resolves a bounded `s_setpc_b64` jump table (`targets.len() <= 256`) of
/// either a `.rodata` 32-bit signed displacement table (`s_load_dword` +
/// `s_getpc_b64` + `s_add_u32`/`s_addc_u32`) or a fixed-stride inline jump sled
/// (`s_lshl_b32`/`s_mul_i32` + `s_getpc_b64` + `s_add_u32`/`s_addc_u32`),
/// dominated by an unsigned range check, `s_min_u32`, `s_and_b32` mask, or
/// low-bit `s_bfe_u32`.
fn jump_table<'a>(
    code: &[u8],
    before: &impl Fn(usize) -> Option<&'a Instruction>,
    branches_to: &impl Fn(usize) -> Vec<&'a Instruction>,
    setpc: &Instruction,
) -> Result<Option<SwitchFlow>, ShaderError> {
    let m = setpc.words[0] & 0xFF;
    if m >= 127 {
        return Ok(None);
    }
    let m = m as u8;
    let mut crossed_guard = None;

    // 1. Find `s_addc_u32 s(m+1), ...`
    let mut at = setpc.offset;
    let mut addc_info = None;
    for _ in 0..8 {
        let Some(prev) = step_prev(before, branches_to, at, &mut crossed_guard) else {
            return Ok(None);
        };
        let Some(name) = prev.name() else {
            return Ok(None);
        };
        if prev.encoding == Encoding::Sop2 && name == "s_addc_u32" {
            let w = prev.words[0];
            if ((w >> 16) & 0x7F) == u32::from(m + 1) {
                addc_info = Some((
                    prev.offset,
                    w & 0xFF,
                    (w >> 8) & 0xFF,
                    prev.words.get(1).copied(),
                ));
                break;
            }
        }
        if inst_clobbers(prev, name, m, false) || inst_clobbers(prev, name, m + 1, false) {
            return Ok(None);
        }
        at = prev.offset;
    }
    let Some((addc_at, addc_s0, addc_s1, addc_lit)) = addc_info else {
        return Ok(None);
    };

    // 2. Find `s_add_u32 sm, sa, disp_reg`
    at = addc_at;
    let mut add_match = None;
    for _ in 0..8 {
        let Some(prev) = step_prev(before, branches_to, at, &mut crossed_guard) else {
            return Ok(None);
        };
        let Some(name) = prev.name() else {
            return Ok(None);
        };
        if prev.encoding == Encoding::Sop2 && name == "s_add_u32" {
            let w = prev.words[0];
            let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
            if sdst == u32::from(m) && s0 < 128 && s1 < 128 {
                for (a_cand, disp_cand) in [(s0 as u8, s1 as u8), (s1 as u8, s0 as u8)] {
                    if a_cand >= 127 || m == a_cand + 1 {
                        continue;
                    }
                    let a_hi = u32::from(a_cand + 1);
                    let hi_reg = if addc_s0 == a_hi && sop_const(addc_s1, addc_lit) == Some(0) {
                        Some(None)
                    } else if addc_s1 == a_hi && sop_const(addc_s0, addc_lit) == Some(0) {
                        Some(None)
                    } else if addc_s0 == a_hi && addc_s1 < 128 {
                        Some(Some(addc_s1 as u8))
                    } else if addc_s1 == a_hi && addc_s0 < 128 {
                        Some(Some(addc_s0 as u8))
                    } else {
                        None
                    };
                    let Some(hi_reg) = hi_reg else {
                        continue;
                    };
                    if let Some(base_pc) =
                        resolve_pc_const_pair(before, branches_to, prev.offset, a_cand)
                    {
                        add_match = Some((prev.offset, base_pc, disp_cand, hi_reg));
                        break;
                    }
                }
                if add_match.is_some() {
                    break;
                }
                return Ok(None);
            }
        }
        let addc_clobbered = (addc_s0 < 128 && inst_clobbers(prev, name, addc_s0 as u8, false))
            || (addc_s1 < 128 && inst_clobbers(prev, name, addc_s1 as u8, false));
        if inst_clobbers(prev, name, m, true) || addc_clobbered {
            return Ok(None);
        }
        at = prev.offset;
    }
    let Some((add_at, base_pc, mut disp_reg, hi_reg)) = add_match else {
        return Ok(None);
    };

    let requires_non_neg_disp = match hi_reg {
        None => true,
        Some(hr) => match check_disp_hi(before, branches_to, add_at, hr, disp_reg) {
            Some(req) => req,
            None => return Ok(None),
        },
    };

    // 3. Trace `disp_reg` backwards to either JT-1 (`s_load_dword`) or JT-2 (scaled index).
    #[derive(Clone)]
    enum TableKind {
        Rodata {
            table_addr: i64,
            base_pc: i64,
            requires_non_neg_disp: bool,
        },
        Sled {
            base_pc: i64,
            stride: u32,
            requires_non_neg_disp: bool,
            /// Intermediate 32-bit adjustments in execution order (from scale to `s_setpc_b64`).
            disp_ops_rev: Vec<(u32, i64)>,
        },
    }

    let mut kind = None;
    let mut disp_ops_rev: Vec<(u32, i64)> = Vec::new();
    let mut scale_info = None; // (idx_reg, scale_dst, scale, scale_at)
    at = add_at;
    for _ in 0..16 {
        let Some(prev) = step_prev(before, branches_to, at, &mut crossed_guard) else {
            return Ok(None);
        };
        let Some(name) = prev.name() else {
            return Ok(None);
        };
        if !inst_clobbers(prev, name, disp_reg, false) {
            at = prev.offset;
            continue;
        }
        if prev.encoding == Encoding::Smem && name == "s_load_dword" {
            let Fields::Smem {
                data: Some(Operand::Scalar { code: dst, dwords: 1 }),
                base: Operand::Scalar { code: t_base, dwords: 2 },
                offset: imm,
                soffset: Operand::Scalar { code: soff, dwords: 1 },
                ..
            } = prev.fields(true)
            else {
                return Ok(None);
            };
            if dst != disp_reg || t_base >= 127 || !disp_ops_rev.is_empty() {
                return Ok(None);
            }
            let (table_base, mut soff_reg, mut soff_at) = if soff != NULL {
                if soff >= 108 {
                    return Ok(None);
                }
                let Some(tb) = resolve_pc_const_pair(before, branches_to, prev.offset, t_base)
                else {
                    return Ok(None);
                };
                (tb, soff, prev.offset)
            } else {
                // `table_base + soff_reg` folded via `s_add_u32` + `s_addc_u32 0`.
                let mut cur_at = prev.offset;
                let mut g = crossed_guard;
                let mut found_fold = None;
                let mut addc_s = None;
                for _ in 0..8 {
                    let Some(p2) = step_prev(before, branches_to, cur_at, &mut g) else {
                        break;
                    };
                    let Some(n2) = p2.name() else { break };
                    if addc_s.is_none()
                        && p2.encoding == Encoding::Sop2
                        && n2 == "s_addc_u32"
                        && ((p2.words[0] >> 16) & 0x7F) == u32::from(t_base + 1)
                    {
                        let w = p2.words[0];
                        let (s0, s1) = (w & 0xFF, (w >> 8) & 0xFF);
                        let lit = p2.words.get(1).copied();
                        let b_hi = if sop_const(s1, lit) == Some(0) && (1..128).contains(&s0) {
                            Some((s0 - 1) as u8)
                        } else if sop_const(s0, lit) == Some(0) && (1..128).contains(&s1) {
                            Some((s1 - 1) as u8)
                        } else {
                            None
                        };
                        if let Some(b_lo) = b_hi {
                            addc_s = Some(b_lo);
                            cur_at = p2.offset;
                            continue;
                        }
                        break;
                    }
                    if let Some(b_lo) = addc_s
                        && p2.encoding == Encoding::Sop2
                        && n2 == "s_add_u32"
                        && ((p2.words[0] >> 16) & 0x7F) == u32::from(t_base)
                    {
                        let w = p2.words[0];
                        let (s0, s1) = (w & 0xFF, (w >> 8) & 0xFF);
                        let soff_cand = if s0 == u32::from(b_lo) && s1 < 108 {
                            Some(s1 as u8)
                        } else if s1 == u32::from(b_lo) && s0 < 108 {
                            Some(s0 as u8)
                        } else {
                            None
                        };
                        if let Some(sr) = soff_cand
                            && let Some(tb) =
                                resolve_pc_const_pair(before, branches_to, p2.offset, b_lo)
                        {
                            crossed_guard = g;
                            found_fold = Some((tb, sr, p2.offset));
                        }
                        break;
                    }
                    if inst_clobbers(p2, n2, t_base, addc_s.is_some())
                        || inst_clobbers(p2, n2, t_base + 1, addc_s.is_some())
                    {
                        break;
                    }
                    cur_at = p2.offset;
                }
                let Some(f) = found_fold else {
                    return Ok(None);
                };
                f
            };
            // Trace `soff_reg` to `idx_reg * 4` (`s_lshl_b32 _, idx, 2` or `s_mul_i32 _, idx, 4`).
            let mut cur_at = soff_at;
            for _ in 0..12 {
                let Some(p2) = step_prev(before, branches_to, cur_at, &mut crossed_guard) else {
                    return Ok(None);
                };
                let Some(n2) = p2.name() else {
                    return Ok(None);
                };
                if !inst_clobbers(p2, n2, soff_reg, false) {
                    cur_at = p2.offset;
                    continue;
                }
                if p2.encoding == Encoding::Sop1 && n2 == "s_mov_b32" {
                    let w = p2.words[0];
                    let (sdst, s0) = ((w >> 16) & 0x7F, w & 0xFF);
                    if sdst == u32::from(soff_reg) && s0 < 108 {
                        soff_reg = s0 as u8;
                        cur_at = p2.offset;
                        continue;
                    }
                }
                if p2.encoding == Encoding::Sop2 && n2 == "s_lshl_b32" {
                    let w = p2.words[0];
                    let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
                    if sdst == u32::from(soff_reg)
                        && s0 < 108
                        && sop_const(s1, p2.words.get(1).copied()) == Some(2)
                    {
                        scale_info = Some((s0 as u8, soff_reg, 4u32, p2.offset));
                        kind = Some(TableKind::Rodata {
                            table_addr: table_base + i64::from(imm),
                            base_pc,
                            requires_non_neg_disp,
                        });
                        break;
                    }
                }
                if p2.encoding == Encoding::Sop2 && n2 == "s_mul_i32" {
                    let w = p2.words[0];
                    let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
                    if sdst == u32::from(soff_reg)
                        && let Some((idx, k)) =
                            sop2_reg_and_const(s0, s1, p2.words.get(1).copied())
                                .or_else(|| sop2_reg_and_const(s1, s0, p2.words.get(1).copied()))
                        && idx < 108
                        && k == 4
                    {
                        scale_info = Some((idx as u8, soff_reg, 4u32, p2.offset));
                        kind = Some(TableKind::Rodata {
                            table_addr: table_base + i64::from(imm),
                            base_pc,
                            requires_non_neg_disp,
                        });
                        break;
                    }
                }
                return Ok(None);
            }
            soff_at = cur_at;
            let _ = soff_at;
            break;
        }
        if prev.encoding == Encoding::Sop1 && name == "s_mov_b32" {
            let w = prev.words[0];
            let (sdst, s0) = ((w >> 16) & 0x7F, w & 0xFF);
            if sdst == u32::from(disp_reg) && s0 < 108 {
                disp_reg = s0 as u8;
                at = prev.offset;
                continue;
            }
            return Ok(None);
        }
        if prev.encoding == Encoding::Sop2 && name == "s_add_u32" {
            let w = prev.words[0];
            let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
            if sdst == u32::from(disp_reg)
                && let Some((src, k)) = sop2_reg_and_const(s0, s1, prev.words.get(1).copied())
                    .or_else(|| sop2_reg_and_const(s1, s0, prev.words.get(1).copied()))
                && src < 108
            {
                let exact = if requires_non_neg_disp {
                    i64::from(k)
                } else {
                    i64::from(k as i32)
                };
                disp_ops_rev.push((k, exact));
                disp_reg = src as u8;
                at = prev.offset;
                continue;
            }
            return Ok(None);
        }
        if prev.encoding == Encoding::Sopk && name == "s_addk_i32" {
            let w = prev.words[0];
            if ((w >> 16) & 0x7F) == u32::from(disp_reg) {
                let delta = w as i16;
                disp_ops_rev.push(((delta as i32) as u32, i64::from(delta)));
                at = prev.offset;
                continue;
            }
            return Ok(None);
        }
        if prev.encoding == Encoding::Sop2 && name == "s_lshl_b32" {
            let w = prev.words[0];
            let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
            if sdst == u32::from(disp_reg)
                && s0 < 108
                && let Some(shift) = sop_const(s1, prev.words.get(1).copied())
                && (2..=16).contains(&shift)
            {
                let stride = 1u32 << shift;
                scale_info = Some((s0 as u8, disp_reg, stride, prev.offset));
                kind = Some(TableKind::Sled {
                    base_pc,
                    stride,
                    requires_non_neg_disp,
                    disp_ops_rev,
                });
                break;
            }
            return Ok(None);
        }
        if prev.encoding == Encoding::Sop2 && name == "s_mul_i32" {
            let w = prev.words[0];
            let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
            if sdst == u32::from(disp_reg)
                && let Some((idx, stride)) = sop2_reg_and_const(s0, s1, prev.words.get(1).copied())
                    .or_else(|| sop2_reg_and_const(s1, s0, prev.words.get(1).copied()))
                && idx < 108
                && (4..=65536).contains(&stride)
                && stride.is_multiple_of(4)
            {
                scale_info = Some((idx as u8, disp_reg, stride, prev.offset));
                kind = Some(TableKind::Sled {
                    base_pc,
                    stride,
                    requires_non_neg_disp,
                    disp_ops_rev,
                });
                break;
            }
            return Ok(None);
        }
        if prev.encoding == Encoding::Sop2
            && matches!(
                name,
                "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32"
            )
        {
            let w = prev.words[0];
            let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
            let shift = match name {
                "s_lshl2_add_u32" => 2u32,
                "s_lshl3_add_u32" => 3,
                _ => 4,
            };
            if sdst == u32::from(disp_reg)
                && s0 < 108
                && let Some(k) = sop_const(s1, prev.words.get(1).copied())
            {
                let stride = 1u32 << shift;
                let exact = if requires_non_neg_disp {
                    i64::from(k)
                } else {
                    i64::from(k as i32)
                };
                disp_ops_rev.push((k, exact));
                scale_info = Some((s0 as u8, disp_reg, stride, prev.offset));
                kind = Some(TableKind::Sled {
                    base_pc,
                    stride,
                    requires_non_neg_disp,
                    disp_ops_rev,
                });
                break;
            }
            return Ok(None);
        }
        return Ok(None);
    }

    let (Some(kind), Some((idx_reg, scale_dst, scale, scale_at))) = (kind, scale_info) else {
        return Ok(None);
    };
    let has_sled_disp_ops = matches!(&kind, TableKind::Sled { disp_ops_rev, .. } if !disp_ops_rev.is_empty());

    // 4. Verify whether `idx_reg` (or in-place `scale_dst`) survives unclobbered to `setpc`.
    let mut idx_clobbered = false;
    let mut scale_dst_clobbered = false;
    at = setpc.offset;
    let mut check_guard = None;
    loop {
        let Some(prev) = step_prev(before, branches_to, at, &mut check_guard) else {
            return Ok(None);
        };
        if prev.offset == scale_at {
            break;
        }
        if prev.offset < scale_at {
            return Ok(None);
        }
        let Some(name) = prev.name() else {
            return Ok(None);
        };
        if inst_clobbers(prev, name, idx_reg, false) {
            idx_clobbered = true;
        }
        if inst_clobbers(prev, name, scale_dst, false) {
            scale_dst_clobbered = true;
        }
        at = prev.offset;
    }
    let (cmp_reg, cmp_scale) = if !idx_clobbered && scale_dst != idx_reg && idx_reg < 108 {
        (idx_reg, 1u32)
    } else if scale_dst == idx_reg
        && !scale_dst_clobbered
        && !has_sled_disp_ops
        && scale_dst < 108
    {
        (scale_dst, scale)
    } else {
        return Ok(None);
    };

    // 5. Find the dominating unsigned index bound `N` (`1 <= N <= 256`).
    let mut bound = None;
    if let Some((br_off, bounded_at, scc_is_one)) = crossed_guard
        && cmp_scale == 1
    {
        if let Some((n, cmp_off)) = parse_u32_bound(before, branches_to, br_off, idx_reg, scc_is_one)
        {
            bound = Some((n, cmp_off, Some((br_off, bounded_at))));
        }
    }
    if bound.is_none() {
        let mut cur_reg = idx_reg;
        let mut cur_at = scale_at;
        let mut walk_guard = None;
        for _ in 0..16 {
            let Some(prev) = step_prev(before, branches_to, cur_at, &mut walk_guard) else {
                break;
            };
            if let Some((br_off, bounded_at, scc_is_one)) = walk_guard {
                if let Some((n, cmp_off)) =
                    parse_u32_bound(before, branches_to, br_off, cur_reg, scc_is_one)
                {
                    bound = Some((n, cmp_off, Some((br_off, bounded_at))));
                }
                break;
            }
            let Some(name) = prev.name() else { break };
            if !inst_clobbers(prev, name, cur_reg, false) {
                cur_at = prev.offset;
                continue;
            }
            if prev.encoding == Encoding::Sop2 && name == "s_and_b32" {
                let w = prev.words[0];
                let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
                if sdst == u32::from(cur_reg)
                    && let Some((_, mask)) = sop2_reg_and_const(s0, s1, prev.words.get(1).copied())
                        .or_else(|| sop2_reg_and_const(s1, s0, prev.words.get(1).copied()))
                    && mask < MAX_SWITCH_CASES as u32
                    && (mask + 1).is_power_of_two()
                {
                    bound = Some(((mask + 1) as usize, prev.offset, None));
                }
                break;
            }
            if prev.encoding == Encoding::Sop2 && name == "s_min_u32" {
                let w = prev.words[0];
                let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
                if sdst == u32::from(cur_reg)
                    && let Some((_, max_val)) =
                        sop2_reg_and_const(s0, s1, prev.words.get(1).copied())
                            .or_else(|| sop2_reg_and_const(s1, s0, prev.words.get(1).copied()))
                    && max_val < MAX_SWITCH_CASES as u32
                {
                    bound = Some(((max_val + 1) as usize, prev.offset, None));
                }
                break;
            }
            if prev.encoding == Encoding::Sop2 && name == "s_bfe_u32" {
                let w = prev.words[0];
                let (sdst, s0, s1) = ((w >> 16) & 0x7F, w & 0xFF, (w >> 8) & 0xFF);
                if sdst == u32::from(cur_reg)
                    && s0 < 108
                    && let Some(ctrl) = sop_const(s1, prev.words.get(1).copied())
                    && (ctrl & 0x1F) == 0
                    && (1..=8).contains(&((ctrl >> 16) & 0x7F))
                {
                    bound = Some((1usize << ((ctrl >> 16) & 0x7F), prev.offset, None));
                }
                break;
            }
            if prev.encoding == Encoding::Sop1 && name == "s_mov_b32" {
                let w = prev.words[0];
                let (sdst, s0) = ((w >> 16) & 0x7F, w & 0xFF);
                if sdst == u32::from(cur_reg) && s0 < 108 {
                    cur_reg = s0 as u8;
                    cur_at = prev.offset;
                    continue;
                }
            }
            break;
        }
    }

    let Some((count, bound_at, guard)) = bound else {
        return Ok(None);
    };
    if (count as u64)
        .checked_mul(u64::from(cmp_scale))
        .is_none_or(|v| v > u64::from(u32::MAX))
    {
        return Ok(None);
    }

    // 6. Materialize and validate all `count` case targets.
    let mut targets = Vec::with_capacity(count);
    match kind {
        TableKind::Rodata {
            table_addr,
            base_pc,
            requires_non_neg_disp,
        } => {
            if table_addr < 0 {
                return Err(isa(setpc.offset, "far jump target outside the code"));
            }
            let table_off = table_addr as usize;
            if !table_off.is_multiple_of(4) {
                return Err(isa(setpc.offset, "a branch lands inside an instruction"));
            }
            if table_off
                .checked_add(4 * count)
                .is_none_or(|end| end > code.len())
            {
                return Err(isa(setpc.offset, "far jump target outside the code"));
            }
            for k in 0..count {
                let off = table_off + 4 * k;
                let disp = i32::from_le_bytes(code[off..off + 4].try_into().expect("4 bytes"));
                if requires_non_neg_disp && disp < 0 {
                    return Err(isa(setpc.offset, "far jump target outside the code"));
                }
                let target = base_pc + i64::from(disp);
                match usize::try_from(target) {
                    Ok(t) if t < code.len() && t.is_multiple_of(4) => targets.push(t),
                    Ok(t) if t < code.len() => {
                        return Err(isa(setpc.offset, "a branch lands inside an instruction"));
                    }
                    _ => return Err(isa(setpc.offset, "far jump target outside the code")),
                }
            }
        }
        TableKind::Sled {
            base_pc,
            stride,
            requires_non_neg_disp,
            disp_ops_rev,
        } => {
            for k in 0..count {
                let mut disp_u32 = (k as u32).wrapping_mul(stride);
                let mut disp_exact = i64::from(k as u32) * i64::from(stride);
                for &(du32, di64) in disp_ops_rev.iter().rev() {
                    disp_u32 = disp_u32.wrapping_add(du32);
                    disp_exact += di64;
                }
                let disp_64 = if requires_non_neg_disp {
                    if disp_exact < 0
                        || (disp_u32 as i32) < 0
                        || i64::from(disp_u32) != disp_exact
                    {
                        return Ok(None);
                    }
                    i64::from(disp_u32)
                } else {
                    if disp_exact < i64::from(i32::MIN)
                        || disp_exact > i64::from(i32::MAX)
                        || i64::from(disp_u32 as i32) != disp_exact
                    {
                        return Ok(None);
                    }
                    disp_exact
                };
                let target = base_pc + disp_64;
                match usize::try_from(target) {
                    Ok(t) if t < code.len() && t.is_multiple_of(4) => targets.push(t),
                    Ok(t) if t < code.len() => {
                        return Err(isa(setpc.offset, "a branch lands inside an instruction"));
                    }
                    _ => return Err(isa(setpc.offset, "far jump target outside the code")),
                }
            }
        }
    }

    Ok(Some(SwitchFlow {
        targets,
        cmp_reg,
        cmp_scale,
        bound_at,
        guard,
    }))
}

fn sop_const(code: u32, literal: Option<u32>) -> Option<u32> {
    match code {
        128..=192 => Some(code - 128),
        193..=208 => Some((-(code as i32 - 192)) as u32),
        255 => literal,
        _ => None,
    }
}

fn sop2_reg_and_const(reg_code: u32, const_code: u32, literal: Option<u32>) -> Option<(u32, u32)> {
    if reg_code >= 128 {
        return None;
    }
    Some((reg_code, sop_const(const_code, literal)?))
}

fn operand_writes_reg(op: Option<Operand>, reg: u8) -> bool {
    matches!(op, Some(Operand::Scalar { code, dwords })
        if reg >= code && u16::from(reg) < u16::from(code) + u16::from(dwords))
}

fn sop_writes_scc(encoding: Encoding, name: &str) -> bool {
    match encoding {
        Encoding::Sopc => true,
        Encoding::Sopk => name.starts_with("s_cmpk_") || name == "s_addk_i32",
        _ => {
            let stem = name.split('_').nth(1).unwrap_or("");
            name.contains("saveexec")
                || name.contains("wrexec")
                || matches!(
                    stem,
                    "add"
                        | "sub"
                        | "addc"
                        | "subb"
                        | "min"
                        | "max"
                        | "and"
                        | "or"
                        | "xor"
                        | "andn2"
                        | "orn2"
                        | "nand"
                        | "nor"
                        | "xnor"
                        | "lshl"
                        | "lshr"
                        | "ashr"
                        | "bfe"
                        | "absdiff"
                        | "lshl1"
                        | "lshl2"
                        | "lshl3"
                        | "lshl4"
                        | "not"
                        | "wqm"
                        | "bcnt0"
                        | "bcnt1"
                        | "quadmask"
                        | "abs"
                )
        }
    }
}

fn inst_clobbers(inst: &Instruction, name: &str, reg: u8, check_scc: bool) -> bool {
    match inst.encoding {
        Encoding::Sopp => false,
        Encoding::Sop2 | Encoding::Sop1 | Encoding::Sopc | Encoding::Sopk => {
            let Fields::Sop { dst, .. } = inst.fields(true) else {
                return true;
            };
            operand_writes_reg(dst, reg)
                || ((name.contains("saveexec") || name.contains("wrexec"))
                    && (reg == 126 || reg == 127))
                || (check_scc && sop_writes_scc(inst.encoding, name))
        }
        Encoding::Smem => {
            if name.contains("_load_")
                || matches!(
                    name,
                    "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup"
                )
            {
                let Fields::Smem { data, .. } = inst.fields(true) else {
                    return true;
                };
                operand_writes_reg(data, reg)
            } else {
                false
            }
        }
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p => {
            let Fields::Valu(v) = inst.fields(true) else {
                return true;
            };
            operand_writes_reg(v.dst, reg) || operand_writes_reg(v.carry, reg)
        }
        _ => false,
    }
}

fn instruction(code: &[u8], offset: usize) -> Result<Instruction, ShaderError> {
    let word = |i: usize| {
        code.get(offset + 4 * i..offset + 4 * i + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or(isa(offset, "instruction runs past the end of the code"))
    };
    let w = word(0)?;
    let (encoding, opcode, len) = if w >> 31 == 0 {
        let src0 = w & 0x1FF;
        // Literal constant, SDWA, DPP16, DPP8, DPP8 with fetch-inactive.
        let extra = usize::from(matches!(src0, 0xFF | 0xF9 | 0xFA | 0xE9 | 0xEA));
        match w >> 25 {
            0x3F => {
                let opcode = (w >> 9) & 0xFF;
                // v_nop, v_pipeflush and v_clrexcp ignore SRC0.
                let len = if matches!(opcode, 0x00 | 0x1b | 0x41) { 1 } else { 1 + extra };
                (Encoding::Vop1, opcode, len)
            }
            0x3E => (Encoding::Vopc, (w >> 17) & 0xFF, 1 + extra),
            op => {
                let mk_ak = name(Encoding::Vop2, op as u16).is_some_and(|n| {
                    matches!(
                        n,
                        "v_madmk_f32"
                            | "v_madak_f32"
                            | "v_fmamk_f32"
                            | "v_fmaak_f32"
                            | "v_madmk_f16"
                            | "v_madak_f16"
                            | "v_fmamk_f16"
                            | "v_fmaak_f16"
                    )
                });
                (Encoding::Vop2, op, 1 + extra.max(usize::from(mk_ak)))
            }
        }
    } else if w >> 30 == 0b10 {
        let literal = |srcs: &[u32]| 1 + usize::from(srcs.contains(&0xFF));
        match w >> 23 {
            0x17D => (Encoding::Sop1, (w >> 8) & 0xFF, literal(&[w & 0xFF])),
            0x17E => (
                Encoding::Sopc,
                (w >> 16) & 0x7F,
                literal(&[w & 0xFF, (w >> 8) & 0xFF]),
            ),
            0x17F => (Encoding::Sopp, (w >> 16) & 0x7F, 1),
            _ if w >> 28 == 0b1011 => {
                let op = (w >> 23) & 0x1F;
                let imm32 = name(Encoding::Sopk, op as u16) == Some("s_setreg_imm32_b32");
                (Encoding::Sopk, op, 1 + usize::from(imm32))
            }
            _ => (
                Encoding::Sop2,
                (w >> 23) & 0x7F,
                literal(&[w & 0xFF, (w >> 8) & 0xFF]),
            ),
        }
    } else {
        let vop3 =
            |w1: u32| 2 + usize::from([w1, w1 >> 9, w1 >> 18].iter().any(|s| s & 0x1FF == 0xFF));
        match w >> 26 {
            0x32 => (Encoding::Vintrp, (w >> 16) & 0x3, 1),
            0x33 => (Encoding::Vop3p, (w >> 16) & 0x7F, vop3(word(1)?)),
            0x35 => (Encoding::Vop3, (w >> 16) & 0x3FF, vop3(word(1)?)),
            0x36 => (Encoding::Ds, (w >> 18) & 0xFF, 2),
            0x37 => {
                let encoding = match (w >> 14) & 3 {
                    0 => Encoding::Flat,
                    1 => Encoding::Scratch,
                    2 => Encoding::Global,
                    _ => return Err(isa(offset, "reserved FLAT segment")),
                };
                (encoding, (w >> 18) & 0x7F, 2)
            }
            0x38 => (Encoding::Mubuf, (w >> 18) & 0x7F | (w >> 25 & 1) << 7, 2),
            0x3A => (
                Encoding::Mtbuf,
                (w >> 16) & 0x7 | (word(1)? >> 21 & 1) << 3,
                2,
            ),
            // Bits 2:1 count extra dwords of non-sequential address registers.
            0x3C => (
                Encoding::Mimg,
                (w >> 18) & 0x7F | (w & 1) << 7,
                2 + (w as usize >> 1 & 3),
            ),
            0x3D => (Encoding::Smem, (w >> 18) & 0xFF, 2),
            0x3E => (Encoding::Exp, 0, 2),
            _ => return Err(isa(offset, "unknown encoding")),
        }
    };
    let opcode = opcode as u16;
    Ok(Instruction {
        offset,
        encoding,
        opcode,
        words: (0..len).map(word).collect::<Result<_, _>>()?,
        name: name(encoding, opcode),
    })
}

fn name(encoding: Encoding, opcode: u16) -> Option<&'static str> {
    use opcodes as t;
    let (table, op) = match encoding {
        Encoding::Sop2 => (t::SOP2, opcode),
        Encoding::Sopk => (t::SOPK, opcode),
        Encoding::Sop1 => (t::SOP1, opcode),
        Encoding::Sopc => (t::SOPC, opcode),
        Encoding::Sopp => (t::SOPP, opcode),
        Encoding::Smem => (t::SMEM, opcode),
        Encoding::Vop2 => (t::VOP2, opcode),
        Encoding::Vop1 => (t::VOP1, opcode),
        Encoding::Vopc => (t::VOPC, opcode),
        // VOP3 also encodes the VOPC, VOP2 and VOP1 opcodes at fixed bases.
        Encoding::Vop3 => match opcode {
            0x000..0x100 => (t::VOPC, opcode),
            0x100..0x140 => (t::VOP2, opcode - 0x100),
            0x180..0x200 => (t::VOP1, opcode - 0x180),
            _ => (t::VOP3, opcode),
        },
        Encoding::Vop3p => (t::VOP3P, opcode),
        Encoding::Vintrp => (t::VINTRP, opcode),
        Encoding::Ds => (t::DS, opcode),
        Encoding::Mubuf => (t::MUBUF, opcode),
        Encoding::Mtbuf => (t::MTBUF, opcode),
        Encoding::Mimg => (t::MIMG, opcode),
        Encoding::Exp => return Some("exp"),
        Encoding::Flat => (t::FLAT, opcode),
        Encoding::Global => (t::GLOBAL, opcode),
        Encoding::Scratch => (t::SCRATCH, opcode),
    };
    table
        .binary_search_by_key(&op, |&(o, _)| o)
        .ok()
        .map(|i| table[i].1)
}

fn isa(offset: usize, reason: &'static str) -> ShaderError {
    ShaderError::Isa { offset, reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S_ENDPGM: u32 = 0xBF81_0000;
    /// s_branch / s_cbranch_scc0 with a dword offset relative to the next instruction.
    const fn sopp(op: u32, simm16: i16) -> u32 {
        0xBF80_0000 | op << 16 | simm16 as u16 as u32
    }

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn summary(code: &[u32]) -> Vec<(usize, usize, &'static str)> {
        decode(&bytes(code))
            .unwrap()
            .iter()
            .map(|i| (i.offset, i.words.len(), i.name().unwrap_or("?")))
            .collect()
    }

    #[test]
    fn operandless_vop1_preserves_the_following_instruction() {
        for (opcode, name) in [(0, "v_nop"), (0x1b, "v_pipeflush"), (0x41, "v_clrexcp")] {
            for src in 0..=0x1ff {
                let word = 0x7e00_0000 | (opcode << 9) | src;
                assert_eq!(summary(&[word, S_ENDPGM]), [(0, 1, name), (4, 1, "s_endpgm")], "{name} SRC0={src:#x}");
            }
        }
        assert_eq!(summary(&[0x7e00_02ff, 123, S_ENDPGM]), [(0, 2, "v_mov_b32"), (8, 1, "s_endpgm")]);
    }

    #[test]
    fn vop3_cmpx_writes_the_active_exec_lanes() {
        let code = bytes(&[0xd411_0005, 0x0001_e501, S_ENDPGM]);
        let decoded = decode(&code).unwrap();
        assert_eq!(decoded[0].name(), Some("v_cmpx_lt_f32"));
        for (wave64, dwords) in [(false, 1), (true, 2)] {
            let Fields::Valu(v) = decoded[0].fields(wave64) else { panic!("expected a vector instruction") };
            assert_eq!(v.dst, Some(Operand::Scalar { code: 126, dwords }));
        }
    }

    #[test]
    fn flat_offsets_ignore_bit_eleven() {
        let offset = |word0: u32| {
            let code = bytes(&[word0, 0x0000_0001, S_ENDPGM]);
            match decode(&code).unwrap()[0].fields(false) {
                Fields::Flat { offset, .. } => offset,
                fields => panic!("{fields:?}"),
            }
        };
        // flat_load_dword v0, v[1:2]: the FLAT offset is 11-bit and
        // unsigned, so bit 11 is ignored (0x800 -> 0, 0xfff -> 0x7ff).
        assert_eq!(offset(0xDC30_0800), 0);
        assert_eq!(offset(0xDC30_0FFF), 0x7FF);
    }

    #[test]
    fn tables_are_sorted() {
        for t in [
            opcodes::SOP2,
            opcodes::SOPK,
            opcodes::SOP1,
            opcodes::SOPC,
            opcodes::SOPP,
            opcodes::SMEM,
            opcodes::VOP2,
            opcodes::VOP1,
            opcodes::VOPC,
            opcodes::VOP3,
            opcodes::VOP3P,
            opcodes::VINTRP,
            opcodes::DS,
            opcodes::MUBUF,
            opcodes::MTBUF,
            opcodes::MIMG,
            opcodes::FLAT,
            opcodes::GLOBAL,
            opcodes::SCRATCH,
        ] {
            assert!(t.windows(2).all(|w| w[0].0 < w[1].0));
        }
    }

    #[test]
    fn lengths_and_names() {
        let code = [
            0xBE80_03FF,
            0x3F80_0000, // s_mov_b32 s0, literal
            0x0600_0000, // v_add_f32 v0, s0, v0
            0xD54B_0000,
            0x03FE_0000,
            0x4000_0000, // v_fma_f32 with a literal src2
            0xF080_0F0A,
            0,
            0, // image_sample (2D) with one extra address dword
            0xF800_080F,
            0, // exp
            S_ENDPGM,
        ];
        assert_eq!(
            summary(&code),
            [
                (0, 2, "s_mov_b32"),
                (8, 1, "v_add_f32"),
                (12, 3, "v_fma_f32"),
                (24, 3, "image_sample"),
                (36, 2, "exp"),
                (44, 1, "s_endpgm"),
            ]
        );
    }

    #[test]
    fn follows_branches_and_skips_data() {
        let code = [
            sopp(0x04, 1), // s_cbranch_scc0 -> 8
            sopp(0x02, 1), // s_branch -> 12
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM, // data follows the program end
            0xFFFF_FFFF,
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| i.0).collect();
        assert_eq!(found, [0, 4, 8, 12]);
    }

    #[test]
    fn follows_far_jumps() {
        let code = [
            0xBE88_1F00, // s_getpc_b64 s[8:9]
            0x8008_FF08,
            20,          // s_add_u32 s8, s8, 20  -> 4 + 20 = 24
            0x8209_8009, // s_addc_u32 s9, s9, 0
            0xBE80_2008, // s_setpc_b64 s[8:9]
            0xFFFF_FFFF, // not code
            S_ENDPGM,
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| (i.0, i.2)).collect();
        assert_eq!(
            found,
            [
                (0, "s_getpc_b64"),
                (4, "s_add_u32"),
                (12, "s_addc_u32"),
                (16, "s_setpc_b64"),
                (24, "s_endpgm"),
            ]
        );
        // Through other registers (a handover to another stage): the path ends.
        assert_eq!(summary(&[0xBE80_2018, S_ENDPGM]).len(), 1);
    }

    #[test]
    fn follows_far_jumps_backward() {
        // The compiler's backward far jump adds a negative offset: the low
        // dword as a 32-bit literal, the high dword as -1 with the carry.
        let code = [
            sopp(0x02, 1), // s_branch -> 8, past the jump target
            S_ENDPGM,      // the far jump's target: only it reaches here
            0xBE88_1F00,   // s_getpc_b64 s[8:9]
            0x8008_FF08,
            0xFFFF_FFF8, // s_add_u32 s8, s8, -8 -> 12 - 8 = 4
            0x8209_C109, // s_addc_u32 s9, s9, -1
            0xBE80_2008, // s_setpc_b64 s[8:9]
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| (i.0, i.2)).collect();
        assert_eq!(
            found,
            [
                (0, "s_branch"),
                (4, "s_endpgm"),
                (8, "s_getpc_b64"),
                (12, "s_add_u32"),
                (20, "s_addc_u32"),
                (24, "s_setpc_b64"),
            ]
        );
    }

    #[test]
    fn follows_far_jump_commuted_and_inline_const() {
        let code = [
            0xBE88_1F00, // s_getpc_b64 s[8:9] (pc4 = 4)
            0x8008_0890, // s_add_u32 s8, 16, s8 -> 20
            0x8209_8009, // s_addc_u32 s9, s9, 0
            0xBE80_2008, // s_setpc_b64 s[8:9]
            0xFFFF_FFFF, // dead island
            S_ENDPGM,
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| (i.0, i.2)).collect();
        assert_eq!(
            found,
            [
                (0, "s_getpc_b64"),
                (4, "s_add_u32"),
                (8, "s_addc_u32"),
                (12, "s_setpc_b64"),
                (20, "s_endpgm"),
            ]
        );
    }

    #[test]
    fn follows_far_jump_distinct_dest_and_lookback() {
        let code = [
            0xBE88_1F00, // 0: s_getpc_b64 s[8:9] (pc4 = 4)
            0xBF80_0000, // 4: s_nop 0
            0x800A_FF08,
            28,          // 8: s_add_u32 s10, s8, 28 -> 32
            0xBE8C_0380, // 16: s_mov_b32 s12, 0
            0x820B_8009, // 20: s_addc_u32 s11, s9, 0
            0xBE80_200A, // 24: s_setpc_b64 s[10:11]
            0xFFFF_FFFF, // 28: dead island
            S_ENDPGM,    // 32: target
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| (i.0, i.2)).collect();
        assert_eq!(
            found,
            [
                (0, "s_getpc_b64"),
                (4, "s_nop"),
                (8, "s_add_u32"),
                (16, "s_mov_b32"),
                (20, "s_addc_u32"),
                (24, "s_setpc_b64"),
                (32, "s_endpgm"),
            ]
        );
    }

    #[test]
    fn follows_far_jump_sub_backward() {
        let code = [
            sopp(0x02, 1), // 0: s_branch -> 8
            S_ENDPGM,      // 4: backward far-jump target
            0xBE88_1F00,   // 8: s_getpc_b64 s[8:9] (pc4 = 12)
            0x808A_8808,   // 12: s_sub_u32 s10, s8, 8 -> 4
            0x828B_8009,   // 16: s_subb_u32 s11, s9, 0
            0xBE80_200A,   // 20: s_setpc_b64 s[10:11]
        ];
        let found: Vec<_> = summary(&code).iter().map(|i| (i.0, i.2)).collect();
        assert_eq!(
            found,
            [
                (0, "s_branch"),
                (4, "s_endpgm"),
                (8, "s_getpc_b64"),
                (12, "s_sub_u32"),
                (16, "s_subb_u32"),
                (20, "s_setpc_b64"),
            ]
        );
    }

    #[test]
    fn rejects_far_jump_bad_high_and_clobbers() {
        // Non-zero sign extension for small positive offset.
        let bad_hi = [
            0xBE88_1F00,
            0x8008_9008, // s_add_u32 s8, s8, 16
            0x8209_8109, // s_addc_u32 s9, s9, 1
            0xBE80_2008,
            0xFFFF_FFFF,
            S_ENDPGM,
        ];
        assert_eq!(summary(&bad_hi).len(), 4);

        // Clobbered SCC between s_add_u32 and s_addc_u32.
        let clobber_scc = [
            0xBE88_1F00,
            0x8008_9408, // s_add_u32 s8, s8, 20
            0xBF06_8080, // s_cmp_eq_u32 0, 0
            0x8209_8009, // s_addc_u32 s9, s9, 0
            0xBE80_2008,
            0xFFFF_FFFF,
            S_ENDPGM,
        ];
        assert_eq!(summary(&clobber_scc).len(), 5);

        // Clobbered s8 between s_getpc_b64 and s_add_u32.
        let clobber_lo = [
            0xBE88_1F00,
            0xBE88_0380, // s_mov_b32 s8, 0
            0x8008_9408,
            0x8209_8009,
            0xBE80_2008,
            0xFFFF_FFFF,
            S_ENDPGM,
        ];
        assert_eq!(summary(&clobber_lo).len(), 5);

        // Misaligned target (+17).
        let unaligned = [
            0xBE88_1F00,
            0x8008_9108, // s_add_u32 s8, s8, 17
            0x8209_8009,
            0xBE80_2008,
            0xFFFF_FFFF,
            S_ENDPGM,
        ];
        assert!(matches!(
            decode(&bytes(&unaligned)),
            Err(ShaderError::Isa {
                reason: "a branch lands inside an instruction",
                ..
            })
        ));
    }

    #[test]
    fn rejects_bad_code() {
        assert!(decode(&[0; 3]).is_err(), "size not a multiple of 4");
        assert!(
            decode(&bytes(&[sopp(0x02, 100)])).is_err(),
            "branch out of range"
        );
        assert!(
            decode(&bytes(&[0xBE80_03FF])).is_err(),
            "literal past the end"
        );
        assert!(
            decode(&bytes(&[0xE400_0000, 0])).is_err(),
            "unknown encoding"
        );
        // s_cbranch_scc0 into the literal of the s_mov_b32 at 4.
        assert!(decode(&bytes(&[sopp(0x04, 1), 0xBE80_03FF, S_ENDPGM, S_ENDPGM])).is_err());
    }
}
