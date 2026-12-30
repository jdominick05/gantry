//! `s_setreg_{imm32,b32}` and `s_getreg_b32` handling (#371).
//!
//! The RDNA2 ISA (30 November 2020) specifies the access instructions in
//! section 5.8 (Table 15) and the hardware-register encoding table in Table 16:
//! `SIMM16 = {size[4:0], offset[4:0], hwRegId[5:0]}`, with `hwRegId` 1 = MODE,
//! 20 = FLAT_SCRATCH_LO and 21 = FLAT_SCRATCH_HI. Section 3.5 (Table 4) and
//! section 6.4 (Table 24) give the MODE register layout: `FP_ROUND[3:0]` with
//! `[1:0]` the single-precision round mode and `[3:2]` the double/half
//! round mode; 0 = nearest even, 1 = +infinity, 2 = -infinity, 3 = toward
//! zero. Section 3.12.1 (Table 6) says the initial round/denorm modes come
//! from the launch registers (`SPI_SHADER_PGM_RSRC1_*.{float,round}_mode`),
//! which this crate's `Program` and `Io` descriptions do not carry. The
//! initial double/half round mode therefore defaults to round-to-nearest-even
//! (0), the value the existing lowerings assume, and a caller that knows the
//! launch mode can override it through `emit_compute_with_initial_round`
//! (the other entry points pass the default; see `spirv::emit_stage`).
//!
//! Two forms are exact no-ops and emit nothing:
//!
//! - a write to FLAT_SCRATCH_LO/HI, by either form (the `s_setreg_imm32_b32`
//!   literal or an `s_setreg_b32` SGPR, whatever its value), when the program
//!   has no scratch or flat memory access (`scratch_*` / `flat_*`, whose
//!   hardware addressing uses the flat-scratch base, RDNA2 sections 9.5 and
//!   9.8) and no `s_getreg_b32` read-back of those registers. The written
//!   value then cannot influence any result, so no constant proof is asked
//!   of an `s_setreg_b32` source here; a write beside an access or a
//!   read-back is refused as `flat scratch register`.
//! - a write to MODE `FP_ROUND[3:2]` (hwreg offset 2, size 2) whose value is
//!   tracked through the control-flow graph. The write is dropped, and every
//!   operation that rounds a result to double or half precision (see
//!   [`fp_round_half_affected`]) is refused as `fp round mode` while the
//!   tracked state is anything but nearest even — except `v_interp_p2_f16`,
//!   which is also accepted under tracked round-toward-zero (`3`) and lowered
//!   with RTZ narrowing. No result is ever approximated under +infinity,
//!   -infinity, or a join of differing modes. Rounding is never emulated here.
//!
//! Everything else keeps a precise refusal: another hardware register is
//! `setreg register` (the POPS packer included), a MODE write of any other
//! field - the single-precision bits, the denorm bits, a full-width write or
//! one straddling fields - is `setreg mode field`, a MODE `s_setreg_b32`
//! whose SGPR source is not a provable constant is `setreg source`, and a
//! MODE read-back beside a MODE write is `setreg readback`. `s_round_mode 0`
//! resets tracked `FP_ROUND[3:2]` to `RNE` (RDNA2 section 5.8, Table 15) so a
//! default reset after an RTZ bracket is tracked accurately for f16
//! interpolation; non-zero `s_round_mode` and `s_denorm_mode` keep their
//! existing handling and are not tracked by this pass.

use super::alu_spec::{AluOp, alu_spec};
use super::half::{F16Op, HalfOp, UnaryF16, half_op};
use crate::ShaderError;
use crate::gfx10::{Fields, Operand, inline_float};
use crate::ir::{Inst, Phi, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

/// The MODE hardware register id (RDNA2 section 5.8, Table 16).
const HWREG_MODE: u32 = 1;
/// The flat-scratch hardware register ids (Table 16).
const HWREG_FLAT_SCRATCH_LO: u32 = 20;
const HWREG_FLAT_SCRATCH_HI: u32 = 21;
/// The scalar operand code for the always-zero NULL register.
const SCALAR_NULL: u8 = 125;

/// Round-to-nearest-even, the assumed initial `FP_ROUND[3:2]` value.
pub(super) const FP_ROUND_RNE: u8 = 0;
/// Round-toward-zero `FP_ROUND[3:2]` value.
pub(super) const FP_ROUND_RTZ: u8 = 3;

fn err<T>(offset: usize, what: &'static str) -> Result<T, ShaderError> {
    Err(ShaderError::Unsupported { offset, what })
}

/// The `{id, offset, size}` a `SIMM16` hardware-register encoding names
/// (RDNA2 section 5.8): id bits 5:0, offset bits 10:6, size bits 15:11 plus
/// one (1..32).
fn hwreg_fields(imm: u16) -> (u32, u32, u32) {
    (
        u32::from(imm & 0x3F),
        u32::from(imm >> 6 & 0x1F),
        u32::from(imm >> 11 & 0x1F) + 1,
    )
}

/// The constant an operand names outright: a literal or an inline integer or
/// float code, mirroring the decoder's inline table.
fn operand_constant(operand: &Operand) -> Option<u32> {
    match operand {
        Operand::Const(code @ 128..=192) => Some(u32::from(*code) - 128),
        Operand::Const(code @ 193..=208) => Some((-(i32::from(*code) - 192)) as u32),
        Operand::Const(code) => inline_float(*code).map(|(bits, _)| bits),
        Operand::Literal(bits) => Some(*bits),
        _ => None,
    }
}

/// The definitions of every SSA value in `program`, by the value written.
struct Definitions<'a> {
    insts: HashMap<Value, &'a Inst>,
    phis: HashMap<Value, &'a Phi>,
}

impl<'a> Definitions<'a> {
    fn new(program: &'a Program) -> Self {
        let mut insts = HashMap::new();
        let mut phis = HashMap::new();
        for block in &program.blocks {
            for phi in &block.phis {
                phis.insert(phi.value, phi);
            }
            for inst in &block.insts {
                for (_, value) in &inst.writes {
                    insts.insert(*value, inst);
                }
            }
        }
        Self { insts, phis }
    }

    /// The constant `value` provably holds, following `s_mov_b32` copies and
    /// `s_movk_i32` definitions (and a phi whose every argument is the same
    /// provable constant). Anything else - a program input, a load, an
    /// arithmetic result - is not provable here. `seen` is the recursion
    /// stack: a value leaves it when its own proof finishes, so a phi whose
    /// arguments share a definition still proves through both arms.
    fn constant(&self, value: Value, seen: &mut HashSet<Value>) -> Option<u32> {
        if !seen.insert(value) {
            return None;
        }
        let proved = self.constant_inner(value, seen);
        seen.remove(&value);
        proved
    }

    fn constant_inner(&self, value: Value, seen: &mut HashSet<Value>) -> Option<u32> {
        if let Some(phi) = self.phis.get(&value) {
            let mut agreed: Option<u32> = None;
            for arg in &phi.args {
                let arg = self.constant(*arg, seen)?;
                match agreed {
                    None => agreed = Some(arg),
                    Some(previous) if previous == arg => {}
                    _ => return None,
                }
            }
            return agreed;
        }
        let inst = self.insts.get(&value)?;
        let Fields::Sop { src, imm, .. } = &inst.fields else {
            return None;
        };
        match inst.name() {
            "s_mov_b32" => self.operand_value(inst, src.first()?, seen),
            "s_movk_i32" => imm.map(|value| i32::from(value as i16) as u32),
            _ => None,
        }
    }

    /// The constant an instruction's operand provably holds: an SGPR source
    /// follows the value it reaches in `inst`; anything else must name its
    /// constant outright ([`operand_constant`]). The decoder yields
    /// `Operand::Scalar` for source codes 0..=127 (`fields::source`), so the
    /// `Operand::Const` arm below (real-SGPR codes 0..=101) is unreachable
    /// from decoded programs; it is kept so a hand-built `Program` naming an
    /// SGPR that way resolves identically instead of refusing.
    fn operand_value(
        &self,
        inst: &Inst,
        operand: &Operand,
        seen: &mut HashSet<Value>,
    ) -> Option<u32> {
        match operand {
            Operand::Scalar { code, .. } if *code == SCALAR_NULL => Some(0),
            Operand::Scalar { code, .. } => {
                let read = (*inst).read(Reg::S(*code))?;
                self.constant(read, seen)
            }
            Operand::Const(code @ 0..=101) => {
                let read = (*inst).read(Reg::S(*code))?;
                self.constant(read, seen)
            }
            operand => operand_constant(operand),
        }
    }
}

/// The value an `s_setreg_b32` writes: its SGPR source's provable constant.
fn setreg_b32_value(defs: &Definitions, inst: &Inst) -> Option<u32> {
    let Fields::Sop { src, .. } = &inst.fields else {
        return None;
    };
    defs.operand_value(inst, src.first()?, &mut HashSet::new())
}

/// The value an `s_setreg_imm32_b32` writes: its 32-bit literal.
fn setreg_imm32_value(inst: &Inst) -> Option<u32> {
    let Fields::Sop { src, .. } = &inst.fields else {
        return None;
    };
    match src.first()? {
        Operand::Literal(bits) => Some(*bits),
        _ => None,
    }
}

/// What a program-wide scan of the setreg forms found.
#[derive(Default)]
struct Scan {
    /// A `scratch_*` or `flat_*` access anywhere.
    has_flat_access: bool,
    /// An `s_getreg_b32` of FLAT_SCRATCH_LO/HI anywhere.
    flat_readback: bool,
    /// A setreg of MODE anywhere (any field form).
    has_mode_write: bool,
}

fn scan(program: &Program) -> Scan {
    let mut scan = Scan::default();
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            if name.starts_with("scratch_") || name.starts_with("flat_") {
                scan.has_flat_access = true;
            }
            let Fields::Sop { imm: Some(imm), .. } = &inst.fields else {
                continue;
            };
            let (id, _, _) = hwreg_fields(*imm);
            match name {
                "s_getreg_b32" if id == HWREG_FLAT_SCRATCH_LO || id == HWREG_FLAT_SCRATCH_HI => {
                    scan.flat_readback = true;
                }
                "s_setreg_b32" | "s_setreg_imm32_b32" if id == HWREG_MODE => {
                    scan.has_mode_write = true;
                }
                _ => {}
            }
        }
    }
    scan
}

/// Whether `name` rounds a result to f64 precision under `FP_ROUND[3:2]`,
/// other than the shapes that return a boolean, an integer or a mere
/// selection. Every f64 operation is refused downstream today; naming the
/// round mode first under a non-RNE state keeps the refusal precise about
/// why the program cannot be translated exactly.
fn f64_rounding(name: &str) -> bool {
    if !name.contains("_f64") {
        return false;
    }
    if name.starts_with("v_cmp") || name.contains("_class_") {
        return false;
    }
    !matches!(
        name,
        "v_cvt_f32_f64"
            | "v_cvt_i32_f64"
            | "v_cvt_u32_f64"
            | "v_min_f64"
            | "v_max_f64"
            | "v_frexp_mant_f64"
            | "v_frexp_exp_i32_f64"
    )
}

/// Whether an instruction's rounding the MODE `FP_ROUND[3:2]` field governs:
/// it rounds a result to double or half precision (RDNA2 sections 3.5 and
/// 6.4). That is the supported f16 arithmetic of the `half` family except the
/// selections (`min`/`max`/`med3` return an operand unchanged) - and a
/// selection carrying an output modifier is no longer a selection: `omod`
/// scales its result by a power of two, which rounds to half precision, so
/// those count too - the packed forms of the same, `v_fma_mixlo/hi_f16`, the
/// integer-to-half conversions `v_cvt_f16_{i16,u16}`, and `v_cvt_f16_f32`
/// (affected: its output rounding to half follows this field). It is not
/// `v_cvt_pkrtz_f16_f32`, whose name fixes round-to-zero, not
/// the exact widenings and packings (`v_cvt_f32_f16`, `v_pack_b32_f16`), not
/// the half-to-integer conversions, and not `v_fma_mix_f32`, whose result is
/// single precision (`FP_ROUND[1:0]`). The f16 interpolation's rounding
/// instruction `v_interp_p2_f16` (RFC 0015 F2) rounds its f32 interpolant to
/// half, so it is included; its `v_interp_p1ll_f16` writes no rounded half
/// here. Unary `f16` math (`sqrt`/`log`/`exp`/`fract`/`sin`/`cos`) rounds to
/// half precision and is included; fixed-mode rounding ops
/// (`floor`/`ceil`/`trunc`/`rndne`) are not. Double-precision operations
/// ([`f64_rounding`]) are included for the same reason.
pub(super) fn fp_round_half_affected(inst: &Inst) -> bool {
    let name = inst.name();
    let omod = match &inst.fields {
        Fields::Valu(value) => value.omod,
        _ => 0,
    };
    match half_op(name) {
        Some(HalfOp::F16 { op, .. }) => {
            matches!(
                op,
                F16Op::Add
                    | F16Op::Sub
                    | F16Op::SubRev
                    | F16Op::Mul
                    | F16Op::Fma
                    | F16Op::Unary(
                        UnaryF16::Sqrt
                            | UnaryF16::Log
                            | UnaryF16::Exp
                            | UnaryF16::Fract
                            | UnaryF16::Sin
                            | UnaryF16::Cos
                    )
            ) || (matches!(
                op,
                F16Op::Min | F16Op::Max | F16Op::Min3 | F16Op::Max3 | F16Op::Med3
            ) && omod != 0)
        }
        Some(HalfOp::Fmac)
        | Some(HalfOp::FmaLit)
        | Some(HalfOp::Ldexp)
        | Some(HalfOp::Rcp)
        | Some(HalfOp::Rsq)
        | Some(HalfOp::PkFmac)
        | Some(HalfOp::Mix { .. })
        | Some(HalfOp::CvtF16 { .. }) => true,
        _ => {
            matches!(
                alu_spec(name).map(|spec| spec.op),
                Some(AluOp::F32ToF16 { rtz: false, .. })
            ) || name == "v_interp_p2_f16"
                || f64_rounding(name)
                // A scaled `min`/`max` is no longer a selection.
                || omod != 0 && matches!(name, "v_min_f64" | "v_max_f64")
        }
    }
}

/// The tracked `FP_ROUND[3:2]` state at a point: a known mode (0..=3) or
/// unknown (a join of differing modes, or an unprovable predecessor).
#[derive(Clone, Copy, PartialEq, Eq)]
enum ModeState {
    Known(u8),
    Unknown,
}

fn meet(states: impl Iterator<Item = Option<ModeState>>) -> Option<ModeState> {
    let mut agreed: Option<ModeState> = None;
    for state in states.flatten() {
        match (agreed, state) {
            (None, state) => agreed = Some(state),
            (Some(ModeState::Known(a)), ModeState::Known(b)) if a == b => {}
            (Some(ModeState::Unknown), _) => {}
            _ => agreed = Some(ModeState::Unknown),
        }
    }
    agreed
}

/// Check every `s_setreg` form in `program` and track the MODE
/// `FP_ROUND[3:2]` writes against `initial_half_round` (0..=3; the launch
/// mode the caller asserts, RNE by default). Returns the instruction sites
/// `(block_index, inst_index)` of `v_interp_p2_f16` that run under known RTZ
/// (`3`), or the first refusal in block order / after the dataflow settles.
/// A program with neither a setreg nor an affected operation is unchanged.
pub(super) fn check_setreg(
    program: &Program,
    initial_half_round: u8,
) -> Result<HashSet<(usize, usize)>, ShaderError> {
    if initial_half_round > 3 {
        return Err(ShaderError::Malformed("initial fp round mode"));
    }
    let scan = scan(program);
    let defs = Definitions::new(program);

    // Classification pass, in block order: the MODE value each accepted
    // MODE write installs, parallel to the blocks' instructions.
    let mut mode_writes: Vec<Vec<Option<u8>>> = Vec::with_capacity(program.blocks.len());
    for block in &program.blocks {
        let mut writes = Vec::with_capacity(block.insts.len());
        for inst in &block.insts {
            let mut mode_write = None;
            let name = inst.name();
            if name == "s_round_mode" && matches!(inst.fields, Fields::Sopp { imm: 0 }) {
                mode_write = Some(FP_ROUND_RNE);
            } else if let Fields::Sop { imm: Some(imm), .. } = &inst.fields {
                let (id, offset, size) = hwreg_fields(*imm);
                let off = inst.machine.offset;
                match name {
                    "s_getreg_b32" if id == HWREG_MODE && scan.has_mode_write => {
                        return err(off, "setreg readback");
                    }
                    "s_setreg_b32" | "s_setreg_imm32_b32"
                        if id == HWREG_FLAT_SCRATCH_LO || id == HWREG_FLAT_SCRATCH_HI =>
                    {
                        // No access and no read-back: the value is
                        // unobservable, so neither form needs a proof.
                        if scan.has_flat_access || scan.flat_readback {
                            return err(off, "flat scratch register");
                        }
                    }
                    "s_setreg_b32" | "s_setreg_imm32_b32" if id == HWREG_MODE => {
                        if offset != 2 || size != 2 {
                            return err(off, "setreg mode field");
                        }
                        let value = if name == "s_setreg_imm32_b32" {
                            setreg_imm32_value(inst)
                        } else {
                            setreg_b32_value(&defs, inst)
                        };
                        let Some(value) = value else {
                            return err(off, "setreg source");
                        };
                        mode_write = Some((value & 3) as u8);
                    }
                    "s_setreg_b32" | "s_setreg_imm32_b32" => {
                        return err(off, "setreg register");
                    }
                    _ => {}
                }
            }
            writes.push(mode_write);
        }
        mode_writes.push(writes);
    }

    // Forward dataflow over the machine CFG: a block's entry state is the
    // meet of its predecessors' exit states (block 0 also meets the initial
    // mode), and a MODE write replaces the state for the rest of its block.
    let count = program.blocks.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (block, program_block) in program.blocks.iter().enumerate() {
        for successor in program_block.exit.successors() {
            if successor < count {
                preds[successor].push(block);
            }
        }
    }
    let initial = ModeState::Known(initial_half_round);
    let mut entry: Vec<Option<ModeState>> = vec![None; count];
    let mut exit: Vec<Option<ModeState>> = vec![None; count];
    loop {
        let mut changed = false;
        for block in 0..count {
            let mut states: Vec<Option<ModeState>> =
                preds[block].iter().map(|pred| exit[*pred]).collect();
            if block == 0 {
                states.push(Some(initial));
            }
            let block_entry = meet(states.into_iter());
            if block_entry != entry[block] {
                entry[block] = block_entry;
                changed = true;
            }
            let mut state = entry[block];
            for write in &mode_writes[block] {
                if let Some(value) = write {
                    state = Some(ModeState::Known(*value));
                }
            }
            if state != exit[block] {
                exit[block] = state;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // The settled states: affected operations require known RNE, except
    // `v_interp_p2_f16` which also supports known RTZ (`3`). Unreachable
    // blocks (no entry state) never run.
    let mut rtz_interp_p2 = HashSet::new();
    for (block_index, block) in program.blocks.iter().enumerate() {
        let Some(mut state) = entry[block_index] else {
            continue;
        };
        for (inst_index, inst) in block.insts.iter().enumerate() {
            if let Some(value) = mode_writes[block_index][inst_index] {
                state = ModeState::Known(value);
            } else if fp_round_half_affected(inst) {
                if state == ModeState::Known(FP_ROUND_RTZ) && inst.name() == "v_interp_p2_f16" {
                    rtz_interp_p2.insert((block_index, inst_index));
                } else if state != ModeState::Known(FP_ROUND_RNE) {
                    return err(inst.machine.offset, "fp round mode");
                }
            }
        }
    }
    Ok(rtz_interp_p2)
}
