use super::const_prop::collect_const_u32;
use super::liveness::{live_values, mask_high_values, program_keeps_old};
use super::queries::{has_split_wave64_exec, program_uses_exec, saveexec_op};
use super::{is_exec_reg, is_vcc_reg};
use crate::gfx10::Operand;
use crate::ir::{Inst, Program, Reg, Value};
use crate::spirv::wqm::{WqmMode, wqm_mode};
use std::collections::{HashMap, HashSet};

/// Whether the program uses an integer 64-bit pair (or an inline integer
/// constant) as a wave mask, or joins a mask dword with an integer dword at
/// a phi (#379). A value used as a mask means bit `lane` of the integer for
/// each invocation, so the lowering reads `SubgroupLocalInvocationId`
/// (`lane`); a mask dword materialised as its packed integer bits ballots
/// (`ballot`). An inline constant that is all zero or all one in the wave's
/// lanes folds to a constant boolean and needs neither. This mirrors the
/// conversion points in `emit_stage::wave`/`alu`: an integer source is a
/// register pair whose low dword the type pass does not have as a boolean,
/// or an inline integer constant. A paired dword that *is* a boolean (a
/// mixed-type pair) materialises with one ballot of that dword.
pub(in crate::spirv) struct IntegerMaskUse {
    pub(in crate::spirv) lane: bool,
    pub(in crate::spirv) ballot: bool,
}

/// The bits of a one-dword mask source that are known when the module is made: a constant, a
/// literal, NULL, or an ordinary SGPR that `const_u32` knows.
pub(in crate::spirv) fn known_mask_dword(
    inst: &Inst,
    operand: &Operand,
    const_u32: &HashMap<Value, u32>,
) -> Option<u32> {
    super::inline_bits(operand).or_else(|| match *operand {
        Operand::Literal(bits) => Some(bits),
        Operand::Scalar {
            code: crate::gfx10::NULL,
            ..
        } => Some(0),
        Operand::Scalar { code, .. }
            if !is_exec_reg(Reg::S(code)) && !is_vcc_reg(Reg::S(code)) && code != crate::ir::M0 =>
        {
            inst.read(Reg::S(code))
                .and_then(|v| const_u32.get(&v).copied())
        }
        _ => None,
    })
}

/// [`known_mask_dword`] for a pair: its low and its high dword.
pub(in crate::spirv) fn known_mask_pair(
    inst: &Inst,
    operand: &Operand,
    const_u32: &HashMap<Value, u32>,
) -> Option<(u32, u32)> {
    super::wide::inline_int64(operand).or_else(|| match *operand {
        Operand::Literal(bits) => Some((bits, 0)),
        Operand::Scalar { code, dwords: 2 }
            if code % 2 == 0 && !is_exec_reg(Reg::S(code)) && !is_vcc_reg(Reg::S(code)) =>
        {
            let dword = |code: Option<u8>| {
                code.and_then(|c| inst.read(Reg::S(c)))
                    .and_then(|v| const_u32.get(&v).copied())
            };
            dword(Some(code)).zip(dword(code.checked_add(1)))
        }
        _ => None,
    })
}

/// The boolean that a mask of these bits is in every lane, if it is the same in all of them.
pub(in crate::spirv) const fn every_lane(lo: u32, hi: u32, wave64: bool) -> Option<bool> {
    match (lo, hi) {
        (0, 0) => Some(false),
        (u32::MAX, u32::MAX) => Some(true),
        (0, _) if !wave64 => Some(false),
        (u32::MAX, _) if !wave64 => Some(true),
        _ => None,
    }
}

pub(in crate::spirv) fn integer_mask_use(program: &Program, is_graphics: bool) -> IntegerMaskUse {
    use super::alu_spec::Ty;
    let mask_high = mask_high_values(program, is_graphics);
    let types = super::alu_spec::value_types(program, &HashSet::new(), is_graphics, &mask_high);
    let ty_of = |value: Value| types.get(&value).copied().unwrap_or(Ty::U32);
    let is_mask_pair = |inst: &Inst, operand: &Operand| -> bool {
        let Operand::Scalar { code, dwords: 2 } = *operand else {
            return false;
        };
        inst.read(Reg::S(code))
            .is_some_and(|value| ty_of(value) == Ty::Bool)
    };
    let is_mask_dword_any = |inst: &Inst, operand: &Operand| -> bool {
        let Operand::Scalar { code, .. } = *operand else {
            return false;
        };
        is_exec_reg(Reg::S(code))
            || inst
                .read(Reg::S(code))
                .is_some_and(|value| ty_of(value) == Ty::Bool)
    };
    let is_int_dword = |inst: &Inst, operand: &Operand| -> bool {
        let Operand::Scalar { code, .. } = *operand else {
            return false;
        };
        !is_exec_reg(Reg::S(code))
            && inst
                .read(Reg::S(code))
                .is_some_and(|value| ty_of(value) != Ty::Bool)
    };
    let inline_needs_lane = |operand: &Operand| -> bool {
        super::wide::inline_int64(operand).is_some_and(|(lo, hi)| {
            if program.wave64 {
                !((lo == 0 && hi == 0) || (lo == u32::MAX && hi == u32::MAX))
            } else {
                lo != 0 && lo != u32::MAX
            }
        })
    };
    let inline_needs_lane_b32 = |operand: &Operand| -> bool {
        super::inline_bits(operand).is_some()
            && !matches!(*operand, Operand::Const(128) | Operand::Const(193))
    };
    // A register pair (or, when `single`, its lone low dword in wave32)
    // whose low dword is not a boolean.
    let is_int_pair = |inst: &Inst, operand: &Operand, single: bool| -> bool {
        let Operand::Scalar { code, dwords } = *operand else {
            return false;
        };
        if dwords != if single { 1 } else { 2 } {
            return false;
        }
        inst.read(Reg::S(code))
            .is_some_and(|value| ty_of(value) != Ty::Bool)
    };
    let pair_hi_bool = |inst: &Inst, operand: &Operand| -> bool {
        program.wave64
            && matches!(operand, Operand::Scalar { code, dwords: 2 }
                if inst.read(Reg::S(code + 1)).is_some_and(|v| ty_of(v) == Ty::Bool))
    };
    // The high dword is a boolean that `wide_scan_source` reads with a ballot of its own. In
    // wave32 the high half of a mask pair is no such dword: no lane has a bit there.
    let hi_ballot = |inst: &Inst, operand: &Operand| -> bool {
        matches!(*operand, Operand::Scalar { code, dwords: 2 }
        if code
            .checked_add(1)
            .and_then(|hi| inst.read(Reg::S(hi)))
            .is_some_and(|v| {
                ty_of(v) == Ty::Bool && (program.wave64 || !mask_high.contains(&v))
            }))
    };
    let uses_exec = program_uses_exec(program);
    let keeps_old = program_keeps_old(program);
    let live = live_values(program, uses_exec, keeps_old, &HashSet::new());
    let const_u32 = collect_const_u32(program, uses_exec);
    let is_fold_const_32 = |inst: &Inst, operand: &Operand| -> bool {
        known_mask_dword(inst, operand, &const_u32)
            .is_some_and(|bits| every_lane(bits, bits, false).is_some())
    };
    let is_fold_const_64 = |inst: &Inst, operand: &Operand| -> bool {
        known_mask_pair(inst, operand, &const_u32)
            .is_some_and(|(lo, hi)| every_lane(lo, hi, program.wave64).is_some())
    };
    let mut result = IntegerMaskUse {
        lane: has_split_wave64_exec(program),
        ballot: false,
    };
    let w64_cross_half_bool = |inst: &Inst, operand: &Operand, target_is_hi: bool| -> bool {
        if !program.wave64 {
            return false;
        }
        let Operand::Scalar { code, .. } = *operand else {
            return false;
        };
        let Some(val) = inst.read(Reg::S(code)) else {
            return false;
        };
        if ty_of(val) != Ty::Bool {
            return false;
        }
        let src_is_hi =
            code == crate::ir::EXEC + 1 || code == crate::ir::VCC + 1 || mask_high.contains(&val);
        src_is_hi != target_is_hi
    };
    for inst in program.blocks.iter().flat_map(|block| &block.insts) {
        let name = inst.name();
        let sources = super::operands(inst);
        let first_int_lane = |result: &mut IntegerMaskUse, inst: &Inst, operand: &Operand| {
            if !is_fold_const_64(inst, operand)
                && (inline_needs_lane(operand) || is_int_pair(inst, operand, false))
            {
                result.lane = true;
                result.ballot |= pair_hi_bool(inst, operand);
            }
        };
        let mark_lane = |result: &mut IntegerMaskUse| {
            result.lane = true;
        };
        let mark_ballot = |result: &mut IntegerMaskUse| {
            result.ballot = true;
        };
        let dest_is_mask = |inst: &Inst| -> bool {
            inst.writes.iter().any(|&(reg, val)| {
                is_exec_reg(reg) || (matches!(reg, Reg::S(_)) && ty_of(val) == Ty::Bool)
            })
        };
        match name {
            "s_mov_b32" => {
                if dest_is_mask(inst) {
                    if program.wave64 && inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg)) {
                        let target_is_hi = inst
                            .writes
                            .iter()
                            .any(|&(reg, _)| reg == Reg::S(crate::ir::EXEC + 1));
                        if let Some(source) = sources.first()
                            && w64_cross_half_bool(inst, source, target_is_hi)
                        {
                            mark_ballot(&mut result);
                        }
                    } else if !program.wave64
                        && let Some(source) = sources.first()
                        && !is_fold_const_32(inst, source)
                        && (is_int_dword(inst, source) || inline_needs_lane_b32(source))
                    {
                        mark_lane(&mut result);
                    }
                } else if inst
                    .writes
                    .iter()
                    .find(|(reg, _)| *reg != Reg::Scc)
                    .is_some_and(|&(_, value)| ty_of(value) != Ty::Bool)
                    && sources
                        .first()
                        .is_some_and(|source| is_mask_dword_any(inst, source))
                {
                    mark_ballot(&mut result);
                }
            }
            "v_mov_b32" => {
                if super::emit_stage::valu_plain_no_mods(inst)
                    && sources
                        .first()
                        .is_some_and(|source| is_mask_dword_any(inst, source))
                {
                    mark_ballot(&mut result);
                }
            }
            "v_or3_b32" | "v_xor3_b32" | "v_and_or_b32" | "v_and_b32" | "v_or_b32"
            | "v_xor_b32" => {
                let count = if matches!(name, "v_or3_b32" | "v_xor3_b32" | "v_and_or_b32") {
                    3
                } else {
                    2
                };
                if super::emit_stage::valu_plain_no_mods(inst)
                    && sources
                        .iter()
                        .take(count)
                        .any(|source| is_mask_dword_any(inst, source))
                {
                    mark_ballot(&mut result);
                }
            }
            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
            | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_not_b32" | "s_ff0_i32_b32"
            | "s_ff1_i32_b32" | "s_bcnt0_i32_b32" | "s_bcnt1_i32_b32" | "s_flbit_i32_b32"
            | "s_flbit_i32" | "s_quadmask_b32" => {
                if dest_is_mask(inst) {
                    if name == "s_quadmask_b32" {
                        let writes_exec_b32 = inst.writes.iter().any(|&(reg, _)| {
                            if program.wave64 {
                                is_exec_reg(reg)
                            } else {
                                reg == Reg::S(crate::ir::EXEC)
                            }
                        });
                        if writes_exec_b32 {
                            mark_lane(&mut result);
                            if sources.first().is_some_and(|s| is_mask_dword_any(inst, s)) {
                                mark_ballot(&mut result);
                            }
                        }
                    } else if program.wave64
                        && inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg))
                        && !matches!(
                            name,
                            "s_ff0_i32_b32"
                                | "s_ff1_i32_b32"
                                | "s_bcnt0_i32_b32"
                                | "s_bcnt1_i32_b32"
                                | "s_flbit_i32_b32"
                                | "s_flbit_i32"
                        )
                    {
                        let target_is_hi = inst
                            .writes
                            .iter()
                            .any(|&(reg, _)| reg == Reg::S(crate::ir::EXEC + 1));
                        let count = if name == "s_not_b32" { 1 } else { 2 };
                        if sources
                            .iter()
                            .take(count)
                            .any(|s| w64_cross_half_bool(inst, s, target_is_hi))
                        {
                            mark_ballot(&mut result);
                        }
                    } else if !program.wave64
                        && matches!(
                            name,
                            "s_and_b32"
                                | "s_or_b32"
                                | "s_xor_b32"
                                | "s_andn2_b32"
                                | "s_orn2_b32"
                                | "s_nand_b32"
                                | "s_nor_b32"
                                | "s_xnor_b32"
                        )
                        && sources.iter().take(2).any(|s| {
                            !is_fold_const_32(inst, s)
                                && (is_int_dword(inst, s) || inline_needs_lane_b32(s))
                        })
                    {
                        mark_lane(&mut result);
                    }
                } else {
                    let count = if matches!(
                        name,
                        "s_ff0_i32_b32"
                            | "s_ff1_i32_b32"
                            | "s_bcnt0_i32_b32"
                            | "s_bcnt1_i32_b32"
                            | "s_flbit_i32_b32"
                            | "s_flbit_i32"
                            | "s_quadmask_b32"
                            | "s_not_b32"
                    ) {
                        1
                    } else {
                        2
                    };
                    let ordinary_bool = !program.wave64
                        && matches!(
                            name,
                            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
                        )
                        && inst
                            .writes
                            .iter()
                            .find(|(reg, _)| *reg != Reg::Scc)
                            .is_some_and(|&(reg, value)| {
                                matches!(reg, Reg::S(dst) if dst < crate::ir::VCC)
                                    && ty_of(value) == Ty::Bool
                            });
                    let live_scc = inst.write(Reg::Scc).is_some_and(|scc| live.contains(&scc));
                    if (!ordinary_bool || live_scc)
                        && sources
                            .iter()
                            .take(count)
                            .any(|s| is_mask_dword_any(inst, s))
                    {
                        mark_ballot(&mut result);
                    }
                }
            }
            "s_mov_b64" | "s_not_b64" => {
                if dest_is_mask(inst)
                    && let Some(source) = sources.first()
                {
                    first_int_lane(&mut result, inst, source);
                }
            }
            "s_bfm_b32" | "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let writes_exec_b32 = inst.writes.iter().any(|&(reg, _)| {
                    if program.wave64 {
                        is_exec_reg(reg)
                    } else {
                        reg == Reg::S(crate::ir::EXEC)
                    }
                });
                if writes_exec_b32 {
                    mark_lane(&mut result);
                    if sources.iter().take(2).any(|s| is_mask_dword_any(inst, s)) {
                        mark_ballot(&mut result);
                    }
                }
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                if inst.writes.iter().any(|&(reg, _)| {
                    if program.wave64 {
                        is_exec_reg(reg)
                    } else {
                        reg == Reg::S(crate::ir::EXEC)
                    }
                }) {
                    mark_lane(&mut result);
                }
            }
            "s_bitset0_b64" | "s_bitset1_b64" => {
                if dest_is_mask(inst) {
                    mark_lane(&mut result);
                }
            }
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" | "s_bfm_b64" | "s_quadmask_b64" => {
                if dest_is_mask(inst) {
                    mark_lane(&mut result);
                    let dword_ballot = if name == "s_bfm_b64" {
                        sources.iter().take(2).any(|s| is_mask_dword_any(inst, s))
                    } else if name == "s_quadmask_b64" {
                        false
                    } else {
                        sources.get(1).is_some_and(|s| is_mask_dword_any(inst, s))
                    };
                    if dword_ballot {
                        mark_ballot(&mut result);
                    }
                }
                if name != "s_bfm_b64"
                    && let Some(source) = sources.first()
                    && (is_mask_pair(inst, source) || hi_ballot(inst, source))
                {
                    mark_ballot(&mut result);
                }
            }
            "s_bitreplicate_b64_b32" => {
                if dest_is_mask(inst) {
                    mark_lane(&mut result);
                }
                if sources.first().is_some_and(|s| is_mask_dword_any(inst, s)) {
                    mark_ballot(&mut result);
                }
            }
            "s_wqm_b32" => {
                // The same question the emitter asks, so a high mask dword,
                // which reads as an integer, counts too.
                if dest_is_mask(inst)
                    && !program.wave64
                    && let Some(source) = sources.first()
                    && !is_fold_const_32(inst, source)
                    && wqm_mode(inst, program, &types, &mask_high) == WqmMode::IntToMask
                {
                    mark_lane(&mut result);
                }
            }
            "s_wqm_b64" => {
                if dest_is_mask(inst)
                    && let Some(source) = sources.first()
                {
                    first_int_lane(&mut result, inst, source);
                }
            }
            "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64" => {
                if let Some(source) = sources.first() {
                    first_int_lane(&mut result, inst, source);
                }
            }
            "s_andn1_wrexec_b32" | "s_andn2_wrexec_b32" => {
                if !program.wave64
                    && let Some(source) = sources.first()
                    && !is_fold_const_32(inst, source)
                    && (is_int_dword(inst, source) || inline_needs_lane_b32(source))
                {
                    mark_lane(&mut result);
                }
            }
            name if saveexec_op(name).is_some() => {
                let is_b32 = saveexec_op(name).is_some_and(|(_, b32)| b32);
                if is_b32 {
                    if !program.wave64
                        && let Some(source) = sources.first()
                        && !is_fold_const_32(inst, source)
                        && (is_int_dword(inst, source) || inline_needs_lane_b32(source))
                    {
                        mark_lane(&mut result);
                    }
                } else if let Some(source) = sources.first() {
                    first_int_lane(&mut result, inst, source);
                }
            }
            "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                if inst
                    .read(Reg::S(crate::ir::VCC))
                    .is_some_and(|v| ty_of(v) != Ty::Bool)
                {
                    mark_lane(&mut result);
                }
            }
            "v_cndmask_b32" => {
                if let Some(source) = sources.get(2) {
                    if program.wave64 {
                        first_int_lane(&mut result, inst, source);
                    } else if is_int_pair(inst, source, true) {
                        mark_lane(&mut result);
                    }
                }
            }
            "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                if let Some(source) = sources.get(2) {
                    if program.wave64 {
                        first_int_lane(&mut result, inst, source);
                    } else if is_int_dword(inst, source) || inline_needs_lane_b32(source) {
                        mark_lane(&mut result);
                    }
                }
            }
            "s_cmp_eq_u64" | "s_cmp_lg_u64" | "s_bitcmp0_b64" | "s_bitcmp1_b64" => {
                let count = if name.starts_with("s_bitcmp") { 1 } else { 2 };
                for source in sources.iter().take(count) {
                    if matches!(source, Operand::Const(251 | 252))
                        || matches!(*source, Operand::Scalar { code, dwords: 2 }
                            if is_exec_reg(Reg::S(code))
                                || inst
                                    .read(Reg::S(code))
                                    .is_some_and(|v| ty_of(v) == Ty::Bool)
                        )
                        || hi_ballot(inst, source)
                    {
                        mark_ballot(&mut result);
                    }
                }
            }
            "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
            | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" => {
                if sources.len() >= 2 {
                    let left_mask = is_mask_pair(inst, &sources[0]);
                    let right_mask = is_mask_pair(inst, &sources[1]);
                    let mixed = (left_mask
                        && (inline_needs_lane(&sources[1])
                            || is_int_pair(inst, &sources[1], false)
                            || super::wide::inline_int64(&sources[1]).is_some()))
                        || (right_mask
                            && (inline_needs_lane(&sources[0])
                                || is_int_pair(inst, &sources[0], false)
                                || super::wide::inline_int64(&sources[0]).is_some()));
                    let both_int_to_mask = dest_is_mask(inst) && !left_mask && !right_mask;
                    if mixed || both_int_to_mask {
                        first_int_lane(&mut result, inst, &sources[0]);
                        first_int_lane(&mut result, inst, &sources[1]);
                        // An ordinary (integer) destination materialises the
                        // result mask with one ballot.
                        if mixed
                            && inst
                                .writes
                                .iter()
                                .find(|(reg, _)| *reg != Reg::Scc)
                                .is_some_and(|&(_, value)| ty_of(value) != Ty::Bool)
                        {
                            mark_ballot(&mut result);
                        }
                    }
                }
            }
            "s_cselect_b64" | "s_cmov_b64" => {
                // Mask pair with a constant 0 or -1 (inline or SGPR-held):
                // no lane read (the constant folds), but an ordinary
                // destination materialises by ballot. Two integer pairs into a
                // mask destination extract bit `lane`.
                let pair: Option<[Operand; 2]> = if name == "s_cmov_b64" {
                    if let crate::gfx10::Fields::Sop {
                        dst: Some(dst_op),
                        src,
                        ..
                    } = &inst.fields
                    {
                        src.first().map(|&s0| [s0, *dst_op])
                    } else {
                        None
                    }
                } else if sources.len() >= 2 {
                    Some([sources[0], sources[1]])
                } else {
                    None
                };
                if let Some(pair) = pair {
                    let left_mask = is_mask_pair(inst, &pair[0]);
                    let right_mask = is_mask_pair(inst, &pair[1]);
                    let form = (left_mask && is_fold_const_64(inst, &pair[1]))
                        || (right_mask && is_fold_const_64(inst, &pair[0]));
                    if form
                        && inst
                            .writes
                            .iter()
                            .find(|(reg, _)| *reg != Reg::Scc)
                            .is_some_and(|&(_, value)| ty_of(value) != Ty::Bool)
                    {
                        mark_ballot(&mut result);
                    }
                    if dest_is_mask(inst) && !(left_mask && right_mask) && !form {
                        first_int_lane(&mut result, inst, &pair[0]);
                        first_int_lane(&mut result, inst, &pair[1]);
                    }
                }
            }
            "s_cselect_b32" | "s_cmov_b32" => {
                let pair: Option<[Operand; 2]> = if name == "s_cmov_b32" {
                    if let crate::gfx10::Fields::Sop {
                        dst: Some(dst_op),
                        src,
                        ..
                    } = &inst.fields
                    {
                        src.first().map(|&s0| [s0, *dst_op])
                    } else {
                        None
                    }
                } else if sources.len() >= 2 {
                    Some([sources[0], sources[1]])
                } else {
                    None
                };
                if let Some(pair) = pair {
                    if dest_is_mask(inst) {
                        if program.wave64 && inst.writes.iter().any(|&(reg, _)| is_exec_reg(reg)) {
                            let target_is_hi = inst
                                .writes
                                .iter()
                                .any(|&(reg, _)| reg == Reg::S(crate::ir::EXEC + 1));
                            if pair
                                .iter()
                                .any(|s| w64_cross_half_bool(inst, s, target_is_hi))
                            {
                                mark_ballot(&mut result);
                            }
                        } else if !program.wave64
                            && pair.iter().any(|s| {
                                !is_fold_const_32(inst, s)
                                    && (is_int_dword(inst, s) || inline_needs_lane_b32(s))
                            })
                        {
                            mark_lane(&mut result);
                        }
                    } else {
                        let ordinary_bool = !program.wave64
                            && inst
                                .writes
                                .iter()
                                .find(|(reg, _)| *reg != Reg::Scc)
                                .is_some_and(|&(reg, value)| {
                                    matches!(reg, Reg::S(dst) if dst < crate::ir::VCC)
                                        && ty_of(value) == Ty::Bool
                                });
                        if !ordinary_bool && pair.iter().any(|s| is_mask_dword_any(inst, s)) {
                            mark_ballot(&mut result);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // A live ordinary-SGPR phi whose result is an integer dword but one of
    // whose arms is a mask dword: the mask arm reaches the phi as its packed
    // lane bits (one ballot on that edge). A promoted `Ty::Bool` ordinary-SGPR
    // phi with a `Ty::U32` arm folds known `0`/`-1` constants with zero
    // subgroup reads and otherwise extracts bit `lane` (`lane = true`, never
    // `ballot = true`).
    for block in &program.blocks {
        for phi in &block.phis {
            let Reg::S(code) = phi.reg else {
                continue;
            };
            if !live.contains(&phi.value)
                || (code >= crate::ir::VCC && !is_vcc_reg(phi.reg) && !is_exec_reg(phi.reg))
            {
                continue;
            }
            if ty_of(phi.value) == Ty::U32 {
                // In wave32, the odd high half (`s5` of a `s[4:5]` `_b64` mask
                // pair) beside a promoted/bool `s4` phi lowers any `mask_high`
                // boolean arm straight to `0` (`put_mask_ballot` with `is_hi`)
                // and emits zero ballots; keep lone odd phis setting `ballot`.
                let paired_w32_hi = !program.wave64
                    && code % 2 == 1
                    && block
                        .phis
                        .iter()
                        .any(|p| p.reg == Reg::S(code - 1) && ty_of(p.value) == Ty::Bool)
                    && phi.args.iter().all(|&arg| {
                        arg == phi.value || ty_of(arg) != Ty::Bool || mask_high.contains(&arg)
                    });
                if !paired_w32_hi
                    && phi
                        .args
                        .iter()
                        .any(|&arg| arg != phi.value && ty_of(arg) == Ty::Bool)
                {
                    result.ballot = true;
                }
            } else if ty_of(phi.value) == Ty::Bool {
                if program.wave64
                    && code % 2 == 1
                    && block.phis.iter().any(|p| p.reg == Reg::S(code - 1))
                {
                    continue;
                }
                let partner_reg = if code % 2 == 0 {
                    Reg::S(code + 1)
                } else {
                    Reg::S(code - 1)
                };
                let phi_partner = program
                    .wave64
                    .then(|| block.phis.iter().find(|p| p.reg == partner_reg))
                    .flatten();
                for (pos, &arg) in phi.args.iter().enumerate() {
                    if arg == phi.value || ty_of(arg) != Ty::U32 {
                        continue;
                    }
                    let arg_const = const_u32.get(&arg).copied();
                    let is_fold_const = if program.wave64 {
                        let partner =
                            phi_partner
                                .and_then(|h| h.args.get(pos).copied())
                                .or_else(|| {
                                    block.preds.get(pos).and_then(|&pred| {
                                        crate::cfg::value_at_end(program, pred, partner_reg)
                                    })
                                });
                        let partner_bool = partner.is_some_and(|v| ty_of(v) == Ty::Bool);
                        let partner_const = partner.and_then(|v| const_u32.get(&v).copied());
                        !partner_bool
                            && matches!(
                                (arg_const, partner_const),
                                (Some(0), Some(0)) | (Some(u32::MAX), Some(u32::MAX))
                            )
                    } else {
                        matches!(arg_const, Some(0) | Some(u32::MAX))
                    };
                    if !is_fold_const {
                        result.lane = true;
                    }
                }
            }
        }
    }
    result
}
