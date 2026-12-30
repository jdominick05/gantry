//! Register classification, VALU modifier validation, mask operand
//! helpers, and compare opcode classification.

use super::alu_spec::{Ty, alu_spec};
use super::{
    OP_F_ORD_EQUAL, OP_F_ORD_GREATER_THAN, OP_F_ORD_GREATER_THAN_EQUAL, OP_F_ORD_LESS_THAN,
    OP_F_ORD_LESS_THAN_EQUAL, OP_F_ORD_NOT_EQUAL, OP_F_UNORD_EQUAL, OP_F_UNORD_GREATER_THAN,
    OP_F_UNORD_GREATER_THAN_EQUAL, OP_F_UNORD_LESS_THAN, OP_F_UNORD_LESS_THAN_EQUAL,
    OP_F_UNORD_NOT_EQUAL, OP_I_EQUAL, OP_I_NOT_EQUAL, OP_S_GREATER_THAN, OP_S_GREATER_THAN_EQUAL,
    OP_S_LESS_THAN, OP_S_LESS_THAN_EQUAL, OP_U_GREATER_THAN, OP_U_GREATER_THAN_EQUAL,
    OP_U_LESS_THAN, OP_U_LESS_THAN_EQUAL, emit_stage, half, operands, wide,
};
use crate::gfx10::{Dpp, Fields, Operand};
use crate::ir::{Inst, Reg, Value};
use std::collections::HashMap;

fn is_mask_reg(reg: Reg) -> bool {
    match reg {
        Reg::Scc => true,
        Reg::S(code) => {
            code == crate::ir::VCC
                || code == crate::ir::VCC + 1
                || code == crate::ir::EXEC
                || code == crate::ir::EXEC + 1
        }
        Reg::V(_) => false,
    }
}

/// An ordinary scalar register or SCC: a wave-wide value, not a per-lane mask.
fn is_scalar_reg(reg: Reg) -> bool {
    matches!(reg, Reg::Scc | Reg::S(_)) && !is_vcc_reg(reg) && !is_exec_reg(reg)
}

/// Whether `operand` names a pair whose low dword the type table has as a
/// boolean: VCC, EXEC, or a scalar pair a mask save wrote (`s_and_saveexec`).
/// The whole-mask flags (`src_vccz`/`src_execz`) are not pairs of registers.
pub(super) fn bool_pair(inst: &Inst, operand: &Operand, types: &HashMap<Value, Ty>) -> bool {
    let code = match *operand {
        Operand::Scalar { code, dwords } if dwords == 2 => code,
        _ => return false,
    };
    inst.read(Reg::S(code))
        .and_then(|value| types.get(&value).copied())
        == Some(Ty::Bool)
}

pub(super) fn is_exec_reg(reg: Reg) -> bool {
    match reg {
        Reg::S(code) => code == crate::ir::EXEC || code == crate::ir::EXEC + 1,
        _ => false,
    }
}

/// Whether a VALU instruction carries any modifier (`emit_io` refuses all
/// modifiers).
pub(super) fn valu_has_modifiers(inst: &Inst) -> bool {
    let Fields::Valu(value) = &inst.fields else {
        return false;
    };
    let mix = inst.name() == "v_fma_mix_f32";
    let source_modifier = match value.dpp {
        Some(Dpp::Lanes { .. }) => value.opsel != 0 || value.opsel_hi != 0,
        Some(Dpp::Row { .. }) => {
            value.neg != 0 || value.abs != 0 || value.opsel != 0 || value.opsel_hi != 0
        }
        None => {
            !mix && (value.neg != 0 || value.abs != 0 || value.opsel != 0 || value.opsel_hi != 0)
        }
    };
    value.clamp || value.omod != 0 || value.sdwa.is_some() || source_modifier
}

/// Output scale factor (`omod`: 1 -> *2.0, 2 -> *4.0, 3 -> *0.5) as `f32` bits.
pub(super) fn omod_scale(omod: u8) -> Option<u32> {
    match omod & 3 {
        1 => Some(2.0f32.to_bits()),
        2 => Some(4.0f32.to_bits()),
        3 => Some(0.5f32.to_bits()),
        _ => None,
    }
}

fn valu_has_float_modifiers(value: &crate::gfx10::Valu) -> bool {
    value.abs != 0 || value.neg != 0 || value.clamp || value.omod != 0
}

pub(super) fn sdwa_src_count(inst: &Inst) -> usize {
    match inst.machine.encoding {
        crate::gfx10::Encoding::Vop1 => 1,
        _ => 2,
    }
}

/// Whether a VALU instruction in `emit_compute` (and stage emitters) carries
/// a modifier that is not lowered: unsupported `opsel`, invalid SDWA
/// combinations, or float/output/sext modifiers on incompatible operands or
/// results.
pub(super) fn valu_unsupported_modifier(inst: &Inst) -> bool {
    let Fields::Valu(value) = &inst.fields else {
        return false;
    };
    let name = inst.name();
    if name.starts_with("v_interp_") {
        // Interpolation decodes its own modifiers (`op_sel[3]` is the p2's
        // half) and refuses the rest by name (RFC 0015 section 9.5).
        return false;
    }
    if name == "v_fma_mix_f32" {
        return value.sdwa.is_some() || value.dpp.is_some() || value.abs != 0;
    }
    if name == "v_fma_legacy_f32" && (value.sdwa.is_some() || value.dpp.is_some()) {
        return true;
    }
    if emit_stage::is_permlane(name) {
        // RDNA 2 ISA §12.12: 32-bit VOP3 `v_permlane{,x}16_b32` only uses
        // `op_sel[0]` (`FI`) and `op_sel[1]` (`BOUND_CTRL`); `op_sel[3:2]` are
        // unused and ignored.
        return !(inst.machine.encoding == crate::gfx10::Encoding::Vop3
            && value.opsel_hi == 0
            && value.neg_hi == 0
            && value.sdwa.is_none()
            && value.dpp.is_none()
            && !valu_has_float_modifiers(value));
    }
    if emit_stage::is_dot_op(name) {
        return emit_stage::dot_refusal(inst).is_some();
    }
    if emit_stage::is_wide_media_op(name) {
        return emit_stage::wide_media_unsupported_modifier(inst);
    }
    if half::is_half_op(name) {
        return half::half_unsupported_modifier(inst);
    }
    if wide::is_wide_op(name) {
        return wide::wide_unsupported_modifier(inst);
    }
    if emit_stage::is_f64_op(name) {
        return emit_stage::f64_unsupported_modifier(inst);
    }
    let is_known_no_mod_valu = matches!(
        name,
        "v_movrels_b32"
            | "v_movreld_b32"
            | "v_swap_b32"
            | "v_readfirstlane_b32"
            | "v_readlane_b32"
            | "v_writelane_b32"
            | "v_mbcnt_lo_u32_b32"
            | "v_mbcnt_hi_u32_b32"
    );
    let is_known_valu = is_known_no_mod_valu
        || matches!(
            name,
            "v_mov_b32" | "v_cndmask_b32" | "v_fmac_f32" | "v_fmac_legacy_f32" | "v_mac_f32"
        )
        || compare_spec(name).is_some()
        || alu_spec(name).is_some();
    if !is_known_valu {
        // Let `emit_stage::body()` report the actual unimplemented opcode name
        // instead of masking VOP3P `opsel_hi` or VOP3 source modifiers as
        // `"valu modifier"`.
        return false;
    }
    if value.opsel_hi != 0 || value.neg_hi != 0 {
        return true;
    }
    let allowed_opsel: u8 = if inst.machine.encoding == crate::gfx10::Encoding::Vop3 {
        match name {
            "v_pack_b32_f16" => 0b0011,
            "v_cvt_f32_f16" => 0b0001,
            "v_cvt_f16_f32" => 0b1000,
            _ if compare_spec(name).is_some_and(|spec| spec.half.is_some()) => {
                if matches!(
                    compare_spec(name).expect("checked").kind,
                    CompareKind::ClassF16
                ) {
                    0b0001
                } else {
                    0b0011
                }
            }
            _ => 0,
        }
    } else {
        0
    };
    if value.opsel & !allowed_opsel != 0 {
        return true;
    }
    if value.dpp.is_some() && value.sdwa.is_some() {
        return true;
    }
    if value.dpp.is_some() && emit_stage::dpp_base(name).is_none() {
        return valu_has_float_modifiers(value);
    }
    if value.sdwa.is_none() && !valu_has_float_modifiers(value) {
        return false;
    }
    let has_float = valu_has_float_modifiers(value);
    let (arg_tys, result_ty, src_count): (&[Ty], Option<Ty>, usize) = match name {
        "v_mov_b32" => {
            if operands(inst)
                .first()
                .is_some_and(|op| mask_operand(op).is_some())
            {
                return true;
            }
            if has_float {
                (&[Ty::F32], Some(Ty::F32), 1)
            } else {
                (&[Ty::U32], Some(Ty::U32), 1)
            }
        }
        "v_cndmask_b32" => (&[Ty::F32, Ty::F32], None, 2),
        "v_fmac_f32" | "v_fmac_legacy_f32" | "v_mac_f32" => (&[Ty::F32, Ty::F32], Some(Ty::F32), 2),
        _ if compare_spec(name).is_some() => {
            let spec = compare_spec(name).expect("checked");
            let args = match spec.half {
                Some(HalfCmp::F16) => {
                    if matches!(spec.kind, CompareKind::ClassF16) {
                        &[Ty::F32, Ty::U32][..]
                    } else {
                        &[Ty::F32, Ty::F32][..]
                    }
                }
                Some(HalfCmp::I16 | HalfCmp::U16) => &[Ty::U32, Ty::U32][..],
                None => match spec.args {
                    [Ty::F32, Ty::F32] => &[Ty::F32, Ty::F32][..],
                    [Ty::F32, Ty::U32] => &[Ty::F32, Ty::U32][..],
                    _ => &[Ty::U32, Ty::U32][..],
                },
            };
            (args, None, 2)
        }
        _ if alu_spec(name).is_some() => {
            let spec = alu_spec(name).expect("checked");
            let args = match name {
                // `v_cvt_f32_f16` and `v_pack_b32_f16` read 16-bit float halves
                // stored as low bits of `Ty::U32`, but VOP3 `abs`/`neg` still
                // operate on their half-float sign bit.
                "v_cvt_f32_f16" => &[Ty::F32][..],
                "v_pack_b32_f16" => &[Ty::F32, Ty::F32][..],
                _ => spec.args,
            };
            (args, Some(spec.result), operands(inst).len())
        }
        _ => return true,
    };
    if let Some(sdwa) = value.sdwa {
        if !matches!(
            inst.machine.encoding,
            crate::gfx10::Encoding::Vop1
                | crate::gfx10::Encoding::Vop2
                | crate::gfx10::Encoding::Vopc
        ) || matches!(
            name,
            "v_madmk_f32" | "v_madak_f32" | "v_fmamk_f32" | "v_fmaak_f32" | "v_readfirstlane_b32"
        ) {
            return true;
        }
        let sdwa_srcs = sdwa_src_count(inst);
        if sdwa.dst_sel > 6 || sdwa.dst_unused > 2 {
            return true;
        }
        if (0..sdwa_srcs).any(|i| sdwa.src_sel[i] > 6) {
            return true;
        }
        if value
            .src
            .iter()
            .take(sdwa_srcs)
            .any(|op| matches!(op, Operand::Literal(_)))
        {
            return true;
        }
        if (value.abs | value.neg | sdwa.sext) >> sdwa_srcs != 0 {
            return true;
        }
        if compare_spec(name).is_some() && (sdwa.dst_sel != 6 || sdwa.dst_unused != 0) {
            return true;
        }
        if name == "v_mov_b32" {
            if sdwa.sext != 0 && has_float {
                return true;
            }
        } else if name == "v_cndmask_b32" {
            if (sdwa.sext & (value.abs | value.neg)) != 0 {
                return true;
            }
        } else {
            for i in 0..sdwa_srcs {
                if (sdwa.sext >> i) & 1 != 0 && arg_tys.get(i) != Some(&Ty::U32) {
                    return true;
                }
            }
        }
    }
    let float_cmp_clamp_ok = inst.machine.encoding == crate::gfx10::Encoding::Vop3
        && compare_spec(name).is_some_and(|spec| {
            !matches!(spec.kind, CompareKind::ClassF32 | CompareKind::ClassF16)
                && (spec.args == [Ty::F32, Ty::F32] || spec.half == Some(HalfCmp::F16))
        });
    let clamp_ok = result_ty == Some(Ty::F32)
        || float_cmp_clamp_ok
        || matches!(
            name,
            "v_cvt_f16_f32"
                | "v_cvt_pkrtz_f16_f32"
                | "v_add_nc_u32"
                | "v_sub_nc_u32"
                | "v_subrev_nc_u32"
                | "v_add_nc_i32"
                | "v_sub_nc_i32"
                | "v_mul_u32_u24"
                | "v_mul_i32_i24"
                | "v_mad_u32_u24"
                | "v_mad_i32_i24"
                | "v_sad_u8"
                | "v_sad_hi_u8"
                | "v_sad_u16"
                | "v_sad_u32"
                | "v_msad_u8"
        );
    let omod_ok = result_ty == Some(Ty::F32) || name == "v_cvt_f16_f32";
    if (value.clamp && !clamp_ok) || (value.omod != 0 && !omod_ok) {
        return true;
    }
    for i in 0..3 {
        if ((value.neg | value.abs) >> i) & 1 != 0
            && (i >= src_count || arg_tys.get(i) != Some(&Ty::F32))
        {
            return true;
        }
    }
    false
}

/// A source operand that is a whole-mask flag rather than this invocation's
/// bit: `vccz` (251) and `execz` (252). Their console meaning is `mask == 0`
/// across the wave; without a wave reduction they are refused. To an analysis
/// a flag is an unknown wave-wide scalar that depends on the mask, never the
/// mask; `scalar_dependency_values` in `exec` keeps the dependency.
pub(super) fn mask_flag(operand: &Operand) -> bool {
    matches!(*operand, Operand::Const(251) | Operand::Const(252))
}

/// The per-lane boolean masks: SCC, and VCC's two dwords. Writing a raw
/// integer into one would spread the same value over every invocation.
pub(super) fn is_vcc_reg(reg: Reg) -> bool {
    matches!(reg, Reg::S(code) if code == crate::ir::VCC || code == crate::ir::VCC + 1)
}

pub(super) fn mask_operand(operand: &Operand) -> Option<Reg> {
    match *operand {
        Operand::Const(253) => Some(Reg::Scc),
        _ => None,
    }
}

/// How a compare lowers: the SPIR-V operation, its two source types, and
/// whether `s_cmpk_*` sign-extends (`_i32`) or zero-extends (`_u32`) `simm16`.
#[derive(Clone, Copy)]
pub(super) enum CompareKind {
    Op(u32),
    Const(bool),
    Ordered { unordered: bool },
    ClassF32,
    ClassF16,
    ClassF64,
    BitCmp { zero: bool },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HalfCmp {
    F16,
    I16,
    U16,
}

#[derive(Clone, Copy)]
pub(super) struct CompareSpec {
    pub(super) kind: CompareKind,
    pub(super) args: [Ty; 2],
    pub(super) signed_imm: bool,
    pub(super) half: Option<HalfCmp>,
    pub(super) f64_cmp: bool,
}

pub(super) fn compare_spec(name: &str) -> Option<CompareSpec> {
    if name == "s_bitcmp0_b32" || name == "s_bitcmp1_b32" {
        return Some(CompareSpec {
            kind: CompareKind::BitCmp {
                zero: name == "s_bitcmp0_b32",
            },
            args: [Ty::U32, Ty::U32],
            signed_imm: false,
            half: None,
            f64_cmp: false,
        });
    }
    let is_cmpk = name.starts_with("s_cmpk_");
    let kind = name
        .strip_prefix("v_cmp_")
        .or_else(|| name.strip_prefix("v_cmpx_"))
        .or_else(|| name.strip_prefix("s_cmp_"))
        .or_else(|| name.strip_prefix("s_cmpk_"))?;
    let spec = |kind, args| CompareSpec {
        kind,
        args,
        signed_imm: is_cmpk && name.ends_with("_i32"),
        half: None,
        f64_cmp: false,
    };
    let half_spec = |kind, half| CompareSpec {
        kind,
        args: [Ty::U32, Ty::U32],
        signed_imm: false,
        half: Some(half),
        f64_cmp: false,
    };
    let f64_spec = |kind| CompareSpec {
        kind,
        args: [Ty::U32, Ty::U32],
        signed_imm: false,
        half: None,
        f64_cmp: true,
    };
    let cmp = |op, ty| spec(CompareKind::Op(op), [ty, ty]);
    let cmp16 = |op, half| half_spec(CompareKind::Op(op), half);
    let cmp64 = |op| f64_spec(CompareKind::Op(op));
    Some(match kind {
        "class_f32" => spec(CompareKind::ClassF32, [Ty::F32, Ty::U32]),
        "class_f16" => half_spec(CompareKind::ClassF16, HalfCmp::F16),
        "class_f64" => f64_spec(CompareKind::ClassF64),
        "f_i32" | "f_u32" => spec(CompareKind::Const(false), [Ty::U32, Ty::U32]),
        "t_i32" | "t_u32" => spec(CompareKind::Const(true), [Ty::U32, Ty::U32]),
        "eq_u32" | "eq_i32" => cmp(OP_I_EQUAL, Ty::U32),
        "ne_u32" | "ne_i32" | "lg_u32" | "lg_i32" => cmp(OP_I_NOT_EQUAL, Ty::U32),
        "gt_u32" => cmp(OP_U_GREATER_THAN, Ty::U32),
        "ge_u32" => cmp(OP_U_GREATER_THAN_EQUAL, Ty::U32),
        "lt_u32" => cmp(OP_U_LESS_THAN, Ty::U32),
        "le_u32" => cmp(OP_U_LESS_THAN_EQUAL, Ty::U32),
        "gt_i32" => cmp(OP_S_GREATER_THAN, Ty::U32),
        "ge_i32" => cmp(OP_S_GREATER_THAN_EQUAL, Ty::U32),
        "lt_i32" => cmp(OP_S_LESS_THAN, Ty::U32),
        "le_i32" => cmp(OP_S_LESS_THAN_EQUAL, Ty::U32),
        "f_f32" => spec(CompareKind::Const(false), [Ty::F32, Ty::F32]),
        "tru_f32" => spec(CompareKind::Const(true), [Ty::F32, Ty::F32]),
        "o_f32" => spec(
            CompareKind::Ordered { unordered: false },
            [Ty::F32, Ty::F32],
        ),
        "u_f32" => spec(CompareKind::Ordered { unordered: true }, [Ty::F32, Ty::F32]),
        "eq_f32" => cmp(OP_F_ORD_EQUAL, Ty::F32),
        "lg_f32" => cmp(OP_F_ORD_NOT_EQUAL, Ty::F32),
        "lt_f32" => cmp(OP_F_ORD_LESS_THAN, Ty::F32),
        "gt_f32" => cmp(OP_F_ORD_GREATER_THAN, Ty::F32),
        "le_f32" => cmp(OP_F_ORD_LESS_THAN_EQUAL, Ty::F32),
        "ge_f32" => cmp(OP_F_ORD_GREATER_THAN_EQUAL, Ty::F32),
        "nlg_f32" => cmp(OP_F_UNORD_EQUAL, Ty::F32),
        "neq_f32" => cmp(OP_F_UNORD_NOT_EQUAL, Ty::F32),
        "nge_f32" => cmp(OP_F_UNORD_LESS_THAN, Ty::F32),
        "nle_f32" => cmp(OP_F_UNORD_GREATER_THAN, Ty::F32),
        "ngt_f32" => cmp(OP_F_UNORD_LESS_THAN_EQUAL, Ty::F32),
        "nlt_f32" => cmp(OP_F_UNORD_GREATER_THAN_EQUAL, Ty::F32),
        "f_f64" => f64_spec(CompareKind::Const(false)),
        "tru_f64" => f64_spec(CompareKind::Const(true)),
        "o_f64" => f64_spec(CompareKind::Ordered { unordered: false }),
        "u_f64" => f64_spec(CompareKind::Ordered { unordered: true }),
        "eq_f64" => cmp64(OP_F_ORD_EQUAL),
        "lg_f64" => cmp64(OP_F_ORD_NOT_EQUAL),
        "lt_f64" => cmp64(OP_F_ORD_LESS_THAN),
        "gt_f64" => cmp64(OP_F_ORD_GREATER_THAN),
        "le_f64" => cmp64(OP_F_ORD_LESS_THAN_EQUAL),
        "ge_f64" => cmp64(OP_F_ORD_GREATER_THAN_EQUAL),
        "nlg_f64" => cmp64(OP_F_UNORD_EQUAL),
        "neq_f64" => cmp64(OP_F_UNORD_NOT_EQUAL),
        "nge_f64" => cmp64(OP_F_UNORD_LESS_THAN),
        "nle_f64" => cmp64(OP_F_UNORD_GREATER_THAN),
        "ngt_f64" => cmp64(OP_F_UNORD_LESS_THAN_EQUAL),
        "nlt_f64" => cmp64(OP_F_UNORD_GREATER_THAN_EQUAL),
        "f_f16" => half_spec(CompareKind::Const(false), HalfCmp::F16),
        "tru_f16" => half_spec(CompareKind::Const(true), HalfCmp::F16),
        "o_f16" => half_spec(CompareKind::Ordered { unordered: false }, HalfCmp::F16),
        "u_f16" => half_spec(CompareKind::Ordered { unordered: true }, HalfCmp::F16),
        "eq_f16" => cmp16(OP_F_ORD_EQUAL, HalfCmp::F16),
        "lg_f16" => cmp16(OP_F_ORD_NOT_EQUAL, HalfCmp::F16),
        "lt_f16" => cmp16(OP_F_ORD_LESS_THAN, HalfCmp::F16),
        "gt_f16" => cmp16(OP_F_ORD_GREATER_THAN, HalfCmp::F16),
        "le_f16" => cmp16(OP_F_ORD_LESS_THAN_EQUAL, HalfCmp::F16),
        "ge_f16" => cmp16(OP_F_ORD_GREATER_THAN_EQUAL, HalfCmp::F16),
        "nlg_f16" => cmp16(OP_F_UNORD_EQUAL, HalfCmp::F16),
        "neq_f16" => cmp16(OP_F_UNORD_NOT_EQUAL, HalfCmp::F16),
        "nge_f16" => cmp16(OP_F_UNORD_LESS_THAN, HalfCmp::F16),
        "nle_f16" => cmp16(OP_F_UNORD_GREATER_THAN, HalfCmp::F16),
        "ngt_f16" => cmp16(OP_F_UNORD_LESS_THAN_EQUAL, HalfCmp::F16),
        "nlt_f16" => cmp16(OP_F_UNORD_GREATER_THAN_EQUAL, HalfCmp::F16),
        "lt_i16" => cmp16(OP_S_LESS_THAN, HalfCmp::I16),
        "eq_i16" => cmp16(OP_I_EQUAL, HalfCmp::I16),
        "le_i16" => cmp16(OP_S_LESS_THAN_EQUAL, HalfCmp::I16),
        "gt_i16" => cmp16(OP_S_GREATER_THAN, HalfCmp::I16),
        "ne_i16" => cmp16(OP_I_NOT_EQUAL, HalfCmp::I16),
        "ge_i16" => cmp16(OP_S_GREATER_THAN_EQUAL, HalfCmp::I16),
        "lt_u16" => cmp16(OP_U_LESS_THAN, HalfCmp::U16),
        "eq_u16" => cmp16(OP_I_EQUAL, HalfCmp::U16),
        "le_u16" => cmp16(OP_U_LESS_THAN_EQUAL, HalfCmp::U16),
        "gt_u16" => cmp16(OP_U_GREATER_THAN, HalfCmp::U16),
        "ne_u16" => cmp16(OP_I_NOT_EQUAL, HalfCmp::U16),
        "ge_u16" => cmp16(OP_U_GREATER_THAN_EQUAL, HalfCmp::U16),
        _ => return None,
    })
}
