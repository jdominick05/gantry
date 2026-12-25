//! Entry-EXEC faithfulness, scalar/mask operand checks, and VALU/coordinate half shapes.

use super::super::super::alu_spec::Ty;
use super::super::super::exec::{UnlaunchedBits, UnlaunchedMaskState};
use super::super::super::half::{HalfOp, half_op};
use super::super::super::{is_exec_reg, is_vcc_reg};
use super::super::exec_classes::{ExecClass, last_write};
use super::loads::is_mask_value;
use super::meta::FaithfulMeta;
use super::types::HalfFaithful;
use crate::gfx10::{NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

pub(super) fn compute_entry_exec_faithful(
    program: &Program,
    masks: &HashSet<Value>,
    classes: &HashMap<Value, ExecClass>,
    unlaunched_masks: &UnlaunchedMaskState,
) -> Vec<bool> {
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let pair_ok = |lo: Value, inst_hi: Option<Value>| -> bool {
        classes.get(&lo).is_some_and(|&c| c != ExecClass::Unsafe)
            || (masks.contains(&lo)
                && (!program.wave64 || inst_hi.is_some_and(|hi| masks.contains(&hi)))
                && unlaunched_masks
                    .partial_active
                    .as_ref()
                    .is_none_or(|partial| {
                        partial.get(&lo) == Some(&UnlaunchedBits::Zero)
                            && (!program.wave64
                                || inst_hi.is_some_and(|hi| {
                                    partial.get(&hi) == Some(&UnlaunchedBits::Zero)
                                }))
                    }))
    };
    let entry_ok = program
        .inputs
        .iter()
        .find(|(r, _)| *r == exec_lo)
        .is_some_and(|&(_, lo)| {
            let hi = program
                .inputs
                .iter()
                .find(|(r, _)| *r == exec_hi)
                .map(|&(_, h)| h);
            pair_ok(lo, hi)
        });
    let n = program.blocks.len();
    let mut ent = vec![true; n];
    let mut ex = vec![true; n];
    loop {
        let mut ch = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            let ne = if let Some(phi) = block.phis.iter().find(|p| p.reg == exec_lo) {
                let phi_hi = block
                    .phis
                    .iter()
                    .find(|p| p.reg == exec_hi)
                    .map(|p| p.value);
                pair_ok(phi.value, phi_hi)
            } else {
                (bi != 0 || entry_ok) && block.preds.iter().all(|&p| ex[p])
            };
            let nx = if let Some(prev) = block
                .insts
                .iter()
                .rev()
                .find(|i| last_write(i, exec_lo).is_some())
            {
                let lo = last_write(prev, exec_lo).expect("checked");
                pair_ok(lo, last_write(prev, exec_hi))
            } else {
                ne
            };
            if ne != ent[bi] || nx != ex[bi] {
                ent[bi] = ne;
                ex[bi] = nx;
                ch = true;
            }
        }
        if !ch {
            return ent;
        }
    }
}

pub(in crate::spirv::helper_lane) fn scalar_op_in_masks(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: &Operand,
    masks: &HashSet<Value>,
    get_val: &dyn Fn(Value) -> HalfFaithful,
    zero_ok: bool,
    ones_ok: bool,
) -> bool {
    let wave64 = meta.program.wave64;
    match *op {
        Operand::Const(128) => zero_ok,
        Operand::Const(193) => ones_ok,
        Operand::Const(251) => {
            let dwords = if wave64 { 2 } else { 1 };
            reg_pair_in_masks(inst, crate::ir::VCC, dwords, wave64, masks)
        }
        Operand::Const(252) => {
            let dwords = if wave64 { 2 } else { 1 };
            reg_pair_in_masks(inst, crate::ir::EXEC, dwords, wave64, masks)
        }
        Operand::Const(_) => super::super::super::inline_bits(op).is_some(),
        Operand::Literal(bits) => {
            if bits == 0 {
                zero_ok
            } else if !wave64 && bits == u32::MAX {
                ones_ok
            } else {
                true
            }
        }
        Operand::Scalar { code, .. } if code == NULL => zero_ok,
        Operand::Scalar { code, dwords } => {
            reg_pair_in_masks(inst, code, dwords, wave64, masks)
                || (!is_exec_reg(Reg::S(code))
                    && !is_vcc_reg(Reg::S(code))
                    && (0..dwords).all(|k| {
                        code.checked_add(k)
                            .and_then(|c| inst.read(Reg::S(c)))
                            .is_some_and(|v| {
                                !is_mask_value(meta, v)
                                    && !meta.readlane_tainted.contains(&v)
                                    && get_val(v).is_full()
                            })
                    }))
        }
        _ => false,
    }
}

pub(in crate::spirv::helper_lane) fn reg_pair_in_masks(
    inst: &Inst,
    code: u8,
    dwords: u8,
    wave64: bool,
    masks: &HashSet<Value>,
) -> bool {
    let lo_ok = inst.read(Reg::S(code)).is_some_and(|v| masks.contains(&v));
    let hi_ok = !wave64
        || dwords != 2
        || code
            .checked_add(1)
            .and_then(|c| inst.read(Reg::S(c)))
            .is_some_and(|v| masks.contains(&v));
    lo_ok && hi_ok
}

pub(in crate::spirv::helper_lane) fn is_mask_operand(
    inst: &Inst,
    op: &Operand,
    types: &HashMap<Value, Ty>,
) -> bool {
    matches!(
        op,
        Operand::Scalar {
            code: 126 | 127,
            ..
        } | Operand::Const(251 | 252)
    ) || matches!(*op, Operand::Scalar { code, dwords }
    if (0..dwords).any(|i| {
        code.checked_add(i)
            .and_then(|c| inst.read(Reg::S(c)))
            .and_then(|v| types.get(&v).copied())
            == Some(Ty::Bool)
    }))
}

pub(in crate::spirv::helper_lane) fn is_wave_reduction_op(name: &str) -> bool {
    matches!(name, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32")
        || name.starts_with("s_bcnt1")
        || name.starts_with("s_ff1")
        || name.starts_with("s_flbit")
}

/// Checks whether a scalar operand (SGPR or Const or inline) is faithful,
/// returning `None` if not a scalar/const operand or `Some(bool)`.
pub(in crate::spirv::helper_lane) fn scalar_data_ok(
    inst: &Inst,
    op: &Operand,
    readlane_tainted: &HashSet<Value>,
    types: &HashMap<Value, Ty>,
    get_val: &dyn Fn(Value) -> HalfFaithful,
    allow_mask: bool,
) -> bool {
    if !allow_mask && is_mask_operand(inst, op, types) {
        return false;
    }
    match *op {
        Operand::Const(_) | Operand::Literal(_) => true,
        Operand::Scalar { code, .. } if code == NULL => true,
        Operand::Scalar { code, dwords } => (0..dwords).all(|k| {
            code.checked_add(k)
                .and_then(|c| inst.read(Reg::S(c)))
                .is_some_and(|v| !readlane_tainted.contains(&v) && get_val(v).is_full())
        }),
        Operand::Vector { .. } | Operand::Attr { .. } => false,
    }
}

/// Which halves a VALU instruction overwrites (under full WQM write), and
/// whether unused halves / bytes preserve `old_dst`.
/// Returns `(written_halves, preserves_other_half, subhalf_preserves_written)`.
pub(in crate::spirv::helper_lane) fn valu_write_shape(
    name: &str,
    v: &crate::gfx10::Valu,
) -> (HalfFaithful, bool, bool) {
    if let Some(sdwa) = v.sdwa {
        if sdwa.dst_sel == 6 || sdwa.dst_unused != 2 {
            return (HalfFaithful::FULL, false, false);
        }
        return match sdwa.dst_sel {
            4 => (HalfFaithful::LO, true, false),
            5 => (HalfFaithful::HI, true, false),
            _ => (HalfFaithful::NONE, true, true),
        };
    }
    if name == "v_cvt_f16_f32" {
        return (HalfFaithful::from_high(v.opsel & 8 != 0), true, false);
    }
    if let Some(hop) = half_op(name) {
        return match hop {
            HalfOp::F16 { packed: false, .. }
            | HalfOp::Int { packed: false, .. }
            | HalfOp::CvtF16 { .. }
            | HalfOp::CvtInt { .. } => (HalfFaithful::from_high(v.opsel & 8 != 0), true, false),
            HalfOp::Fmac | HalfOp::Rcp | HalfOp::Rsq => (HalfFaithful::LO, true, false),
            HalfOp::Mix { high } => (HalfFaithful::from_high(high), true, false),
            HalfOp::F16 { packed: true, .. }
            | HalfOp::Int { packed: true, .. }
            | HalfOp::PkFmac
            | HalfOp::MadU32 { .. }
            | HalfOp::CvtPk { .. }
            | HalfOp::PkNorm { .. } => (HalfFaithful::FULL, false, false),
        };
    }
    (HalfFaithful::FULL, false, false)
}

/// Required `HalfFaithful` bits for packed coordinate VGPR `i`: under `a16`,
/// an odd trailing coordinate dword needs only `LO` unless `lod` or `clamp`
/// shares its `HI` half (`2 * i + 1 == mimg_coords && has_lod_or_clamp`).
pub(in crate::spirv) fn coord_half_need(
    a16: bool,
    mimg_coords: u8,
    has_lod_or_clamp: bool,
    i: usize,
) -> HalfFaithful {
    if a16 && 2 * i + 1 >= usize::from(mimg_coords) {
        if 2 * i + 1 == usize::from(mimg_coords) && has_lod_or_clamp {
            HalfFaithful::FULL
        } else {
            HalfFaithful::LO
        }
    } else {
        HalfFaithful::FULL
    }
}
