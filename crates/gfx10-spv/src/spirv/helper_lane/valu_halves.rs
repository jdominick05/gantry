//! VALU half-word faithfulness propagation and DPP operand checks.

use super::faithful::{
    FaithfulMeta, HalfFaithful, HelperFaithful, is_mask_operand, is_wave_reduction_op,
    reg_pair_in_masks, scalar_data_ok, scalar_op_in_masks, valu_write_shape,
};
use super::super::alu_spec::Ty;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::HashMap;

fn valu_single_op_halves(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: &Operand,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> HalfFaithful {
    match *op {
        Operand::Const(_) | Operand::Literal(_) => HalfFaithful::FULL,
        Operand::Scalar { code, .. } if code == NULL => HalfFaithful::FULL,
        Operand::Scalar { .. } => {
            if scalar_data_ok(
                inst,
                op,
                &meta.readlane_tainted,
                &meta.types,
                get_val,
                false,
            ) {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        Operand::Vector { reg, dwords: 1 } => inst
            .read(Reg::V(reg))
            .filter(|v| !meta.readlane_tainted.contains(v))
            .map(get_val)
            .unwrap_or(HalfFaithful::NONE),
        Operand::Vector { reg, dwords } => {
            if (0..dwords).all(|k| {
                inst.read(Reg::V(reg + k))
                    .is_some_and(|v| !meta.readlane_tainted.contains(&v) && get_val(v).is_full())
            }) {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        Operand::Attr { .. } => HalfFaithful::NONE,
    }
}

/// Returns `(false_scopes, true_scopes)` on which `op0` (`pred == 0`) and `op1` (`pred == 1`)
/// suffice when `v_cndmask_b32`'s predicate mask is in `state.masks`.
fn cndmask_pred_branch_scopes(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    v: &crate::gfx10::Valu,
    exec_m: Option<Value>,
    state: &HelperFaithful,
) -> (Vec<Value>, Vec<Value>) {
    let pred_val = match v.src.get(2) {
        Some(Operand::Scalar { code, dwords }) => (!meta.program.wave64 || *dwords == 2)
            .then(|| inst.read(Reg::S(*code)))
            .flatten()
            .filter(|&lo| {
                !meta.program.wave64
                    || code
                        .checked_add(1)
                        .and_then(|c| inst.read(Reg::S(c)))
                        .is_some_and(|hi| meta.wqm.pair_hi.get(&lo) == Some(&hi))
            }),
        Some(Operand::Const(251)) => inst.read(Reg::S(crate::ir::VCC)).filter(|&lo| {
            !meta.program.wave64
                || inst
                    .read(Reg::S(crate::ir::VCC + 1))
                    .is_some_and(|hi| meta.wqm.pair_hi.get(&lo) == Some(&hi))
        }),
        Some(Operand::Const(252)) => inst.read(Reg::S(crate::ir::EXEC)).filter(|&lo| {
            !meta.program.wave64
                || inst
                    .read(Reg::S(crate::ir::EXEC + 1))
                    .is_some_and(|hi| meta.wqm.pair_hi.get(&lo) == Some(&hi))
        }),
        Some(_) => None,
        None => inst.read(Reg::S(crate::ir::VCC)).filter(|&lo| {
            !meta.program.wave64
                || inst
                    .read(Reg::S(crate::ir::VCC + 1))
                    .is_some_and(|hi| meta.wqm.pair_hi.get(&lo) == Some(&hi))
        }),
    };
    let mut false_scopes = Vec::new();
    let mut true_scopes = Vec::new();
    if let Some(em) = exec_m {
        false_scopes.push(em);
        true_scopes.push(em);
    }
    let Some(pv) = pred_val else {
        return (false_scopes, true_scopes);
    };
    let pred_c = state.exec_scope_key(meta.program, meta.wqm, pv);
    let exec_c = exec_m.map(|em| state.exec_scope_key(meta.program, meta.wqm, em));

    let push_comp_of = |key: Value, ec: Value, dst: &mut Vec<Value>| {
        if let Some(pairs) = meta.complement_pair.get(&key) {
            for &(m2, p) in pairs {
                if state.mask_sub_of(ec, p, meta.wqm) {
                    dst.push(m2);
                }
            }
        }
    };

    true_scopes.push(pred_c);
    if let Some(ec) = exec_c {
        if let Some(&and_p) = meta.and_pairs.get(&(ec, pred_c)) {
            true_scopes.push(and_p);
        }
        if let Some(&inner) = meta.not_mask.get(&pred_c) {
            push_comp_of(inner, ec, &mut true_scopes);
            if let Some(&and_p) = meta.and_pairs.get(&(ec, inner)) {
                push_comp_of(and_p, ec, &mut true_scopes);
            }
        }
    }

    if let Some(ec) = exec_c {
        push_comp_of(pred_c, ec, &mut false_scopes);
        if let Some(&and_p) = meta.and_pairs.get(&(ec, pred_c)) {
            push_comp_of(and_p, ec, &mut false_scopes);
        }
    }
    if let Some(&inner) = meta.not_mask.get(&pred_c) {
        false_scopes.push(inner);
        if let Some(ec) = exec_c
            && let Some(&and_p) = meta.and_pairs.get(&(ec, inner))
        {
            false_scopes.push(and_p);
        }
    }
    (false_scopes, true_scopes)
}

fn cndmask_op_halves_on(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: &Operand,
    scopes: &[Value],
    state: &HelperFaithful,
    bi: usize,
) -> HalfFaithful {
    let mut acc = {
        let get_global = |val: Value| state.faithful_halves_on_at(val, None, meta.wqm, bi);
        valu_single_op_halves(meta, inst, op, &get_global)
    };
    for &s in scopes {
        let get_s = |val: Value| state.faithful_halves_on_at(val, Some(s), meta.wqm, bi);
        acc = acc.union(valu_single_op_halves(meta, inst, op, &get_s));
    }
    acc
}

fn cndmask_op_ok_on(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: &Operand,
    need: HalfFaithful,
    scopes: &[Value],
    state: &HelperFaithful,
    bi: usize,
) -> bool {
    let get_global = |val: Value| state.faithful_halves_on_at(val, None, meta.wqm, bi);
    valu_single_op_ok(meta, inst, op, need, &get_global)
        || scopes.iter().any(|&s| {
            let get_s = |val: Value| state.faithful_halves_on_at(val, Some(s), meta.wqm, bi);
            valu_single_op_ok(meta, inst, op, need, &get_s)
        })
}

/// Checks whether non-mask VALU operands have required halves (with per-half
/// propagation through plain `v_mov_b32` and `v_cndmask_b32`) AND any mask
/// operand (on `v_cndmask_b32` or carry-in ops) is in `state.masks`.
/// Returns `(ops_ok, (written_halves, preserves_other_half, subhalf_preserves_written))`.
pub(super) fn valu_data_and_mask_halves_ok(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    state: &HelperFaithful,
    exec_m: Option<Value>,
    bi: usize,
) -> (bool, (HalfFaithful, bool, bool)) {
    let name = inst.name();
    let Fields::Valu(v) = &inst.fields else {
        return (false, (HalfFaithful::NONE, false, false));
    };
    if is_wave_reduction_op(name) {
        return (false, (HalfFaithful::NONE, false, false));
    }
    let get_val = |val: Value| state.faithful_halves_on_at(val, exec_m, meta.wqm, bi);

    if super::super::half_live::is_plain_mov_no_mods(inst) {
        let Some(op0) = v.src.first() else {
            return (false, (HalfFaithful::NONE, false, false));
        };
        if is_mask_operand(inst, op0, &meta.types) {
            return (false, (HalfFaithful::NONE, false, false));
        }
        let halves = valu_single_op_halves(meta, inst, op0, &get_val);
        return (!halves.is_empty(), (halves, false, false));
    }

    if name == "v_cndmask_b32" {
        let (Some(op0), Some(op1)) = (v.src.first(), v.src.get(1)) else {
            return (false, (HalfFaithful::NONE, false, false));
        };
        if is_mask_operand(inst, op0, &meta.types) || is_mask_operand(inst, op1, &meta.types) {
            return (false, (HalfFaithful::NONE, false, false));
        }
        let pred_ok = if let Some(pred) = v.src.get(2) {
            scalar_op_in_masks(meta, inst, pred, &state.masks, &get_val, true, true)
        } else {
            reg_pair_in_masks(
                inst,
                crate::ir::VCC,
                if meta.program.wave64 { 2 } else { 1 },
                meta.program.wave64,
                &state.masks,
            )
        };
        if !pred_ok {
            return (false, (HalfFaithful::NONE, false, false));
        }
        let (false_scopes, true_scopes) = cndmask_pred_branch_scopes(meta, inst, v, exec_m, state);
        if v.abs == 0 && v.neg == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() {
            let h0 = cndmask_op_halves_on(meta, inst, op0, &false_scopes, state, bi);
            let h1 = cndmask_op_halves_on(meta, inst, op1, &true_scopes, state, bi);
            let halves = h0.intersect(h1);
            return (!halves.is_empty(), (halves, false, false));
        }
        let ok = cndmask_op_ok_on(
            meta,
            inst,
            op0,
            meta.valu_src_need(inst, v, 0, HalfFaithful::FULL),
            &false_scopes,
            state,
            bi,
        ) && cndmask_op_ok_on(
            meta,
            inst,
            op1,
            meta.valu_src_need(inst, v, 1, HalfFaithful::FULL),
            &true_scopes,
            state,
            bi,
        );
        return (ok, valu_write_shape(name, v));
    }

    if matches!(
        name,
        "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32"
    ) {
        let ok = (0..2).all(|i| {
            v.src.get(i).is_some_and(|op| {
                !is_mask_operand(inst, op, &meta.types)
                    && valu_single_op_ok(
                        meta,
                        inst,
                        op,
                        meta.valu_src_need(inst, v, i, HalfFaithful::FULL),
                        &get_val,
                    )
            })
        }) && if let Some(pred) = v.src.get(2) {
            scalar_op_in_masks(meta, inst, pred, &state.masks, &get_val, true, true)
        } else {
            reg_pair_in_masks(
                inst,
                crate::ir::VCC,
                if meta.program.wave64 { 2 } else { 1 },
                meta.program.wave64,
                &state.masks,
            )
        };
        return (ok, valu_write_shape(name, v));
    }

    if let Some(res) = valu_forward_halves(meta, inst, v, &get_val) {
        return res;
    }

    let ok = v.src.iter().enumerate().all(|(idx, op)| {
        !is_mask_operand(inst, op, &meta.types)
            && valu_single_op_ok(
                meta,
                inst,
                op,
                meta.valu_src_need(inst, v, idx, HalfFaithful::FULL),
                &get_val,
            )
    });
    (ok, valu_write_shape(name, v))
}

fn valu_forward_halves(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    v: &crate::gfx10::Valu,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> Option<(bool, (HalfFaithful, bool, bool))> {
    if !super::super::half_live::valu_no_mods_no_dpp(v) {
        return None;
    }
    let name = inst.name();
    let check_no_masks = || {
        !v.src
            .iter()
            .any(|op| is_mask_operand(inst, op, &meta.types))
    };
    let const_of = |idx: usize| {
        v.src.get(idx).and_then(|op| {
            super::super::half_live::static_const_u32(inst, op, meta.const_u32, !meta.uses_exec)
        })
    };
    let op_halves = |idx: usize| valu_single_op_halves(meta, inst, &v.src[idx], get_val);
    let demand = |idx: usize, dst_need: HalfFaithful| meta.valu_src_need(inst, v, idx, dst_need);
    let bits_half = |b: u32| HalfFaithful::from_half_mask(super::super::half_live::bits_to_half(b));

    let out = match name {
        "v_and_b32" if v.src.len() >= 2 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if let Some(m) = const_of(1) {
                op_halves(0).union(bits_half(m).complement())
            } else if let Some(m) = const_of(0) {
                op_halves(1).union(bits_half(m).complement())
            } else {
                op_halves(0).intersect(op_halves(1))
            }
        }
        "v_or_b32" if v.src.len() >= 2 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if let Some(m) = const_of(1) {
                op_halves(0).union(bits_half(!m).complement())
            } else if let Some(m) = const_of(0) {
                op_halves(1).union(bits_half(!m).complement())
            } else {
                op_halves(0).intersect(op_halves(1))
            }
        }
        "v_xor_b32" if v.src.len() >= 2 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            op_halves(0).intersect(op_halves(1))
        }
        "v_not_b32" if !v.src.is_empty() => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            op_halves(0)
        }
        "v_lshrrev_b32" | "v_ashrrev_i32" | "v_lshlrev_b32" if v.src.len() >= 2 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if const_of(0).is_some() {
                let h1 = op_halves(1);
                HalfFaithful::from_lo_hi(
                    h1.contains(demand(1, HalfFaithful::LO)),
                    h1.contains(demand(1, HalfFaithful::HI)),
                )
            } else if op_halves(0).is_full() && op_halves(1).is_full() {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        "v_bfe_u32" | "v_bfe_i32" if v.src.len() >= 3 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if const_of(1).is_some() && const_of(2).is_some() {
                let h0 = op_halves(0);
                HalfFaithful::from_lo_hi(
                    h0.contains(demand(0, HalfFaithful::LO)),
                    h0.contains(demand(0, HalfFaithful::HI)),
                )
            } else if op_halves(0).is_full() && op_halves(1).is_full() && op_halves(2).is_full() {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        "v_perm_b32" | "v_alignbit_b32" | "v_alignbyte_b32" if v.src.len() >= 3 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if const_of(2).is_some() {
                let (h0, h1) = (op_halves(0), op_halves(1));
                let lo = h0.contains(demand(0, HalfFaithful::LO))
                    && h1.contains(demand(1, HalfFaithful::LO));
                let hi = h0.contains(demand(0, HalfFaithful::HI))
                    && h1.contains(demand(1, HalfFaithful::HI));
                HalfFaithful::from_lo_hi(lo, hi)
            } else if op_halves(0).is_full() && op_halves(1).is_full() && op_halves(2).is_full() {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        "v_bfi_b32" if v.src.len() >= 3 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if const_of(0).is_some() {
                let (h1, h2) = (op_halves(1), op_halves(2));
                let lo = h1.contains(demand(1, HalfFaithful::LO))
                    && h2.contains(demand(2, HalfFaithful::LO));
                let hi = h1.contains(demand(1, HalfFaithful::HI))
                    && h2.contains(demand(2, HalfFaithful::HI));
                HalfFaithful::from_lo_hi(lo, hi)
            } else {
                op_halves(0).intersect(op_halves(1)).intersect(op_halves(2))
            }
        }
        "v_and_or_b32" if v.src.len() >= 3 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            let and_out = if let Some(m) = const_of(1) {
                op_halves(0).union(bits_half(m).complement())
            } else if let Some(m) = const_of(0) {
                op_halves(1).union(bits_half(m).complement())
            } else {
                op_halves(0).intersect(op_halves(1))
            };
            if let Some(c2) = const_of(2) {
                and_out.union(bits_half(!c2).complement())
            } else {
                and_out.intersect(op_halves(2))
            }
        }
        "v_lshl_or_b32" if v.src.len() >= 3 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            let shl_out = if const_of(1).is_some() {
                let h0 = op_halves(0);
                HalfFaithful::from_lo_hi(
                    h0.contains(demand(0, HalfFaithful::LO)),
                    h0.contains(demand(0, HalfFaithful::HI)),
                )
            } else if op_halves(0).is_full() && op_halves(1).is_full() {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            };
            if let Some(c2) = const_of(2) {
                shl_out.union(bits_half(!c2).complement())
            } else {
                shl_out.intersect(op_halves(2))
            }
        }
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3"
            if !v.src.is_empty() =>
        {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            let need = demand(0, HalfFaithful::FULL);
            if op_halves(0).contains(need) {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        _ => return None,
    };
    Some((!out.is_empty(), (out, false, false)))
}

pub(super) fn valu_single_op_ok(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: &Operand,
    need: HalfFaithful,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> bool {
    match *op {
        Operand::Const(_) | Operand::Literal(_) => true,
        Operand::Scalar { code, .. } if code == NULL => true,
        Operand::Scalar { .. } => scalar_data_ok(
            inst,
            op,
            &meta.readlane_tainted,
            &meta.types,
            get_val,
            false,
        ),
        Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
            let n = if dwords > 1 { HalfFaithful::FULL } else { need };
            inst.read(Reg::V(reg + k))
                .is_some_and(|v| !meta.readlane_tainted.contains(&v) && get_val(v).contains(n))
        }),
        Operand::Attr { .. } => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn valu_dpp_operands_ok(
    program: &Program,
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    dpp: Dpp,
    dst_reg: u8,
    state: &HelperFaithful,
    exec_m: Option<Value>,
    bi: usize,
) -> (bool, (HalfFaithful, bool, bool)) {
    let name = inst.name();
    if super::super::emit_stage::dpp_base(name).is_none() {
        return (false, (HalfFaithful::NONE, false, false));
    }
    let Fields::Valu(v) = &inst.fields else {
        return (false, (HalfFaithful::NONE, false, false));
    };
    let Some(Operand::Vector { reg: s0, .. }) = v.src.first().copied() else {
        return (false, (HalfFaithful::NONE, false, false));
    };
    let Some(sv) = inst.read(Reg::V(s0)) else {
        return (false, (HalfFaithful::NONE, false, false));
    };
    if meta.readlane_tainted.contains(&sv) {
        return (false, (HalfFaithful::NONE, false, false));
    }
    let fi = matches!(dpp, Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. });
    let bc = matches!(
        dpp,
        Dpp::Row {
            bound_ctrl: true,
            ..
        }
    );
    let old_flows = match dpp {
        Dpp::Row {
            row_mask,
            bank_mask,
            ..
        } => {
            let rows: u8 = if program.wave64 { 0xF } else { 0x3 };
            (row_mask & rows) != rows || bank_mask != 0xF
        }
        Dpp::Lanes { .. } => false,
    };
    let get_val = |val: Value| state.faithful_halves_on_at(val, exec_m, meta.wqm, bi);
    let src0_ok_for = |need: HalfFaithful| -> bool {
        if fi {
            state.has_at(sv, need, bi)
                || exec_m.is_some_and(|em| {
                    state.enclosing_quad_uniform_on_at(sv, need, em, meta.wqm, bi)
                })
        } else {
            get_val(sv).contains(need)
        }
    };
    let old_needed_base = old_flows || (!fi && !bc);
    if super::super::half_live::is_plain_mov_no_mods(inst) {
        let mut out = HalfFaithful::NONE;
        for half in [HalfFaithful::LO, HalfFaithful::HI] {
            let old_ok = !old_needed_base
                || inst
                    .read(Reg::V(dst_reg))
                    .is_some_and(|ov| get_val(ov).contains(half));
            if src0_ok_for(half) && old_ok {
                out = out.union(half);
            }
        }
        return (!out.is_empty(), (out, false, false));
    }

    let need0 = meta.valu_src_need(inst, v, 0, HalfFaithful::FULL);
    let (wh, pres, sub_pres) = valu_write_shape(name, v);
    if !src0_ok_for(need0) {
        return (false, (wh, pres, sub_pres));
    }
    let is_fmac = matches!(
        name,
        "v_fmac_f32" | "v_mac_f32" | "v_fmac_f16" | "v_pk_fmac_f16"
    );
    if (old_needed_base || is_fmac)
        && !inst
            .read(Reg::V(dst_reg))
            .is_some_and(|ov| get_val(ov).contains(if pres { wh } else { HalfFaithful::FULL }))
    {
        return (false, (wh, pres, sub_pres));
    }
    let rest_ok = if name == "v_cndmask_b32" {
        let pred_ok = if let Some(pred) = v.src.get(2) {
            scalar_op_in_masks(meta, inst, pred, &state.masks, &get_val, true, true)
        } else {
            reg_pair_in_masks(
                inst,
                crate::ir::VCC,
                if program.wave64 { 2 } else { 1 },
                program.wave64,
                &state.masks,
            )
        };
        let (_, true_scopes) = cndmask_pred_branch_scopes(meta, inst, v, exec_m, state);
        let s1_ok = v.src.get(1).is_some_and(|op| {
            !is_mask_operand(inst, op, &meta.types)
                && cndmask_op_ok_on(meta, inst, op, HalfFaithful::FULL, &true_scopes, state, bi)
        });
        s1_ok && pred_ok
    } else {
        v.src[1..].iter().enumerate().all(|(idx, op)| {
            !is_mask_operand(inst, op, &meta.types)
                && valu_single_op_ok(
                    meta,
                    inst,
                    op,
                    meta.valu_src_need(inst, v, idx + 1, HalfFaithful::FULL),
                    &get_val,
                )
        })
    };
    (rest_ok, (wh, pres, sub_pres))
}

pub(super) fn reads_mask_as_data_strict(inst: &Inst, types: &HashMap<Value, Ty>) -> bool {
    let mut ops: Vec<&Operand> = Vec::new();
    match &inst.fields {
        Fields::Sop { src, .. } => ops.extend(src.iter()),
        Fields::Valu(valu) => ops.extend(valu.src.iter()),
        _ => {}
    }
    ops.iter().any(|op| is_mask_operand(inst, op, types))
}
