use super::exec::{
    ExecDom, ExecState, NonemptyExec, canon_exec, canon_exec_state, cur_exec_of_inst,
};
use super::sentinel::Sentinel;
use super::{PcRelPlan, PcVal};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, M0, Program, Reg, Value};
use crate::spirv::alu_spec::{Ty, alu_spec};
use crate::spirv::emit_stage::{is_permlane, valu_plain_no_mods};
use crate::spirv::exec::{dpp_of, reads_old_destination_reg};
use crate::spirv::memory_helpers::{
    GlobalOp, LdsAccess, LdsKind, MubufOp, ScratchOp, is_ds_wave_shuffle, lds_access, parse_global,
    parse_scratch,
};
use crate::spirv::typed_buffer::{mubuf_op, typed_access};
use crate::spirv::{MimgOp, inline_bits, is_exec_reg, operands, parse_mimg};
use std::collections::{HashMap, HashSet, VecDeque};

pub(super) fn scalar_val(inst: &Inst, op: Operand) -> Option<Value> {
    match op {
        Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
        _ => None,
    }
}

pub(super) fn operand_pc_val(inst: &Inst, op: Operand, state: &HashMap<Value, PcVal>) -> Option<PcVal> {
    let val = match op {
        Operand::Scalar { code, dwords: 1 } if code != NULL => inst.read(Reg::S(code))?,
        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg))?,
        _ => return None,
    };
    Some(state.get(&val).copied().unwrap_or(PcVal::Bottom))
}

pub(super) fn operand_any_pc(inst: &Inst, op: Operand, state: &HashMap<Value, PcVal>) -> bool {
    let is_pc_val = |v: Value| {
        matches!(
            state.get(&v).copied(),
            Some(PcVal::Top | PcVal::PcLo { .. } | PcVal::PcHi { .. })
        )
    };
    match op {
        Operand::Scalar { code, dwords } if code != NULL => {
            (0..dwords).any(|i| inst.read(Reg::S(code + i)).is_some_and(is_pc_val))
        }
        Operand::Const(251) => {
            (0..2).any(|i| inst.read(Reg::S(crate::ir::VCC + i)).is_some_and(is_pc_val))
        }
        Operand::Vector { reg, dwords } => {
            (0..dwords).any(|i| inst.read(Reg::V(reg + i)).is_some_and(is_pc_val))
        }
        _ => false,
    }
}

pub(super) fn operand_value(inst: &Inst, op: Operand) -> Option<Value> {
    match op {
        Operand::Scalar { code, dwords: 1 } if code != NULL => inst.read(Reg::S(code)),
        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

pub(super) fn is_mask_op(inst: &Inst, op: Operand, types: &HashMap<Value, Ty>) -> bool {
    match op {
        Operand::Const(251 | 252) => true,
        Operand::Scalar { code, dwords } => (0..dwords).any(|i| {
            let reg = Reg::S(code + i);
            is_exec_reg(reg)
                || inst.read(reg).and_then(|v| types.get(&v).copied()) == Some(Ty::Bool)
        }),
        _ => false,
    }
}

pub(super) fn const_operand(inst: &Inst, op: Operand, const_u32: &HashMap<Value, u32>) -> Option<u32> {
    inline_bits(&op).or_else(|| match op {
        Operand::Scalar { code, dwords: 1 } if code != NULL => inst
            .read(Reg::S(code))
            .and_then(|v| const_u32.get(&v).copied()),
        Operand::Vector { reg, dwords: 1 } => inst
            .read(Reg::V(reg))
            .and_then(|v| const_u32.get(&v).copied()),
        _ => None,
    })
}

pub(super) fn is_ordinary_scalar_reg(reg: Reg) -> bool {
    matches!(reg, Reg::S(code) if !is_exec_reg(reg) && code != M0)
}

pub(super) fn is_ordinary_scalar_val(reg: Reg, val: Value, types: &HashMap<Value, Ty>) -> bool {
    is_ordinary_scalar_reg(reg) && types.get(&val).copied().unwrap_or(Ty::U32) != Ty::Bool
}

pub(super) fn is_vgpr_pc_op(name: &str) -> bool {
    matches!(
        name,
        "v_mov_b32"
            | "v_add_co_u32"
            | "v_add_co_ci_u32"
            | "v_sub_co_u32"
            | "v_subrev_co_u32"
            | "v_sub_co_ci_u32"
            | "v_subrev_co_ci_u32"
            | "v_add_nc_u32"
            | "v_sub_nc_u32"
            | "v_subrev_nc_u32"
            | "v_lshl_add_u32"
            | "v_cndmask_b32"
    )
}

pub(super) fn analyze_local_consts_and_low16_zero(
    program: &Program,
    base_const_u32: &HashMap<Value, u32>,
    types: &HashMap<Value, Ty>,
    entry_preheader: bool,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
) -> (HashMap<Value, u32>, HashSet<Value>) {
    let mut consts = base_const_u32.clone();
    let mut low16_zero: HashSet<Value> = consts
        .iter()
        .filter(|&(_, &v)| (v & 0xFFFF) == 0)
        .map(|(&k, _)| k)
        .collect();
    let c_op = |inst: &Inst, op: Operand, c: &HashMap<Value, u32>| -> Option<u32> {
        (!is_mask_op(inst, op, types))
            .then(|| const_operand(inst, op, c))
            .flatten()
    };
    let lz_op = |inst: &Inst, op: Operand, c: &HashMap<Value, u32>, lz: &HashSet<Value>| -> bool {
        if let Some(k) = const_operand(inst, op, c) {
            return (k & 0xFFFF) == 0;
        }
        !is_mask_op(inst, op, types) && scalar_val(inst, op).is_some_and(|v| lz.contains(&v))
    };
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if !is_ordinary_scalar_val(phi.reg, phi.value, types) {
                    continue;
                }
                let mut args: Vec<Value> = phi
                    .args
                    .iter()
                    .copied()
                    .filter(|&a| a != phi.value)
                    .collect();
                if entry_preheader
                    && bi == 0
                    && let Some(&(_, entry_arg)) =
                        program.inputs.iter().find(|(reg, _)| *reg == phi.reg)
                {
                    args.push(entry_arg);
                }
                if args.is_empty() {
                    continue;
                }
                if let Some(&first_c) = consts.get(&args[0])
                    && args.iter().all(|a| consts.get(a) == Some(&first_c))
                    && consts.insert(phi.value, first_c) != Some(first_c)
                {
                    changed = true;
                    if (first_c & 0xFFFF) == 0 {
                        low16_zero.insert(phi.value);
                    }
                } else if args.iter().all(|a| {
                    low16_zero.contains(a) || consts.get(a).is_some_and(|k| (k & 0xFFFF) == 0)
                }) {
                    changed |= low16_zero.insert(phi.value);
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                if name == "v_mov_b32"
                    && valu_plain_no_mods(inst)
                    && let [(Reg::V(_), dst_val)] = inst.writes.as_slice()
                    && crate::spirv::exec::exec_is_all_active(
                        program,
                        inst,
                        uses_exec,
                        all_active,
                        hi_all_active,
                    )
                    && let Some(src) = operands(inst).first().copied()
                {
                    if let Some(k) = c_op(inst, src, &consts)
                        && consts.insert(*dst_val, k) != Some(k)
                    {
                        changed = true;
                    }
                    continue;
                }
                if matches!(
                    name,
                    "v_lshlrev_b32"
                        | "v_lshrrev_b32"
                        | "v_add_nc_u32"
                        | "v_sub_nc_u32"
                        | "v_subrev_nc_u32"
                        | "v_and_b32"
                        | "v_or_b32"
                        | "v_xor_b32"
                        | "v_lshl_add_u32"
                ) && valu_plain_no_mods(inst)
                    && let [(Reg::V(_), dst_val)] = inst.writes.as_slice()
                    && crate::spirv::exec::exec_is_all_active(
                        program,
                        inst,
                        uses_exec,
                        all_active,
                        hi_all_active,
                    )
                {
                    let sources = operands(inst);
                    let computed = match name {
                        "v_lshl_add_u32" if sources.len() >= 3 => c_op(inst, sources[0], &consts)
                            .zip(c_op(inst, sources[1], &consts))
                            .zip(c_op(inst, sources[2], &consts))
                            .map(|((a, b), c)| a.wrapping_shl(b & 31).wrapping_add(c)),
                        _ if sources.len() >= 2 => c_op(inst, sources[0], &consts)
                            .zip(c_op(inst, sources[1], &consts))
                            .and_then(|(a, b)| match name {
                                "v_lshlrev_b32" => Some(b.wrapping_shl(a & 31)),
                                "v_lshrrev_b32" => Some(b.wrapping_shr(a & 31)),
                                "v_add_nc_u32" => Some(a.wrapping_add(b)),
                                "v_sub_nc_u32" => Some(a.wrapping_sub(b)),
                                "v_subrev_nc_u32" => Some(b.wrapping_sub(a)),
                                "v_and_b32" => Some(a & b),
                                "v_or_b32" => Some(a | b),
                                "v_xor_b32" => Some(a ^ b),
                                _ => None,
                            }),
                        _ => None,
                    };
                    if let Some(k) = computed
                        && consts.insert(*dst_val, k) != Some(k)
                    {
                        changed = true;
                    }
                    continue;
                }
                fn record_const(
                    consts: &mut HashMap<Value, u32>,
                    low16_zero: &mut HashSet<Value>,
                    changed: &mut bool,
                    dv: Value,
                    k: u32,
                ) {
                    if consts.insert(dv, k) != Some(k) {
                        *changed = true;
                    }
                    if (k & 0xFFFF) == 0 {
                        *changed |= low16_zero.insert(dv);
                    }
                }
                if name == "s_mov_b64" {
                    let data: Vec<(Reg, Value)> = inst
                        .writes
                        .iter()
                        .copied()
                        .filter(|(reg, _)| *reg != Reg::Scc)
                        .collect();
                    if data.len() == 2
                        && data
                            .iter()
                            .all(|&(r, v)| is_ordinary_scalar_val(r, v, types))
                        && let Some(src) = operands(inst).first().copied()
                        && !is_mask_op(inst, src, types)
                    {
                        match src {
                            Operand::Literal(bits) => {
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[0].1,
                                    bits,
                                );
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[1].1,
                                    0,
                                );
                            }
                            Operand::Scalar { code: NULL, .. } => {
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[0].1,
                                    0,
                                );
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[1].1,
                                    0,
                                );
                            }
                            Operand::Scalar { code, dwords: 2 } => {
                                for (i, &(_, dv)) in data.iter().enumerate() {
                                    if let Some(sv) = inst.read(Reg::S(code + i as u8)) {
                                        if let Some(&k) = consts.get(&sv) {
                                            record_const(
                                                &mut consts,
                                                &mut low16_zero,
                                                &mut changed,
                                                dv,
                                                k,
                                            );
                                        } else if low16_zero.contains(&sv) {
                                            changed |= low16_zero.insert(dv);
                                        }
                                    }
                                }
                            }
                            _ if crate::spirv::wide::inline_int64(&src).is_some() => {
                                let (lo, hi) = crate::spirv::wide::inline_int64(&src).expect("checked");
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[0].1,
                                    lo,
                                );
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    data[1].1,
                                    hi,
                                );
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                let Some(&(reg, dst_val)) = inst.writes.iter().find(|&&(r, _)| r != Reg::Scc)
                else {
                    continue;
                };
                if !is_ordinary_scalar_val(reg, dst_val, types) {
                    continue;
                }
                let sources = operands(inst);
                match name {
                    "v_readfirstlane_b32" if valu_plain_no_mods(inst) && !sources.is_empty() => {
                        if let Some(k) = c_op(inst, sources[0], &consts) {
                            record_const(&mut consts, &mut low16_zero, &mut changed, dst_val, k);
                        }
                    }
                    "s_mov_b32" if !sources.is_empty() => {
                        if let Some(k) = c_op(inst, sources[0], &consts) {
                            record_const(&mut consts, &mut low16_zero, &mut changed, dst_val, k);
                        } else if lz_op(inst, sources[0], &consts, &low16_zero) {
                            changed |= low16_zero.insert(dst_val);
                        }
                    }
                    "s_movk_i32" => {
                        if let Fields::Sop { imm: Some(imm), .. } = &inst.fields {
                            record_const(
                                &mut consts,
                                &mut low16_zero,
                                &mut changed,
                                dst_val,
                                i32::from(*imm as i16) as u32,
                            );
                        }
                    }
                    "s_addk_i32" => {
                        if let Fields::Sop {
                            dst: Some(d),
                            imm: Some(imm),
                            ..
                        } = &inst.fields
                            && let Some(old) = const_operand(inst, *d, &consts)
                        {
                            record_const(
                                &mut consts,
                                &mut low16_zero,
                                &mut changed,
                                dst_val,
                                old.wrapping_add(i32::from(*imm as i16) as u32),
                            );
                        }
                    }
                    "s_bitset0_b32" | "s_bitset1_b32" if !sources.is_empty() => {
                        if let Fields::Sop { dst: Some(d), .. } = &inst.fields
                            && let Some(bit) = c_op(inst, sources[0], &consts)
                        {
                            let bit = bit & 31;
                            if let Some(old) = const_operand(inst, *d, &consts) {
                                let k = if name == "s_bitset1_b32" {
                                    old | (1u32 << bit)
                                } else {
                                    old & !(1u32 << bit)
                                };
                                record_const(
                                    &mut consts,
                                    &mut low16_zero,
                                    &mut changed,
                                    dst_val,
                                    k,
                                );
                            } else if lz_op(inst, *d, &consts, &low16_zero)
                                && (name == "s_bitset0_b32" || bit >= 16)
                            {
                                changed |= low16_zero.insert(dst_val);
                            }
                        }
                    }
                    _ if sources.len() >= 2 => {
                        let c0 = c_op(inst, sources[0], &consts);
                        let c1 = c_op(inst, sources[1], &consts);
                        let same_val = scalar_val(inst, sources[0])
                            .zip(scalar_val(inst, sources[1]))
                            .is_some_and(|(v0, v1)| v0 == v1);
                        let folded = match (c0, c1) {
                            (Some(a), Some(b)) => match name {
                                "s_bfm_b32" => Some(
                                    ((1u32.wrapping_shl(a & 31)).wrapping_sub(1))
                                        .wrapping_shl(b & 31),
                                ),
                                "s_lshl_b32" => Some(a.wrapping_shl(b & 31)),
                                "s_lshr_b32" => Some(a.wrapping_shr(b & 31)),
                                "s_ashr_i32" => Some(((a as i32).wrapping_shr(b & 31)) as u32),
                                "s_add_u32" | "s_add_i32" => Some(a.wrapping_add(b)),
                                "s_sub_u32" | "s_sub_i32" => Some(a.wrapping_sub(b)),
                                "s_mul_i32" => Some(a.wrapping_mul(b)),
                                "s_lshl1_add_u32" => Some(a.wrapping_shl(1).wrapping_add(b)),
                                "s_lshl2_add_u32" => Some(a.wrapping_shl(2).wrapping_add(b)),
                                "s_lshl3_add_u32" => Some(a.wrapping_shl(3).wrapping_add(b)),
                                "s_lshl4_add_u32" => Some(a.wrapping_shl(4).wrapping_add(b)),
                                "s_and_b32" => Some(a & b),
                                "s_andn2_b32" => Some(a & !b),
                                "s_or_b32" => Some(a | b),
                                "s_xor_b32" => Some(a ^ b),
                                "s_cselect_b32" if a == b => Some(a),
                                _ => None,
                            },
                            _ => match name {
                                "s_and_b32" | "s_mul_i32" if c0 == Some(0) || c1 == Some(0) => {
                                    Some(0)
                                }
                                "s_andn2_b32"
                                    if c0 == Some(0) || c1 == Some(u32::MAX) || same_val =>
                                {
                                    Some(0)
                                }
                                "s_xor_b32" | "s_sub_u32" | "s_sub_i32" if same_val => Some(0),
                                _ => None,
                            },
                        };
                        if let Some(k) = folded {
                            record_const(&mut consts, &mut low16_zero, &mut changed, dst_val, k);
                            continue;
                        }
                        let lz0 = lz_op(inst, sources[0], &consts, &low16_zero);
                        let lz1 = lz_op(inst, sources[1], &consts, &low16_zero);
                        let keeps_lz = match name {
                            "s_bfm_b32" | "s_lshl_b32" => c1.is_some_and(|b| (b & 31) >= 16),
                            "s_and_b32" => lz0 || lz1,
                            "s_andn2_b32" => lz0 || c1.is_some_and(|k| (k & 0xFFFF) == 0xFFFF),
                            "s_or_b32" | "s_xor_b32" | "s_cselect_b32" => lz0 && lz1,
                            _ => false,
                        };
                        if keeps_lz {
                            changed |= low16_zero.insert(dst_val);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    (consts, low16_zero)
}

pub(super) fn compute_dominators(program: &Program) -> Vec<Vec<bool>> {
    let n = program.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut preds = vec![Vec::new(); n];
    let mut succs = vec![Vec::new(); n];
    for (bi, block) in program.blocks.iter().enumerate() {
        match block.exit {
            crate::ir::Exit::Jump(t) => {
                if t < n {
                    succs[bi].push(t);
                    preds[t].push(bi);
                }
            }
            crate::ir::Exit::Branch { taken, not_taken } => {
                if taken < n {
                    succs[bi].push(taken);
                    preds[taken].push(bi);
                }
                if not_taken < n {
                    succs[bi].push(not_taken);
                    preds[not_taken].push(bi);
                }
            }
            crate::ir::Exit::End | crate::ir::Exit::Indirect => {}
        }
    }
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(bi) = stack.pop() {
        for &s in &succs[bi] {
            if !reachable[s] {
                reachable[s] = true;
                stack.push(s);
            }
        }
    }
    let mut dom = vec![vec![true; n]; n];
    for (bi, row) in dom.iter_mut().enumerate() {
        if bi == 0 || !reachable[bi] || preds[bi].is_empty() {
            row.fill(false);
            row[bi] = true;
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 1..n {
            if !reachable[bi] || preds[bi].is_empty() {
                continue;
            }
            let mut next = vec![true; n];
            for &p in &preds[bi] {
                if !reachable[p] {
                    continue;
                }
                for d in 0..n {
                    next[d] &= dom[p][d];
                }
            }
            next[bi] = true;
            if next != dom[bi] {
                dom[bi] = next;
                changed = true;
            }
        }
    }
    dom
}

fn is_cross_lane_old_dst_reader(inst: &Inst) -> bool {
    let name = inst.name();
    dpp_of(inst).is_some()
        || is_ds_wave_shuffle(name)
        || is_permlane(name)
        || matches!(
            name,
            "v_readfirstlane_b32"
                | "v_readlane_b32"
                | "v_writelane_b32"
                | "v_mbcnt_lo_u32_b32"
                | "v_mbcnt_hi_u32_b32"
                | "v_movrels_b32"
                | "v_movreld_b32"
                | "v_movrelsd_b32"
                | "v_movrelsd_2_b32"
                | "v_swap_b32"
                | "v_swaprel_b32"
        )
}

fn is_cross_lane_reader(inst: &Inst) -> bool {
    is_cross_lane_old_dst_reader(inst)
        || parse_mimg(inst.name()).is_some_and(|op| {
            matches!(op, MimgOp::GetLod) || matches!(op, MimgOp::Sample(m) if m.is_implicit_lod())
        })
}

fn is_planned_pc_load_addr_reg(plan: &PcRelPlan, site: (usize, usize), inst: &Inst, r: u8) -> bool {
    if plan.global_island(site).is_some()
        && matches!(
            parse_global(inst.name()),
            Some(GlobalOp::LoadDwords(_) | GlobalOp::LoadSubword(_))
        )
        && let Fields::Flat {
            addr: Some(Operand::Vector { reg, dwords }),
            data: None,
            ..
        } = &inst.fields
    {
        return r >= *reg && r < reg.saturating_add(*dwords);
    }
    if plan.mubuf_island(site).is_some()
        && typed_access(inst).is_none()
        && matches!(
            mubuf_op(inst),
            Some(MubufOp::LoadDwords(_) | MubufOp::LoadSubword(_))
        )
        && let Fields::Buffer {
            addr: Operand::Vector { reg, dwords },
            offen,
            idxen,
            lds: false,
            tfe: false,
            ..
        } = &inst.fields
        && (*offen || *idxen)
    {
        return r >= *reg && r < reg.saturating_add(*dwords);
    }
    false
}

fn eligible_dead_old_dst_inst(inst: &Inst, reg: u8) -> bool {
    let name = inst.name();
    if is_cross_lane_old_dst_reader(inst) || reads_old_destination_reg(inst, reg) {
        return false;
    }
    if matches!(inst.fields, Fields::Vintrp { .. })
        || name.starts_with("v_interp_")
        || name.starts_with("v_dot")
        || matches!(
            name,
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" | "v_fmac_f16" | "v_pk_fmac_f16"
        )
    {
        return false;
    }
    if matches!(
        parse_global(name),
        Some(GlobalOp::LoadDwords(_) | GlobalOp::LoadSubword(_) | GlobalOp::Atomic(_))
    ) {
        return true;
    }
    if typed_access(inst).is_none()
        && matches!(
            mubuf_op(inst),
            Some(MubufOp::LoadDwords(_) | MubufOp::LoadSubword(_) | MubufOp::Atomic(_))
        )
    {
        return true;
    }
    if let Some((op, _)) = typed_access(inst)
        && !op.store
        && matches!(&inst.fields, Fields::Buffer { tfe: false, .. })
    {
        return true;
    }
    if matches!(
        parse_mimg(name),
        Some(MimgOp::Load { .. } | MimgOp::Sample(_) | MimgOp::Gather4(_) | MimgOp::GetLod)
    ) && matches!(
        &inst.fields,
        Fields::Image {
            tfe: false,
            lwe: false,
            ..
        }
    ) {
        return true;
    }
    if matches!(
        lds_access(name),
        Some(LdsAccess {
            store: false,
            kind: LdsKind::Dwords(_) | LdsKind::Subword(_),
            d16_high: None,
            ..
        })
    ) {
        return true;
    }
    if matches!(
        parse_scratch(name),
        Some(ScratchOp::LoadDwords(_) | ScratchOp::LoadSubword(_))
    ) {
        return true;
    }
    matches!(
        name,
        "v_mov_b32"
            | "v_cndmask_b32"
            | "v_fma_mix_f32"
            | "v_fma_mixlo_f16"
            | "v_fma_mixhi_f16"
            | "v_add_co_u32"
            | "v_add_co_ci_u32"
            | "v_sub_co_u32"
            | "v_subrev_co_u32"
            | "v_sub_co_ci_u32"
            | "v_subrev_co_ci_u32"
    ) || alu_spec(name).is_some()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PcDefSite {
    Entry,
    Phi(usize, usize),
    Inst(usize, usize),
}

#[derive(Clone, Debug)]
struct PcLaneOrigin {
    write_execs: Vec<ExecState>,
    has_all_active: bool,
    pre_pc: Option<Value>,
}

fn push_unique_exec(list: &mut Vec<ExecState>, alias: &HashMap<Value, Value>, es: ExecState) {
    let ce = canon_exec_state(alias, es);
    if !list.iter().any(|&x| canon_exec_state(alias, x) == ce) {
        list.push(es);
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_pc_lane_origin(
    program: &Program,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    plan: &PcRelPlan,
    def_site: &HashMap<Value, PcDefSite>,
    is_loop_header: &[bool],
    val: Value,
    visiting: &mut HashSet<Value>,
) -> Option<PcLaneOrigin> {
    if !plan.is_pc(val) && !plan.is_mixed_phi(val) {
        return Some(PcLaneOrigin {
            write_execs: Vec::new(),
            has_all_active: false,
            pre_pc: Some(val),
        });
    }
    if !visiting.insert(val) {
        return None;
    }
    let result = match def_site.get(&val).copied() {
        Some(PcDefSite::Entry) | None => None,
        Some(PcDefSite::Inst(dbi, dii)) => {
            let def_inst = &program.blocks[dbi].insts[dii];
            let write_reg = def_inst
                .writes
                .iter()
                .find(|&&(_, wv)| wv == val)
                .map(|&(r, _)| r)?;
            if !matches!(write_reg, Reg::V(_)) {
                None
            } else if !uses_exec {
                Some(PcLaneOrigin {
                    write_execs: Vec::new(),
                    has_all_active: true,
                    pre_pc: None,
                })
            } else if let Some(es) = cur_exec_of_inst(program, def_inst) {
                if all_active.contains(&es.lo) && es.hi.is_none_or(|h| hi_all_active.contains(&h)) {
                    Some(PcLaneOrigin {
                        write_execs: Vec::new(),
                        has_all_active: true,
                        pre_pc: None,
                    })
                } else {
                    let old_v = def_inst.read(write_reg)?;
                    let mut orig = resolve_pc_lane_origin(
                        program,
                        uses_exec,
                        all_active,
                        hi_all_active,
                        plan,
                        def_site,
                        is_loop_header,
                        old_v,
                        visiting,
                    )?;
                    push_unique_exec(&mut orig.write_execs, &plan.exec_alias, es);
                    Some(orig)
                }
            } else {
                None
            }
        }
        Some(PcDefSite::Phi(pbi, ppi)) => {
            if is_loop_header[pbi] {
                None
            } else {
                let phi = &program.blocks[pbi].phis[ppi];
                if !matches!(phi.reg, Reg::V(_)) {
                    None
                } else {
                    let mut write_execs = Vec::new();
                    let mut has_all_active = false;
                    let mut pre_pc: Option<Value> = None;
                    let mut saw_arm = false;
                    let mut ok = true;
                    for &arg in &phi.args {
                        if arg == phi.value {
                            continue;
                        }
                        saw_arm = true;
                        let Some(arm) = resolve_pc_lane_origin(
                            program,
                            uses_exec,
                            all_active,
                            hi_all_active,
                            plan,
                            def_site,
                            is_loop_header,
                            arg,
                            visiting,
                        ) else {
                            ok = false;
                            break;
                        };
                        has_all_active |= arm.has_all_active;
                        for we in arm.write_execs {
                            push_unique_exec(&mut write_execs, &plan.exec_alias, we);
                        }
                        if !arm.has_all_active {
                            let Some(ap) = arm.pre_pc else {
                                ok = false;
                                break;
                            };
                            match pre_pc {
                                None => pre_pc = Some(ap),
                                Some(prev) if prev == ap => {}
                                Some(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if ok && saw_arm {
                        Some(PcLaneOrigin {
                            write_execs,
                            has_all_active,
                            pre_pc: if has_all_active { None } else { pre_pc },
                        })
                    } else {
                        None
                    }
                }
            }
        }
    };
    visiting.remove(&val);
    result
}

pub(super) fn compute_dead_pc_old_dst(
    program: &Program,
    types: &HashMap<Value, Ty>,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    nonempty_exec: &NonemptyExec,
    exec_known_nonzero: &crate::spirv::exec::ExecKnownNonZero,
    plan: &PcRelPlan,
    exec_dom: &mut ExecDom,
) -> (
    HashMap<(usize, usize, u8), Option<Value>>,
    HashMap<Value, HashMap<Value, Value>>,
) {
    let mut out = HashMap::new();
    let mut disjoint_phis = HashMap::new();
    if plan.values.is_empty() && plan.mixed_phis.is_empty() {
        return (out, disjoint_phis);
    }
    let exec_reg = Reg::S(crate::ir::EXEC);
    let dom = compute_dominators(program);
    let is_loop_header: Vec<bool> = program
        .blocks
        .iter()
        .enumerate()
        .map(|(bi, block)| {
            block
                .preds
                .iter()
                .any(|&p| p < dom.len() && bi < dom[p].len() && dom[p][bi])
        })
        .collect();
    let mut def_block: HashMap<Value, Option<usize>> = HashMap::new();
    let mut def_site: HashMap<Value, PcDefSite> = HashMap::new();
    for &(_, val) in &program.inputs {
        def_block.insert(val, None);
        def_site.insert(val, PcDefSite::Entry);
    }
    let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    let mut inst_uses: HashMap<Value, Vec<(usize, usize, Reg)>> = HashMap::new();
    let mut op_reads: Vec<Vec<Vec<Reg>>> = Vec::with_capacity(program.blocks.len());
    for (bi, block) in program.blocks.iter().enumerate() {
        for (pi, phi) in block.phis.iter().enumerate() {
            def_block.insert(phi.value, Some(bi));
            def_site.insert(phi.value, PcDefSite::Phi(bi, pi));
            for &arg in &phi.args {
                if arg != phi.value {
                    phi_uses.entry(arg).or_default().push((bi, pi));
                }
            }
        }
        let mut block_reads = Vec::with_capacity(block.insts.len());
        for (ii, inst) in block.insts.iter().enumerate() {
            for &(_, val) in &inst.writes {
                def_block.insert(val, Some(bi));
                def_site.insert(val, PcDefSite::Inst(bi, ii));
            }
            for &(reg, val) in &inst.reads {
                if matches!(reg, Reg::V(_)) {
                    inst_uses.entry(val).or_default().push((bi, ii, reg));
                }
            }
            block_reads.push(crate::ir::operand_reads(program, inst));
        }
        op_reads.push(block_reads);
    }

    let value_dominates_inst = |val: Value, bi: usize, ii: usize| -> bool {
        match def_site.get(&val).copied() {
            Some(PcDefSite::Entry) => true,
            Some(PcDefSite::Phi(pbi, _)) => dom[bi][pbi],
            Some(PcDefSite::Inst(dbi, dii)) => {
                (dbi != bi && dom[bi][dbi]) || (dbi == bi && dii < ii)
            }
            None => false,
        }
    };
    let value_dominates_block_end = |val: Value, pred_bi: usize| -> bool {
        match def_site.get(&val).copied() {
            Some(PcDefSite::Entry) => true,
            Some(PcDefSite::Phi(pbi, _)) | Some(PcDefSite::Inst(pbi, _)) => dom[pred_bi][pbi],
            None => false,
        }
    };

    let dword_strictly_dominates_block = |val: Value, phi_bi: usize| -> bool {
        let canon = canon_exec(&plan.exec_alias, val);
        match def_block.get(&canon).copied() {
            Some(None) => true,
            Some(Some(def_bi)) => def_bi != phi_bi && dom[phi_bi][def_bi],
            None => false,
        }
    };
    let exec_strictly_dominates_block = |write_exec: ExecState, phi_bi: usize| -> bool {
        dword_strictly_dominates_block(write_exec.lo, phi_bi)
            && write_exec
                .hi
                .is_none_or(|wh| dword_strictly_dominates_block(wh, phi_bi))
    };

    let is_exec_all_active = |es: ExecState| -> bool {
        !uses_exec
            || (all_active.contains(&es.lo) && es.hi.is_none_or(|h| hi_all_active.contains(&h)))
    };

    let is_dead_killer_site = |ubi: usize,
                               uii: usize,
                               ureg: Reg,
                               only_use: (usize, usize, u8),
                               dead_sites: &HashSet<(usize, usize, u8)>|
     -> bool {
        let Reg::V(r) = ureg else {
            return false;
        };
        let key = (ubi, uii, r);
        if key == only_use {
            return !op_reads[ubi][uii].contains(&ureg)
                && eligible_dead_old_dst_inst(&program.blocks[ubi].insts[uii], r);
        }
        dead_sites.contains(&key)
            && !op_reads[ubi][uii].contains(&ureg)
            && eligible_dead_old_dst_inst(&program.blocks[ubi].insts[uii], r)
    };

    let dead_outside = |exec_dom: &mut ExecDom,
                        root: Value,
                        write_exec: ExecState,
                        old_val: Value,
                        site: (usize, usize, u8),
                        dead_sites: &HashSet<(usize, usize, u8)>|
     -> bool {
        if is_exec_all_active(write_exec) {
            return true;
        }
        let collect_dead_phi_closure = |start_phi: Value,
                                        only_use: (usize, usize, u8)|
         -> HashSet<Value> {
            let Some(PcDefSite::Phi(sbi, spi)) = def_site.get(&start_phi).copied() else {
                return HashSet::new();
            };
            if !matches!(program.blocks[sbi].phis[spi].reg, Reg::V(_)) {
                return HashSet::new();
            }
            let mut closure = HashSet::new();
            let mut q = VecDeque::new();
            closure.insert(start_phi);
            q.push_back(start_phi);
            while let Some(pv) = q.pop_front() {
                if let Some(ius) = inst_uses.get(&pv) {
                    for &(ubi, uii, ureg) in ius {
                        if !is_dead_killer_site(ubi, uii, ureg, only_use, dead_sites) {
                            return HashSet::new();
                        }
                    }
                }
                if let Some(pus) = phi_uses.get(&pv) {
                    for &(pbi, ppi) in pus {
                        let next_phi = &program.blocks[pbi].phis[ppi];
                        if !matches!(next_phi.reg, Reg::V(_)) {
                            return HashSet::new();
                        }
                        if closure.insert(next_phi.value) {
                            q.push_back(next_phi.value);
                        }
                    }
                }
            }
            closure
        };
        let mut dead_backedge_phis = HashSet::new();
        if matches!(def_site.get(&old_val), Some(PcDefSite::Phi(_, _))) {
            dead_backedge_phis.extend(collect_dead_phi_closure(old_val, site));
        } else {
            // Walk backward through loop-body inst-defined writes of `Reg::V(site.2)`
            // whose inactive lanes are never observed outside their own write EXEC.
            let mut cur = old_val;
            let mut consumer_site = (site.0, site.1);
            let mut consumer_exec = write_exec;
            let mut chain_seen = HashSet::new();
            let mut pending_phi_uses: Vec<Value> = Vec::new();
            while chain_seen.insert(cur)
                && let Some(PcDefSite::Inst(dbi, dii)) = def_site.get(&cur).copied()
            {
                let def_inst = &program.blocks[dbi].insts[dii];
                let reg_v = Reg::V(site.2);
                if !def_inst.writes.iter().any(|&(w, v)| w == reg_v && v == cur)
                    || !eligible_dead_old_dst_inst(def_inst, site.2)
                    || op_reads[dbi][dii].contains(&reg_v)
                {
                    break;
                }
                let Some(def_exec) = cur_exec_of_inst(program, def_inst) else {
                    break;
                };
                let def_all_active = all_active.contains(&def_exec.lo)
                    && def_exec.hi.is_none_or(|h| hi_all_active.contains(&h));
                if !def_all_active && !exec_dom.exec_dominates(def_exec, consumer_exec) {
                    break;
                }
                if let Some(pus) = phi_uses.get(&cur) {
                    let mut bad_phi = false;
                    for &(pbi, ppi) in pus {
                        let next_phi = &program.blocks[pbi].phis[ppi];
                        if !matches!(next_phi.reg, Reg::V(_)) {
                            bad_phi = true;
                            break;
                        }
                        pending_phi_uses.push(next_phi.value);
                    }
                    if bad_phi {
                        break;
                    }
                }
                let uses_safe = inst_uses.get(&cur).is_none_or(|ius| {
                    ius.iter().all(|&(ubi, uii, ureg)| {
                        if ubi == consumer_site.0 && uii == consumer_site.1 && ureg == reg_v {
                            return true;
                        }
                        if is_dead_killer_site(
                            ubi,
                            uii,
                            ureg,
                            (consumer_site.0, consumer_site.1, site.2),
                            dead_sites,
                        ) {
                            return true;
                        }
                        let uinst = &program.blocks[ubi].insts[uii];
                        if uinst.writes.iter().any(|&(wr, _)| wr == ureg) {
                            return false;
                        }
                        let Some(use_exec) = cur_exec_of_inst(program, uinst) else {
                            return false;
                        };
                        if !def_all_active && !exec_dom.exec_dominates(def_exec, use_exec) {
                            return false;
                        }
                        if is_cross_lane_reader(uinst) {
                            let use_all_active = all_active.contains(&use_exec.lo)
                                && use_exec.hi.is_none_or(|h| hi_all_active.contains(&h));
                            if !(uinst.name() == "v_readfirstlane_b32"
                                && (use_all_active
                                    || nonempty_exec.is_nonempty_at(
                                        ubi,
                                        uii,
                                        canon_exec_state(&plan.exec_alias, use_exec),
                                    )
                                    || exec_known_nonzero.is_nonzero_at(ubi, uii)
                                    || plan.is_guarded_rfl((ubi, uii))))
                            {
                                return false;
                            }
                        }
                        true
                    })
                });
                if !uses_safe {
                    break;
                }
                let Some(prev_old) = def_inst.read(reg_v) else {
                    break;
                };
                if matches!(def_site.get(&prev_old), Some(PcDefSite::Phi(_, _))) {
                    let closure = collect_dead_phi_closure(prev_old, (dbi, dii, site.2));
                    if pending_phi_uses.iter().all(|pv| closure.contains(pv)) {
                        dead_backedge_phis.extend(closure);
                    }
                    break;
                }
                cur = prev_old;
                consumer_site = (dbi, dii);
                consumer_exec = def_exec;
            }
        }
        let mut queue = VecDeque::new();
        let mut seen = HashSet::new();
        seen.insert(root);
        queue.push_back(root);
        while let Some(v) = queue.pop_front() {
            if let Some(pus) = phi_uses.get(&v) {
                for &(phi_bi, phi_idx) in pus {
                    let phi = &program.blocks[phi_bi].phis[phi_idx];
                    if dead_backedge_phis.contains(&phi.value) {
                        continue;
                    }
                    if !matches!(phi.reg, Reg::V(_))
                        || plan.mixed_phis.contains(&phi.value)
                        || !exec_strictly_dominates_block(write_exec, phi_bi)
                    {
                        if matches!(phi.reg, Reg::V(_)) {
                            let fwd_closure = collect_dead_phi_closure(phi.value, site);
                            if !fwd_closure.is_empty() {
                                dead_backedge_phis.extend(fwd_closure);
                                continue;
                            }
                        }
                        return false;
                    }
                    if seen.insert(phi.value) {
                        queue.push_back(phi.value);
                    }
                }
            }
            if let Some(ius) = inst_uses.get(&v) {
                for &(bi, ii, reg) in ius {
                    let inst = &program.blocks[bi].insts[ii];
                    let Some(use_exec) = cur_exec_of_inst(program, inst) else {
                        return false;
                    };
                    if !exec_dom.exec_dominates(write_exec, use_exec) {
                        return false;
                    }
                    if is_cross_lane_reader(inst) {
                        let use_all_active = all_active.contains(&use_exec.lo)
                            && use_exec.hi.is_none_or(|h| hi_all_active.contains(&h));
                        if !(inst.name() == "v_readfirstlane_b32"
                            && (use_all_active
                                || nonempty_exec.is_nonempty_at(
                                    bi,
                                    ii,
                                    canon_exec_state(&plan.exec_alias, use_exec),
                                )
                                || exec_known_nonzero.is_nonzero_at(bi, ii)
                                || plan.is_guarded_rfl((bi, ii))))
                        {
                            return false;
                        }
                    }
                    for &(wreg, dst2) in &inst.writes {
                        if wreg == reg && seen.insert(dst2) {
                            queue.push_back(dst2);
                        }
                    }
                }
            }
        }
        true
    };

    let _ = exec_reg;
    struct DeadCandidate {
        site: (usize, usize, u8),
        dst_val: Value,
        old: Value,
        write_exec: ExecState,
        all_active_write: bool,
        reads_op: bool,
    }
    let mut candidates = Vec::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            let write_exec = if uses_exec {
                let Some(es) = cur_exec_of_inst(program, inst) else {
                    continue;
                };
                es
            } else {
                ExecState {
                    lo: Value(0),
                    hi: None,
                }
            };
            for &(reg, dst_val) in &inst.writes {
                let Reg::V(r) = reg else {
                    continue;
                };
                let Some(old) = inst.read(reg) else {
                    continue;
                };
                if !plan.is_pc(old) && !plan.is_mixed_phi(old) {
                    continue;
                }
                if !eligible_dead_old_dst_inst(inst, r) {
                    continue;
                }
                let reads_op = op_reads[bi][ii].contains(&reg);
                if reads_op && !is_planned_pc_load_addr_reg(plan, (bi, ii), inst, r) {
                    continue;
                }
                candidates.push(DeadCandidate {
                    site: (bi, ii, r),
                    dst_val,
                    old,
                    write_exec,
                    all_active_write: is_exec_all_active(write_exec),
                    reads_op,
                });
            }
        }
    }

    // Greatest-fixed-point pruning for multi-site dead-old-dst phi closures:
    // only non-op-read sites may act as killers inside a dead phi closure, and
    // all-active writes are unconditionally dead.
    let mut dead_sites: HashSet<(usize, usize, u8)> = candidates
        .iter()
        .filter(|c| !c.reads_op)
        .map(|c| c.site)
        .collect();
    if uses_exec {
        let mut pruned = true;
        while pruned {
            pruned = false;
            for cand in &candidates {
                if cand.reads_op || cand.all_active_write || !dead_sites.contains(&cand.site) {
                    continue;
                }
                if !dead_outside(
                    exec_dom,
                    cand.dst_val,
                    cand.write_exec,
                    cand.old,
                    cand.site,
                    &dead_sites,
                ) {
                    dead_sites.remove(&cand.site);
                    pruned = true;
                }
            }
        }
    }

    for cand in &candidates {
        let (bi, ii, r) = cand.site;
        let is_dead = if !cand.reads_op {
            dead_sites.contains(&cand.site)
        } else {
            dead_outside(
                exec_dom,
                cand.dst_val,
                cand.write_exec,
                cand.old,
                cand.site,
                &dead_sites,
            )
        };
        if is_dead {
            out.insert(cand.site, None);
        } else if uses_exec {
            let mut visiting = HashSet::new();
            if let Some(orig) = resolve_pc_lane_origin(
                program,
                uses_exec,
                all_active,
                hi_all_active,
                plan,
                &def_site,
                &is_loop_header,
                cand.old,
                &mut visiting,
            ) && !orig.has_all_active
                && !orig.write_execs.is_empty()
                && orig
                    .write_execs
                    .iter()
                    .all(|&we| exec_dom.exec_dominates(cand.write_exec, we))
                && let Some(prev) = orig.pre_pc
                && !plan.is_pc(prev)
                && !plan.is_mixed_phi(prev)
                && types.get(&prev).copied().unwrap_or(Ty::U32) != Ty::Bool
                && value_dominates_inst(prev, bi, ii)
            {
                out.insert((bi, ii, r), Some(prev));
            }
        }
    }

    // Disjoint-lane VGPR mixed phis: when every PC/mixed arm of a non-loop-header
    // VGPR mixed phi originates from narrowed write_exec(s) provably disjoint from
    // every downstream data read's EXEC (and no cross-lane reader observes it),
    // substitute the arm's pre-PC non-PC value on that edge.
    if uses_exec && !plan.mixed_phis.is_empty() {
        let sentinel = Sentinel {
            program,
            plan,
            def_site: &def_site,
            is_loop_header: &is_loop_header,
        };
        for (bi, block) in program.blocks.iter().enumerate() {
            if is_loop_header[bi] {
                continue;
            }
            for phi in &block.phis {
                if !plan.mixed_phis.contains(&phi.value) || !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                let phi_is_bool = types.get(&phi.value).copied().unwrap_or(Ty::U32) == Ty::Bool;
                if phi_is_bool || block.preds.len() != phi.args.len() {
                    continue;
                }
                let mut repls: HashMap<Value, Value> = HashMap::new();
                let mut all_write_execs: Vec<ExecState> = Vec::new();
                let mut ok = true;
                for (&pred, &arg) in block.preds.iter().zip(&phi.args) {
                    if arg == phi.value {
                        continue;
                    }
                    if plan.is_pc(arg) || plan.is_mixed_phi(arg) {
                        let mut visiting = HashSet::new();
                        let Some(orig) = resolve_pc_lane_origin(
                            program,
                            uses_exec,
                            all_active,
                            hi_all_active,
                            plan,
                            &def_site,
                            &is_loop_header,
                            arg,
                            &mut visiting,
                        ) else {
                            ok = false;
                            break;
                        };
                        let Some(prev) = orig.pre_pc else {
                            ok = false;
                            break;
                        };
                        if orig.has_all_active
                            || orig.write_execs.is_empty()
                            || plan.is_pc(prev)
                            || plan.is_mixed_phi(prev)
                            || types.get(&prev).copied().unwrap_or(Ty::U32) == Ty::Bool
                            || !value_dominates_block_end(prev, pred)
                        {
                            ok = false;
                            break;
                        }
                        for we in orig.write_execs {
                            push_unique_exec(&mut all_write_execs, &plan.exec_alias, we);
                        }
                        repls.insert(arg, prev);
                    }
                }
                if !ok || repls.is_empty() || all_write_execs.is_empty() {
                    continue;
                }
                let mut queue = VecDeque::new();
                let mut seen = HashSet::new();
                seen.insert(phi.value);
                queue.push_back(phi.value);
                while let Some(v) = queue.pop_front() {
                    if let Some(pus) = phi_uses.get(&v) {
                        for &(pbi, ppi) in pus {
                            let merged = &program.blocks[pbi];
                            if merged.preds.len() == merged.phis[ppi].args.len()
                                && merged
                                    .preds
                                    .iter()
                                    .zip(&merged.phis[ppi].args)
                                    .filter(|&(_, &arg)| arg == v)
                                    .all(|(&from, _)| {
                                        sentinel.empty_edge(
                                            exec_dom,
                                            from,
                                            pbi,
                                            v,
                                            &all_write_execs,
                                        )
                                    })
                            {
                                continue;
                            }
                            if is_loop_header[pbi] {
                                ok = false;
                                break;
                            }
                            let pval = program.blocks[pbi].phis[ppi].value;
                            if !matches!(program.blocks[pbi].phis[ppi].reg, Reg::V(_)) {
                                ok = false;
                                break;
                            }
                            if seen.insert(pval) {
                                queue.push_back(pval);
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if let Some(ius) = inst_uses.get(&v) {
                        for &(ubi, uii, ureg) in ius {
                            let inst = &program.blocks[ubi].insts[uii];
                            let is_op_read = op_reads[ubi][uii].contains(&ureg);
                            let writes_ureg = inst.writes.iter().any(|&(wr, _)| wr == ureg);
                            let is_dead_old = !is_op_read
                                && matches!(ureg, Reg::V(r) if out.contains_key(&(ubi, uii, r)));
                            if is_dead_old {
                                continue;
                            }
                            if is_cross_lane_reader(inst) {
                                ok = false;
                                break;
                            }
                            let Some(use_exec) = cur_exec_of_inst(program, inst) else {
                                ok = false;
                                break;
                            };
                            if is_op_read
                                && !all_write_execs
                                    .iter()
                                    .all(|&we| exec_dom.exec_disjoint(we, use_exec))
                            {
                                ok = false;
                                break;
                            }
                            if writes_ureg
                                && !all_write_execs
                                    .iter()
                                    .all(|&we| exec_dom.exec_dominates(use_exec, we))
                                && !sentinel.covers(exec_dom, v, use_exec, &all_write_execs)
                            {
                                for &(wr, dst2) in &inst.writes {
                                    if wr == ureg && seen.insert(dst2) {
                                        queue.push_back(dst2);
                                    }
                                }
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                }
                if ok {
                    disjoint_phis.insert(phi.value, repls);
                }
            }
        }
        // A phi whose pointers all come through substituted phis holds none.
        let mut grew = true;
        while grew {
            grew = false;
            for (bi, block) in program.blocks.iter().enumerate() {
                for phi in &block.phis {
                    if is_loop_header[bi]
                        || !matches!(phi.reg, Reg::V(_))
                        || !plan.mixed_phis.contains(&phi.value)
                        || disjoint_phis.contains_key(&phi.value)
                        || !phi
                            .args
                            .iter()
                            .all(|&a| a == phi.value || sentinel.pc_free(a, &disjoint_phis))
                    {
                        continue;
                    }
                    disjoint_phis.insert(phi.value, HashMap::new());
                    grew = true;
                }
            }
        }
    }

    (out, disjoint_phis)
}
