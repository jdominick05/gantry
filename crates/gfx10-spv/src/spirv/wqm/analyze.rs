//! Top-level WQM analysis entrypoints (`analyze_wqm`, `analyze_wqm_with`)
//! and returning-atomic exactness checks.

use super::masks::{
    compute_const_all_ones, compute_const_zeros, compute_pair_hi, is_b32_sop, is_modeled_mask_sop,
    low_mask_write_allowed, mask_exec_in, mask_src_value, write_pairs,
};
use super::origins::compute_wqm_origins;
use super::quad_zero::{compute_exec_known_zero_sites, compute_quad_uniform};
use super::sub_of::{
    SupEnv, build_negated_of, build_rev_sub_defs, build_sub_defs, compute_sub_of_target,
};
use super::{
    DomInfo, WqmMode, WqmOrigin, WqmState, compute_whole_quads, is_exec_masked_mask_writer,
    is_exec_reg, is_returning_atomic, pruned_greatest_fixpoint, wqm_mode,
};
use crate::gfx10::Fields;
use crate::ir::{Inst, Program, Reg, Value};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

fn is_cross_lane_or_implicit_lod_consumer(inst: &Inst) -> bool {
    if matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some()) {
        return true;
    }
    let name = inst.name();
    if name.starts_with("v_permlane")
        || name.starts_with("v_readfirstlane")
        || name.starts_with("v_readlane")
        || name.starts_with("v_writelane")
        || name.starts_with("v_mbcnt")
        || name.starts_with("ds_")
        || name.starts_with("v_movrel")
        || name.starts_with("v_swap")
        || name.starts_with("s_wqm")
    {
        return true;
    }
    super::parse_mimg(name).is_some_and(|op| {
        matches!(op, super::MimgOp::GetLod)
            || matches!(
                op,
                super::MimgOp::Sample(m) | super::MimgOp::Gather4(m) if m.is_implicit_lod()
            )
    })
}

fn inst_reads_value_as_operand(program: &Program, inst: &Inst, val: Value) -> bool {
    crate::ir::operand_reads(program, inst)
        .into_iter()
        .any(|reg| inst.read(reg) == Some(val))
}

fn returning_atomic_dst_dead(program: &Program, dst_value: Value) -> bool {
    let mut visited = HashSet::new();
    let mut worklist = vec![dst_value];
    visited.insert(dst_value);
    while let Some(cur) = worklist.pop() {
        for block in &program.blocks {
            for phi in &block.phis {
                if phi.args.contains(&cur) && visited.insert(phi.value) {
                    worklist.push(phi.value);
                }
            }
            for inst in &block.insts {
                if !inst.reads.iter().any(|&(_, v)| v == cur) {
                    continue;
                }
                if is_cross_lane_or_implicit_lod_consumer(inst)
                    || inst_reads_value_as_operand(program, inst, cur)
                {
                    return false;
                }
                for &(reg, written) in &inst.writes {
                    if matches!(reg, Reg::V(_))
                        && inst.read(reg) == Some(cur)
                        && visited.insert(written)
                    {
                        worklist.push(written);
                    }
                }
            }
        }
    }
    true
}

fn returning_atomic_dst_exact_only(
    program: &Program,
    wqm: &WqmState,
    exact_chain: &[Value],
    dst_value: Value,
) -> bool {
    let mut visited = HashSet::new();
    let mut worklist = vec![dst_value];
    visited.insert(dst_value);
    while let Some(cur) = worklist.pop() {
        for block in &program.blocks {
            for phi in &block.phis {
                if phi.args.contains(&cur) && visited.insert(phi.value) {
                    worklist.push(phi.value);
                }
            }
            for inst in &block.insts {
                if !inst.reads.iter().any(|&(_, v)| v == cur) {
                    continue;
                }
                if is_cross_lane_or_implicit_lod_consumer(inst) {
                    return false;
                }
                if inst_reads_value_as_operand(program, inst, cur) {
                    let Some(exec_inst) = inst.read(Reg::S(crate::ir::EXEC)) else {
                        return false;
                    };
                    if !exact_chain.iter().all(|&m| wqm.sub_of(exec_inst, m)) {
                        return false;
                    }
                    for &(reg, written) in &inst.writes {
                        if matches!(reg, Reg::V(_)) && visited.insert(written) {
                            worklist.push(written);
                        }
                    }
                } else {
                    for &(reg, written) in &inst.writes {
                        if matches!(reg, Reg::V(_))
                            && inst.read(reg) == Some(cur)
                            && visited.insert(written)
                        {
                            worklist.push(written);
                        }
                    }
                }
            }
        }
    }
    true
}

fn compute_allowed_returning_atomics(program: &Program, wqm: &WqmState) -> HashSet<Value> {
    let mut allowed = HashSet::new();
    for block in &program.blocks {
        for inst in &block.insts {
            if !is_returning_atomic(inst) {
                continue;
            }
            let Some(exec_val) = inst.read(Reg::S(crate::ir::EXEC)) else {
                continue;
            };
            let dst_vals: Vec<Value> = inst
                .writes
                .iter()
                .filter_map(|(r, v)| matches!(r, Reg::V(_)).then_some(*v))
                .collect();
            let Some(&first_dst) = dst_vals.first() else {
                continue;
            };
            let chain_storage: [Value; 1];
            let origin = wqm.origin_of(exec_val);
            let exact_chain: &[Value] = match origin {
                WqmOrigin::WidenedFrom(e) => {
                    chain_storage = [e];
                    &chain_storage
                }
                WqmOrigin::WidenedChain(ref c) => c.values(),
                _ => continue,
            };
            if exact_chain.iter().all(|m| wqm.all_active.contains(m))
                || dst_vals.iter().all(|&dst_val| {
                    returning_atomic_dst_dead(program, dst_val)
                        || returning_atomic_dst_exact_only(program, wqm, exact_chain, dst_val)
                })
            {
                allowed.insert(first_dst);
            }
        }
    }
    allowed
}

#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::spirv) fn analyze_wqm(
    program: &Program,
    stage: super::Stage,
    ep: bool,
) -> Result<WqmState, crate::ShaderError> {
    let is_graphics = matches!(stage, super::Stage::Vertex | super::Stage::Fragment);
    let mask_high = super::exec::mask_high_values(program, is_graphics);
    let types = super::alu_spec::value_types(program, &HashSet::new(), is_graphics, &mask_high);
    analyze_wqm_with(program, stage, ep, None, &mask_high, &types)
}

pub(in crate::spirv) fn analyze_wqm_with(
    program: &Program,
    stage: super::Stage,
    ep: bool,
    local_size: Option<[u32; 3]>,
    mask_high: &HashSet<Value>,
    types: &HashMap<Value, super::alu_spec::Ty>,
) -> Result<WqmState, crate::ShaderError> {
    let mut has_fragment_wqm = false;
    for inst in program.blocks.iter().flat_map(|b| &b.insts) {
        let (name, offset) = (inst.name(), inst.machine.offset);
        if matches!(name, "s_wqm_b64" | "s_wqm_b32") {
            let mode = wqm_mode(inst, program, types, mask_high);
            if name == "s_wqm_b32" && program.wave64 && mode != WqmMode::ScalarInt {
                return Err(crate::ShaderError::Unsupported {
                    offset,
                    what: "wave64 wqm b32",
                });
            }
            if mode == WqmMode::LaneBool {
                match stage {
                    super::Stage::Vertex => {
                        return Err(crate::ShaderError::Unsupported {
                            offset,
                            what: "wqm in non-fragment stage",
                        });
                    }
                    super::Stage::Compute if !compute_whole_quads(local_size) => {
                        return Err(crate::ShaderError::Unsupported {
                            offset,
                            what: "wqm partial quad",
                        });
                    }
                    super::Stage::Fragment => has_fragment_wqm = true,
                    super::Stage::Compute | super::Stage::Mesh => {}
                }
            }
        }
    }

    let whole_quads = stage == super::Stage::Fragment
        || (stage == super::Stage::Compute && compute_whole_quads(local_size))
        || stage == super::Stage::Mesh;
    let wave64 = program.wave64;
    let pair_hi = compute_pair_hi(program, ep);

    let ehas = |reg: Reg, set: &HashSet<Value>| {
        program
            .inputs
            .iter()
            .any(|&(r, v)| r == reg && set.contains(&v))
    };
    let phi_all = |bi: usize, p: &crate::ir::Phi, set: &HashSet<Value>| {
        (!(ep && bi == 0) || ehas(p.reg, set))
            && !p.args.is_empty()
            && p.args.iter().all(|a| *a == p.value || set.contains(a))
    };
    let exec_inputs: HashSet<Value> = program
        .inputs
        .iter()
        .filter(|(r, _)| is_exec_reg(*r) && (!wave64 || *r != Reg::S(crate::ir::EXEC + 1)))
        .map(|&(_, v)| v)
        .collect();
    let mut exec_phis: HashSet<Value> = program
        .blocks
        .iter()
        .flat_map(|b| &b.phis)
        .filter(|p| is_exec_reg(p.reg) && (!wave64 || p.reg != Reg::S(crate::ir::EXEC + 1)))
        .map(|p| p.value)
        .collect();
    let mut all_active = HashSet::new();
    loop {
        all_active.clear();
        all_active.extend(exec_inputs.iter().copied());
        all_active.extend(exec_phis.iter().copied());
        while {
            let mut ch = false;
            for inst in program.blocks.iter().flat_map(|b| &b.insts) {
                if let Fields::Sop { src, .. } = &inst.fields {
                    let name = inst.name();
                    let wqm_lane_bool = whole_quads
                        && matches!(name, "s_wqm_b64" | "s_wqm_b32")
                        && wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool;
                    let b32 = is_b32_sop(name);
                    let src0_active =
                        mask_src_value(inst, src, 0, wave64, b32, mask_high, &pair_hi)
                            .is_some_and(|v| all_active.contains(&v));
                    let src1_active =
                        mask_src_value(inst, src, 1, wave64, b32, mask_high, &pair_hi)
                            .is_some_and(|v| all_active.contains(&v));
                    let ok = match name {
                        "s_mov_b64" => src0_active,
                        "s_mov_b32" if !wave64 => src0_active,
                        "s_and_b64" => src0_active && src1_active,
                        "s_and_b32" if !wave64 => src0_active && src1_active,
                        "s_wqm_b64" => wqm_lane_bool && src0_active,
                        "s_wqm_b32" if !wave64 => wqm_lane_bool && src0_active,
                        "s_or_b64" => src0_active || src1_active,
                        "s_or_b32" if !wave64 => src0_active || src1_active,
                        _ => false,
                    };
                    if ok {
                        for (r, w, _) in write_pairs(inst) {
                            if low_mask_write_allowed(r, wave64) {
                                ch |= all_active.insert(w);
                            }
                        }
                    }
                    if let Some((op, is_b32)) = super::exec::saveexec_op(name)
                        && (!is_b32 || !wave64)
                    {
                        let old_active = mask_exec_in(inst, wave64, &pair_hi)
                            .is_some_and(|v| all_active.contains(&v));
                        let exec_active = match op {
                            super::exec::SaveExecOp::Or => old_active || src0_active,
                            super::exec::SaveExecOp::And => old_active && src0_active,
                            super::exec::SaveExecOp::OrN2 => src0_active,
                            _ => false,
                        };
                        for (r, w, _) in write_pairs(inst) {
                            if low_mask_write_allowed(r, wave64)
                                && ((is_exec_reg(r) && exec_active)
                                    || (!is_exec_reg(r) && old_active))
                            {
                                ch |= all_active.insert(w);
                            }
                        }
                    }
                }
            }
            ch
        } {}
        let mut pruned = false;
        for (bi, b) in program.blocks.iter().enumerate() {
            for p in &b.phis {
                if exec_phis.contains(&p.value) && !phi_all(bi, p, &all_active) {
                    pruned |= exec_phis.remove(&p.value);
                }
            }
        }
        if !pruned {
            break;
        }
    }
    if wave64 {
        let hi_active: Vec<Value> = all_active
            .iter()
            .filter_map(|v| pair_hi.get(v).copied())
            .collect();
        all_active.extend(hi_active);
    }

    let mut uses_quad_wqm = false;
    for inst in program.blocks.iter().flat_map(|b| &b.insts) {
        if matches!(inst.name(), "s_wqm_b64" | "s_wqm_b32")
            && wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool
            && let Fields::Sop { src, .. } = &inst.fields
        {
            let b32 = is_b32_sop(inst.name());
            let src_active = mask_src_value(inst, src, 0, wave64, b32, mask_high, &pair_hi)
                .is_some_and(|v| all_active.contains(&v));
            uses_quad_wqm |= !src_active;
        }
    }

    let exact = if has_fragment_wqm {
        let exact_seeds: HashSet<Value> = program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|inst| {
                matches!(inst.fields, Fields::Sop { .. })
                    && matches!(inst.name(), "s_wqm_b64" | "s_wqm_b32")
                    && wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool
            })
            .flat_map(|inst| {
                write_pairs(inst)
                    .into_iter()
                    .filter(|&(r, w, _)| {
                        low_mask_write_allowed(r, wave64) && (!wave64 || pair_hi.contains_key(&w))
                    })
                    .map(|(_, w, _)| w)
            })
            .collect();
        let mut exact_set = pruned_greatest_fixpoint(
            program,
            ep,
            &exact_seeds,
            |inst, premise, out| {
                let Fields::Sop { src, .. } = &inst.fields else {
                    return;
                };
                let name = inst.name();
                let b32 = is_b32_sop(name);
                let src_in = |i: usize| {
                    mask_src_value(inst, src, i, wave64, b32, mask_high, &pair_hi)
                        .is_some_and(|v| premise.contains(&v))
                };
                let emit_all = |out: &mut Vec<Value>| {
                    for (r, w, _) in write_pairs(inst) {
                        if low_mask_write_allowed(r, wave64) {
                            out.push(w);
                        }
                    }
                };
                match name {
                    "s_wqm_b64" | "s_wqm_b32"
                        if (!b32 || !wave64)
                            && wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool =>
                    {
                        emit_all(out);
                    }
                    "s_mov_b64" => {
                        if src_in(0) {
                            emit_all(out);
                        }
                    }
                    "s_mov_b32" if !wave64 => {
                        if src_in(0) {
                            emit_all(out);
                        }
                    }
                    "s_and_b64" => {
                        if src_in(0) && src_in(1) {
                            emit_all(out);
                        }
                    }
                    "s_and_b32" if !wave64 => {
                        if src_in(0) && src_in(1) {
                            emit_all(out);
                        }
                    }
                    _ if matches!(super::exec::saveexec_op(name), Some((_, sb32)) if !sb32 || !wave64) =>
                    {
                        let oe = mask_exec_in(inst, wave64, &pair_hi)
                            .is_some_and(|v| premise.contains(&v));
                        if oe {
                            for (r, w, _) in write_pairs(inst) {
                                if !is_exec_reg(r) && low_mask_write_allowed(r, wave64) {
                                    out.push(w);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            },
        );
        if wave64 {
            let hi_exact: Vec<Value> = exact_set
                .iter()
                .filter_map(|v| pair_hi.get(v).copied())
                .collect();
            exact_set.extend(hi_exact);
        }
        exact_set
    } else {
        HashSet::new()
    };

    let const_zeros = compute_const_zeros(program, ep, mask_high, &pair_hi);
    let const_all_ones = compute_const_all_ones(program, ep, &const_zeros, mask_high, &pair_hi);
    let quad_uniform = compute_quad_uniform(
        program,
        ep,
        whole_quads,
        &const_zeros,
        &const_all_ones,
        mask_high,
        types,
        &pair_hi,
    );

    let dom_info = DomInfo::compute(program);
    let mut sub_cache: HashMap<Value, HashSet<Value>> = HashMap::new();
    let mut cache_sub_target = |target: Value| {
        if !wave64 || pair_hi.contains_key(&target) {
            sub_cache.entry(target).or_insert_with(|| {
                compute_sub_of_target(
                    program,
                    ep,
                    whole_quads,
                    target,
                    &const_zeros,
                    mask_high,
                    types,
                    &pair_hi,
                    &dom_info,
                )
            });
        }
    };
    for &ei in &exec_inputs {
        cache_sub_target(ei);
    }
    if whole_quads {
        for block in &program.blocks {
            for inst in &block.insts {
                if matches!(inst.name(), "s_wqm_b32" | "s_wqm_b64")
                    && wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool
                    && let Fields::Sop { src, .. } = &inst.fields
                    && let Some(e) = mask_src_value(
                        inst,
                        src,
                        0,
                        wave64,
                        is_b32_sop(inst.name()),
                        mask_high,
                        &pair_hi,
                    )
                {
                    cache_sub_target(e);
                }
            }
        }
        let wqm_derived: HashSet<Value> = if !wave64 {
            let mut derived = HashSet::new();
            let mut work = Vec::new();
            let push_d = |v: Value, derived: &mut HashSet<Value>, work: &mut Vec<Value>| {
                if !mask_high.contains(&v) && derived.insert(v) {
                    work.push(v);
                }
            };
            let mut phi_users: HashMap<Value, Vec<&crate::ir::Phi>> = HashMap::new();
            let mut inst_users: HashMap<Value, Vec<&Inst>> = HashMap::new();
            for block in &program.blocks {
                for phi in &block.phis {
                    if low_mask_write_allowed(phi.reg, false) && !mask_high.contains(&phi.value) {
                        for &arg in &phi.args {
                            phi_users.entry(arg).or_default().push(phi);
                        }
                    }
                }
                for inst in &block.insts {
                    let name = inst.name();
                    if matches!(name, "s_wqm_b32" | "s_wqm_b64")
                        && wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool
                    {
                        for (r, w, _) in write_pairs(inst) {
                            if low_mask_write_allowed(r, false) {
                                push_d(w, &mut derived, &mut work);
                            }
                        }
                    }
                    if is_exec_masked_mask_writer(inst) {
                        if let Some(ev) = mask_exec_in(inst, false, &pair_hi) {
                            inst_users.entry(ev).or_default().push(inst);
                        }
                    } else if is_modeled_mask_sop(name, false)
                        && let Fields::Sop { src, .. } = &inst.fields
                    {
                        let b32 = is_b32_sop(name);
                        if let Some(ev) = mask_exec_in(inst, false, &pair_hi) {
                            inst_users.entry(ev).or_default().push(inst);
                        }
                        for i in 0..src.len() {
                            if let Some(sv) =
                                mask_src_value(inst, src, i, false, b32, mask_high, &pair_hi)
                            {
                                inst_users.entry(sv).or_default().push(inst);
                            }
                        }
                    }
                }
            }
            while let Some(v) = work.pop() {
                if let Some(phis) = phi_users.get(&v) {
                    for phi in phis {
                        push_d(phi.value, &mut derived, &mut work);
                    }
                }
                if let Some(insts) = inst_users.get(&v) {
                    for &inst in insts {
                        if super::exec::saveexec_op(inst.name()).is_some() {
                            let exec_in_d = mask_exec_in(inst, false, &pair_hi)
                                .is_some_and(|ev| derived.contains(&ev));
                            for (r, w, _) in write_pairs(inst) {
                                if low_mask_write_allowed(r, false) && (is_exec_reg(r) || exec_in_d)
                                {
                                    push_d(w, &mut derived, &mut work);
                                }
                            }
                        } else {
                            for (r, w, _) in write_pairs(inst) {
                                if low_mask_write_allowed(r, false) {
                                    push_d(w, &mut derived, &mut work);
                                }
                            }
                        }
                    }
                }
            }
            derived
        } else {
            HashSet::new()
        };
        for &q in &quad_uniform {
            if !const_zeros.contains(&q)
                && !const_all_ones.contains(&q)
                && if wave64 {
                    pair_hi.contains_key(&q)
                } else {
                    types.get(&q).copied() == Some(super::alu_spec::Ty::Bool)
                        || wqm_derived.contains(&q)
                }
            {
                cache_sub_target(q);
            }
        }
    }
    let negated_of = if has_fragment_wqm {
        build_negated_of(program, &const_all_ones, mask_high, &pair_hi)
    } else {
        HashMap::new()
    };
    let sub_defs = build_sub_defs(program, ep, mask_high, &pair_hi, &negated_of);
    let rev_sub_defs = build_rev_sub_defs(&sub_defs);

    let (origin, wqm_exact_root, dag_sub_cache) = if has_fragment_wqm {
        let sup_env = SupEnv::new(
            program,
            ep,
            types,
            &const_zeros,
            &const_all_ones,
            mask_high,
            &pair_hi,
            &negated_of,
            &sub_defs,
            &dom_info,
        );
        compute_wqm_origins(
            program,
            ep,
            types,
            mask_high,
            &pair_hi,
            &const_zeros,
            &const_all_ones,
            &quad_uniform,
            &negated_of,
            &sub_cache,
            &sub_defs,
            &rev_sub_defs,
            &sup_env,
            &dom_info,
        )
    } else {
        (HashMap::new(), HashMap::new(), HashMap::new())
    };

    let exec_known_zero_sites = if stage == super::Stage::Fragment && has_fragment_wqm {
        compute_exec_known_zero_sites(
            program,
            ep,
            types,
            &const_zeros,
            mask_high,
            &pair_hi,
            &dom_info,
            &sub_cache,
            &sub_defs,
            &rev_sub_defs,
        )
    } else {
        HashSet::new()
    };

    let mut wqm = WqmState {
        all_active,
        exact,
        quad_uniform,
        exec_known_zero_sites,
        allowed_returning_atomic_dsts: HashSet::new(),
        uses_quad_wqm,
        has_fragment_wqm,
        origin,
        wqm_exact_root,
        sub_cache,
        dag_sub_cache: RefCell::new(dag_sub_cache),
        sub_defs,
        rev_sub_defs,
        const_zeros,
        pair_hi,
        dom_info,
        wave64,
    };
    if has_fragment_wqm {
        wqm.allowed_returning_atomic_dsts = compute_allowed_returning_atomics(program, &wqm);
    }
    Ok(wqm)
}
