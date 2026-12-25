//! Quad-uniform mask tracking and CFG-based EXEC == 0 known-zero site
//! analysis.

use super::masks::{
    is_all_ones_mask_op, is_b32_sop, is_modeled_mask_sop, low_mask_write_allowed, mask_exec_in,
    mask_src_value, push_low_writes, push_saveexec_writes, write_pairs,
};
use super::{
    DomInfo, SubDef, WqmMode, is_exec_masked_mask_writer, is_exec_reg, is_zero_op,
    pruned_greatest_fixpoint, wqm_mode,
};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

pub(super) fn compute_quad_uniform(
    program: &Program,
    ep: bool,
    whole_quads: bool,
    const_zeros: &HashSet<Value>,
    const_all_ones: &HashSet<Value>,
    mask_high: &HashSet<Value>,
    types: &HashMap<Value, super::alu_spec::Ty>,
    pair_hi: &HashMap<Value, Value>,
) -> HashSet<Value> {
    let wave64 = program.wave64;
    let phi = if wave64 { Some(pair_hi) } else { None };
    let mut qu_seeds: HashSet<Value> = const_zeros
        .iter()
        .copied()
        .chain(const_all_ones.iter().copied())
        .filter(|v| !wave64 || pair_hi.contains_key(v))
        .collect();
    if whole_quads {
        for inst in program.blocks.iter().flat_map(|b| &b.insts) {
            if matches!(inst.fields, Fields::Sop { .. })
                && matches!(inst.name(), "s_wqm_b64" | "s_wqm_b32")
                && (!is_b32_sop(inst.name()) || !wave64)
                && wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool
            {
                let mut w = Vec::new();
                push_low_writes(inst, wave64, phi, &mut w);
                qu_seeds.extend(w);
            }
        }
    }
    let mut qu_set = pruned_greatest_fixpoint(program, ep, &qu_seeds, |inst, premise, out| {
        let Fields::Sop { src, .. } = &inst.fields else {
            return;
        };
        let name = inst.name();
        if !is_modeled_mask_sop(name, wave64) {
            return;
        }
        let b32 = is_b32_sop(name);
        let src_val = |i: usize| mask_src_value(inst, src, i, wave64, b32, mask_high, pair_hi);
        let is_qu = |i: usize| {
            is_zero_op(src, i)
                || is_all_ones_mask_op(src, i, wave64)
                || src_val(i).is_some_and(|v| premise.contains(&v))
        };
        match name {
            "s_wqm_b64" | "s_wqm_b32"
                if whole_quads
                    && wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool =>
            {
                push_low_writes(inst, wave64, phi, out);
            }
            "s_mov_b32" | "s_mov_b64" | "s_not_b32" | "s_not_b64" if is_qu(0) => {
                push_low_writes(inst, wave64, phi, out);
            }
            "s_and_b32" | "s_and_b64" | "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64"
            | "s_andn2_b32" | "s_andn2_b64" | "s_orn2_b32" | "s_orn2_b64" | "s_nand_b32"
            | "s_nand_b64" | "s_nor_b32" | "s_nor_b64" | "s_xnor_b32" | "s_xnor_b64"
            | "s_cselect_b32" | "s_cselect_b64"
                if is_qu(0) && is_qu(1) =>
            {
                push_low_writes(inst, wave64, phi, out);
            }
            _ if super::exec::saveexec_op(name).is_some() => {
                let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                let oe = mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v));
                let exec_new_qu = match op {
                    super::exec::SaveExecOp::Or => {
                        (oe && is_qu(0)) || is_all_ones_mask_op(src, 0, wave64)
                    }
                    super::exec::SaveExecOp::OrN1 => (oe && is_qu(0)) || is_zero_op(src, 0),
                    _ => oe && is_qu(0),
                };
                push_saveexec_writes(inst, wave64, phi, exec_new_qu, oe, out);
            }
            "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" | "s_andn2_wrexec_b32"
            | "s_andn2_wrexec_b64"
                if mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v))
                    && is_qu(0) =>
            {
                push_low_writes(inst, wave64, phi, out);
            }
            _ => {}
        }
    });
    if wave64 {
        qu_set.retain(|v| pair_hi.contains_key(v));
        let hi_qu: Vec<Value> = qu_set
            .iter()
            .filter_map(|v| pair_hi.get(v).copied())
            .collect();
        qu_set.extend(hi_qu);
    }
    qu_set
}

fn scc_branch_zero_info(
    program: &Program,
    pi: usize,
    last: &Inst,
    exit_vset: &HashSet<Value>,
    scc_def: &HashMap<Value, (usize, usize)>,
    dom_info: &DomInfo,
    const_zeros: &HashSet<Value>,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
) -> Option<(bool, bool, Vec<Value>)> {
    let wave64 = program.wave64;
    let lname = last.name();
    if matches!(lname, "s_cbranch_execz" | "s_cbranch_execnz") {
        let ev = mask_exec_in(last, wave64, pair_hi)?;
        return Some((lname == "s_cbranch_execz", true, vec![ev]));
    }
    if !matches!(lname, "s_cbranch_scc0" | "s_cbranch_scc1") {
        return None;
    }
    let &(def_bi, def_ii) = scc_def.get(&last.read(Reg::Scc)?)?;
    if def_bi != pi && (!dom_info.reachable[def_bi] || !dom_info.block_dominates(def_bi, pi)) {
        return None;
    }
    let def_inst = &program.blocks[def_bi].insts[def_ii];
    let Fields::Sop { src, .. } = &def_inst.fields else {
        return None;
    };
    let dname = def_inst.name();
    if matches!(dname, "s_cmp_eq_u64" | "s_cmp_lg_u64")
        || (!wave64 && matches!(dname, "s_cmp_eq_u32" | "s_cmp_lg_u32"))
    {
        let b32 = dname.ends_with("_u32");
        let m = |i| mask_src_value(def_inst, src, i, wave64, b32, mask_high, pair_hi);
        let z = |i| {
            is_zero_op(src, i)
                || m(i).is_some_and(|v| const_zeros.contains(&v) || exit_vset.contains(&v))
        };
        let tested = if z(0) {
            m(1)
        } else if z(1) {
            m(0)
        } else {
            None
        }?;
        let to_taken = (dname.starts_with("s_cmp_eq_") && lname == "s_cbranch_scc1")
            || (dname.starts_with("s_cmp_lg_") && lname == "s_cbranch_scc0");
        return Some((to_taken, false, vec![tested]));
    }
    if !is_modeled_mask_sop(dname, wave64)
        || matches!(
            dname,
            "s_mov_b32" | "s_mov_b64" | "s_cselect_b32" | "s_cselect_b64"
        )
    {
        return None;
    }
    let mut seeds = Vec::new();
    if super::exec::saveexec_op(dname).is_some() {
        push_saveexec_writes(def_inst, wave64, Some(pair_hi), true, false, &mut seeds);
    } else {
        push_low_writes(def_inst, wave64, Some(pair_hi), &mut seeds);
    }
    seeds.retain(|w| !mask_high.contains(w));
    let b32 = is_b32_sop(dname);
    for slot in 0..usize::from(matches!(dname, "s_or_b32" | "s_or_b64")) * 2
        + usize::from(matches!(dname, "s_wqm_b32" | "s_wqm_b64"))
    {
        if let Some(v) = mask_src_value(def_inst, src, slot, wave64, b32, mask_high, pair_hi) {
            seeds.push(v);
        }
    }
    (!seeds.is_empty()).then_some((lname == "s_cbranch_scc0", false, seeds))
}

pub(super) fn compute_exec_known_zero_sites(
    program: &Program,
    ep: bool,
    types: &HashMap<Value, super::alu_spec::Ty>,
    const_zeros: &HashSet<Value>,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
    dom_info: &DomInfo,
    sub_cache: &HashMap<Value, HashSet<Value>>,
    sub_defs: &HashMap<Value, SubDef>,
    rev_sub_defs: &HashMap<Value, Vec<Value>>,
) -> HashSet<(usize, Value)> {
    let meet_zero = |a: Option<bool>, b: Option<bool>| match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) => Some(x && y),
    };
    let n = program.blocks.len();
    if n == 0 {
        return HashSet::new();
    }
    let (reachable, preds) = (&dom_info.reachable, &dom_info.preds);
    let wave64 = program.wave64;
    let exec_lo = Reg::S(crate::ir::EXEC);

    let mut scc_def = HashMap::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            for &(r, v) in &inst.writes {
                if r == Reg::Scc {
                    scc_def.insert(v, (bi, ii));
                }
            }
        }
    }

    // In Wave32, `Ty::U32` can hold real lane masks (e.g. `s_xor_b32(..., Literal(u32::MAX))`
    // or `#446` integer masks). Compute the O(N) backward closure from `EXEC` and relevant
    // SCC-branch checks so those masks are preserved while unrelated integer SGPRs are excluded.
    let exec_relevant: HashSet<Value> = if wave64 {
        HashSet::new()
    } else {
        let mut rel = HashSet::new();
        let mut work = Vec::new();
        let push_rel = |v: Value, rel: &mut HashSet<Value>, work: &mut Vec<Value>| {
            if !mask_high.contains(&v) && rel.insert(v) {
                work.push(v);
            }
        };
        for &(r, v) in &program.inputs {
            if r == exec_lo {
                push_rel(v, &mut rel, &mut work);
            }
        }
        let mut phi_by_val: HashMap<Value, &crate::ir::Phi> = HashMap::new();
        let mut def_inst: HashMap<Value, &Inst> = HashMap::new();
        let mut branch_scc_insts: Vec<&Inst> = Vec::new();
        for block in &program.blocks {
            for phi in &block.phis {
                if phi.reg == exec_lo {
                    push_rel(phi.value, &mut rel, &mut work);
                    for &arg in &phi.args {
                        push_rel(arg, &mut rel, &mut work);
                    }
                }
                if low_mask_write_allowed(phi.reg, false) && !mask_high.contains(&phi.value) {
                    phi_by_val.insert(phi.value, phi);
                }
            }
            for inst in &block.insts {
                for &(r, v) in &inst.reads {
                    if r == exec_lo {
                        push_rel(v, &mut rel, &mut work);
                    }
                }
                for &(r, v) in &inst.writes {
                    if r == exec_lo {
                        push_rel(v, &mut rel, &mut work);
                    }
                }
                for (r, w, _) in write_pairs(inst) {
                    if low_mask_write_allowed(r, false) && !mask_high.contains(&w) {
                        def_inst.insert(w, inst);
                    }
                }
            }
            if let crate::ir::Exit::Branch { .. } = block.exit
                && let Some(last) = block.insts.last()
                && matches!(last.name(), "s_cbranch_scc0" | "s_cbranch_scc1")
                && let Some(scc_v) = last.read(Reg::Scc)
                && let Some(&(def_bi, def_ii)) = scc_def.get(&scc_v)
            {
                branch_scc_insts.push(&program.blocks[def_bi].insts[def_ii]);
            }
        }
        loop {
            while let Some(v) = work.pop() {
                if let Some(phi) = phi_by_val.get(&v) {
                    for &arg in &phi.args {
                        push_rel(arg, &mut rel, &mut work);
                    }
                }
                if let Some(inst) = def_inst.get(&v) {
                    let name = inst.name();
                    if is_exec_masked_mask_writer(inst) {
                        if let Some(ev) = mask_exec_in(inst, false, pair_hi) {
                            push_rel(ev, &mut rel, &mut work);
                        }
                    } else if is_modeled_mask_sop(name, false)
                        && let Fields::Sop { src, .. } = &inst.fields
                    {
                        let b32 = is_b32_sop(name);
                        if let Some(ev) = mask_exec_in(inst, false, pair_hi) {
                            push_rel(ev, &mut rel, &mut work);
                        }
                        for i in 0..src.len() {
                            if let Some(sv) =
                                mask_src_value(inst, src, i, false, b32, mask_high, pair_hi)
                            {
                                push_rel(sv, &mut rel, &mut work);
                            }
                        }
                    }
                }
            }
            let mut scc_added = false;
            let is_rel_or_bool = |sv: Value, rel: &HashSet<Value>| {
                rel.contains(&sv) || types.get(&sv).copied() == Some(super::alu_spec::Ty::Bool)
            };
            for &inst in &branch_scc_insts {
                let name = inst.name();
                let Fields::Sop { src, .. } = &inst.fields else {
                    continue;
                };
                if is_modeled_mask_sop(name, false) {
                    let b32 = is_b32_sop(name);
                    let any_rel = (0..src.len()).any(|i| {
                        mask_src_value(inst, src, i, false, b32, mask_high, pair_hi)
                            .is_some_and(|sv| is_rel_or_bool(sv, &rel))
                    }) || mask_exec_in(inst, false, pair_hi)
                        .is_some_and(|ev| is_rel_or_bool(ev, &rel));
                    if any_rel {
                        for (r, w, _) in write_pairs(inst) {
                            if low_mask_write_allowed(r, false)
                                && !mask_high.contains(&w)
                                && rel.insert(w)
                            {
                                work.push(w);
                                scc_added = true;
                            }
                        }
                    }
                } else if matches!(name, "s_cmp_eq_u32" | "s_cmp_lg_u32") {
                    for i in 0..src.len().min(2) {
                        let Some(sv) =
                            mask_src_value(inst, src, i, false, true, mask_high, pair_hi)
                        else {
                            continue;
                        };
                        if rel.contains(&sv) {
                            continue;
                        }
                        let mask_def = def_inst.get(&sv).is_some_and(|d| {
                            let dname = d.name();
                            if !is_modeled_mask_sop(dname, false) {
                                return false;
                            }
                            let Fields::Sop { src: dsrc, .. } = &d.fields else {
                                return false;
                            };
                            let db32 = is_b32_sop(dname);
                            (0..dsrc.len()).any(|j| {
                                mask_src_value(d, dsrc, j, false, db32, mask_high, pair_hi)
                                    .is_some_and(|dv| is_rel_or_bool(dv, &rel))
                            }) || mask_exec_in(d, false, pair_hi)
                                .is_some_and(|ev| is_rel_or_bool(ev, &rel))
                        }) || phi_by_val
                            .get(&sv)
                            .is_some_and(|p| p.args.iter().any(|&a| is_rel_or_bool(a, &rel)));
                        if mask_def && rel.insert(sv) {
                            work.push(sv);
                            scc_added = true;
                        }
                    }
                }
            }
            if !scc_added {
                break;
            }
        }
        rel
    };

    let mut mov_edges: HashMap<Value, Vec<Value>> = HashMap::new();
    let valid_mask_val = |v: Value| {
        !mask_high.contains(&v)
            && if wave64 {
                pair_hi.contains_key(&v)
            } else {
                types.get(&v).copied() == Some(super::alu_spec::Ty::Bool)
                    || exec_relevant.contains(&v)
            }
    };
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            let b32 = is_b32_sop(name);
            let mov_src = if matches!(name, "s_mov_b32" | "s_mov_b64")
                && (!b32 || !wave64)
                && let Fields::Sop { src, .. } = &inst.fields
            {
                mask_src_value(inst, src, 0, wave64, b32, mask_high, pair_hi)
            } else {
                None
            };
            if let Some(src_v) = mov_src
                && valid_mask_val(src_v)
            {
                for (r, w, _) in write_pairs(inst) {
                    if low_mask_write_allowed(r, wave64) && valid_mask_val(w) {
                        mov_edges.entry(src_v).or_default().push(w);
                        mov_edges.entry(w).or_default().push(src_v);
                    }
                }
            }
        }
    }

    let mut zero_closure_cache: HashMap<Value, Vec<Value>> = HashMap::new();

    let mov_bfs = |seeds: &[Value], out: &mut HashSet<Value>| {
        let mut work: Vec<Value> = seeds.iter().copied().filter(|&s| out.insert(s)).collect();
        while let Some(v) = work.pop() {
            if let Some(nbrs) = mov_edges.get(&v) {
                work.extend(nbrs.iter().copied().filter(|&nxt| out.insert(nxt)));
            }
        }
    };
    let mut expand_zero_closure = |seeds: &[Value], out: &mut HashSet<Value>| {
        let mut roots = HashSet::new();
        mov_bfs(seeds, &mut roots);
        let mut expanded: Vec<Value> = Vec::new();
        for r in roots {
            let closure = zero_closure_cache.entry(r).or_insert_with(|| {
                if wave64 && !pair_hi.contains_key(&r) {
                    return Vec::new();
                }
                if let Some(set) = sub_cache.get(&r) {
                    let mut out_vec: Vec<Value> =
                        set.iter().copied().filter(|&v| valid_mask_val(v)).collect();
                    if valid_mask_val(r) && !set.contains(&r) {
                        out_vec.push(r);
                    }
                    return out_vec;
                }
                let mut known = HashSet::new();
                known.insert(r);
                let mut work = vec![r];
                let mut out_vec = if valid_mask_val(r) {
                    vec![r]
                } else {
                    Vec::new()
                };
                while let Some(u) = work.pop() {
                    let Some(users) = rev_sub_defs.get(&u) else {
                        continue;
                    };
                    for &cand in users {
                        if known.contains(&cand) || !valid_mask_val(cand) {
                            continue;
                        }
                        let ok = match sub_defs.get(&cand) {
                            Some(SubDef::AnyParent { .. }) => true,
                            Some(SubDef::AllParents(args)) => {
                                !args.is_empty()
                                    && args
                                        .iter()
                                        .all(|a| const_zeros.contains(a) || known.contains(a))
                            }
                            Some(SubDef::Phi { block, args }) => {
                                !args.is_empty()
                                    && dom_info.def_dom_at(r, *block, None)
                                    && args
                                        .iter()
                                        .all(|a| const_zeros.contains(a) || known.contains(a))
                            }
                            None => false,
                        };
                        if ok {
                            known.insert(cand);
                            work.push(cand);
                            out_vec.push(cand);
                        }
                    }
                }
                out_vec
            });
            for &v in closure.iter() {
                if !out.contains(&v) {
                    expanded.push(v);
                }
            }
        }
        mov_bfs(&expanded, out);
    };

    let step_inst_zero = |inst: &Inst,
                          cur_zero: &mut bool,
                          cur_exec_val: &mut Option<Value>,
                          val_zero: &mut HashSet<Value>| {
        let writes_exec_lo = inst.writes.iter().any(|(r, _)| *r == exec_lo);
        let writes_exec_hi = inst
            .writes
            .iter()
            .any(|(r, _)| *r == Reg::S(crate::ir::EXEC + 1));
        let touches_exec = writes_exec_lo || (wave64 && writes_exec_hi);
        let name = inst.name();
        let exec_pair_ok =
            |w: Value| !wave64 || (writes_exec_lo && writes_exec_hi && pair_hi.contains_key(&w));
        let reset_exec = |cz: &mut bool, cev: &mut Option<Value>| {
            if touches_exec {
                *cz = false;
                *cev = None;
            }
        };
        let apply_writes = |cz: &mut bool,
                            cev: &mut Option<Value>,
                            vz: &mut HashSet<Value>,
                            exec_z: bool,
                            other_z: bool| {
            for (r, w, _) in write_pairs(inst) {
                if !low_mask_write_allowed(r, wave64) {
                    continue;
                }
                if is_exec_reg(r) {
                    if exec_pair_ok(w) {
                        *cz = exec_z;
                        *cev = Some(w);
                    } else {
                        *cz = false;
                        *cev = None;
                    }
                } else if valid_mask_val(w) && other_z {
                    vz.insert(w);
                }
            }
        };
        let exec_in_zero = |vz: &HashSet<Value>| {
            mask_exec_in(inst, wave64, pair_hi)
                .is_some_and(|ex| *cur_zero || const_zeros.contains(&ex) || vz.contains(&ex))
        };

        if is_exec_masked_mask_writer(inst) {
            let rz = exec_in_zero(val_zero);
            apply_writes(cur_zero, cur_exec_val, val_zero, rz, rz);
            return;
        }
        let Fields::Sop { src, .. } = &inst.fields else {
            reset_exec(cur_zero, cur_exec_val);
            return;
        };
        let b32 = is_b32_sop(name);
        if b32 && wave64 {
            reset_exec(cur_zero, cur_exec_val);
            return;
        }
        let op_zero = |i: usize, vz: &HashSet<Value>| -> bool {
            if is_zero_op(src, i) {
                return true;
            }
            if let Some(&Operand::Scalar { code, dwords }) = src.get(i) {
                if code == crate::ir::EXEC && dwords == if b32 { 1 } else { 2 } {
                    return exec_in_zero(vz);
                }
                if !b32 && !wave64 && (code == crate::ir::EXEC + 1 || code == crate::ir::VCC + 1) {
                    return false;
                }
            }
            mask_src_value(inst, src, i, wave64, b32, mask_high, pair_hi)
                .is_some_and(|v| const_zeros.contains(&v) || vz.contains(&v))
        };

        let (exec_z, other_z) = match name {
            "s_mov_b32" | "s_mov_b64" | "s_wqm_b32" | "s_wqm_b64" => {
                let z = op_zero(0, val_zero);
                (z, z)
            }
            "s_and_b32" | "s_and_b64" => {
                let z = op_zero(0, val_zero) || op_zero(1, val_zero);
                (z, z)
            }
            "s_or_b32" | "s_or_b64" | "s_cselect_b32" | "s_cselect_b64" => {
                let z = op_zero(0, val_zero) && op_zero(1, val_zero);
                (z, z)
            }
            "s_xor_b32" | "s_xor_b64" => {
                let s0 = mask_src_value(inst, src, 0, wave64, b32, mask_high, pair_hi);
                let s1 = mask_src_value(inst, src, 1, wave64, b32, mask_high, pair_hi);
                let z = s0.zip(s1).is_some_and(|(a, b)| a == b)
                    || (op_zero(0, val_zero) && op_zero(1, val_zero))
                    || (is_all_ones_mask_op(src, 0, wave64) && is_all_ones_mask_op(src, 1, wave64));
                (z, z)
            }
            "s_andn2_b32" | "s_andn2_b64" => {
                let z = is_all_ones_mask_op(src, 1, wave64) || op_zero(0, val_zero);
                (z, z)
            }
            _ if super::exec::saveexec_op(name).is_some() => {
                let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                let old_z = exec_in_zero(val_zero);
                let s0_z = op_zero(0, val_zero);
                let new_z = match op {
                    super::exec::SaveExecOp::And => old_z || s0_z,
                    super::exec::SaveExecOp::Or | super::exec::SaveExecOp::Xor => old_z && s0_z,
                    super::exec::SaveExecOp::AndN1 => is_all_ones_mask_op(src, 0, wave64) || old_z,
                    super::exec::SaveExecOp::AndN2 => s0_z,
                    super::exec::SaveExecOp::Nor => is_all_ones_mask_op(src, 0, wave64),
                    super::exec::SaveExecOp::Xnor => old_z && is_all_ones_mask_op(src, 0, wave64),
                    _ => false,
                };
                (new_z, old_z)
            }
            "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" => {
                let z = is_all_ones_mask_op(src, 0, wave64) || exec_in_zero(val_zero);
                (z, z)
            }
            "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => {
                let z = op_zero(0, val_zero);
                (z, z)
            }
            _ => {
                reset_exec(cur_zero, cur_exec_val);
                return;
            }
        };
        apply_writes(cur_zero, cur_exec_val, val_zero, exec_z, other_z);
    };

    let init_block_state = |bi: usize,
                            entry_z: bool,
                            entry_vals: &HashSet<Value>,
                            edge_vals_zero: &HashMap<(usize, usize), HashSet<Value>>,
                            exit_vals_zero: &[Option<HashSet<Value>>],
                            exit_exec_vals: &[Option<Value>]|
     -> (bool, Option<Value>, HashSet<Value>) {
        let mut val_zero = entry_vals.clone();
        let block = &program.blocks[bi];
        for phi in &block.phis {
            if !low_mask_write_allowed(phi.reg, wave64) || !valid_mask_val(phi.value) {
                continue;
            }
            if is_exec_reg(phi.reg) && entry_z {
                val_zero.insert(phi.value);
                continue;
            }
            if phi.args.is_empty() || (ep && bi == 0) {
                continue;
            }
            let all_zero = if phi.args.len() == block.preds.len() {
                phi.args.iter().zip(&block.preds).all(|(&arg, &p)| {
                    !reachable.get(p).copied().unwrap_or(false)
                        || const_zeros.contains(&arg)
                        || edge_vals_zero
                            .get(&(p, bi))
                            .is_none_or(|s| s.contains(&arg))
                })
            } else {
                phi.args
                    .iter()
                    .all(|a| const_zeros.contains(a) || val_zero.contains(a))
            };
            if all_zero {
                val_zero.insert(phi.value);
            }
        }
        let cur_exec_val = if let Some(phi) = block.phis.iter().find(|p| p.reg == exec_lo) {
            Some(phi.value).filter(|&v| !wave64 || pair_hi.contains_key(&v))
        } else if bi == 0 {
            program
                .inputs
                .iter()
                .find(|(r, _)| *r == exec_lo)
                .map(|&(_, v)| v)
                .filter(|&v| !wave64 || pair_hi.contains_key(&v))
        } else {
            let mut iter = preds[bi]
                .iter()
                .copied()
                .filter(|&p| reachable[p] && exit_vals_zero[p].is_some())
                .map(|p| exit_exec_vals[p]);
            iter.next()
                .flatten()
                .filter(|&first| iter.all(|e| e == Some(first)))
        };
        let cur_zero = entry_z
            || cur_exec_val.is_some_and(|ev| const_zeros.contains(&ev) || val_zero.contains(&ev));
        if cur_zero && let Some(ev) = cur_exec_val {
            val_zero.insert(ev);
        }
        (cur_zero, cur_exec_val, val_zero)
    };

    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, u8)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((bi, next_child)) = stack.last_mut() {
        let b = *bi;
        let succ = match program.blocks[b].exit {
            crate::ir::Exit::Jump(s) if *next_child == 0 => {
                *next_child = 1;
                Some(s)
            }
            crate::ir::Exit::Branch { taken, not_taken } if *next_child < 2 => {
                let s = if *next_child == 0 { taken } else { not_taken };
                *next_child += 1;
                Some(s)
            }
            _ => None,
        };
        if let Some(s) = succ {
            if s < n && !visited[s] {
                visited[s] = true;
                stack.push((s, 0));
            }
        } else {
            postorder.push(b);
            stack.pop();
        }
    }
    let mut rpo_pos = vec![usize::MAX; n];
    for (idx, &bi) in postorder.iter().rev().enumerate() {
        rpo_pos[bi] = idx;
    }

    let mut entry_zero: Vec<Option<bool>> = vec![None; n];
    let mut entry_vals_zero: Vec<Option<HashSet<Value>>> = vec![None; n];
    let mut exit_vals_zero: Vec<Option<HashSet<Value>>> = vec![None; n];
    let mut exit_exec_vals: Vec<Option<Value>> = vec![None; n];
    let mut edge_zero: HashMap<(usize, usize), bool> = HashMap::new();
    let mut edge_vals_zero: HashMap<(usize, usize), HashSet<Value>> = HashMap::new();

    let run_block_exit = |bi: usize,
                          entry_z: bool,
                          entry_vals: &HashSet<Value>,
                          edge_vals_zero: &HashMap<(usize, usize), HashSet<Value>>,
                          exit_vals_zero: &[Option<HashSet<Value>>],
                          exit_exec_vals: &[Option<Value>]| {
        let (mut cur_zero, mut cur_exec_val, mut val_zero) = init_block_state(
            bi,
            entry_z,
            entry_vals,
            edge_vals_zero,
            exit_vals_zero,
            exit_exec_vals,
        );
        for inst in &program.blocks[bi].insts {
            step_inst_zero(inst, &mut cur_zero, &mut cur_exec_val, &mut val_zero);
        }
        (Some(cur_zero), cur_exec_val, val_zero)
    };

    let meet_val_sets = |dst: &mut Option<HashSet<Value>>, incoming: &HashSet<Value>| match dst {
        None => *dst = Some(incoming.clone()),
        Some(existing) => existing.retain(|v| incoming.contains(v)),
    };

    let mut in_worklist = vec![false; n];
    let mut worklist: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    in_worklist[0] = true;
    worklist.push(Reverse((rpo_pos[0], 0)));

    while let Some(Reverse((_, bi))) = worklist.pop() {
        in_worklist[bi] = false;
        if !reachable[bi] {
            continue;
        }
        let (new_entry, new_vals) = if bi == 0 {
            (false, HashSet::new())
        } else {
            let mut inc_z: Option<bool> = None;
            let mut inc_vals: Option<HashSet<Value>> = None;
            for &p in &preds[bi] {
                if !reachable[p] {
                    continue;
                }
                if let (Some(&ez), Some(evs)) =
                    (edge_zero.get(&(p, bi)), edge_vals_zero.get(&(p, bi)))
                {
                    inc_z = meet_zero(inc_z, Some(ez));
                    meet_val_sets(&mut inc_vals, evs);
                }
            }
            let (Some(new_entry), Some(new_vals)) = (inc_z, inc_vals) else {
                continue;
            };
            (new_entry, new_vals)
        };

        let (new_exit, new_eev, new_exit_vals) = run_block_exit(
            bi,
            new_entry,
            &new_vals,
            &edge_vals_zero,
            &exit_vals_zero,
            &exit_exec_vals,
        );
        let eev_changed = new_eev != exit_exec_vals[bi];
        entry_zero[bi] = Some(new_entry);
        entry_vals_zero[bi] = Some(new_vals);
        exit_vals_zero[bi] = Some(new_exit_vals);
        exit_exec_vals[bi] = new_eev;

        let ex_z = new_exit.expect("exit");
        let exit_vset = exit_vals_zero[bi].as_ref().expect("exit vals");
        let mut push_edge = |succ: usize, z: bool, vs: &HashSet<Value>| {
            if succ >= n || !reachable[succ] {
                return;
            }
            let edge_changed = edge_zero.get(&(bi, succ)).copied() != Some(z)
                || edge_vals_zero.get(&(bi, succ)) != Some(vs);
            if edge_changed {
                edge_zero.insert((bi, succ), z);
                edge_vals_zero.insert((bi, succ), vs.clone());
            }
            if (edge_changed || eev_changed) && !in_worklist[succ] {
                in_worklist[succ] = true;
                worklist.push(Reverse((rpo_pos[succ], succ)));
            }
        };
        match program.blocks[bi].exit {
            crate::ir::Exit::Jump(succ) => push_edge(succ, ex_z, exit_vset),
            crate::ir::Exit::Branch { taken, not_taken } => {
                if taken == not_taken {
                    push_edge(taken, ex_z, exit_vset);
                } else {
                    let branch_info = program.blocks[bi].insts.last().and_then(|last| {
                        scc_branch_zero_info(
                            program,
                            bi,
                            last,
                            exit_vset,
                            &scc_def,
                            dom_info,
                            const_zeros,
                            mask_high,
                            pair_hi,
                        )
                    });
                    if let Some((to_taken, force_exec, seeds)) = branch_info {
                        let mut zset = exit_vset.clone();
                        expand_zero_closure(&seeds, &mut zset);
                        let zstate = ex_z
                            || force_exec
                            || new_eev
                                .is_some_and(|ex| const_zeros.contains(&ex) || zset.contains(&ex));
                        let (zero_succ, other_succ) = if to_taken {
                            (taken, not_taken)
                        } else {
                            (not_taken, taken)
                        };
                        push_edge(zero_succ, zstate, &zset);
                        push_edge(other_succ, ex_z, exit_vset);
                    } else {
                        push_edge(taken, ex_z, exit_vset);
                        push_edge(not_taken, ex_z, exit_vset);
                    }
                }
            }
            _ => {}
        }
    }

    let mut sites = HashSet::new();
    let mut non_zero_sites = HashSet::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        let Some(entry_z) = entry_zero[bi] else {
            continue;
        };
        if !reachable[bi] {
            continue;
        }
        let empty = HashSet::new();
        let entry_vals = entry_vals_zero[bi].as_ref().unwrap_or(&empty);
        let (mut cur_zero, mut cur_exec_val, mut val_zero) = init_block_state(
            bi,
            entry_z,
            entry_vals,
            &edge_vals_zero,
            &exit_vals_zero,
            &exit_exec_vals,
        );
        for inst in &block.insts {
            let iname = inst.name();
            let guarded = if iname == "exp" {
                matches!(inst.fields, Fields::Exp { done: true, .. })
            } else {
                (iname.contains("_store") || iname.contains("_atomic"))
                    && !iname.starts_with("scratch_")
            };
            if guarded {
                if let Some(ev) = mask_exec_in(inst, wave64, pair_hi) {
                    if cur_zero || const_zeros.contains(&ev) || val_zero.contains(&ev) {
                        sites.insert((inst.machine.offset, ev));
                    } else {
                        non_zero_sites.insert((inst.machine.offset, ev));
                    }
                } else if let Some(ev) = inst.read(exec_lo) {
                    non_zero_sites.insert((inst.machine.offset, ev));
                }
            }
            step_inst_zero(inst, &mut cur_zero, &mut cur_exec_val, &mut val_zero);
        }
    }
    for site in non_zero_sites {
        sites.remove(&site);
    }
    sites
}
