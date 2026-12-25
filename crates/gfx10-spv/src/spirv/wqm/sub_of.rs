//! Subset (sub_of) and superset (SupEnv) mask-order analysis, SubDef
//! DAG construction, reverse-dependency indexing, and #[cfg(test)] DAG
//! helpers.

use super::masks::{
    is_all_ones_mask_op, is_b32_sop, is_modeled_mask_sop, low_mask_write_allowed, mask_exec_in,
    mask_src_value, push_low_writes, push_saveexec_writes, write_pairs,
};
use super::{
    DomInfo, SubDef, WqmMode, is_exec_masked_mask_writer, is_exec_reg, is_zero_op, wqm_mode,
};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

fn pruned_gfp_dom(
    program: &Program,
    ep: bool,
    seeds: &HashSet<Value>,
    dom_info: &DomInfo,
    dom_root: Value,
    mut step: impl FnMut(&Inst, &HashSet<Value>, &mut Vec<Value>),
) -> HashSet<Value> {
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
    let mut active_phis: HashSet<Value> = program
        .blocks
        .iter()
        .enumerate()
        .filter(|&(bi, _)| dom_info.def_dom_at(dom_root, bi, None))
        .flat_map(|(bi, b)| {
            b.phis
                .iter()
                .filter(move |p| !p.args.is_empty() || (ep && bi == 0 && ehas(p.reg, seeds)))
        })
        .map(|p| p.value)
        .collect();
    let mut propagate =
        |cur: &mut HashSet<Value>, active: &HashSet<Value>, cap: Option<&HashSet<Value>>| {
            let mut out = Vec::new();
            loop {
                let mut ch = false;
                for (bi, b) in program.blocks.iter().enumerate() {
                    for p in &b.phis {
                        let fire = active.contains(&p.value)
                            && cap.map_or_else(
                                || phi_all(bi, p, cur),
                                |c| {
                                    c.contains(&p.value)
                                        && (p.args.iter().any(|a| cur.contains(a))
                                            || (ep && bi == 0 && ehas(p.reg, cur)))
                                },
                            );
                        if fire {
                            ch |= cur.insert(p.value);
                        }
                    }
                    for inst in &b.insts {
                        out.clear();
                        step(inst, cur, &mut out);
                        for v in out.drain(..) {
                            if cap.is_none_or(|c| c.contains(&v)) {
                                ch |= cur.insert(v);
                            }
                        }
                    }
                }
                if !ch {
                    break;
                }
            }
        };
    let (mut set, mut reached) = (HashSet::new(), HashSet::new());
    loop {
        set.clear();
        set.extend(seeds.iter().chain(active_phis.iter()).copied());
        propagate(&mut set, &active_phis, None);
        reached.clear();
        reached.extend(seeds.iter().copied());
        propagate(&mut reached, &active_phis, Some(&set));
        let prev = active_phis.len();
        for (bi, b) in program.blocks.iter().enumerate() {
            for p in &b.phis {
                if active_phis.contains(&p.value)
                    && (!reached.contains(&p.value) || !phi_all(bi, p, &set))
                {
                    active_phis.remove(&p.value);
                }
            }
        }
        if active_phis.len() == prev {
            return set;
        }
    }
}

/// Computes all values `x` satisfying `x <= target` (`sub_of(x, target)`) via
/// dominance-guarded pruned greatest fixpoint so cross-iteration loop phis
/// cannot prove `phi <= target` unless `target` strictly dominates the phi block.
pub(super) fn compute_sub_of_target(
    program: &Program,
    ep: bool,
    whole_quads: bool,
    target: Value,
    const_zeros: &HashSet<Value>,
    mask_high: &HashSet<Value>,
    types: &HashMap<Value, super::alu_spec::Ty>,
    pair_hi: &HashMap<Value, Value>,
    dom_info: &DomInfo,
) -> HashSet<Value> {
    let wave64 = program.wave64;
    let mut seeds = const_zeros.clone();
    seeds.insert(target);
    let mut set = pruned_gfp_dom(
        program,
        ep,
        &seeds,
        dom_info,
        target,
        |inst, premise, out| {
            let name = inst.name();
            if is_exec_masked_mask_writer(inst) {
                if mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v)) {
                    for (r, w, _) in write_pairs(inst) {
                        if low_mask_write_allowed(r, wave64) {
                            out.push(w);
                        }
                    }
                }
                return;
            }
            let Fields::Sop { src, .. } = &inst.fields else {
                return;
            };
            if !is_modeled_mask_sop(name, wave64) {
                return;
            }
            let b32 = is_b32_sop(name);
            let src_val = |i: usize| mask_src_value(inst, src, i, wave64, b32, mask_high, pair_hi);
            let in_sub =
                |i: usize| is_zero_op(src, i) || src_val(i).is_some_and(|v| premise.contains(&v));
            let emit_all = |out: &mut Vec<Value>| {
                for (r, w, _) in write_pairs(inst) {
                    if low_mask_write_allowed(r, wave64) {
                        out.push(w);
                    }
                }
            };
            match name {
                "s_mov_b32" | "s_mov_b64" => {
                    if in_sub(0) {
                        emit_all(out);
                    }
                    if let Some(s) = src_val(0)
                        && write_pairs(inst).iter().any(|&(r, w, _)| {
                            low_mask_write_allowed(r, wave64) && premise.contains(&w)
                        })
                    {
                        out.push(s);
                    }
                }
                "s_and_b32" | "s_and_b64" => {
                    if in_sub(0) || in_sub(1) {
                        emit_all(out);
                    }
                }
                "s_andn2_b32" | "s_andn2_b64" => {
                    if in_sub(0) {
                        emit_all(out);
                    }
                }
                "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" | "s_cselect_b32"
                | "s_cselect_b64" => {
                    if in_sub(0) && in_sub(1) {
                        emit_all(out);
                    }
                }
                _ if super::exec::saveexec_op(name).is_some() => {
                    let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                    let exec_old = mask_exec_in(inst, wave64, pair_hi);
                    let old_in = exec_old.is_some_and(|v| premise.contains(&v));
                    let saved_in = write_pairs(inst).iter().any(|&(r, w, _)| {
                        !is_exec_reg(r) && low_mask_write_allowed(r, wave64) && premise.contains(&w)
                    });
                    if saved_in && let Some(eo) = exec_old {
                        out.push(eo);
                    }
                    let exec_new_in = match op {
                        super::exec::SaveExecOp::And => old_in || saved_in || in_sub(0),
                        super::exec::SaveExecOp::AndN1 => old_in || saved_in,
                        super::exec::SaveExecOp::AndN2 => in_sub(0),
                        super::exec::SaveExecOp::Or | super::exec::SaveExecOp::Xor => {
                            (old_in || saved_in) && in_sub(0)
                        }
                        super::exec::SaveExecOp::OrN2
                        | super::exec::SaveExecOp::Nand
                        | super::exec::SaveExecOp::Nor
                        | super::exec::SaveExecOp::Xnor
                        | super::exec::SaveExecOp::OrN1 => false,
                    };
                    for (r, w, _) in write_pairs(inst) {
                        if !low_mask_write_allowed(r, wave64) {
                            continue;
                        }
                        if is_exec_reg(r) {
                            if exec_new_in {
                                out.push(w);
                            }
                        } else if old_in {
                            out.push(w);
                        }
                    }
                }
                "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" => {
                    if mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v)) {
                        emit_all(out);
                    }
                }
                "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => {
                    if in_sub(0) {
                        emit_all(out);
                    }
                }
                "s_wqm_b32" | "s_wqm_b64"
                    if whole_quads
                        && (!b32 || !wave64)
                        && wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool =>
                {
                    if let Some(s) = src_val(0)
                        && write_pairs(inst).iter().any(|&(r, w, _)| {
                            low_mask_write_allowed(r, wave64) && premise.contains(&w)
                        })
                    {
                        out.push(s);
                    }
                }
                _ => {}
            }
        },
    );
    if wave64 {
        set.retain(|v| pair_hi.contains_key(v));
    }
    set
}

pub(super) fn build_negated_of(
    program: &Program,
    const_all_ones: &HashSet<Value>,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
) -> HashMap<Value, Value> {
    let wave64 = program.wave64;
    let mut neg_of = HashMap::new();
    let is_ones_op = |inst: &Inst, src: &[Operand], i: usize, b32: bool| -> bool {
        is_all_ones_mask_op(src, i, wave64)
            || mask_src_value(inst, src, i, wave64, b32, mask_high, pair_hi)
                .is_some_and(|v| const_all_ones.contains(&v))
    };
    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            if !is_modeled_mask_sop(name, wave64) {
                continue;
            }
            let Fields::Sop { src, .. } = &inst.fields else {
                continue;
            };
            let b32 = is_b32_sop(name);
            let src_val = |i: usize| mask_src_value(inst, src, i, wave64, b32, mask_high, pair_hi);
            // Scope negation tracking to `s_xor(x, -1)` / `s_xor(-1, x)` so `s_not` preserves
            // existing Slice 1 widening refusal semantics.
            let x = if matches!(name, "s_xor_b32" | "s_xor_b64") {
                if is_ones_op(inst, src, 1, b32) {
                    src_val(0)
                } else if is_ones_op(inst, src, 0, b32) {
                    src_val(1)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(x) = x {
                for (r, w, _) in write_pairs(inst) {
                    if low_mask_write_allowed(r, wave64)
                        && !mask_high.contains(&w)
                        && (!wave64 || pair_hi.contains_key(&w))
                    {
                        neg_of.insert(w, x);
                    }
                }
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &program.blocks {
            for inst in &block.insts {
                let name = inst.name();
                let b32 = is_b32_sop(name);
                if !matches!(name, "s_mov_b32" | "s_mov_b64") || (b32 && wave64) {
                    continue;
                }
                let Fields::Sop { src, .. } = &inst.fields else {
                    continue;
                };
                if let Some(sv) = mask_src_value(inst, src, 0, wave64, b32, mask_high, pair_hi)
                    && let Some(&x) = neg_of.get(&sv)
                {
                    for (r, w, _) in write_pairs(inst) {
                        if low_mask_write_allowed(r, wave64)
                            && !mask_high.contains(&w)
                            && (!wave64 || pair_hi.contains_key(&w))
                            && neg_of.insert(w, x) != Some(x)
                        {
                            changed = true;
                        }
                    }
                }
            }
        }
    }
    neg_of
}

pub(super) fn build_sub_defs(
    program: &Program,
    ep: bool,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
    negated_of: &HashMap<Value, Value>,
) -> HashMap<Value, SubDef> {
    let wave64 = program.wave64;
    let mut defs = HashMap::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for phi in &block.phis {
            if !low_mask_write_allowed(phi.reg, wave64)
                || mask_high.contains(&phi.value)
                || (wave64 && !pair_hi.contains_key(&phi.value))
            {
                continue;
            }
            let mut args = phi.args.clone();
            if ep && bi == 0 {
                let Some(ev) = program
                    .inputs
                    .iter()
                    .find(|(r, _)| *r == phi.reg)
                    .map(|&(_, v)| v)
                else {
                    continue;
                };
                args.push(ev);
            }
            if !args.is_empty() {
                defs.insert(phi.value, SubDef::Phi { block: bi, args });
            }
        }
        for inst in &block.insts {
            let name = inst.name();
            let mut put_all = |sub: SubDef| {
                for (r, w, _) in write_pairs(inst) {
                    if low_mask_write_allowed(r, wave64) && (!wave64 || pair_hi.contains_key(&w)) {
                        defs.insert(w, sub.clone());
                    }
                }
            };
            if is_exec_masked_mask_writer(inst) {
                if let Some(eo) = mask_exec_in(inst, wave64, pair_hi) {
                    put_all(SubDef::AnyParent {
                        a: Some(eo),
                        b: None,
                        disjoint: None,
                    });
                }
                continue;
            }
            let Fields::Sop { src, .. } = &inst.fields else {
                continue;
            };
            if !is_modeled_mask_sop(name, wave64) {
                continue;
            }
            let src_val = |i: usize| {
                mask_src_value(inst, src, i, wave64, is_b32_sop(name), mask_high, pair_hi)
            };
            match name {
                "s_mov_b32" | "s_mov_b64" => put_all(SubDef::AnyParent {
                    a: src_val(0),
                    b: None,
                    disjoint: None,
                }),
                "s_and_b32" | "s_and_b64" => {
                    let s0 = src_val(0);
                    let s1 = src_val(1);
                    let disjoint = s1
                        .and_then(|v| negated_of.get(&v).copied())
                        .or_else(|| s0.and_then(|v| negated_of.get(&v).copied()));
                    put_all(SubDef::AnyParent {
                        a: s0,
                        b: s1,
                        disjoint,
                    });
                }
                "s_andn2_b32" | "s_andn2_b64" => {
                    let s1 = src_val(1);
                    if let Some(x) = s1.and_then(|v| negated_of.get(&v).copied()) {
                        put_all(SubDef::AnyParent {
                            a: src_val(0),
                            b: Some(x),
                            disjoint: s1,
                        });
                    } else {
                        put_all(SubDef::AnyParent {
                            a: src_val(0),
                            b: None,
                            disjoint: s1,
                        });
                    }
                }
                "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" | "s_cselect_b32"
                | "s_cselect_b64" => match (src_val(0), src_val(1)) {
                    (Some(a), Some(b)) => put_all(SubDef::AllParents(vec![a, b])),
                    (Some(a), None) if is_zero_op(src, 1) => put_all(SubDef::AnyParent {
                        a: Some(a),
                        b: None,
                        disjoint: None,
                    }),
                    (None, Some(b)) if is_zero_op(src, 0) => put_all(SubDef::AnyParent {
                        a: Some(b),
                        b: None,
                        disjoint: None,
                    }),
                    _ => {}
                },
                _ if super::exec::saveexec_op(name).is_some() => {
                    let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                    let eo = mask_exec_in(inst, wave64, pair_hi);
                    let s0 = src_val(0);
                    for (r, w, _) in write_pairs(inst) {
                        if !low_mask_write_allowed(r, wave64)
                            || (wave64 && !pair_hi.contains_key(&w))
                        {
                            continue;
                        }
                        if is_exec_reg(r) {
                            match op {
                                super::exec::SaveExecOp::And => {
                                    defs.insert(
                                        w,
                                        SubDef::AnyParent {
                                            a: eo,
                                            b: s0,
                                            disjoint: s0.and_then(|v| negated_of.get(&v).copied()),
                                        },
                                    );
                                }
                                super::exec::SaveExecOp::AndN1 => {
                                    let neg_x = s0.and_then(|v| negated_of.get(&v).copied());
                                    defs.insert(
                                        w,
                                        SubDef::AnyParent {
                                            a: eo,
                                            b: neg_x,
                                            disjoint: s0,
                                        },
                                    );
                                }
                                super::exec::SaveExecOp::AndN2 => {
                                    defs.insert(
                                        w,
                                        SubDef::AnyParent {
                                            a: s0,
                                            b: None,
                                            disjoint: eo,
                                        },
                                    );
                                }
                                super::exec::SaveExecOp::Or | super::exec::SaveExecOp::Xor => {
                                    match (eo, s0) {
                                        (Some(a), Some(b)) => {
                                            defs.insert(w, SubDef::AllParents(vec![a, b]));
                                        }
                                        (Some(a), None) if is_zero_op(src, 0) => {
                                            defs.insert(
                                                w,
                                                SubDef::AnyParent {
                                                    a: Some(a),
                                                    b: None,
                                                    disjoint: None,
                                                },
                                            );
                                        }
                                        _ => {}
                                    }
                                }
                                _ => {}
                            }
                        } else {
                            defs.insert(
                                w,
                                SubDef::AnyParent {
                                    a: eo,
                                    b: None,
                                    disjoint: None,
                                },
                            );
                        }
                    }
                }
                "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" => {
                    let s0 = src_val(0);
                    put_all(SubDef::AnyParent {
                        a: mask_exec_in(inst, wave64, pair_hi),
                        b: s0.and_then(|v| negated_of.get(&v).copied()),
                        disjoint: s0,
                    });
                }
                "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => put_all(SubDef::AnyParent {
                    a: src_val(0),
                    b: None,
                    disjoint: mask_exec_in(inst, wave64, pair_hi),
                }),
                _ => {}
            }
        }
    }
    defs
}

pub(super) struct SupEnv<'a> {
    program: &'a Program,
    ep: bool,
    types: &'a HashMap<Value, super::alu_spec::Ty>,
    const_zeros: &'a HashSet<Value>,
    const_all_ones: &'a HashSet<Value>,
    mask_high: &'a HashSet<Value>,
    pair_hi: &'a HashMap<Value, Value>,
    negated_of: &'a HashMap<Value, Value>,
    sub_defs: &'a HashMap<Value, SubDef>,
    dom_info: &'a DomInfo,
    phi_by_val: HashMap<Value, (usize, usize)>,
}

impl<'a> SupEnv<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        program: &'a Program,
        ep: bool,
        types: &'a HashMap<Value, super::alu_spec::Ty>,
        const_zeros: &'a HashSet<Value>,
        const_all_ones: &'a HashSet<Value>,
        mask_high: &'a HashSet<Value>,
        pair_hi: &'a HashMap<Value, Value>,
        negated_of: &'a HashMap<Value, Value>,
        sub_defs: &'a HashMap<Value, SubDef>,
        dom_info: &'a DomInfo,
    ) -> Self {
        let wave64 = program.wave64;
        let mut phi_by_val = HashMap::new();
        for (bi, block) in program.blocks.iter().enumerate() {
            for (pi, phi) in block.phis.iter().enumerate() {
                if low_mask_write_allowed(phi.reg, wave64)
                    && !mask_high.contains(&phi.value)
                    && (!wave64 || pair_hi.contains_key(&phi.value))
                    && (!phi.args.is_empty() || (ep && bi == 0))
                {
                    phi_by_val.insert(phi.value, (bi, pi));
                }
            }
        }
        Self {
            program,
            ep,
            types,
            const_zeros,
            const_all_ones,
            mask_high,
            pair_hi,
            negated_of,
            sub_defs,
            dom_info,
            phi_by_val,
        }
    }

    fn upward_supersets(&self, l: Value) -> (HashSet<Value>, HashSet<Value>) {
        let wave64 = self.program.wave64;
        let mut phase1 = HashSet::new();
        let mut disjoint = HashSet::new();
        if wave64 && !self.pair_hi.contains_key(&l) {
            return (phase1, disjoint);
        }
        let mut queue = vec![l];
        phase1.insert(l);
        while let Some(u) = queue.pop() {
            let Some(SubDef::AnyParent { a, b, disjoint: d }) = self.sub_defs.get(&u) else {
                continue;
            };
            if let Some(d) = *d {
                disjoint.insert(d);
            }
            for v in [*a, *b].into_iter().flatten() {
                if (!wave64 || self.pair_hi.contains_key(&v)) && phase1.insert(v) {
                    queue.push(v);
                }
            }
        }
        (phase1, disjoint)
    }

    fn sup_with_pairs(
        &self,
        u: Value,
        pairs: &HashSet<(Value, Value)>,
        upward_cache: &mut HashMap<Value, (HashSet<Value>, HashSet<Value>)>,
    ) -> HashSet<Value> {
        let wave64 = self.program.wave64;
        if wave64 && !self.pair_hi.contains_key(&u) {
            return HashSet::new();
        }
        let (phase1, disjoint) = upward_cache
            .entry(u)
            .or_insert_with(|| self.upward_supersets(u));
        let mut seeds: HashSet<Value> = phase1
            .iter()
            .copied()
            .chain(self.const_all_ones.iter().copied())
            .filter(|v| !wave64 || self.pair_hi.contains_key(v))
            .collect();
        for &(p_l, p_x) in pairs {
            if phase1.contains(&p_l) && (!wave64 || self.pair_hi.contains_key(&p_x)) {
                seeds.insert(p_x);
            }
        }
        let mut set = pruned_gfp_dom(
            self.program,
            self.ep,
            &seeds,
            self.dom_info,
            u,
            |inst, premise, out| {
                let Fields::Sop { src, .. } = &inst.fields else {
                    return;
                };
                let name = inst.name();
                if !is_modeled_mask_sop(name, wave64) {
                    return;
                }
                let b32 = is_b32_sop(name);
                let src_val = |i: usize| {
                    mask_src_value(inst, src, i, wave64, b32, self.mask_high, self.pair_hi)
                };
                let is_z = |i: usize| {
                    is_zero_op(src, i) || src_val(i).is_some_and(|v| self.const_zeros.contains(&v))
                };
                let in_sup = |i: usize| {
                    is_all_ones_mask_op(src, i, wave64)
                        || src_val(i).is_some_and(|v| premise.contains(&v))
                };
                let neg_disjoint = |i: usize| {
                    src_val(i)
                        .and_then(|v| self.negated_of.get(&v))
                        .is_some_and(|b| self.const_zeros.contains(b) || disjoint.contains(b))
                };
                let neg_in_sup = |i: usize| {
                    src_val(i)
                        .and_then(|v| self.negated_of.get(&v))
                        .is_some_and(|x| premise.contains(x))
                };
                let phi = if wave64 { Some(self.pair_hi) } else { None };
                match name {
                    "s_mov_b32" | "s_mov_b64" if in_sup(0) => {
                        push_low_writes(inst, wave64, phi, out)
                    }
                    "s_wqm_b32" | "s_wqm_b64"
                        if wqm_mode(inst, self.program, self.types, self.mask_high)
                            == WqmMode::LaneBool
                            && in_sup(0) =>
                    {
                        push_low_writes(inst, wave64, phi, out);
                    }
                    "s_or_b32" | "s_or_b64" if in_sup(0) || in_sup(1) => {
                        push_low_writes(inst, wave64, phi, out);
                    }
                    "s_orn2_b32" | "s_orn2_b64" if in_sup(0) || is_z(1) || neg_in_sup(1) => {
                        push_low_writes(inst, wave64, phi, out);
                    }
                    "s_and_b32" | "s_and_b64"
                        if (in_sup(0) && (in_sup(1) || neg_disjoint(1)))
                            || (in_sup(1) && neg_disjoint(0)) =>
                    {
                        push_low_writes(inst, wave64, phi, out);
                    }
                    "s_cselect_b32" | "s_cselect_b64" if in_sup(0) && in_sup(1) => {
                        push_low_writes(inst, wave64, phi, out);
                    }
                    "s_andn2_b32" | "s_andn2_b64"
                        if in_sup(0)
                            && (is_z(1)
                                || neg_in_sup(1)
                                || src_val(1).is_some_and(|b| disjoint.contains(&b))) =>
                    {
                        push_low_writes(inst, wave64, phi, out);
                    }
                    "s_xor_b32" | "s_xor_b64"
                        if (in_sup(0) && is_z(1)) || (in_sup(1) && is_z(0)) =>
                    {
                        push_low_writes(inst, wave64, phi, out);
                    }
                    _ if super::exec::saveexec_op(name).is_some() => {
                        let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                        let exec_in = mask_exec_in(inst, wave64, self.pair_hi);
                        let oe = exec_in.is_some_and(|v| premise.contains(&v));
                        let ez = exec_in.is_some_and(|v| self.const_zeros.contains(&v));
                        let exec_new_sup = match op {
                            super::exec::SaveExecOp::And => oe && (in_sup(0) || neg_disjoint(0)),
                            super::exec::SaveExecOp::Or => oe || in_sup(0),
                            super::exec::SaveExecOp::Xor => (oe && is_z(0)) || (ez && in_sup(0)),
                            super::exec::SaveExecOp::AndN1 => oe && (is_z(0) || neg_in_sup(0)),
                            super::exec::SaveExecOp::AndN2 => in_sup(0) && ez,
                            super::exec::SaveExecOp::OrN2 => in_sup(0) || ez,
                            super::exec::SaveExecOp::OrN1 => oe || is_z(0) || neg_in_sup(0),
                            super::exec::SaveExecOp::Nand
                            | super::exec::SaveExecOp::Nor
                            | super::exec::SaveExecOp::Xnor => false,
                        };
                        push_saveexec_writes(inst, wave64, phi, exec_new_sup, oe, out);
                    }
                    _ => {}
                }
            },
        );
        if wave64 {
            set.retain(|v| self.pair_hi.contains_key(v));
        }
        set
    }

    fn phi_pair_check(
        &self,
        bi: usize,
        pi_l: usize,
        pi_x: usize,
        require_all: bool,
        pairs: &HashSet<(Value, Value)>,
        sup_memo: &mut HashMap<Value, HashSet<Value>>,
        upward_cache: &mut HashMap<Value, (HashSet<Value>, HashSet<Value>)>,
    ) -> bool {
        let b = &self.program.blocks[bi];
        let (p_l, p_x) = (&b.phis[pi_l], &b.phis[pi_x]);
        let mut check_edge = |al: Value, ax: Value| {
            sup_memo
                .entry(al)
                .or_insert_with(|| self.sup_with_pairs(al, pairs, upward_cache))
                .contains(&ax)
        };
        let entry_pair = (self.ep && bi == 0)
            .then(|| {
                let el = self
                    .program
                    .inputs
                    .iter()
                    .find(|(r, _)| *r == p_l.reg)
                    .map(|&(_, v)| v)?;
                let ex = self
                    .program
                    .inputs
                    .iter()
                    .find(|(r, _)| *r == p_x.reg)
                    .map(|&(_, v)| v)?;
                Some((el, ex))
            })
            .flatten();
        if require_all {
            p_l.args
                .iter()
                .zip(&p_x.args)
                .all(|(&al, &ax)| check_edge(al, ax))
                && (!(self.ep && bi == 0) || entry_pair.is_some_and(|(el, ex)| check_edge(el, ex)))
        } else {
            p_l.args
                .iter()
                .zip(&p_x.args)
                .any(|(&al, &ax)| check_edge(al, ax))
                || entry_pair.is_some_and(|(el, ex)| check_edge(el, ex))
        }
    }

    pub(super) fn compute_sup_of_target(&self, l: Value) -> HashSet<Value> {
        let wave64 = self.program.wave64;
        if wave64 && !self.pair_hi.contains_key(&l) {
            return HashSet::new();
        }
        let mut upward_cache: HashMap<Value, (HashSet<Value>, HashSet<Value>)> = HashMap::new();
        let (phase1_l, _) = self.upward_supersets(l);
        let mut cand_pl: Vec<(usize, usize)> = Vec::new();
        let mut seen_pl: HashSet<Value> = HashSet::new();
        let mut phi_work: Vec<Value> = phase1_l
            .iter()
            .copied()
            .filter(|v| self.phi_by_val.contains_key(v))
            .collect();
        while let Some(pv) = phi_work.pop() {
            if !seen_pl.insert(pv) {
                continue;
            }
            let Some(&(bi, pi)) = self.phi_by_val.get(&pv) else {
                continue;
            };
            cand_pl.push((bi, pi));
            let phi = &self.program.blocks[bi].phis[pi];
            let extra = (self.ep && bi == 0)
                .then(|| {
                    self.program
                        .inputs
                        .iter()
                        .find(|(r, _)| *r == phi.reg)
                        .map(|&(_, v)| v)
                })
                .flatten();
            for arg in phi.args.iter().copied().chain(extra) {
                let (up, _) = upward_cache
                    .entry(arg)
                    .or_insert_with(|| self.upward_supersets(arg));
                for &v in up.iter() {
                    if self.phi_by_val.contains_key(&v) && !seen_pl.contains(&v) {
                        phi_work.push(v);
                    }
                }
            }
        }
        upward_cache.insert(l, self.upward_supersets(l));
        if cand_pl.is_empty() {
            return self.sup_with_pairs(l, &HashSet::new(), &mut upward_cache);
        }

        let mut pair_records = Vec::new();
        for (bi, pi_l) in cand_pl {
            let block = &self.program.blocks[bi];
            let p_l = &block.phis[pi_l];
            for (pi_x, p_x) in block.phis.iter().enumerate() {
                if p_x.value != p_l.value
                    && p_x.args.len() == p_l.args.len()
                    && self.phi_by_val.contains_key(&p_x.value)
                    && (!(self.ep && bi == 0)
                        || (self.program.inputs.iter().any(|(r, v)| {
                            *r == p_l.reg && (!wave64 || self.pair_hi.contains_key(v))
                        }) && self.program.inputs.iter().any(|(r, v)| {
                            *r == p_x.reg && (!wave64 || self.pair_hi.contains_key(v))
                        })))
                {
                    pair_records.push((bi, pi_l, pi_x));
                }
            }
        }
        if pair_records.is_empty() {
            return self.sup_with_pairs(l, &HashSet::new(), &mut upward_cache);
        }

        let pair_key = |(bi, pi_l, pi_x): (usize, usize, usize)| {
            let b = &self.program.blocks[bi];
            (b.phis[pi_l].value, b.phis[pi_x].value)
        };
        let mut active_pairs: HashSet<(Value, Value)> =
            pair_records.iter().map(|&r| pair_key(r)).collect();
        loop {
            let mut grounded: HashSet<(Value, Value)> = HashSet::new();
            let mut sup_memo: HashMap<Value, HashSet<Value>> = HashMap::new();
            loop {
                let mut added_pls: Vec<Value> = Vec::new();
                for &rec in &pair_records {
                    let key = pair_key(rec);
                    if active_pairs.contains(&key)
                        && !grounded.contains(&key)
                        && self.phi_pair_check(
                            rec.0,
                            rec.1,
                            rec.2,
                            false,
                            &grounded,
                            &mut sup_memo,
                            &mut upward_cache,
                        )
                    {
                        grounded.insert(key);
                        added_pls.push(key.0);
                    }
                }
                if added_pls.is_empty() {
                    break;
                }
                sup_memo.retain(|al, _| {
                    upward_cache
                        .get(al)
                        .is_some_and(|(up, _)| !added_pls.iter().any(|pl| up.contains(pl)))
                });
            }
            let next_active: HashSet<(Value, Value)> = pair_records
                .iter()
                .filter_map(|&rec| {
                    let key = pair_key(rec);
                    (grounded.contains(&key)
                        && self.phi_pair_check(
                            rec.0,
                            rec.1,
                            rec.2,
                            true,
                            &grounded,
                            &mut sup_memo,
                            &mut upward_cache,
                        ))
                    .then_some(key)
                })
                .collect();
            if next_active == active_pairs || next_active.is_empty() {
                return self.sup_with_pairs(l, &next_active, &mut upward_cache);
            }
            active_pairs = next_active;
        }
    }
}

#[cfg(test)]
fn dag_sub_of_with(
    sub_defs: &HashMap<Value, SubDef>,
    const_zeros: &HashSet<Value>,
    dom_info: &DomInfo,
    v: Value,
    target: Value,
    memo: &mut HashMap<Value, bool>,
) -> bool {
    if v == target || const_zeros.contains(&v) {
        return true;
    }
    if let Some(&res) = memo.get(&v) {
        return res;
    }
    // Cycle guard: mark `false` while visiting so cyclic phis never self-justify.
    memo.insert(v, false);
    let res = match sub_defs.get(&v) {
        Some(SubDef::AnyParent { a, b, .. }) => {
            a.is_some_and(|lhs| dag_sub_of_with(sub_defs, const_zeros, dom_info, lhs, target, memo))
                || b.is_some_and(|rhs| {
                    dag_sub_of_with(sub_defs, const_zeros, dom_info, rhs, target, memo)
                })
        }
        Some(SubDef::AllParents(args)) => {
            !args.is_empty()
                && args
                    .iter()
                    .all(|&a| dag_sub_of_with(sub_defs, const_zeros, dom_info, a, target, memo))
        }
        Some(SubDef::Phi { block, args }) => {
            !args.is_empty()
                && dom_info.def_dom_at(target, *block, None)
                && args
                    .iter()
                    .all(|&a| dag_sub_of_with(sub_defs, const_zeros, dom_info, a, target, memo))
        }
        None => false,
    };
    memo.insert(v, res);
    res
}

#[cfg(test)]
pub(in crate::spirv) fn test_dom_info(program: &Program) -> DomInfo {
    DomInfo::compute(program)
}

#[cfg(test)]
pub(in crate::spirv) fn test_build_rev_sub_defs(
    sub_defs: &HashMap<Value, SubDef>,
) -> HashMap<Value, Vec<Value>> {
    build_rev_sub_defs(sub_defs)
}

#[cfg(test)]
pub(in crate::spirv) fn test_compute_dag_sub_of_target(
    target: Value,
    wave64: bool,
    pair_hi: &HashMap<Value, Value>,
    const_zeros: &HashSet<Value>,
    dom_info: &DomInfo,
    sub_defs: &HashMap<Value, SubDef>,
    rev_sub_defs: &HashMap<Value, Vec<Value>>,
) -> HashSet<Value> {
    compute_dag_sub_of_target(
        target,
        wave64,
        pair_hi,
        const_zeros,
        dom_info,
        sub_defs,
        rev_sub_defs,
    )
}

#[cfg(test)]
pub(in crate::spirv) fn test_dag_sub_of_with(
    sub_defs: &HashMap<Value, SubDef>,
    const_zeros: &HashSet<Value>,
    dom_info: &DomInfo,
    v: Value,
    target: Value,
) -> bool {
    let mut memo = HashMap::new();
    dag_sub_of_with(sub_defs, const_zeros, dom_info, v, target, &mut memo)
}

pub(super) fn build_rev_sub_defs(sub_defs: &HashMap<Value, SubDef>) -> HashMap<Value, Vec<Value>> {
    let mut rev_sub_defs: HashMap<Value, Vec<Value>> = HashMap::new();
    for (&v, def) in sub_defs {
        match def {
            SubDef::AnyParent { a, b, .. } => {
                if let Some(p) = *a {
                    rev_sub_defs.entry(p).or_default().push(v);
                }
                if let Some(p) = *b {
                    rev_sub_defs.entry(p).or_default().push(v);
                }
            }
            SubDef::AllParents(args) | SubDef::Phi { args, .. } => {
                for &p in args {
                    rev_sub_defs.entry(p).or_default().push(v);
                }
            }
        }
    }
    rev_sub_defs
}

/// Computes `{v | v <= target}` as the least fixpoint over reverse `sub_defs`
/// adjacency, seeded with `target` and `const_zeros`.
///
/// Preserves `dag_sub_of_with` rules (`AnyParent`, non-empty `AllParents`,
/// non-empty `Phi` gated by `dom_info.def_dom_at(target, block, None)`, and
/// Wave64 `pair_hi` filtering on the returned set) without DFS cycle-guard
/// poisoning.
pub(super) fn compute_dag_sub_of_target(
    target: Value,
    wave64: bool,
    pair_hi: &HashMap<Value, Value>,
    const_zeros: &HashSet<Value>,
    dom_info: &DomInfo,
    sub_defs: &HashMap<Value, SubDef>,
    rev_sub_defs: &HashMap<Value, Vec<Value>>,
) -> HashSet<Value> {
    if wave64 && !pair_hi.contains_key(&target) {
        return HashSet::new();
    }
    let mut known: HashSet<Value> = HashSet::with_capacity(const_zeros.len() + 1);
    let mut work: Vec<Value> = Vec::with_capacity(const_zeros.len() + 1);
    let push = |v: Value, known: &mut HashSet<Value>, work: &mut Vec<Value>| {
        if known.insert(v) {
            work.push(v);
        }
    };
    push(target, &mut known, &mut work);
    for &z in const_zeros {
        push(z, &mut known, &mut work);
    }
    let mut remaining: HashMap<Value, usize> = HashMap::new();
    while let Some(u) = work.pop() {
        let Some(users) = rev_sub_defs.get(&u) else {
            continue;
        };
        for &cand in users {
            if known.contains(&cand) {
                continue;
            }
            let ready = match sub_defs.get(&cand) {
                Some(SubDef::AnyParent { .. }) => true,
                Some(SubDef::AllParents(args)) => {
                    if args.is_empty() {
                        false
                    } else {
                        let rem = remaining.entry(cand).or_insert(args.len());
                        *rem -= 1;
                        *rem == 0
                    }
                }
                Some(SubDef::Phi { block, args }) => {
                    if args.is_empty() || !dom_info.def_dom_at(target, *block, None) {
                        false
                    } else {
                        let rem = remaining.entry(cand).or_insert(args.len());
                        *rem -= 1;
                        *rem == 0
                    }
                }
                None => false,
            };
            if ready {
                known.insert(cand);
                work.push(cand);
            }
        }
    }
    if wave64 {
        known.retain(|v| pair_hi.contains_key(v));
    }
    known
}
