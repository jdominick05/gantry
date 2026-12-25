//! Whole-quad mode mask-origin (WqmOrigin) fixpoint analysis.

use super::masks::{
    is_all_ones_mask_op, is_b32_sop, is_modeled_mask_sop, low_mask_write_allowed, mask_exec_in,
    mask_src_value, write_pairs,
};
use super::sub_of::{SupEnv, compute_dag_sub_of_target};
use super::{
    DomInfo, ExactChain, MAX_WQM_CHAIN, SubDef, WqmMode, WqmOrigin, is_exec_masked_mask_writer,
    is_exec_reg, is_zero_op, wqm_mode,
};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq)]
enum OriginState {
    Top,
    ConstZero,
    Exact,
    UntouchedWqm(Value),
    NarrowedWqm(Value),
    /// Bounded dominating re-widened chain `[m_0, ..., m_{k-1}]` (`k >= 2`).
    RewidenedChain(ExactChain),
    /// Monotone narrowing of `RewidenedChain(c)`.
    NarrowedChain(ExactChain),
    /// `s_wqm(V)` exceeding `MAX_WQM_CHAIN` or widened from a `RestoreOnly*`
    /// state. Maps to `WqmOrigin::Unknown` for direct side effects while
    /// preserving exact-restore via `X & Exact(L <= V)`.
    RestoreOnlyRewidened(Value),
    /// Monotone narrowing or unrelated-exact intersection of a widened mask
    /// (`wqm(C2) & C1` with `C1 !<= C2`). Maps to `WqmOrigin::Unknown` for
    /// direct side effects; recovers `Exact` only via `X & Exact(L <= V)`.
    RestoreOnlyNarrowed(Value),
    Unknown,
}

fn meet_state(a: OriginState, b: OriginState) -> OriginState {
    match (a, b) {
        (OriginState::Unknown, _) | (_, OriginState::Unknown) => OriginState::Unknown,
        (OriginState::Top, x) | (x, OriginState::Top) => x,
        (OriginState::ConstZero, OriginState::ConstZero) => OriginState::ConstZero,
        (OriginState::ConstZero, OriginState::Exact)
        | (OriginState::Exact, OriginState::ConstZero)
        | (OriginState::Exact, OriginState::Exact) => OriginState::Exact,
        (OriginState::ConstZero, OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e))
        | (OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e), OriginState::ConstZero) => {
            OriginState::NarrowedWqm(e)
        }
        (
            OriginState::ConstZero,
            OriginState::RewidenedChain(c) | OriginState::NarrowedChain(c),
        )
        | (
            OriginState::RewidenedChain(c) | OriginState::NarrowedChain(c),
            OriginState::ConstZero,
        ) => OriginState::NarrowedChain(c),
        (
            OriginState::ConstZero,
            OriginState::RestoreOnlyRewidened(v) | OriginState::RestoreOnlyNarrowed(v),
        )
        | (
            OriginState::RestoreOnlyRewidened(v) | OriginState::RestoreOnlyNarrowed(v),
            OriginState::ConstZero,
        ) => OriginState::RestoreOnlyNarrowed(v),
        (OriginState::UntouchedWqm(e1), OriginState::UntouchedWqm(e2)) if e1 == e2 => {
            OriginState::UntouchedWqm(e1)
        }
        (
            OriginState::UntouchedWqm(e1) | OriginState::NarrowedWqm(e1),
            OriginState::UntouchedWqm(e2) | OriginState::NarrowedWqm(e2),
        ) if e1 == e2 => OriginState::NarrowedWqm(e1),
        (OriginState::RewidenedChain(c1), OriginState::RewidenedChain(c2)) if c1 == c2 => {
            OriginState::RewidenedChain(c1)
        }
        (
            OriginState::RewidenedChain(c1) | OriginState::NarrowedChain(c1),
            OriginState::RewidenedChain(c2) | OriginState::NarrowedChain(c2),
        ) if c1 == c2 => OriginState::NarrowedChain(c1),
        (OriginState::RestoreOnlyRewidened(v1), OriginState::RestoreOnlyRewidened(v2))
            if v1 == v2 =>
        {
            OriginState::RestoreOnlyRewidened(v1)
        }
        (
            OriginState::RestoreOnlyRewidened(v1) | OriginState::RestoreOnlyNarrowed(v1),
            OriginState::RestoreOnlyRewidened(v2) | OriginState::RestoreOnlyNarrowed(v2),
        ) if v1 == v2 => OriginState::RestoreOnlyNarrowed(v1),
        _ => OriginState::Unknown,
    }
}

struct OriginQueryCaches<'a> {
    wave64: bool,
    pair_hi: &'a HashMap<Value, Value>,
    const_zeros: &'a HashSet<Value>,
    dom_info: &'a DomInfo,
    sub_cache: &'a HashMap<Value, HashSet<Value>>,
    dag_sub_cache: HashMap<Value, HashSet<Value>>,
    sub_defs: &'a HashMap<Value, SubDef>,
    rev_sub_defs: &'a HashMap<Value, Vec<Value>>,
    sup_env: &'a SupEnv<'a>,
    sup_cache: HashMap<Value, HashSet<Value>>,
}

impl OriginQueryCaches<'_> {
    fn sub_of(&mut self, x: Value, target: Value) -> bool {
        if self.wave64 && (!self.pair_hi.contains_key(&x) || !self.pair_hi.contains_key(&target)) {
            return false;
        }
        if x == target || self.const_zeros.contains(&x) {
            return true;
        }
        if let Some(set) = self.sub_cache.get(&target) {
            return set.contains(&x);
        }
        self.dag_sub_cache
            .entry(target)
            .or_insert_with(|| {
                compute_dag_sub_of_target(
                    target,
                    self.wave64,
                    self.pair_hi,
                    self.const_zeros,
                    self.dom_info,
                    self.sub_defs,
                    self.rev_sub_defs,
                )
            })
            .contains(&x)
    }

    fn sup_of(&mut self, l: Value, x: Value) -> bool {
        self.sup_cache
            .entry(l)
            .or_insert_with(|| self.sup_env.compute_sup_of_target(l))
            .contains(&x)
    }

    fn is_sub(&mut self, x: Value, y: Value) -> bool {
        self.sub_of(x, y) || self.sup_of(x, y)
    }
}

enum MaskItem<'a> {
    Phi {
        bi: usize,
        phi: &'a crate::ir::Phi,
    },
    ExecMasked {
        inst: &'a Inst,
        writes: Vec<(Reg, Value)>,
    },
    Sop {
        bi: usize,
        ii: usize,
        inst: &'a Inst,
        src: &'a [Operand],
        name: &'a str,
        writes: Vec<(Reg, Value)>,
    },
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_wqm_origins(
    program: &Program,
    ep: bool,
    types: &HashMap<Value, super::alu_spec::Ty>,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
    const_zeros: &HashSet<Value>,
    const_all_ones: &HashSet<Value>,
    quad_uniform: &HashSet<Value>,
    negated_of: &HashMap<Value, Value>,
    sub_cache: &HashMap<Value, HashSet<Value>>,
    sub_defs: &HashMap<Value, SubDef>,
    rev_sub_defs: &HashMap<Value, Vec<Value>>,
    sup_env: &SupEnv<'_>,
    dom_info: &DomInfo,
) -> (
    HashMap<Value, WqmOrigin>,
    HashMap<Value, Value>,
    HashMap<Value, HashSet<Value>>,
) {
    let wave64 = program.wave64;
    let chain_subsumes =
        |inner: &ExactChain, outer: &ExactChain, caches: &mut OriginQueryCaches<'_>| {
            outer.values().iter().all(|&m_out| {
                inner
                    .values()
                    .iter()
                    .any(|&m_in| caches.is_sub(m_in, m_out))
            })
        };

    let mut caches = OriginQueryCaches {
        wave64,
        pair_hi,
        const_zeros,
        dom_info,
        sub_cache,
        dag_sub_cache: HashMap::new(),
        sub_defs,
        rev_sub_defs,
        sup_env,
        sup_cache: HashMap::new(),
    };

    let mut mask_items: Vec<MaskItem<'_>> = Vec::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for phi in &block.phis {
            if low_mask_write_allowed(phi.reg, wave64)
                && !mask_high.contains(&phi.value)
                && (!phi.args.is_empty() || (ep && bi == 0))
            {
                mask_items.push(MaskItem::Phi { bi, phi });
            }
        }
        for (ii, inst) in block.insts.iter().enumerate() {
            if is_exec_masked_mask_writer(inst) {
                let writes = write_pairs(inst)
                    .into_iter()
                    .filter(|&(r, _, _)| low_mask_write_allowed(r, wave64))
                    .map(|(r, w, _)| (r, w))
                    .collect();
                mask_items.push(MaskItem::ExecMasked { inst, writes });
            } else if let Fields::Sop { src, .. } = &inst.fields
                && is_modeled_mask_sop(inst.name(), wave64)
            {
                let writes = write_pairs(inst)
                    .into_iter()
                    .filter(|&(r, _, _)| low_mask_write_allowed(r, wave64))
                    .map(|(r, w, _)| (r, w))
                    .collect();
                mask_items.push(MaskItem::Sop {
                    bi,
                    ii,
                    inst,
                    src,
                    name: inst.name(),
                    writes,
                });
            }
        }
    }

    let absorb_and_fn = |w_val: Option<Value>,
                         w_st: OriginState,
                         l_val: Option<Value>,
                         caches: &mut OriginQueryCaches<'_>|
     -> OriginState {
        match w_st {
            OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e) => match (w_val, l_val) {
                (_, Some(l)) if caches.is_sub(l, e) => OriginState::Exact,
                (Some(x), Some(l)) if caches.is_sub(l, x) => OriginState::Exact,
                _ => OriginState::Unknown,
            },
            OriginState::RewidenedChain(c) | OriginState::NarrowedChain(c) => {
                match (w_val, l_val) {
                    (_, Some(l)) if c.values().iter().all(|&m| caches.is_sub(l, m)) => {
                        OriginState::Exact
                    }
                    (Some(x), Some(l)) if caches.is_sub(l, x) => OriginState::Exact,
                    (_, Some(_)) => OriginState::RestoreOnlyNarrowed(c.last()),
                    (_, None) => OriginState::Unknown,
                }
            }
            OriginState::RestoreOnlyRewidened(v) | OriginState::RestoreOnlyNarrowed(v) => {
                match (w_val, l_val) {
                    (_, Some(l)) if caches.is_sub(l, v) => OriginState::Exact,
                    (Some(x), Some(l)) if caches.is_sub(l, x) => OriginState::Exact,
                    _ => OriginState::RestoreOnlyNarrowed(v),
                }
            }
            OriginState::Unknown => match (w_val, l_val) {
                (Some(x), Some(l)) if caches.is_sub(l, x) => OriginState::Exact,
                _ => OriginState::Unknown,
            },
            _ => OriginState::Unknown,
        }
    };

    let and_origin_fn = |(av, ao): (Option<Value>, OriginState),
                         (bv, bo): (Option<Value>, OriginState),
                         a_zero: bool,
                         b_zero: bool,
                         a_ones: bool,
                         b_ones: bool,
                         caches: &mut OriginQueryCaches<'_>|
     -> OriginState {
        if a_zero || b_zero || ao == OriginState::ConstZero || bo == OriginState::ConstZero {
            return OriginState::ConstZero;
        }
        if a_ones {
            return bo;
        }
        if b_ones {
            return ao;
        }
        match (ao, bo) {
            (OriginState::Exact, OriginState::Exact) => OriginState::Exact,
            (OriginState::Unknown, OriginState::Top) | (OriginState::Top, OriginState::Unknown) => {
                OriginState::Unknown
            }
            (OriginState::Top, _) | (_, OriginState::Top) => OriginState::Top,
            (_, OriginState::Exact) => absorb_and_fn(av, ao, bv, caches),
            (OriginState::Exact, _) => absorb_and_fn(bv, bo, av, caches),
            (OriginState::Unknown, _) | (_, OriginState::Unknown) => OriginState::Unknown,
            (OriginState::UntouchedWqm(e1), OriginState::UntouchedWqm(e2)) => {
                if e1 == e2 || caches.is_sub(e2, e1) {
                    OriginState::UntouchedWqm(e2)
                } else if caches.is_sub(e1, e2) {
                    OriginState::UntouchedWqm(e1)
                } else {
                    OriginState::Unknown
                }
            }
            (
                OriginState::UntouchedWqm(e1) | OriginState::NarrowedWqm(e1),
                OriginState::UntouchedWqm(e2) | OriginState::NarrowedWqm(e2),
            ) => {
                if e1 == e2 || caches.is_sub(e2, e1) {
                    OriginState::NarrowedWqm(e2)
                } else if caches.is_sub(e1, e2) {
                    OriginState::NarrowedWqm(e1)
                } else {
                    OriginState::Unknown
                }
            }
            (OriginState::RewidenedChain(c1), OriginState::RewidenedChain(c2)) if c1 == c2 => {
                OriginState::RewidenedChain(c1)
            }
            (
                OriginState::RewidenedChain(c1) | OriginState::NarrowedChain(c1),
                OriginState::RewidenedChain(c2) | OriginState::NarrowedChain(c2),
            ) => {
                if c1 == c2 {
                    OriginState::NarrowedChain(c1)
                } else {
                    match (
                        chain_subsumes(&c2, &c1, caches),
                        chain_subsumes(&c1, &c2, caches),
                    ) {
                        (true, true) => {
                            let k1 = (c1.len, c1.values().iter().map(|v| v.0).collect::<Vec<_>>());
                            let k2 = (c2.len, c2.values().iter().map(|v| v.0).collect::<Vec<_>>());
                            OriginState::NarrowedChain(if k1 <= k2 { c1 } else { c2 })
                        }
                        (true, false) => OriginState::NarrowedChain(c2),
                        (false, true) => OriginState::NarrowedChain(c1),
                        (false, false) => {
                            let (v1, v2) = (c1.last(), c2.last());
                            if v1 == v2 || caches.is_sub(v1, v2) {
                                OriginState::RestoreOnlyNarrowed(v1)
                            } else if caches.is_sub(v2, v1) {
                                OriginState::RestoreOnlyNarrowed(v2)
                            } else {
                                OriginState::Unknown
                            }
                        }
                    }
                }
            }
            (OriginState::RewidenedChain(c), OriginState::UntouchedWqm(e))
            | (OriginState::UntouchedWqm(e), OriginState::RewidenedChain(c))
                if caches.is_sub(c.last(), e) =>
            {
                OriginState::RewidenedChain(c)
            }
            (
                OriginState::RewidenedChain(c) | OriginState::NarrowedChain(c),
                OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e),
            )
            | (
                OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e),
                OriginState::RewidenedChain(c) | OriginState::NarrowedChain(c),
            ) => {
                let untouched_wqm = matches!(ao, OriginState::UntouchedWqm(_))
                    || matches!(bo, OriginState::UntouchedWqm(_));
                if (untouched_wqm && caches.is_sub(c.last(), e))
                    || c.values().iter().any(|&m| caches.is_sub(m, e))
                {
                    OriginState::NarrowedChain(c)
                } else if caches.is_sub(c.last(), e) {
                    OriginState::RestoreOnlyNarrowed(c.last())
                } else if caches.is_sub(e, c.last()) {
                    OriginState::RestoreOnlyNarrowed(e)
                } else {
                    OriginState::Unknown
                }
            }
            (OriginState::RestoreOnlyRewidened(v1), OriginState::RestoreOnlyRewidened(v2))
                if v1 == v2 =>
            {
                OriginState::RestoreOnlyRewidened(v1)
            }
            (a, b) => {
                let single_val = |st: OriginState| -> Option<Value> {
                    match st {
                        OriginState::UntouchedWqm(v)
                        | OriginState::NarrowedWqm(v)
                        | OriginState::RestoreOnlyRewidened(v)
                        | OriginState::RestoreOnlyNarrowed(v) => Some(v),
                        OriginState::RewidenedChain(c) | OriginState::NarrowedChain(c) => {
                            Some(c.last())
                        }
                        OriginState::Top
                        | OriginState::ConstZero
                        | OriginState::Exact
                        | OriginState::Unknown => None,
                    }
                };
                match (single_val(a), single_val(b)) {
                    (Some(v1), Some(v2)) if v1 == v2 || caches.is_sub(v1, v2) => {
                        OriginState::RestoreOnlyNarrowed(v1)
                    }
                    (Some(v1), Some(v2)) if caches.is_sub(v2, v1) => {
                        OriginState::RestoreOnlyNarrowed(v2)
                    }
                    _ => OriginState::Unknown,
                }
            }
        }
    };

    let andn2_origin_fn = |(av, ao): (Option<Value>, OriginState),
                           (bv, bo): (Option<Value>, OriginState),
                           a_zero: bool,
                           b_zero: bool,
                           b_ones: bool,
                           caches: &mut OriginQueryCaches<'_>|
     -> OriginState {
        if a_zero || b_ones || ao == OriginState::ConstZero {
            return OriginState::ConstZero;
        }
        if b_zero || bo == OriginState::ConstZero {
            return ao;
        }
        match (ao, bo) {
            (OriginState::Exact, OriginState::Exact) => OriginState::Exact,
            (OriginState::Top, OriginState::Unknown) | (OriginState::Unknown, OriginState::Top) => {
                OriginState::Unknown
            }
            (OriginState::Top, _) | (_, OriginState::Top) => OriginState::Top,
            (OriginState::Exact, _) => match absorb_and_fn(bv, bo, av, caches) {
                OriginState::Exact => OriginState::Exact,
                _ => OriginState::Unknown,
            },
            (OriginState::Unknown, _) | (_, OriginState::Unknown) => OriginState::Unknown,
            (
                OriginState::UntouchedWqm(e1) | OriginState::NarrowedWqm(e1),
                OriginState::UntouchedWqm(e2) | OriginState::NarrowedWqm(e2),
            ) if e1 == e2 => OriginState::NarrowedWqm(e1),
            (OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e), OriginState::Exact) => {
                OriginState::NarrowedWqm(e)
            }
            (
                OriginState::RewidenedChain(c1) | OriginState::NarrowedChain(c1),
                OriginState::RewidenedChain(c2) | OriginState::NarrowedChain(c2),
            ) if c1 == c2 || chain_subsumes(&c1, &c2, caches) => OriginState::NarrowedChain(c1),
            (
                OriginState::RewidenedChain(c) | OriginState::NarrowedChain(c),
                OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e),
            ) if c.values().iter().any(|&m| caches.is_sub(m, e)) => OriginState::NarrowedChain(c),
            (
                OriginState::RewidenedChain(c) | OriginState::NarrowedChain(c),
                OriginState::Exact,
            ) => OriginState::NarrowedChain(c),
            (
                OriginState::RestoreOnlyRewidened(v1) | OriginState::RestoreOnlyNarrowed(v1),
                OriginState::RestoreOnlyRewidened(v2) | OriginState::RestoreOnlyNarrowed(v2),
            ) if v1 == v2 => OriginState::RestoreOnlyNarrowed(v1),
            (
                OriginState::RestoreOnlyRewidened(v) | OriginState::RestoreOnlyNarrowed(v),
                OriginState::Exact,
            ) => OriginState::RestoreOnlyNarrowed(v),
            _ => OriginState::Unknown,
        }
    };

    let absorb_or_fn = |w_st: OriginState,
                        l_val: Option<Value>,
                        caches: &mut OriginQueryCaches<'_>|
     -> OriginState {
        match w_st {
            OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e) => match l_val {
                Some(x) if caches.is_sub(x, e) => OriginState::NarrowedWqm(e),
                Some(x) if caches.is_sub(e, x) => OriginState::NarrowedWqm(x),
                _ => OriginState::Unknown,
            },
            OriginState::RewidenedChain(c) | OriginState::NarrowedChain(c) => match l_val {
                Some(x) if caches.is_sub(c.last(), x) => OriginState::NarrowedWqm(x),
                Some(x) if c.values().iter().all(|&m| caches.is_sub(x, m)) => {
                    OriginState::NarrowedChain(c)
                }
                Some(x) if caches.is_sub(x, c.last()) => OriginState::RestoreOnlyNarrowed(c.last()),
                _ => OriginState::Unknown,
            },
            OriginState::RestoreOnlyRewidened(v) | OriginState::RestoreOnlyNarrowed(v) => {
                match l_val {
                    Some(x) if caches.is_sub(x, v) => OriginState::RestoreOnlyNarrowed(v),
                    _ => OriginState::Unknown,
                }
            }
            _ => OriginState::Unknown,
        }
    };

    let or_origin_fn = |(av, ao): (Option<Value>, OriginState),
                        (bv, bo): (Option<Value>, OriginState),
                        a_zero: bool,
                        b_zero: bool,
                        caches: &mut OriginQueryCaches<'_>|
     -> OriginState {
        if a_zero || ao == OriginState::ConstZero {
            return bo;
        }
        if b_zero || bo == OriginState::ConstZero {
            return ao;
        }
        match (ao, bo) {
            (OriginState::Unknown, _) | (_, OriginState::Unknown) => OriginState::Unknown,
            (OriginState::Top, _) | (_, OriginState::Top) => OriginState::Top,
            (OriginState::Exact, OriginState::Exact) => OriginState::Exact,
            (_, OriginState::Exact) => absorb_or_fn(ao, bv, caches),
            (OriginState::Exact, _) => absorb_or_fn(bo, av, caches),
            (OriginState::UntouchedWqm(e1), OriginState::UntouchedWqm(e2)) if e1 == e2 => {
                OriginState::UntouchedWqm(e1)
            }
            (
                OriginState::UntouchedWqm(e1) | OriginState::NarrowedWqm(e1),
                OriginState::UntouchedWqm(e2) | OriginState::NarrowedWqm(e2),
            ) if e1 == e2 => OriginState::NarrowedWqm(e1),
            (OriginState::RewidenedChain(c1), OriginState::RewidenedChain(c2)) if c1 == c2 => {
                OriginState::RewidenedChain(c1)
            }
            (
                OriginState::RewidenedChain(c1) | OriginState::NarrowedChain(c1),
                OriginState::RewidenedChain(c2) | OriginState::NarrowedChain(c2),
            ) if c1 == c2 => OriginState::NarrowedChain(c1),
            (OriginState::RestoreOnlyRewidened(v1), OriginState::RestoreOnlyRewidened(v2))
                if v1 == v2 =>
            {
                OriginState::RestoreOnlyRewidened(v1)
            }
            (
                OriginState::RestoreOnlyRewidened(v1) | OriginState::RestoreOnlyNarrowed(v1),
                OriginState::RestoreOnlyRewidened(v2) | OriginState::RestoreOnlyNarrowed(v2),
            ) if v1 == v2 => OriginState::RestoreOnlyNarrowed(v1),
            _ => OriginState::Unknown,
        }
    };
    let xor_origin_fn = |ao: OriginState, bo: OriginState, a_zero: bool, b_zero: bool| {
        if a_zero || ao == OriginState::ConstZero {
            return bo;
        }
        if b_zero || bo == OriginState::ConstZero {
            return ao;
        }
        match (ao, bo) {
            (OriginState::Unknown, _) | (_, OriginState::Unknown) => OriginState::Unknown,
            (OriginState::Top, _) | (_, OriginState::Top) => OriginState::Top,
            (OriginState::Exact, OriginState::Exact) => OriginState::Exact,
            (
                OriginState::UntouchedWqm(e1) | OriginState::NarrowedWqm(e1),
                OriginState::UntouchedWqm(e2) | OriginState::NarrowedWqm(e2),
            ) if e1 == e2 => OriginState::NarrowedWqm(e1),
            (
                OriginState::RewidenedChain(c1) | OriginState::NarrowedChain(c1),
                OriginState::RewidenedChain(c2) | OriginState::NarrowedChain(c2),
            ) if c1 == c2 => OriginState::NarrowedChain(c1),
            (
                OriginState::RestoreOnlyRewidened(v1) | OriginState::RestoreOnlyNarrowed(v1),
                OriginState::RestoreOnlyRewidened(v2) | OriginState::RestoreOnlyNarrowed(v2),
            ) if v1 == v2 => OriginState::RestoreOnlyNarrowed(v1),
            _ => OriginState::Unknown,
        }
    };

    let run_origin_pass = |state: &mut HashMap<Value, OriginState>,
                           caches: &mut OriginQueryCaches<'_>,
                           pinned: &HashMap<Value, OriginState>| {
        let mut changed = true;
        while changed {
            changed = false;
            for item in &mask_items {
                match *item {
                    MaskItem::Phi { bi, phi } => {
                        if pinned.contains_key(&phi.value) {
                            continue;
                        }
                        let Some(&cur) = state.get(&phi.value) else {
                            continue;
                        };
                        if cur == OriginState::Unknown {
                            continue;
                        }
                        let next = if phi.args.is_empty() && !(ep && bi == 0) {
                            OriginState::Unknown
                        } else if wave64 && !pair_hi.contains_key(&phi.value) {
                            OriginState::Unknown
                        } else {
                            let mut m = OriginState::Top;
                            if ep && bi == 0 {
                                let entry_o = program
                                    .inputs
                                    .iter()
                                    .find(|(reg, _)| *reg == phi.reg)
                                    .and_then(|&(_, v)| state.get(&v).copied())
                                    .unwrap_or(OriginState::Unknown);
                                m = meet_state(m, entry_o);
                            }
                            for &arg in &phi.args {
                                let arg_o = if const_zeros.contains(&arg) {
                                    OriginState::ConstZero
                                } else {
                                    state.get(&arg).copied().unwrap_or(OriginState::Unknown)
                                };
                                m = meet_state(m, arg_o);
                            }
                            m
                        };
                        let merged = meet_state(cur, next);
                        if merged != cur {
                            state.insert(phi.value, merged);
                            changed = true;
                        }
                    }
                    MaskItem::ExecMasked { inst, ref writes } => {
                        let next =
                            mask_exec_in(inst, wave64, pair_hi).map_or(OriginState::Unknown, |v| {
                                match state.get(&v).copied().unwrap_or(OriginState::Unknown) {
                                    OriginState::UntouchedWqm(e) => OriginState::NarrowedWqm(e),
                                    OriginState::RewidenedChain(c) => OriginState::NarrowedChain(c),
                                    OriginState::RestoreOnlyRewidened(r) => {
                                        OriginState::RestoreOnlyNarrowed(r)
                                    }
                                    other => other,
                                }
                            });
                        for &(_, w) in writes {
                            if pinned.contains_key(&w) {
                                continue;
                            }
                            let cur = state.get(&w).copied().unwrap_or(OriginState::Unknown);
                            let merged = meet_state(cur, next);
                            if merged != cur {
                                state.insert(w, merged);
                                changed = true;
                            }
                        }
                    }
                    MaskItem::Sop {
                        bi,
                        ii,
                        inst,
                        src,
                        name,
                        ref writes,
                    } => {
                        let val_of = |state: &HashMap<Value, OriginState>, v: Value| {
                            state.get(&v).copied().unwrap_or(OriginState::Unknown)
                        };
                        let b32 = is_b32_sop(name);
                        let src_val = |i: usize| {
                            mask_src_value(inst, src, i, wave64, b32, mask_high, pair_hi)
                        };
                        let is_z = |i: usize| {
                            is_zero_op(src, i)
                                || src_val(i).is_some_and(|v| const_zeros.contains(&v))
                        };
                        let is_ones = |i: usize| {
                            is_all_ones_mask_op(src, i, wave64)
                                || src_val(i).is_some_and(|v| const_all_ones.contains(&v))
                        };
                        let op_origin = |i: usize| -> (Option<Value>, OriginState) {
                            if is_zero_op(src, i) {
                                (None, OriginState::ConstZero)
                            } else if is_all_ones_mask_op(src, i, wave64) {
                                (None, OriginState::Exact)
                            } else if let Some(v) = src_val(i) {
                                let st = if const_zeros.contains(&v) {
                                    OriginState::ConstZero
                                } else {
                                    val_of(state, v)
                                };
                                (Some(v), st)
                            } else {
                                (None, OriginState::Unknown)
                            }
                        };
                        let neg_pair = |i: usize| -> Option<(Value, OriginState, bool, bool)> {
                            let v = src_val(i)?;
                            let x = *negated_of.get(&v)?;
                            let xz = const_zeros.contains(&x);
                            let x1 = const_all_ones.contains(&x);
                            let xo = if xz {
                                OriginState::ConstZero
                            } else {
                                val_of(state, x)
                            };
                            Some((x, xo, xz, x1))
                        };
                        let pick_better = |cur: OriginState, alt: OriginState| -> OriginState {
                            if cur != OriginState::Top && alt == OriginState::Top {
                                return cur;
                            }
                            match (cur, alt) {
                                (OriginState::Unknown, _) => alt,
                                (
                                    OriginState::NarrowedWqm(_) | OriginState::NarrowedChain(_),
                                    OriginState::Exact | OriginState::ConstZero,
                                ) => alt,
                                (
                                    OriginState::RestoreOnlyNarrowed(_),
                                    OriginState::Exact
                                    | OriginState::ConstZero
                                    | OriginState::NarrowedWqm(_)
                                    | OriginState::NarrowedChain(_),
                                ) => alt,
                                (
                                    OriginState::RestoreOnlyRewidened(_),
                                    OriginState::Exact
                                    | OriginState::ConstZero
                                    | OriginState::UntouchedWqm(_)
                                    | OriginState::RewidenedChain(_),
                                ) => alt,
                                _ => cur,
                            }
                        };
                        let exact_pair_origin = |ao: OriginState, bo: OriginState| match (ao, bo) {
                            (OriginState::Unknown, _) | (_, OriginState::Unknown) => {
                                OriginState::Unknown
                            }
                            (OriginState::Top, _) | (_, OriginState::Top) => OriginState::Top,
                            (
                                OriginState::Exact | OriginState::ConstZero,
                                OriginState::Exact | OriginState::ConstZero,
                            ) => OriginState::Exact,
                            _ => OriginState::Unknown,
                        };

                        let write_all =
                            |state: &mut HashMap<Value, OriginState>,
                             changed: &mut bool,
                             next: OriginState| {
                                for &(_, w) in writes {
                                    if pinned.contains_key(&w) {
                                        continue;
                                    }
                                    let cur =
                                        state.get(&w).copied().unwrap_or(OriginState::Unknown);
                                    let merged = meet_state(cur, next);
                                    if merged != cur {
                                        state.insert(w, merged);
                                        *changed = true;
                                    }
                                }
                            };

                        match name {
                            "s_wqm_b32" | "s_wqm_b64" => {
                                let next = if wqm_mode(inst, program, types, mask_high)
                                    != WqmMode::LaneBool
                                {
                                    OriginState::Unknown
                                } else {
                                    match op_origin(0) {
                                        (Some(v), st) if quad_uniform.contains(&v) => st,
                                        (_, OriginState::Top) => OriginState::Top,
                                        (_, OriginState::ConstZero) => OriginState::ConstZero,
                                        (Some(v), OriginState::Exact) => {
                                            OriginState::UntouchedWqm(v)
                                        }
                                        (Some(_), OriginState::UntouchedWqm(e)) => {
                                            OriginState::UntouchedWqm(e)
                                        }
                                        (Some(v), OriginState::NarrowedWqm(e)) => {
                                            if caches.is_sub(v, e) && caches.is_sub(e, v) {
                                                OriginState::UntouchedWqm(e)
                                            } else {
                                                OriginState::RewidenedChain(ExactChain::from_pair(
                                                    e, v,
                                                ))
                                            }
                                        }
                                        (Some(_), OriginState::RewidenedChain(c)) => {
                                            OriginState::RewidenedChain(c)
                                        }
                                        (Some(v), OriginState::NarrowedChain(c)) => {
                                            if caches.is_sub(v, c.last())
                                                && caches.is_sub(c.last(), v)
                                            {
                                                OriginState::RewidenedChain(c)
                                            } else if c.values().iter().any(|&m| {
                                                caches.is_sub(v, m) && caches.is_sub(m, v)
                                            }) {
                                                let mut vals = [Value(0); MAX_WQM_CHAIN];
                                                let mut len = 0usize;
                                                for &m in c.values() {
                                                    if !(caches.is_sub(v, m) && caches.is_sub(m, v))
                                                    {
                                                        vals[len] = m;
                                                        len += 1;
                                                    }
                                                }
                                                vals[len] = v;
                                                OriginState::RewidenedChain(ExactChain {
                                                    len: (len + 1) as u8,
                                                    vals,
                                                })
                                            } else {
                                                c.push(v).map_or(
                                                    OriginState::RestoreOnlyRewidened(v),
                                                    OriginState::RewidenedChain,
                                                )
                                            }
                                        }
                                        (
                                            Some(v),
                                            OriginState::RestoreOnlyRewidened(_)
                                            | OriginState::RestoreOnlyNarrowed(_),
                                        ) => OriginState::RestoreOnlyRewidened(v),
                                        _ => OriginState::Unknown,
                                    }
                                };
                                write_all(state, &mut changed, next);
                            }
                            "s_mov_b32" | "s_mov_b64" => {
                                let (_, next) = op_origin(0);
                                write_all(state, &mut changed, next);
                            }
                            "s_not_b32" | "s_not_b64" => {
                                let (_, ao) = op_origin(0);
                                let next = match ao {
                                    OriginState::Top => OriginState::Top,
                                    OriginState::ConstZero | OriginState::Exact => {
                                        OriginState::Exact
                                    }
                                    _ => OriginState::Unknown,
                                };
                                write_all(state, &mut changed, next);
                            }
                            "s_and_b32" | "s_and_b64" => {
                                let mut next = and_origin_fn(
                                    op_origin(0),
                                    op_origin(1),
                                    is_z(0),
                                    is_z(1),
                                    is_ones(0),
                                    is_ones(1),
                                    caches,
                                );
                                if let Some((x, xo, xz, x1)) = neg_pair(1) {
                                    let alt = andn2_origin_fn(
                                        op_origin(0),
                                        (Some(x), xo),
                                        is_z(0),
                                        xz,
                                        x1,
                                        caches,
                                    );
                                    next = pick_better(next, alt);
                                }
                                if let Some((x, xo, xz, x1)) = neg_pair(0) {
                                    let alt = andn2_origin_fn(
                                        op_origin(1),
                                        (Some(x), xo),
                                        is_z(1),
                                        xz,
                                        x1,
                                        caches,
                                    );
                                    next = pick_better(next, alt);
                                }
                                write_all(state, &mut changed, next);
                            }
                            "s_andn2_b32" | "s_andn2_b64" => {
                                let mut next = andn2_origin_fn(
                                    op_origin(0),
                                    op_origin(1),
                                    is_z(0),
                                    is_z(1),
                                    is_ones(1),
                                    caches,
                                );
                                if let Some((x, xo, xz, x1)) = neg_pair(1) {
                                    let alt = and_origin_fn(
                                        op_origin(0),
                                        (Some(x), xo),
                                        is_z(0),
                                        xz,
                                        is_ones(0),
                                        x1,
                                        caches,
                                    );
                                    next = pick_better(next, alt);
                                }
                                write_all(state, &mut changed, next);
                            }
                            "s_or_b32" | "s_or_b64" => {
                                let next = or_origin_fn(
                                    op_origin(0),
                                    op_origin(1),
                                    is_z(0),
                                    is_z(1),
                                    caches,
                                );
                                write_all(state, &mut changed, next);
                            }
                            "s_xor_b32" | "s_xor_b64" => {
                                let next =
                                    xor_origin_fn(op_origin(0).1, op_origin(1).1, is_z(0), is_z(1));
                                write_all(state, &mut changed, next);
                            }
                            "s_orn2_b32" | "s_orn2_b64" => {
                                let mut next = exact_pair_origin(op_origin(0).1, op_origin(1).1);
                                if let Some((x, xo, xz, _)) = neg_pair(1) {
                                    let alt = or_origin_fn(
                                        op_origin(0),
                                        (Some(x), xo),
                                        is_z(0),
                                        xz,
                                        caches,
                                    );
                                    next = pick_better(next, alt);
                                }
                                write_all(state, &mut changed, next);
                            }
                            "s_nand_b32" | "s_nand_b64" | "s_xnor_b32" | "s_xnor_b64" => {
                                let next = exact_pair_origin(op_origin(0).1, op_origin(1).1);
                                write_all(state, &mut changed, next);
                            }
                            "s_nor_b32" | "s_nor_b64" => {
                                let next = if is_ones(0) || is_ones(1) {
                                    OriginState::ConstZero
                                } else {
                                    exact_pair_origin(op_origin(0).1, op_origin(1).1)
                                };
                                write_all(state, &mut changed, next);
                            }
                            "s_cselect_b32" | "s_cselect_b64" => {
                                let ((av, ao), (bv, bo)) = (op_origin(0), op_origin(1));
                                let mut fits = |exact_v: Option<Value>, ones: bool, m: Value| {
                                    dom_info.def_dom_at(m, bi, Some(ii))
                                        && (exact_v.is_some_and(|a| caches.is_sub(a, m))
                                            || (ones && const_all_ones.contains(&m)))
                                };
                                let mut exact_wqm =
                                    |ev: Option<Value>, ones: bool, st: OriginState| match st {
                                        OriginState::UntouchedWqm(e)
                                        | OriginState::NarrowedWqm(e)
                                            if fits(ev, ones, e) =>
                                        {
                                            Some(OriginState::NarrowedWqm(e))
                                        }
                                        OriginState::RewidenedChain(c)
                                        | OriginState::NarrowedChain(c)
                                            if c.values().iter().all(|&m| fits(ev, ones, m)) =>
                                        {
                                            Some(OriginState::NarrowedChain(c))
                                        }
                                        _ => None,
                                    };
                                let cselect_meet = |a: OriginState, b: OriginState| match (a, b) {
                                    // `cselect(0, Wqm(e))` stays `Unknown` (`RestoreOnlyNarrowed`) for
                                    // direct side effects while still letting `s_and_saveexec s_exact`
                                    // restore `Exact`.
                                    (
                                        OriginState::ConstZero,
                                        OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e),
                                    )
                                    | (
                                        OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e),
                                        OriginState::ConstZero,
                                    ) => OriginState::RestoreOnlyNarrowed(e),
                                    (
                                        OriginState::ConstZero,
                                        OriginState::RewidenedChain(c)
                                        | OriginState::NarrowedChain(c),
                                    )
                                    | (
                                        OriginState::RewidenedChain(c)
                                        | OriginState::NarrowedChain(c),
                                        OriginState::ConstZero,
                                    ) => OriginState::RestoreOnlyNarrowed(c.last()),
                                    _ => meet_state(a, b),
                                };
                                let next = match (ao, bo) {
                                    (OriginState::Unknown, _) | (_, OriginState::Unknown) => {
                                        OriginState::Unknown
                                    }
                                    (OriginState::Top, _) | (_, OriginState::Top) => {
                                        OriginState::Top
                                    }
                                    (OriginState::Exact, _) => exact_wqm(av, is_ones(0), bo)
                                        .unwrap_or_else(|| cselect_meet(ao, bo)),
                                    (_, OriginState::Exact) => exact_wqm(bv, is_ones(1), ao)
                                        .unwrap_or_else(|| cselect_meet(ao, bo)),
                                    _ => cselect_meet(ao, bo),
                                };
                                write_all(state, &mut changed, next);
                            }
                            _ if super::exec::saveexec_op(name).is_some() => {
                                let (op, _) =
                                    super::exec::saveexec_op(name).expect("checked above");
                                let old_pair = mask_exec_in(inst, wave64, pair_hi)
                                    .map_or((None, OriginState::Unknown), |v| {
                                        (Some(v), val_of(state, v))
                                    });
                                let s0 = op_origin(0);
                                let mut exec_next = match op {
                                    super::exec::SaveExecOp::And => and_origin_fn(
                                        old_pair,
                                        s0,
                                        false,
                                        is_z(0),
                                        false,
                                        is_ones(0),
                                        caches,
                                    ),
                                    super::exec::SaveExecOp::Or => {
                                        or_origin_fn(old_pair, s0, false, is_z(0), caches)
                                    }
                                    super::exec::SaveExecOp::AndN1 => andn2_origin_fn(
                                        old_pair,
                                        s0,
                                        false,
                                        is_z(0),
                                        is_ones(0),
                                        caches,
                                    ),
                                    super::exec::SaveExecOp::AndN2 => {
                                        andn2_origin_fn(s0, old_pair, is_z(0), false, false, caches)
                                    }
                                    super::exec::SaveExecOp::Xor => {
                                        xor_origin_fn(s0.1, old_pair.1, is_z(0), false)
                                    }
                                    super::exec::SaveExecOp::Nor => {
                                        if is_ones(0) {
                                            OriginState::ConstZero
                                        } else {
                                            exact_pair_origin(s0.1, old_pair.1)
                                        }
                                    }
                                    super::exec::SaveExecOp::Nand
                                    | super::exec::SaveExecOp::OrN2
                                    | super::exec::SaveExecOp::OrN1
                                    | super::exec::SaveExecOp::Xnor => {
                                        exact_pair_origin(s0.1, old_pair.1)
                                    }
                                };
                                if let Some((x, xo, xz, x1)) = neg_pair(0) {
                                    match op {
                                        super::exec::SaveExecOp::And => {
                                            let alt = andn2_origin_fn(
                                                old_pair,
                                                (Some(x), xo),
                                                false,
                                                xz,
                                                x1,
                                                caches,
                                            );
                                            exec_next = pick_better(exec_next, alt);
                                        }
                                        super::exec::SaveExecOp::AndN1 => {
                                            let alt = and_origin_fn(
                                                old_pair,
                                                (Some(x), xo),
                                                false,
                                                xz,
                                                false,
                                                x1,
                                                caches,
                                            );
                                            exec_next = pick_better(exec_next, alt);
                                        }
                                        super::exec::SaveExecOp::OrN1 => {
                                            let alt = or_origin_fn(
                                                old_pair,
                                                (Some(x), xo),
                                                false,
                                                xz,
                                                caches,
                                            );
                                            exec_next = pick_better(exec_next, alt);
                                        }
                                        _ => {}
                                    }
                                }
                                for &(r, w) in writes {
                                    if pinned.contains_key(&w) {
                                        continue;
                                    }
                                    let next = if is_exec_reg(r) {
                                        exec_next
                                    } else {
                                        old_pair.1
                                    };
                                    let cur = val_of(state, w);
                                    let merged = meet_state(cur, next);
                                    if merged != cur {
                                        state.insert(w, merged);
                                        changed = true;
                                    }
                                }
                            }
                            "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" => {
                                let old_pair = mask_exec_in(inst, wave64, pair_hi)
                                    .map_or((None, OriginState::Unknown), |v| {
                                        (Some(v), val_of(state, v))
                                    });
                                let mut next = andn2_origin_fn(
                                    old_pair,
                                    op_origin(0),
                                    false,
                                    is_z(0),
                                    is_ones(0),
                                    caches,
                                );
                                if let Some((x, xo, xz, x1)) = neg_pair(0) {
                                    let alt = and_origin_fn(
                                        old_pair,
                                        (Some(x), xo),
                                        false,
                                        xz,
                                        false,
                                        x1,
                                        caches,
                                    );
                                    next = pick_better(next, alt);
                                }
                                write_all(state, &mut changed, next);
                            }
                            "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => {
                                let old_pair = mask_exec_in(inst, wave64, pair_hi)
                                    .map_or((None, OriginState::Unknown), |v| {
                                        (Some(v), val_of(state, v))
                                    });
                                let next = andn2_origin_fn(
                                    op_origin(0),
                                    old_pair,
                                    is_z(0),
                                    false,
                                    false,
                                    caches,
                                );
                                write_all(state, &mut changed, next);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    };

    let solve_origin_states = |pinned: &HashMap<Value, OriginState>,
                               caches: &mut OriginQueryCaches<'_>|
     -> HashMap<Value, OriginState> {
        let mut state: HashMap<Value, OriginState> = HashMap::new();
        if let Some(&(_, exec_lo)) = program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::S(crate::ir::EXEC))
        {
            let valid = !wave64
                || program
                    .inputs
                    .iter()
                    .find(|(r, _)| *r == Reg::S(crate::ir::EXEC + 1))
                    .is_some_and(|&(_, hi)| pair_hi.get(&exec_lo) == Some(&hi));
            if valid {
                state.insert(exec_lo, OriginState::Exact);
            }
        }

        for item in &mask_items {
            match item {
                MaskItem::Phi { phi, .. } => {
                    state.insert(phi.value, OriginState::Top);
                }
                MaskItem::ExecMasked { writes, .. } | MaskItem::Sop { writes, .. } => {
                    for &(_, w) in writes {
                        state.insert(w, OriginState::Top);
                    }
                }
            }
        }
        for (&k, &st) in pinned {
            state.insert(k, st);
        }
        run_origin_pass(&mut state, caches, pinned);
        for val in state.values_mut() {
            if *val == OriginState::Top {
                *val = OriginState::Unknown;
            }
        }
        run_origin_pass(&mut state, caches, pinned);
        state
    };

    let empty_pinned = HashMap::new();
    let base_state = solve_origin_states(&empty_pinned, &mut caches);

    // Co-phi WQM loop induction: pair an `Unknown` mask phi `p_exec` with an
    // `Exact` (or co-dependent) mask phi `p_live` in the same block where every
    // incoming edge `(w_j, l_j)` satisfies `w_j in {UntouchedWqm(l_j), NarrowedWqm(l_j)}`
    // (or `Exact` with `w_j == l_j`) and at least one edge is grounded.
    let valid_mask_phi = |bi: usize, phi: &crate::ir::Phi| -> bool {
        low_mask_write_allowed(phi.reg, wave64)
            && !mask_high.contains(&phi.value)
            && (!wave64 || pair_hi.contains_key(&phi.value))
            && (!phi.args.is_empty() || (ep && bi == 0))
    };
    let entry_val = |reg: Reg| -> Option<Value> {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|&(_, v)| v)
    };
    let is_sub_cached =
        |x: Value, y: Value, caches: &mut OriginQueryCaches<'_>| -> bool { caches.is_sub(x, y) };
    let same_mask = |a: Value, b: Value, caches: &mut OriginQueryCaches<'_>| -> bool {
        a == b || (is_sub_cached(a, b, caches) && is_sub_cached(b, a, caches))
    };
    let check_edge = |st: &HashMap<Value, OriginState>,
                      w_j: Value,
                      l_j: Value,
                      is_inv: bool,
                      caches: &mut OriginQueryCaches<'_>|
     -> Option<bool> {
        match st.get(&w_j).copied().unwrap_or(OriginState::Unknown) {
            OriginState::UntouchedWqm(e) if same_mask(e, l_j, caches) => Some(true),
            OriginState::NarrowedWqm(e) if same_mask(e, l_j, caches) => Some(false),
            OriginState::ConstZero => Some(false),
            OriginState::Exact
                if if is_inv {
                    is_sub_cached(w_j, l_j, caches)
                } else {
                    same_mask(w_j, l_j, caches)
                } =>
            {
                Some(false)
            }
            _ => None,
        }
    };

    #[derive(Clone, Copy)]
    enum PinCand {
        CoPhi(usize),
        Invariant(Value),
    }

    let cand_edges = |bi: usize, p_e: &crate::ir::Phi, cand: PinCand| {
        let block = &program.blocks[bi];
        match cand {
            PinCand::CoPhi(pi_l) => {
                let p_l = &block.phis[pi_l];
                let mut e: Vec<_> = p_e
                    .args
                    .iter()
                    .copied()
                    .zip(p_l.args.iter().copied())
                    .collect();
                if ep
                    && bi == 0
                    && let (Some(ee), Some(el)) = (entry_val(p_e.reg), entry_val(p_l.reg))
                {
                    e.push((ee, el));
                }
                (p_l.value, false, e)
            }
            PinCand::Invariant(r) => {
                let mut e: Vec<_> = p_e.args.iter().copied().map(|w| (w, r)).collect();
                if ep
                    && bi == 0
                    && let Some(ee) = entry_val(p_e.reg)
                {
                    e.push((ee, r));
                }
                (r, true, e)
            }
        }
    };

    let run_pin_stage = |base_pinned: &HashMap<Value, OriginState>,
                         init_state: HashMap<Value, OriginState>,
                         pin_cands: &[(usize, usize, Vec<PinCand>)],
                         caches: &mut OriginQueryCaches<'_>|
     -> (HashMap<Value, OriginState>, HashMap<Value, OriginState>) {
        if pin_cands.is_empty() {
            return (HashMap::new(), init_state);
        }
        let mut choice: Vec<Option<(usize, bool)>> = vec![Some((0, true)); pin_cands.len()];
        loop {
            let mut stage_pinned = HashMap::new();
            let mut active_indices = Vec::new();
            for (idx, &(bi, pi_e, ref cands)) in pin_cands.iter().enumerate() {
                if let Some((ci, untouched)) = choice[idx] {
                    let block = &program.blocks[bi];
                    let p_e = &block.phis[pi_e];
                    let root_val = match cands[ci] {
                        PinCand::CoPhi(pi_l) => block.phis[pi_l].value,
                        PinCand::Invariant(e_root) => e_root,
                    };
                    stage_pinned.insert(
                        p_e.value,
                        if untouched {
                            OriginState::UntouchedWqm(root_val)
                        } else {
                            OriginState::NarrowedWqm(root_val)
                        },
                    );
                    active_indices.push(idx);
                }
            }
            if stage_pinned.is_empty() {
                break (HashMap::new(), init_state);
            }

            let mut grounded_stage: HashMap<Value, OriginState> = HashMap::new();
            let mut g_combined = base_pinned.clone();
            let mut g_state_owned: Option<HashMap<Value, OriginState>> = None;
            let mut pending_ground: Vec<(Value, OriginState)> = Vec::new();
            loop {
                let g_state = if let Some(ref st) = g_state_owned {
                    st
                } else {
                    &init_state
                };
                pending_ground.clear();
                for &idx in &active_indices {
                    let (bi, pi_e, ref cands) = pin_cands[idx];
                    let (ci, _) = choice[idx].expect("active");
                    let p_e = &program.blocks[bi].phis[pi_e];
                    if grounded_stage.contains_key(&p_e.value) {
                        continue;
                    }
                    let (root_val, is_inv, edges) = cand_edges(bi, p_e, cands[ci]);
                    let mut any_grounded = false;
                    let mut all_untouched = true;
                    for (w_j, l_j) in edges {
                        if w_j == p_e.value && (is_inv || l_j == root_val) {
                            continue;
                        }
                        if (matches!(
                            g_state.get(&l_j),
                            Some(OriginState::Exact | OriginState::ConstZero)
                        ) || g_combined.contains_key(&w_j))
                            && let Some(u) = check_edge(g_state, w_j, l_j, is_inv, caches)
                        {
                            any_grounded = true;
                            all_untouched &= u;
                        }
                    }
                    if any_grounded {
                        let st = if all_untouched {
                            OriginState::UntouchedWqm(root_val)
                        } else {
                            OriginState::NarrowedWqm(root_val)
                        };
                        grounded_stage.insert(p_e.value, st);
                        pending_ground.push((p_e.value, st));
                    }
                }
                if pending_ground.is_empty() {
                    break;
                }
                g_combined.extend(pending_ground.drain(..));
                g_state_owned = Some(solve_origin_states(&g_combined, caches));
            }

            if grounded_stage.is_empty() {
                for &idx in &active_indices {
                    let (ci, _) = choice[idx].expect("active");
                    choice[idx] = (ci + 1 < pin_cands[idx].2.len()).then_some((ci + 1, true));
                }
                continue;
            }

            let cur_state = if grounded_stage.len() == stage_pinned.len()
                && stage_pinned
                    .iter()
                    .all(|(k, v)| grounded_stage.get(k) == Some(v))
            {
                g_state_owned
                    .take()
                    .expect("non-empty grounded_stage always solves at least once")
            } else {
                let mut combined_pinned = base_pinned.clone();
                combined_pinned.extend(stage_pinned.iter().map(|(&k, &v)| (k, v)));
                solve_origin_states(&combined_pinned, caches)
            };

            let mut changed_choice = false;
            for &idx in &active_indices {
                let (bi, pi_e, ref cands) = pin_cands[idx];
                let (ci, untouched) = choice[idx].expect("active");
                let p_e = &program.blocks[bi].phis[pi_e];
                let (root_val, is_inv, edges) = cand_edges(bi, p_e, cands[ci]);
                let mut ok = grounded_stage.contains_key(&p_e.value)
                    && if is_inv {
                        cur_state.get(&root_val) == Some(&OriginState::Exact)
                    } else {
                        matches!(
                            cur_state.get(&root_val),
                            Some(OriginState::Exact | OriginState::ConstZero)
                        )
                    };
                let mut all_untouched = true;
                if ok {
                    for (w_j, l_j) in edges {
                        if w_j == p_e.value && (is_inv || l_j == root_val) {
                            continue;
                        }
                        match check_edge(&cur_state, w_j, l_j, is_inv, caches) {
                            Some(u) => all_untouched &= u,
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if !ok {
                    choice[idx] = (ci + 1 < cands.len()).then_some((ci + 1, true));
                    changed_choice = true;
                } else if untouched && !all_untouched {
                    choice[idx] = Some((ci, false));
                    changed_choice = true;
                }
            }
            if !changed_choice {
                break (stage_pinned, cur_state);
            }
        }
    };

    // Stage A: co-phi WQM loop induction first so unpinned `Exact` co-phis resolve
    // cleanly without speculative invariant pinning locking `p_live` to WQM.
    let mut cophi_cands: Vec<(usize, usize, Vec<PinCand>)> = Vec::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for (pi_e, p_e) in block.phis.iter().enumerate() {
            if !valid_mask_phi(bi, p_e) || base_state.get(&p_e.value) != Some(&OriginState::Unknown)
            {
                continue;
            }
            let mut cands: Vec<PinCand> = Vec::new();
            for (pi_l, p_l) in block.phis.iter().enumerate() {
                if pi_l == pi_e
                    || !valid_mask_phi(bi, p_l)
                    || p_l.args.len() != p_e.args.len()
                    || !matches!(
                        base_state.get(&p_l.value),
                        Some(OriginState::Exact | OriginState::ConstZero | OriginState::Unknown)
                    )
                    || (ep
                        && bi == 0
                        && (entry_val(p_e.reg).is_none() || entry_val(p_l.reg).is_none()))
                {
                    continue;
                }
                let (_, _, edges) = cand_edges(bi, p_e, PinCand::CoPhi(pi_l));
                let contradicts = edges.into_iter().any(|(w_j, l_j)| {
                    !matches!(
                        base_state.get(&w_j),
                        None | Some(OriginState::Unknown | OriginState::Top)
                    ) && check_edge(&base_state, w_j, l_j, false, &mut caches).is_none()
                });
                if !contradicts {
                    cands.push(PinCand::CoPhi(pi_l));
                }
            }
            if !cands.is_empty() {
                cophi_cands.push((bi, pi_e, cands));
            }
        }
    }
    let (cophi_pinned, after_cophi_state) =
        run_pin_stage(&empty_pinned, base_state, &cophi_cands, &mut caches);

    // Stage B: invariant-root conditional WQM / loop pinning on any remaining
    // `Unknown` phis that merge `Exact(a <= E)` / `ConstZero` with `Wqm(E)`.
    let mut all_wqm_roots: Vec<Value> = after_cophi_state
        .values()
        .filter_map(|&st| match st {
            OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e) => Some(e),
            _ => None,
        })
        .filter(|&e| {
            after_cophi_state.get(&e) == Some(&OriginState::Exact)
                && !mask_high.contains(&e)
                && (!wave64 || pair_hi.contains_key(&e))
        })
        .collect();
    all_wqm_roots.sort_by_key(|v| v.0);
    all_wqm_roots.dedup();

    let mut inv_cands: Vec<(usize, usize, Vec<PinCand>)> = Vec::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for (pi_e, p_e) in block.phis.iter().enumerate() {
            if !valid_mask_phi(bi, p_e)
                || after_cophi_state.get(&p_e.value) != Some(&OriginState::Unknown)
                || (ep && bi == 0 && entry_val(p_e.reg).is_none())
            {
                continue;
            }
            let extra = (ep && bi == 0).then(|| entry_val(p_e.reg)).flatten();
            let mut direct_roots: Vec<Value> = p_e
                .args
                .iter()
                .chain(extra.as_ref())
                .filter_map(|w_j| match after_cophi_state.get(w_j) {
                    Some(OriginState::UntouchedWqm(e) | OriginState::NarrowedWqm(e)) => Some(*e),
                    _ => None,
                })
                .filter(|e| all_wqm_roots.contains(e))
                .collect();
            direct_roots.sort_by_key(|v| v.0);
            direct_roots.dedup();
            let mut cands: Vec<PinCand> = Vec::new();
            for &e_root in direct_roots
                .iter()
                .chain(all_wqm_roots.iter().filter(|e| !direct_roots.contains(e)))
            {
                if !dom_info.def_dom_at(e_root, bi, None) {
                    continue;
                }
                let (_, _, edges) = cand_edges(bi, p_e, PinCand::Invariant(e_root));
                let contradicts = edges.into_iter().any(|(w_j, l_j)| {
                    !matches!(
                        after_cophi_state.get(&w_j),
                        None | Some(OriginState::Unknown | OriginState::Top)
                    ) && check_edge(&after_cophi_state, w_j, l_j, true, &mut caches).is_none()
                });
                if !contradicts {
                    cands.push(PinCand::Invariant(e_root));
                }
            }
            if !cands.is_empty() {
                inv_cands.push((bi, pi_e, cands));
            }
        }
    }
    let (_, state) = run_pin_stage(&cophi_pinned, after_cophi_state, &inv_cands, &mut caches);

    let mut origin = HashMap::with_capacity(state.len());
    let mut untouched_roots = HashMap::new();
    for (v, st) in state {
        match st {
            OriginState::Top => origin.insert(v, WqmOrigin::Top),
            OriginState::Exact | OriginState::ConstZero => origin.insert(v, WqmOrigin::Exact),
            OriginState::UntouchedWqm(e) => {
                untouched_roots.insert(v, e);
                origin.insert(v, WqmOrigin::WidenedFrom(e))
            }
            OriginState::NarrowedWqm(e) => origin.insert(v, WqmOrigin::WidenedFrom(e)),
            OriginState::RewidenedChain(c) | OriginState::NarrowedChain(c) => {
                origin.insert(v, WqmOrigin::WidenedChain(c))
            }
            OriginState::RestoreOnlyRewidened(_)
            | OriginState::RestoreOnlyNarrowed(_)
            | OriginState::Unknown => origin.insert(v, WqmOrigin::Unknown),
        };
    }
    (origin, untouched_roots, caches.dag_sub_cache)
}
