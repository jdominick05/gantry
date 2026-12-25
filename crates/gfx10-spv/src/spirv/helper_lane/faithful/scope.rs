//! Scoped VGPR phi faithfulness evaluation and scope insertion.

use super::super::super::wqm::WqmState;
use super::meta::FaithfulMeta;
use super::types::{HalfFaithful, HelperFaithful};
use crate::ir::Value;
use std::collections::{HashMap, HashSet};

pub(super) fn eval_vgpr_phi_scope(
    meta: &FaithfulMeta<'_>,
    state: &HelperFaithful,
    bi: usize,
    phi_val: Value,
    phi_args: &[Value],
    half: HalfFaithful,
    require_all: bool,
    cap: Option<Value>,
) -> Option<Value> {
    let block = &meta.program.blocks[bi];
    if block.preds.len() != phi_args.len() || phi_args.is_empty() || block.preds.is_empty() {
        return None;
    }
    let mut candidates: Vec<Value> = Vec::new();
    let mut push_cand = |c: Value| {
        if !candidates.contains(&c) {
            candidates.push(c);
        }
    };
    if let Some(c) = cap {
        push_cand(c);
    }
    for (&arg, &pred_bi) in phi_args.iter().zip(&block.preds) {
        if !require_all && arg == phi_val {
            continue;
        }
        if let Some(s) = state.scoped_of(half, arg) {
            push_cand(s);
        }
        if let Some(s) = state.waterfall_grant_scope(half, arg, bi) {
            push_cand(s);
        }
        if let Some(&sk) = meta.execz_skip_edges.get(&(pred_bi, bi)) {
            push_cand(sk);
            if let Some(pairs) = meta.complement_pair.get(&sk) {
                for &(_, p) in pairs {
                    push_cand(p);
                }
            }
        }
    }
    if let Some(ec) = meta.entry_exec_canon[bi] {
        push_cand(ec);
    }

    let arm_covers = |pred_bi: usize, arg: Value, cand: Value| -> bool {
        state.is_faithful_on_at(arg, half, cand, meta.wqm, bi)
            || meta
                .execz_skip_edges
                .get(&(pred_bi, bi))
                .is_some_and(|&sk| {
                    state.mask_sub_of(cand, sk, meta.wqm)
                        || meta.complement_pair.get(&sk).is_some_and(|pairs| {
                            pairs.iter().any(|&(m1, p)| {
                                state.mask_sub_of(cand, p, meta.wqm)
                                    && state.is_faithful_on_at(arg, half, m1, meta.wqm, bi)
                            })
                        })
                })
    };

    let mut valid: Vec<Value> = Vec::new();
    for &cand in &candidates {
        if let Some(c) = cap
            && !state.mask_sub_of(cand, c, meta.wqm)
        {
            continue;
        }
        let ok = if require_all {
            phi_args
                .iter()
                .zip(&block.preds)
                .all(|(&arg, &pred_bi)| arm_covers(pred_bi, arg, cand))
        } else {
            let mut has_non_self = false;
            let mut any_ok = false;
            for (&arg, &pred_bi) in phi_args.iter().zip(&block.preds) {
                if arg != phi_val {
                    has_non_self = true;
                    if arm_covers(pred_bi, arg, cand) {
                        any_ok = true;
                        break;
                    }
                }
            }
            has_non_self && any_ok
        };
        if ok {
            valid.push(cand);
        }
    }

    valid.iter().copied().find(|&c| {
        !valid.iter().any(|&other| {
            other != c
                && !state.mask_sub_of(other, c, meta.wqm)
                && state.mask_sub_of(c, other, meta.wqm)
        })
    })
}

pub(in crate::spirv) fn insert_scoped(
    state: &mut HelperFaithful,
    visited: &mut HashMap<(Value, HalfFaithful), HashSet<Value>>,
    half: HalfFaithful,
    v: Value,
    scope: Value,
    wqm: &WqmState,
) -> bool {
    if state.has(v, half) {
        return false;
    }
    let prev = state.scoped_of(half, v);
    let next = match prev {
        None => {
            if visited
                .get(&(v, half))
                .is_some_and(|seen| seen.contains(&scope))
            {
                return false;
            }
            scope
        }
        Some(ps) if ps == scope => return false,
        Some(ps) => {
            if visited
                .get(&(v, half))
                .is_some_and(|seen| seen.contains(&scope))
            {
                return false;
            }
            if state.mask_sub_of(ps, scope, wqm) && !state.mask_sub_of(scope, ps, wqm) {
                scope
            } else {
                return false;
            }
        }
    };
    if half == HalfFaithful::LO {
        state.scoped_lo.insert(v, next);
    } else if half == HalfFaithful::HI {
        state.scoped_hi.insert(v, next);
    } else {
        return false;
    }
    visited.entry((v, half)).or_default().insert(next);
    true
}
