//! Whole-quad mode (`s_wqm_*`), active-mask, subset (`sub_of`), and
//! [`WqmOrigin`] analysis for `Stage::Fragment` side-effect gating and
//! lowering.


mod analyze;
mod masks;
mod origins;
mod quad_zero;
mod sub_of;

use super::exec::{is_vcc_compare, pruned_greatest_fixpoint};
use super::{MimgOp, Stage, alu_spec, exec, is_exec_reg, is_vcc_reg, parse_mimg};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use sub_of::compute_dag_sub_of_target;

#[cfg_attr(not(test), allow(unused_imports))]
pub(super) use analyze::analyze_wqm;
pub(super) use analyze::analyze_wqm_with;
#[cfg(test)]
pub(super) use sub_of::{
    test_build_rev_sub_defs, test_compute_dag_sub_of_target, test_dag_sub_of_with,
    test_dom_info,
};

pub(super) const MAX_WQM_CHAIN: usize = 8;

/// Bounded chain of dominating exact masks `[m_0, ..., m_{k-1}]` (`2 <= k <= MAX_WQM_CHAIN`)
/// backing a re-widened or re-narrowed Fragment WQM mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExactChain {
    pub(super) len: u8,
    pub(super) vals: [Value; MAX_WQM_CHAIN],
}

impl ExactChain {
    pub(super) fn from_pair(a: Value, b: Value) -> Self {
        let mut vals = [Value(0); MAX_WQM_CHAIN];
        vals[0] = a;
        vals[1] = b;
        Self { len: 2, vals }
    }

    pub(super) fn push(mut self, v: Value) -> Option<Self> {
        let idx = usize::from(self.len);
        if idx >= MAX_WQM_CHAIN {
            return None;
        }
        self.vals[idx] = v;
        self.len += 1;
        Some(self)
    }

    pub(super) fn values(&self) -> &[Value] {
        &self.vals[..usize::from(self.len)]
    }

    pub(super) fn last(&self) -> Value {
        self.vals[usize::from(self.len) - 1]
    }
}

/// Origin of a mask value relative to `s_wqm_*` widening in `Stage::Fragment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WqmOrigin {
    /// Optimistic lattice top during fixpoint solving (pruned to `Unknown` on
    /// seedless cycles).
    Top,
    /// Zero WQM-widened bits; the value itself is its exact mask.
    Exact,
    /// Satisfies `v <= wqm(E)` with `origin(E) == Exact`, and every bit in
    /// `v \ E` came solely from widening `E` — hence `v & E` is exact and
    /// agrees with `v` on every lane of `E`.
    WidenedFrom(Value),
    /// Bounded dominating re-widened chain `[m_0, ..., m_{k-1}]` (`k >= 2`):
    /// `m_0` is `Exact`, each subsequent `m_i` was a monotone narrowing before
    /// `s_wqm(m_i)`, and every bit outside `m_0 & ... & m_{k-1}` came solely
    /// from WQM widening — hence `v & m_0 & ... & m_{k-1}` is exact.
    WidenedChain(ExactChain),
    /// Mixed origins, chain exceeding `MAX_WQM_CHAIN`, `wqm(C2) & C1` with
    /// `C1 !<= C2`, or inverted widened mask. Side effects MUST refuse as
    /// `"side effect in wqm"`.
    Unknown,
}

/// Whole-quad mode (`s_wqm_*`) and active-lane tracking for `Stage::Fragment`.
#[derive(Clone, Default)]
pub(super) struct WqmState {
    pub(super) all_active: HashSet<Value>,
    pub(super) exact: HashSet<Value>,
    pub(super) quad_uniform: HashSet<Value>,
    pub(super) exec_known_zero_sites: HashSet<(usize, Value)>,
    pub(super) allowed_returning_atomic_dsts: HashSet<Value>,
    pub(super) uses_quad_wqm: bool,
    pub(super) has_fragment_wqm: bool,
    pub(super) origin: HashMap<Value, WqmOrigin>,
    pub(super) wqm_exact_root: HashMap<Value, Value>,
    pub(super) sub_cache: HashMap<Value, HashSet<Value>>,
    pub(super) dag_sub_cache: RefCell<HashMap<Value, HashSet<Value>>>,
    pub(super) sub_defs: HashMap<Value, SubDef>,
    pub(super) rev_sub_defs: HashMap<Value, Vec<Value>>,
    pub(super) const_zeros: HashSet<Value>,
    pub(super) pair_hi: HashMap<Value, Value>,
    pub(super) dom_info: DomInfo,
    pub(super) wave64: bool,
}

#[derive(Clone)]
pub(super) enum SubDef {
    /// `v <= a` or `v <= b`, with optional `disjoint` (`v & d == 0`).
    AnyParent {
        a: Option<Value>,
        b: Option<Value>,
        disjoint: Option<Value>,
    },
    /// `v <= p` if `!args.is_empty()` and every `a in args` satisfies `a <= p`.
    AllParents(Vec<Value>),
    /// Phi `v = phi(args)` in `block`: `v <= target` only if `target` strictly
    /// dominates `block` (cross-iteration loop phis cannot prove `v <= target`).
    Phi { block: usize, args: Vec<Value> },
}

impl WqmState {
    pub(super) fn origin_of(&self, value: Value) -> WqmOrigin {
        if !self.has_fragment_wqm {
            return WqmOrigin::Exact;
        }
        self.origin
            .get(&value)
            .copied()
            .unwrap_or(WqmOrigin::Unknown)
    }

    pub(super) fn is_exact(&self, value: Value) -> bool {
        self.origin_of(value) == WqmOrigin::Exact
    }

    pub(super) fn same_exec_wqm(&self, a: Value, b: Value) -> bool {
        match (self.origin_of(a), self.origin_of(b)) {
            (WqmOrigin::Exact, WqmOrigin::Exact) => true,
            (WqmOrigin::WidenedFrom(e1), WqmOrigin::WidenedFrom(e2)) => e1 == e2,
            (WqmOrigin::WidenedChain(c1), WqmOrigin::WidenedChain(c2)) => c1 == c2,
            (WqmOrigin::Unknown, WqmOrigin::Unknown) => true,
            _ => false,
        }
    }

    /// Returns `true` when `x <= target` is proved across valid mask pairs
    /// (`const_zeros` <= any valid mask; checks precomputed `sub_cache` first
    /// for `s_wqm` sources, non-const `quad_uniform` masks, and entry `EXEC`,
    /// otherwise lazily caches the forward least-fixpoint `sub_defs` set in
    /// `dag_sub_cache`).
    pub(super) fn sub_of(&self, x: Value, target: Value) -> bool {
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
            .borrow_mut()
            .entry(target)
            .or_insert_with(|| {
                compute_dag_sub_of_target(
                    target,
                    self.wave64,
                    &self.pair_hi,
                    &self.const_zeros,
                    &self.dom_info,
                    &self.sub_defs,
                    &self.rev_sub_defs,
                )
            })
            .contains(&x)
    }

    /// Returns a quad-uniform faithful mask `Q` (`self.quad_uniform.contains(&Q)`
    /// and `faithful_masks.contains(&Q)`) such that `exec == Q || self.sub_of(exec, Q)`,
    /// preferring `exec` itself if `exec` is quad-uniform and faithful, else the
    /// widest enclosing `Q` (e.g., `s_wqm(all_active)` or `s_wqm(E1)`).
    pub(super) fn enclosing_quad_uniform(
        &self,
        exec: Value,
        faithful_masks: &HashSet<Value>,
    ) -> Option<Value> {
        let is_valid_qu = |q: Value| -> bool {
            self.quad_uniform.contains(&q)
                && faithful_masks.contains(&q)
                && (!self.wave64
                    || self
                        .pair_hi
                        .get(&q)
                        .is_some_and(|hi| faithful_masks.contains(hi)))
        };
        if is_valid_qu(exec) {
            return Some(exec);
        }
        let mut cands: Vec<Value> = self
            .quad_uniform
            .iter()
            .copied()
            .filter(|&q| is_valid_qu(q) && self.sub_of(exec, q))
            .collect();
        if cands.is_empty() {
            return None;
        }
        cands.sort_by_key(|v| v.0);
        cands
            .iter()
            .copied()
            .find(|&q| {
                !cands
                    .iter()
                    .any(|&other| other != q && self.sub_of(q, other) && !self.sub_of(other, q))
            })
            .or_else(|| cands.first().copied())
    }

    pub(super) fn returning_atomic_allowed(
        &self,
        exact_chain: &[Value],
        atomic_dst: Option<Value>,
    ) -> bool {
        exact_chain.iter().all(|m| self.all_active.contains(m))
            || atomic_dst.is_some_and(|dst| self.allowed_returning_atomic_dsts.contains(&dst))
    }

    /// Pre-dispatch gate for Fragment exports, stores, and non-scratch atomics.
    pub(super) fn check_fragment_side_effect(
        &self,
        defined: &HashSet<Value>,
        inst: &Inst,
    ) -> Result<(), crate::ShaderError> {
        let name = inst.name();
        let is_side_effect = name == "exp"
            || ((name.contains("_store") || name.contains("_atomic"))
                && !name.starts_with("scratch_"));
        if !is_side_effect {
            return Ok(());
        }
        let Some(exec_value) = inst.read(Reg::S(crate::ir::EXEC)) else {
            return Ok(());
        };
        if self
            .exec_known_zero_sites
            .contains(&(inst.machine.offset, exec_value))
        {
            return Ok(());
        }
        let atomic_dst = is_returning_atomic(inst).then(|| returning_atomic_dst(inst));
        let atomic_ok = |exact_chain: &[Value]| -> bool {
            match atomic_dst {
                None => true,
                Some(dst) => self.returning_atomic_allowed(exact_chain, dst),
            }
        };
        match self.origin_of(exec_value) {
            WqmOrigin::Exact => Ok(()),
            WqmOrigin::WidenedFrom(exact) if defined.contains(&exact) && atomic_ok(&[exact]) => {
                Ok(())
            }
            WqmOrigin::WidenedChain(chain)
                if chain.values().iter().all(|m| defined.contains(m))
                    && atomic_ok(chain.values()) =>
            {
                Ok(())
            }
            WqmOrigin::WidenedFrom(_)
            | WqmOrigin::WidenedChain(_)
            | WqmOrigin::Top
            | WqmOrigin::Unknown => Err(crate::ShaderError::Unsupported {
                offset: inst.machine.offset,
                what: "side effect in wqm",
            }),
        }
    }
}

pub(super) fn returning_atomic_dst(inst: &Inst) -> Option<Value> {
    inst.writes
        .iter()
        .find(|(r, _)| matches!(r, Reg::V(_)))
        .map(|(_, v)| *v)
}

pub(super) fn is_returning_atomic(inst: &Inst) -> bool {
    inst.name().contains("_atomic")
        && match &inst.fields {
            Fields::Buffer { cache, .. }
            | Fields::Flat { cache, .. }
            | Fields::Image { cache, .. } => cache.glc,
            _ => false,
        }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WqmMode {
    ScalarInt,
    IntToMask,
    LaneBool,
}

pub(super) fn wqm_mode(
    inst: &Inst,
    program: &Program,
    types: &HashMap<Value, super::alu_spec::Ty>,
    mask_high: &HashSet<Value>,
) -> WqmMode {
    let sources = super::operands(inst);
    let src_is_lane_bool = match inst.name() {
        "s_wqm_b32" => sources.first().is_some_and(|op| {
            matches!(*op, Operand::Scalar { code, dwords: 1 }
            if code != crate::ir::EXEC + 1
                && code != crate::ir::VCC + 1
                && inst.read(Reg::S(code)).is_some_and(|v| {
                    types.get(&v).copied() == Some(super::alu_spec::Ty::Bool)
                        && !mask_high.contains(&v)
                }))
        }),
        "s_wqm_b64" => sources
            .first()
            .is_some_and(|op| super::bool_pair(inst, op, types)),
        _ => false,
    };
    if src_is_lane_bool {
        return WqmMode::LaneBool;
    }
    if inst.writes.iter().any(|(reg, _)| {
        is_exec_reg(*reg)
            || (!program.wave64 && *reg == Reg::S(crate::ir::VCC))
            || (inst.name() == "s_wqm_b64" && is_vcc_reg(*reg))
    }) {
        WqmMode::IntToMask
    } else {
        WqmMode::ScalarInt
    }
}

pub(super) fn has_lane_wqm(
    program: &Program,
    types: &HashMap<Value, super::alu_spec::Ty>,
    mask_high: &HashSet<Value>,
) -> bool {
    program.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        matches!(inst.name(), "s_wqm_b32" | "s_wqm_b64")
            && wqm_mode(inst, program, types, mask_high) == WqmMode::LaneBool
    })
}

pub(super) fn has_scalar_wqm(
    program: &Program,
    types: &HashMap<Value, super::alu_spec::Ty>,
    mask_high: &HashSet<Value>,
) -> bool {
    program.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        matches!(inst.name(), "s_wqm_b32" | "s_wqm_b64")
            && wqm_mode(inst, program, types, mask_high) != WqmMode::LaneBool
    })
}

fn compute_whole_quads(local_size: Option<[u32; 3]>) -> bool {
    local_size.is_some_and(|[x, y, z]| {
        let total = u64::from(x) * u64::from(y) * u64::from(z);
        total != 0 && total % 4 == 0
    })
}

fn is_zero_op(src: &[Operand], i: usize) -> bool {
    matches!(
        src.get(i),
        Some(
            Operand::Const(128)
                | Operand::Literal(0)
                | Operand::Scalar {
                    code: crate::gfx10::NULL,
                    ..
                }
        )
    )
}

fn is_exec_masked_mask_writer(inst: &Inst) -> bool {
    let name = inst.name();
    name.starts_with("v_cmpx_") || is_vcc_compare(inst) || super::wide::is_carry_op(name)
}

#[derive(Clone, Copy)]
pub(super) enum DefSite {
    Input,
    Phi(usize),
    Inst(usize, usize),
}

#[derive(Clone, Default)]
pub(super) struct DomInfo {
    reachable: Vec<bool>,
    preds: Vec<Vec<usize>>,
    doms: Vec<Vec<bool>>,
    def_sites: HashMap<Value, DefSite>,
}

impl DomInfo {
    fn compute(program: &Program) -> Self {
        let n = program.blocks.len();
        let (mut reachable, mut preds) = (vec![false; n], vec![Vec::new(); n]);
        if n > 0 {
            reachable[0] = true;
            let mut stack = vec![0usize];
            while let Some(b) = stack.pop() {
                for t in program.blocks[b]
                    .exit
                    .successors()
                    .into_iter()
                    .filter(|&t| t < n)
                {
                    preds[t].push(b);
                    if !reachable[t] {
                        reachable[t] = true;
                        stack.push(t);
                    }
                }
            }
        }
        let mut doms: Vec<Vec<bool>> = (0..n)
            .map(|b| {
                let mut row = vec![reachable[b] && b != 0; n];
                row[b] = true;
                row
            })
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..n {
                if !reachable[b] {
                    continue;
                }
                let mut next = vec![true; n];
                let mut any = false;
                for &p in preds[b].iter().filter(|&&p| reachable[p]) {
                    any = true;
                    next.iter_mut()
                        .zip(&doms[p])
                        .for_each(|(dst, &d)| *dst &= d);
                }
                next[b] = true;
                if any && next != doms[b] {
                    doms[b] = next;
                    changed = true;
                }
            }
        }
        let mut def_sites = HashMap::new();
        for &(_, v) in &program.inputs {
            def_sites.insert(v, DefSite::Input);
        }
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                def_sites.insert(phi.value, DefSite::Phi(bi));
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    def_sites.insert(v, DefSite::Inst(bi, ii));
                }
            }
        }
        Self {
            reachable,
            preds,
            doms,
            def_sites,
        }
    }

    fn block_dominates(&self, a: usize, b: usize) -> bool {
        self.doms
            .get(b)
            .and_then(|d| d.get(a))
            .copied()
            .unwrap_or(false)
    }

    fn def_dom_at(&self, v: Value, use_bi: usize, use_ii: Option<usize>) -> bool {
        let (def_bi, same_blk_ok) = match self.def_sites.get(&v).copied() {
            Some(DefSite::Input) => return true,
            Some(DefSite::Phi(db)) => (db, use_ii.is_some()),
            Some(DefSite::Inst(db, di)) => (db, use_ii.is_some_and(|ui| di < ui)),
            None => return false,
        };
        self.reachable.get(def_bi).copied().unwrap_or(false)
            && self.block_dominates(def_bi, use_bi)
            && (def_bi != use_bi || same_blk_ok)
    }
}
