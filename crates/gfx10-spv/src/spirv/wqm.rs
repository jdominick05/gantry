//! Whole-quad mode (`s_wqm_*`), active-mask, subset (`sub_of`), and
//! [`WqmOrigin`] analysis for `Stage::Fragment` side-effect gating and
//! lowering.

use super::exec::{is_vcc_compare, pruned_greatest_fixpoint};
use super::{is_exec_reg, is_vcc_reg};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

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

fn is_all_ones_op(src: &[Operand], i: usize) -> bool {
    matches!(src.get(i), Some(Operand::Const(193)))
}

fn is_all_ones_mask_op(src: &[Operand], i: usize, wave64: bool) -> bool {
    is_all_ones_op(src, i) || (!wave64 && matches!(src.get(i), Some(Operand::Literal(u32::MAX))))
}

fn write_pairs(inst: &Inst) -> Vec<(Reg, Value, Option<Value>)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < inst.writes.len() {
        let (r, v) = inst.writes[i];
        if r == Reg::Scc {
            i += 1;
            continue;
        }
        let hi = match (r, inst.writes.get(i + 1)) {
            (Reg::S(c), Some(&(Reg::S(c2), v2))) if c2 == c + 1 => {
                i += 2;
                Some(v2)
            }
            _ => {
                i += 1;
                None
            }
        };
        out.push((r, v, hi));
    }
    out
}

fn low_mask_write_allowed(reg: Reg, wave64: bool) -> bool {
    match reg {
        Reg::S(c) if !wave64 && (c == crate::ir::EXEC + 1 || c == crate::ir::VCC + 1) => false,
        Reg::S(_) => true,
        _ => false,
    }
}

/// Reads the low mask dword `Value` of explicit SOP operand `i`, enforcing
/// wave64 pair matching (`pair_hi`) and wave32 `!mask_high` / non-high-reg
/// invariants.
fn mask_src_value(
    inst: &Inst,
    src: &[Operand],
    i: usize,
    wave64: bool,
    is_b32: bool,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
) -> Option<Value> {
    let &Operand::Scalar { code, dwords } = src.get(i)? else {
        return None;
    };
    if is_b32 {
        if wave64 || dwords != 1 || code == crate::ir::EXEC + 1 || code == crate::ir::VCC + 1 {
            return None;
        }
        let v = inst.read(Reg::S(code))?;
        (!mask_high.contains(&v)).then_some(v)
    } else {
        if dwords != 2 {
            return None;
        }
        let lo = inst.read(Reg::S(code))?;
        if wave64 {
            let hi = code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))?;
            (pair_hi.get(&lo) == Some(&hi)).then_some(lo)
        } else {
            (!mask_high.contains(&lo)).then_some(lo)
        }
    }
}

fn mask_exec_in(inst: &Inst, wave64: bool, pair_hi: &HashMap<Value, Value>) -> Option<Value> {
    let lo = inst.read(Reg::S(crate::ir::EXEC))?;
    if wave64 {
        let hi = inst.read(Reg::S(crate::ir::EXEC + 1))?;
        (pair_hi.get(&lo) == Some(&hi)).then_some(lo)
    } else {
        Some(lo)
    }
}

fn push_low_writes(
    inst: &Inst,
    wave64: bool,
    pair_hi: Option<&HashMap<Value, Value>>,
    out: &mut Vec<Value>,
) {
    for (r, w, _) in write_pairs(inst) {
        if low_mask_write_allowed(r, wave64)
            && pair_hi.is_none_or(|ph| !wave64 || ph.contains_key(&w))
        {
            out.push(w);
        }
    }
}

fn push_saveexec_writes(
    inst: &Inst,
    wave64: bool,
    pair_hi: Option<&HashMap<Value, Value>>,
    exec_ok: bool,
    saved_ok: bool,
    out: &mut Vec<Value>,
) {
    for (r, w, _) in write_pairs(inst) {
        if !low_mask_write_allowed(r, wave64)
            || pair_hi.is_some_and(|ph| wave64 && !ph.contains_key(&w))
        {
            continue;
        }
        if (is_exec_reg(r) && exec_ok) || (!is_exec_reg(r) && saved_ok) {
            out.push(w);
        }
    }
}

fn is_b32_sop(name: &str) -> bool {
    name.ends_with("_b32")
}

fn is_modeled_mask_sop(name: &str, wave64: bool) -> bool {
    let b32_ok = !wave64;
    if let Some((_, is_b32)) = super::exec::saveexec_op(name) {
        return !is_b32 || b32_ok;
    }
    match name {
        "s_mov_b64" | "s_not_b64" | "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64"
        | "s_orn2_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_cselect_b64"
        | "s_wqm_b64" | "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64" => true,
        "s_mov_b32" | "s_not_b32" | "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32"
        | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_cselect_b32"
        | "s_wqm_b32" | "s_andn1_wrexec_b32" | "s_andn2_wrexec_b32" => b32_ok,
        _ => false,
    }
}

/// For `program.wave64`, computes valid 64-bit mask `(lo, hi)` pairs via a
/// closed pruned greatest fixpoint so mismatched/partial upper-dword writes or
/// seedless phi cycles can never pass as a valid 64-bit mask pair.
fn compute_pair_hi(program: &Program, ep: bool) -> HashMap<Value, Value> {
    if !program.wave64 {
        return HashMap::new();
    }
    let mut seeds = HashMap::new();
    if let (Some(&(_, lo)), Some(&(_, hi))) = (
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::S(crate::ir::EXEC)),
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::S(crate::ir::EXEC + 1)),
    ) {
        seeds.insert(lo, hi);
    }

    let entry_pair = |reg: Reg, map: &HashMap<Value, Value>| -> Option<(Value, Value)> {
        let Reg::S(c) = reg else {
            return None;
        };
        let lo = program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::S(c))
            .map(|&(_, v)| v)?;
        let hi = program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::S(c + 1))
            .map(|&(_, v)| v)?;
        (map.get(&lo) == Some(&hi)).then_some((lo, hi))
    };

    // Collect candidate phi pairs `(p_lo, p_hi)` for `(Reg::S(c), Reg::S(c + 1))`.
    let mut phi_pairs: Vec<(usize, &crate::ir::Phi, &crate::ir::Phi)> = Vec::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for p_lo in &block.phis {
            let Reg::S(c) = p_lo.reg else {
                continue;
            };
            if c == crate::ir::M0 {
                continue;
            }
            let Some(hi_reg) = c.checked_add(1).map(Reg::S) else {
                continue;
            };
            let Some(p_hi) = block.phis.iter().find(|p| p.reg == hi_reg) else {
                continue;
            };
            if p_lo.args.len() != p_hi.args.len() {
                continue;
            }
            if !p_lo.args.is_empty() || (ep && bi == 0 && entry_pair(p_lo.reg, &seeds).is_some()) {
                phi_pairs.push((bi, p_lo, p_hi));
            }
        }
    }

    let mut active_phis: HashSet<(Value, Value)> = phi_pairs
        .iter()
        .map(|&(_, lo, hi)| (lo.value, hi.value))
        .collect();

    let phi_all =
        |bi: usize, p_lo: &crate::ir::Phi, p_hi: &crate::ir::Phi, map: &HashMap<Value, Value>| {
            (!(ep && bi == 0) || entry_pair(p_lo.reg, map).is_some())
                && !p_lo.args.is_empty()
                && p_lo.args.iter().zip(&p_hi.args).all(|(&a_lo, &a_hi)| {
                    (a_lo == p_lo.value && a_hi == p_hi.value) || map.get(&a_lo) == Some(&a_hi)
                })
        };

    let step_inst =
        |inst: &Inst, premise: &HashMap<Value, Value>, out: &mut Vec<(Value, Value)>| {
            let name = inst.name();
            if is_exec_masked_mask_writer(inst) {
                let exec_ok = inst
                    .read(Reg::S(crate::ir::EXEC))
                    .zip(inst.read(Reg::S(crate::ir::EXEC + 1)))
                    .is_some_and(|(lo, hi)| premise.get(&lo) == Some(&hi));
                if exec_ok {
                    for (r, lo, hi) in write_pairs(inst) {
                        if matches!(r, Reg::S(_))
                            && let Some(hi) = hi
                        {
                            out.push((lo, hi));
                        }
                    }
                }
                return;
            }
            let Fields::Sop { src, .. } = &inst.fields else {
                return;
            };
            if !is_modeled_mask_sop(name, true) {
                return;
            }
            let op_ok = |i: usize| -> bool {
                if is_zero_op(src, i) || is_all_ones_op(src, i) {
                    return true;
                }
                let Some(&Operand::Scalar { code, dwords: 2 }) = src.get(i) else {
                    return false;
                };
                inst.read(Reg::S(code))
                    .zip(code.checked_add(1).and_then(|c| inst.read(Reg::S(c))))
                    .is_some_and(|(lo, hi)| premise.get(&lo) == Some(&hi))
            };
            let exec_ok = inst
                .read(Reg::S(crate::ir::EXEC))
                .zip(inst.read(Reg::S(crate::ir::EXEC + 1)))
                .is_some_and(|(lo, hi)| premise.get(&lo) == Some(&hi));
            match name {
                "s_mov_b64" | "s_not_b64" | "s_wqm_b64" => {
                    if op_ok(0) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_and_b64" => {
                    if is_zero_op(src, 0) || is_zero_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_or_b64" => {
                    if is_all_ones_op(src, 0) || is_all_ones_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_andn2_b64" => {
                    if is_zero_op(src, 0) || is_all_ones_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_orn2_b64" => {
                    if is_all_ones_op(src, 0) || is_zero_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_nand_b64" => {
                    if is_zero_op(src, 0) || is_zero_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_nor_b64" => {
                    if is_all_ones_op(src, 0) || is_all_ones_op(src, 1) || (op_ok(0) && op_ok(1)) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_xor_b64" | "s_xnor_b64" | "s_cselect_b64" => {
                    if op_ok(0) && op_ok(1) {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                _ if matches!(super::exec::saveexec_op(name), Some((_, false))) => {
                    let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                    let exec_new_ok = (exec_ok && op_ok(0))
                        || match op {
                            super::exec::SaveExecOp::And
                            | super::exec::SaveExecOp::AndN2
                            | super::exec::SaveExecOp::Nand
                            | super::exec::SaveExecOp::OrN1 => is_zero_op(src, 0),
                            super::exec::SaveExecOp::Or
                            | super::exec::SaveExecOp::OrN2
                            | super::exec::SaveExecOp::Nor
                            | super::exec::SaveExecOp::AndN1 => is_all_ones_op(src, 0),
                            super::exec::SaveExecOp::Xor | super::exec::SaveExecOp::Xnor => false,
                        };
                    for (r, lo, hi) in write_pairs(inst) {
                        if let Some(hi) = hi {
                            if is_exec_reg(r) {
                                if exec_new_ok {
                                    out.push((lo, hi));
                                }
                            } else if exec_ok {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_andn1_wrexec_b64" => {
                    let ok = is_all_ones_op(src, 0) || (exec_ok && op_ok(0));
                    if ok {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                "s_andn2_wrexec_b64" => {
                    let ok = is_zero_op(src, 0) || (exec_ok && op_ok(0));
                    if ok {
                        for (r, lo, hi) in write_pairs(inst) {
                            if matches!(r, Reg::S(_))
                                && let Some(hi) = hi
                            {
                                out.push((lo, hi));
                            }
                        }
                    }
                }
                _ => {}
            }
        };

    let mut map = HashMap::new();
    let mut reached = HashMap::new();
    let mut out = Vec::new();
    loop {
        map.clear();
        map.extend(seeds.iter().map(|(&k, &v)| (k, v)));
        map.extend(active_phis.iter().copied());
        while {
            let mut ch = false;
            for &(bi, p_lo, p_hi) in &phi_pairs {
                if active_phis.contains(&(p_lo.value, p_hi.value)) && phi_all(bi, p_lo, p_hi, &map)
                {
                    ch |= map.insert(p_lo.value, p_hi.value) != Some(p_hi.value);
                }
            }
            for block in &program.blocks {
                for inst in &block.insts {
                    out.clear();
                    step_inst(inst, &map, &mut out);
                    for (lo, hi) in out.drain(..) {
                        ch |= map.insert(lo, hi) != Some(hi);
                    }
                }
            }
            ch
        } {}

        reached.clear();
        reached.extend(seeds.iter().map(|(&k, &v)| (k, v)));
        while {
            let mut ch = false;
            for &(bi, p_lo, p_hi) in &phi_pairs {
                let key = (p_lo.value, p_hi.value);
                if active_phis.contains(&key)
                    && map.get(&p_lo.value) == Some(&p_hi.value)
                    && ((ep && bi == 0 && entry_pair(p_lo.reg, &reached).is_some())
                        || p_lo
                            .args
                            .iter()
                            .zip(&p_hi.args)
                            .any(|(&a_lo, &a_hi)| reached.get(&a_lo) == Some(&a_hi)))
                {
                    ch |= reached.insert(p_lo.value, p_hi.value) != Some(p_hi.value);
                }
            }
            for block in &program.blocks {
                for inst in &block.insts {
                    out.clear();
                    step_inst(inst, &reached, &mut out);
                    for (lo, hi) in out.drain(..) {
                        if map.get(&lo) == Some(&hi) {
                            ch |= reached.insert(lo, hi) != Some(hi);
                        }
                    }
                }
            }
            ch
        } {}

        let mut pruned = false;
        for &(bi, p_lo, p_hi) in &phi_pairs {
            let key = (p_lo.value, p_hi.value);
            if active_phis.contains(&key)
                && (reached.get(&p_lo.value) != Some(&p_hi.value) || !phi_all(bi, p_lo, p_hi, &map))
            {
                pruned |= active_phis.remove(&key);
            }
        }
        if !pruned {
            return map;
        }
    }
}

fn compute_const_zeros(
    program: &Program,
    ep: bool,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
) -> HashSet<Value> {
    let wave64 = program.wave64;
    let empty_seeds = HashSet::new();
    let mut set = pruned_greatest_fixpoint(program, ep, &empty_seeds, |inst, premise, out| {
        let name = inst.name();
        if is_exec_masked_mask_writer(inst) {
            if mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v)) {
                push_low_writes(inst, wave64, None, out);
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
        let is_z =
            |i: usize| is_zero_op(src, i) || src_val(i).is_some_and(|v| premise.contains(&v));
        match name {
            "s_mov_b32" | "s_mov_b64" | "s_wqm_b32" | "s_wqm_b64" if is_z(0) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_not_b32" | "s_not_b64" if is_all_ones_mask_op(src, 0, wave64) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_and_b32" | "s_and_b64" if is_z(0) || is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_andn2_b32" | "s_andn2_b64" if is_z(0) || is_all_ones_mask_op(src, 1, wave64) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_or_b32" | "s_or_b64" | "s_cselect_b32" | "s_cselect_b64" if is_z(0) && is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_nand_b32" | "s_nand_b64"
                if is_all_ones_mask_op(src, 0, wave64) && is_all_ones_mask_op(src, 1, wave64) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_nor_b32" | "s_nor_b64"
                if is_all_ones_mask_op(src, 0, wave64) || is_all_ones_mask_op(src, 1, wave64) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_xnor_b32" | "s_xnor_b64"
                if (is_all_ones_mask_op(src, 0, wave64) && is_z(1))
                    || (is_z(0) && is_all_ones_mask_op(src, 1, wave64)) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_xor_b32" | "s_xor_b64"
                if (is_z(0) && is_z(1))
                    || (is_all_ones_mask_op(src, 0, wave64)
                        && is_all_ones_mask_op(src, 1, wave64))
                    || src_val(0).zip(src_val(1)).is_some_and(|(a, b)| a == b) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            _ if super::exec::saveexec_op(name).is_some() => {
                let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                let exec_z =
                    mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v));
                let exec_new_z = match op {
                    super::exec::SaveExecOp::And => exec_z || is_z(0),
                    super::exec::SaveExecOp::Or | super::exec::SaveExecOp::Xor => exec_z && is_z(0),
                    super::exec::SaveExecOp::AndN2 => is_z(0),
                    super::exec::SaveExecOp::Nor => is_all_ones_mask_op(src, 0, wave64),
                    super::exec::SaveExecOp::Xnor => exec_z && is_all_ones_mask_op(src, 0, wave64),
                    super::exec::SaveExecOp::AndN1 => exec_z || is_all_ones_mask_op(src, 0, wave64),
                    super::exec::SaveExecOp::OrN2
                    | super::exec::SaveExecOp::Nand
                    | super::exec::SaveExecOp::OrN1 => false,
                };
                push_saveexec_writes(inst, wave64, None, exec_new_z, exec_z, out);
            }
            "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64"
                if mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v))
                    || is_all_ones_mask_op(src, 0, wave64) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" if is_z(0) => {
                push_low_writes(inst, wave64, None, out);
            }
            _ => {}
        }
    });
    if wave64 {
        set.retain(|v| pair_hi.contains_key(v));
    }
    set
}

fn compute_const_all_ones(
    program: &Program,
    ep: bool,
    const_zeros: &HashSet<Value>,
    mask_high: &HashSet<Value>,
    pair_hi: &HashMap<Value, Value>,
) -> HashSet<Value> {
    let wave64 = program.wave64;
    let empty_seeds = HashSet::new();
    let mut set = pruned_greatest_fixpoint(program, ep, &empty_seeds, |inst, premise, out| {
        let Fields::Sop { src, .. } = &inst.fields else {
            return;
        };
        let name = inst.name();
        if !is_modeled_mask_sop(name, wave64) {
            return;
        }
        let b32 = is_b32_sop(name);
        let src_val = |i: usize| mask_src_value(inst, src, i, wave64, b32, mask_high, pair_hi);
        let is_z =
            |i: usize| is_zero_op(src, i) || src_val(i).is_some_and(|v| const_zeros.contains(&v));
        let is_ones = |i: usize| {
            is_all_ones_mask_op(src, i, wave64) || src_val(i).is_some_and(|v| premise.contains(&v))
        };
        match name {
            "s_mov_b32" | "s_mov_b64" | "s_wqm_b32" | "s_wqm_b64" if is_ones(0) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_not_b32" | "s_not_b64" if is_z(0) => push_low_writes(inst, wave64, None, out),
            "s_and_b32" | "s_and_b64" | "s_cselect_b32" | "s_cselect_b64"
                if is_ones(0) && is_ones(1) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_or_b32" | "s_or_b64" if is_ones(0) || is_ones(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_andn2_b32" | "s_andn2_b64" if is_ones(0) && is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_orn2_b32" | "s_orn2_b64" if is_ones(0) || is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_xor_b32" | "s_xor_b64" if (is_ones(0) && is_z(1)) || (is_z(0) && is_ones(1)) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_nand_b32" | "s_nand_b64" if is_z(0) || is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_nor_b32" | "s_nor_b64" if is_z(0) && is_z(1) => {
                push_low_writes(inst, wave64, None, out);
            }
            "s_xnor_b32" | "s_xnor_b64"
                if (is_z(0) && is_z(1))
                    || (is_ones(0) && is_ones(1))
                    || src_val(0).zip(src_val(1)).is_some_and(|(a, b)| a == b) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            _ if super::exec::saveexec_op(name).is_some() => {
                let (op, _) = super::exec::saveexec_op(name).expect("checked above");
                let eo = mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v));
                let ez =
                    mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| const_zeros.contains(&v));
                let s0_z = is_z(0);
                let s0_1 = is_ones(0);
                let exec_new_ones = match op {
                    super::exec::SaveExecOp::And => eo && s0_1,
                    super::exec::SaveExecOp::Or => eo || s0_1,
                    super::exec::SaveExecOp::Xor => (eo && s0_z) || (ez && s0_1),
                    super::exec::SaveExecOp::AndN2 => s0_1 && ez,
                    super::exec::SaveExecOp::OrN2 => s0_1 || ez,
                    super::exec::SaveExecOp::Nand => s0_z || ez,
                    super::exec::SaveExecOp::Nor => s0_z && ez,
                    super::exec::SaveExecOp::Xnor => (eo && s0_1) || (ez && s0_z),
                    super::exec::SaveExecOp::AndN1 => s0_z && eo,
                    super::exec::SaveExecOp::OrN1 => s0_z || eo,
                };
                push_saveexec_writes(inst, wave64, None, exec_new_ones, eo, out);
            }
            "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64"
                if mask_exec_in(inst, wave64, pair_hi).is_some_and(|v| premise.contains(&v))
                    && is_z(0) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64"
                if is_ones(0)
                    && mask_exec_in(inst, wave64, pair_hi)
                        .is_some_and(|v| const_zeros.contains(&v)) =>
            {
                push_low_writes(inst, wave64, None, out);
            }
            _ => {}
        }
    });
    if wave64 {
        set.retain(|v| pair_hi.contains_key(v));
    }
    set
}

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
fn compute_sub_of_target(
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

fn build_negated_of(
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

fn build_sub_defs(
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

struct SupEnv<'a> {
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
    fn new(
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

    fn compute_sup_of_target(&self, l: Value) -> HashSet<Value> {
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

#[cfg(test)]
pub(super) fn test_dom_info(program: &Program) -> DomInfo {
    DomInfo::compute(program)
}

#[cfg(test)]
pub(super) fn test_build_rev_sub_defs(
    sub_defs: &HashMap<Value, SubDef>,
) -> HashMap<Value, Vec<Value>> {
    build_rev_sub_defs(sub_defs)
}

#[cfg(test)]
pub(super) fn test_compute_dag_sub_of_target(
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
pub(super) fn test_dag_sub_of_with(
    sub_defs: &HashMap<Value, SubDef>,
    const_zeros: &HashSet<Value>,
    dom_info: &DomInfo,
    v: Value,
    target: Value,
) -> bool {
    let mut memo = HashMap::new();
    dag_sub_of_with(sub_defs, const_zeros, dom_info, v, target, &mut memo)
}

fn build_rev_sub_defs(sub_defs: &HashMap<Value, SubDef>) -> HashMap<Value, Vec<Value>> {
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
fn compute_dag_sub_of_target(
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
fn compute_wqm_origins(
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

fn compute_quad_uniform(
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

fn compute_exec_known_zero_sites(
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
            let Some(dst_val) = returning_atomic_dst(inst) else {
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
                || returning_atomic_dst_dead(program, dst_val)
                || returning_atomic_dst_exact_only(program, wqm, exact_chain, dst_val)
            {
                allowed.insert(dst_val);
            }
        }
    }
    allowed
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn analyze_wqm(
    program: &Program,
    stage: super::Stage,
    ep: bool,
) -> Result<WqmState, crate::ShaderError> {
    let is_graphics = matches!(stage, super::Stage::Vertex | super::Stage::Fragment);
    let mask_high = super::exec::mask_high_values(program, is_graphics);
    let types = super::alu_spec::value_types(program, &HashSet::new(), is_graphics, &mask_high);
    analyze_wqm_with(program, stage, ep, None, &mask_high, &types)
}

pub(super) fn analyze_wqm_with(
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
