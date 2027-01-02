//! Dominator-aware dead-old-lane analysis for `EXEC`-masked VGPR writes.
//!
//! When a VGPR write `value` is emitted under a narrowed `EXEC` mask `M`,
//! `select_write` normally emits `OpSelect(M, new_id, old_id)` (plus any
//! coercion `OpBitcast` of `old_id`) to preserve `old_id` on `!M` lanes.
//!
//! This pass identifies values whose `!M` lanes are provably never observed
//! anywhere in the program so `select_write` can write/alias `new_id` directly.
//!
//! A candidate `(bi, def_ii, reg, value)` under `M_def` is accepted iff ALL of:
//! - `uses_exec && !efem_entry_exec && !movrel_used`.
//! - `value` is not already all-active, not a pointer/pc-rel/protected/
//!   decorated value, not a Fragment returning atomic (`finish_vector_masked`
//!   selects on an explicit `exec_guard` rather than `EXEC`), and not used as
//!   a `pc_rel` dead-old-dst replacement.
//! - `value` has NO uses in any `OpPhi`, and every instruction use `(ubi, uii)`
//!   is either strictly later in the same basic block (`ubi == bi && uii > def_ii`)
//!   or in a block `ubi` strictly dominated by `bi` (`dominators.dominates(bi, ubi)`).
//! - For every read `(ureg, uval)` with `uval == value` at `use_inst`:
//!   - `ureg` must be a VGPR `Reg::V(r)`.
//!   - If `use_inst` writes `Reg::V(r)` to `dst_u`, then either `dst_u` is
//!     itself in `dead_old_lanes`, or (within the same block `ubi == bi`)
//!     `old_override` forwarding can soundly pass `old_0` on `!M_use`.
//!   - If `value` is read as an operand (i.e. not overwritten in `r`, or
//!     `uses_destination(program, use_inst, r)` is true), then `use_inst` must
//!     be on the strictly lane-local / `EXEC`-guarded allowlist, its `EXEC`
//!     mask `M_use` must be provably a subset of `M_def` (in both halves for
//!     wave64) via the acyclic inter-block mask DAG (loop-header phis are left
//!     unconstrained so loop back-edge widening stays conservative), and for
//!     guarded memory/LDS/image consumers `memory_guard_needed(program, use_inst)`
//!     must be true.
//!
//! Because every allowed dependency goes strictly forward along the dominator
//! tree (or strictly forward inside a single block), a single dominator-tree
//! postorder pass (with reverse instruction order within each block) computes
//! the exact greatest fixpoint in linear time.

use super::*;
use crate::spirv::wqm::is_returning_atomic;
use std::collections::HashSet;

#[derive(Clone, Copy)]
enum MaskNode {
    /// `dst ⊆ a` (e.g. `s_andn2`, `s_and` with a constant, `v_cmp_*`).
    Sub(Value),
    /// `dst ⊆ a` AND `dst ⊆ b` (i.e. `a & b`).
    And(Value, Value),
    /// `dst ⊆ p` whenever BOTH `a ⊆ p` AND `b ⊆ p` (i.e. `a | b`, `a ^ b`).
    Join(Value, Value),
}

enum SrcMask {
    /// Known scalar dword value.
    Val(Value),
    /// Provably zero (`Const(128)` or `Literal(0)`).
    Zero,
    /// Unknown / possibly non-zero constant (cannot bound from above).
    Opaque,
}

/// Acyclic inter-block mask subset DAG over SSA scalar mask dwords.
struct MaskGraph {
    rep: HashMap<Value, Value>,
    nodes: HashMap<Value, MaskNode>,
    multi_joins: HashMap<Value, Vec<Value>>,
    zeros: HashSet<Value>,
    /// In wave64, validated whole-mask `(lo -> hi)` pairs matching the
    /// emitter's single-boolean mask lowering (`wave/logic.rs`). Split-half
    /// pairs assembled by `s_mov_b32` are excluded so `_b64` ops never record
    /// unsound `hi` edges.
    pair_hi: HashMap<Value, Value>,
    /// Whether the program writes `EXEC_LO` / `EXEC_HI` independently.
    split_wave64_exec: bool,
}

impl MaskGraph {
    fn new(program: &Program, split_wave64_exec: bool) -> Self {
        let mut pair_hi = HashMap::new();
        if program.wave64 && !split_wave64_exec {
            let exec_lo = Reg::S(crate::ir::EXEC);
            let exec_hi = Reg::S(crate::ir::EXEC + 1);
            if let (Some(&(_, lo)), Some(&(_, hi))) = (
                program.inputs.iter().find(|&&(r, _)| r == exec_lo),
                program.inputs.iter().find(|&&(r, _)| r == exec_hi),
            ) {
                pair_hi.insert(lo, hi);
            }
            for block in &program.blocks {
                if let (Some(lo), Some(hi)) = (
                    block
                        .phis
                        .iter()
                        .find(|p| p.reg == exec_lo)
                        .map(|p| p.value),
                    block
                        .phis
                        .iter()
                        .find(|p| p.reg == exec_hi)
                        .map(|p| p.value),
                ) {
                    pair_hi.insert(lo, hi);
                }
            }
        }
        Self {
            rep: HashMap::new(),
            nodes: HashMap::new(),
            multi_joins: HashMap::new(),
            zeros: HashSet::new(),
            pair_hi,
            split_wave64_exec,
        }
    }

    fn record_non_loop_phis(
        &mut self,
        block: &crate::ir::Block,
        reachable: &[bool],
        wave64: bool,
    ) {
        let active_preds: Vec<usize> = block
            .preds
            .iter()
            .enumerate()
            .filter_map(|(idx, &pred)| (pred < reachable.len() && reachable[pred]).then_some(idx))
            .collect();
        if active_preds.is_empty() {
            return;
        }
        for phi in &block.phis {
            if !matches!(phi.reg, Reg::S(_)) || phi.args.len() != block.preds.len() {
                continue;
            }
            let mut non_zero: Vec<Value> = Vec::with_capacity(active_preds.len());
            for &idx in &active_preds {
                let c = self.canon(phi.args[idx]);
                if c == phi.value {
                    non_zero.clear();
                    non_zero.push(phi.value);
                    break;
                }
                if !self.zeros.contains(&c) && !non_zero.contains(&c) {
                    non_zero.push(c);
                }
            }
            match non_zero.as_slice() {
                [] => {
                    self.zeros.insert(phi.value);
                }
                &[single] => {
                    if single != phi.value {
                        self.set_alias(phi.value, single);
                    }
                }
                &[a, b] => {
                    if a != phi.value && b != phi.value {
                        self.nodes.insert(phi.value, MaskNode::Join(a, b));
                    }
                }
                _ => {
                    if !non_zero.contains(&phi.value) {
                        self.multi_joins.insert(phi.value, non_zero);
                    }
                }
            }
        }
        if wave64 && !self.split_wave64_exec {
            for lo_phi in &block.phis {
                let Reg::S(code) = lo_phi.reg else {
                    continue;
                };
                if code % 2 != 0 || lo_phi.args.len() != block.preds.len() {
                    continue;
                }
                let Some(hi_phi) = block
                    .phis
                    .iter()
                    .find(|p| p.reg == Reg::S(code + 1) && p.args.len() == block.preds.len())
                else {
                    continue;
                };
                if self.pair_hi.contains_key(&lo_phi.value) {
                    continue;
                }
                let all_paired = active_preds
                    .iter()
                    .all(|&idx| self.is_valid_pair(lo_phi.args[idx], hi_phi.args[idx]));
                if all_paired {
                    self.record_pair(lo_phi.value, hi_phi.value);
                }
            }
        }
    }

    fn is_valid_pair(&self, lo: Value, hi: Value) -> bool {
        self.pair_hi.get(&lo) == Some(&hi)
    }

    fn record_pair(&mut self, lo: Value, hi: Value) {
        self.pair_hi.insert(lo, hi);
    }

    fn canon(&self, mut v: Value) -> Value {
        let mut steps = 0usize;
        let limit = self.rep.len();
        while let Some(&next) = self.rep.get(&v) {
            if next == v || steps >= limit {
                break;
            }
            v = next;
            steps += 1;
        }
        v
    }

    fn is_zero(&self, v: Value) -> bool {
        self.zeros.contains(&self.canon(v))
    }

    fn set_alias(&mut self, dst: Value, src: Value) {
        let s = self.canon(src);
        if self.zeros.contains(&s) {
            self.zeros.insert(dst);
        } else if dst != s {
            self.rep.insert(dst, s);
        }
    }

    fn set_sub(&mut self, dst: Value, src: Value) {
        let s = self.canon(src);
        if self.zeros.contains(&s) {
            self.zeros.insert(dst);
        } else if dst != s {
            self.nodes.insert(dst, MaskNode::Sub(s));
        }
    }

    fn set_and(&mut self, dst: Value, a: SrcMask, b: SrcMask) {
        match (a, b) {
            (SrcMask::Zero, _) | (_, SrcMask::Zero) => {
                self.zeros.insert(dst);
            }
            (SrcMask::Val(va), SrcMask::Val(vb)) => {
                let ca = self.canon(va);
                let cb = self.canon(vb);
                if self.zeros.contains(&ca) || self.zeros.contains(&cb) {
                    self.zeros.insert(dst);
                } else if ca == cb {
                    self.set_alias(dst, ca);
                } else if dst != ca && dst != cb {
                    self.nodes.insert(dst, MaskNode::And(ca, cb));
                }
            }
            (SrcMask::Val(v), SrcMask::Opaque) | (SrcMask::Opaque, SrcMask::Val(v)) => {
                self.set_sub(dst, v);
            }
            (SrcMask::Opaque, SrcMask::Opaque) => {}
        }
    }

    fn set_join(&mut self, dst: Value, a: SrcMask, b: SrcMask) {
        match (a, b) {
            (SrcMask::Zero, SrcMask::Zero) => {
                self.zeros.insert(dst);
            }
            (SrcMask::Zero, SrcMask::Val(v)) | (SrcMask::Val(v), SrcMask::Zero) => {
                self.set_alias(dst, v);
            }
            (SrcMask::Val(va), SrcMask::Val(vb)) => {
                let ca = self.canon(va);
                let cb = self.canon(vb);
                if self.zeros.contains(&ca) && self.zeros.contains(&cb) {
                    self.zeros.insert(dst);
                } else if self.zeros.contains(&ca) {
                    self.set_alias(dst, cb);
                } else if self.zeros.contains(&cb) {
                    self.set_alias(dst, ca);
                } else if ca == cb {
                    self.set_alias(dst, ca);
                } else if dst != ca && dst != cb {
                    self.nodes.insert(dst, MaskNode::Join(ca, cb));
                }
            }
            _ => {}
        }
    }

    fn set_andn2(&mut self, dst: Value, a: SrcMask, b: SrcMask) {
        match (a, b) {
            (SrcMask::Zero, _) => {
                self.zeros.insert(dst);
            }
            (SrcMask::Val(va), SrcMask::Zero) => self.set_alias(dst, va),
            (SrcMask::Val(va), _) => self.set_sub(dst, va),
            (SrcMask::Opaque, _) => {}
        }
    }

    fn set_mov(&mut self, dst: Value, src: SrcMask) {
        match src {
            SrcMask::Zero => {
                self.zeros.insert(dst);
            }
            SrcMask::Val(v) => self.set_alias(dst, v),
            SrcMask::Opaque => {}
        }
    }

    fn is_subset_dword(
        &self,
        sub: Value,
        sup: Value,
        memo: &mut HashMap<(Value, Value), bool>,
    ) -> bool {
        let mut visiting = HashSet::new();
        self.is_subset_dword_inner(sub, sup, memo, &mut visiting)
    }

    fn is_subset_dword_inner(
        &self,
        sub: Value,
        sup: Value,
        memo: &mut HashMap<(Value, Value), bool>,
        visiting: &mut HashSet<(Value, Value)>,
    ) -> bool {
        let s = self.canon(sub);
        let t = self.canon(sup);
        if s == t || self.is_zero(s) {
            return true;
        }
        if let Some(&cached) = memo.get(&(s, t)) {
            return cached;
        }
        // Guard against cycles in hand-built irreducible graphs so queries
        // conservatively return `false` without recursing indefinitely or
        // poisoning `memo`.
        if !visiting.insert((s, t)) {
            return false;
        }
        let ans = if let Some(&node) = self.nodes.get(&s) {
            match node {
                MaskNode::Sub(a) => self.is_subset_dword_inner(a, t, memo, visiting),
                MaskNode::And(a, b) => {
                    self.is_subset_dword_inner(a, t, memo, visiting)
                        || self.is_subset_dword_inner(b, t, memo, visiting)
                }
                MaskNode::Join(a, b) => {
                    self.is_subset_dword_inner(a, t, memo, visiting)
                        && self.is_subset_dword_inner(b, t, memo, visiting)
                }
            }
        } else if let Some(args) = self.multi_joins.get(&s) {
            args.iter()
                .all(|&a| self.is_subset_dword_inner(a, t, memo, visiting))
        } else {
            visiting.remove(&(s, t));
            return false;
        };
        visiting.remove(&(s, t));
        memo.insert((s, t), ans);
        ans
    }

    fn exec_mask_pair(&self, inst: &Inst, wave64: bool) -> Option<(Value, Option<Value>)> {
        let lo = self.canon(inst.read(Reg::S(crate::ir::EXEC))?);
        let hi = if wave64 {
            Some(self.canon(inst.read(Reg::S(crate::ir::EXEC + 1))?))
        } else {
            None
        };
        Some((lo, hi))
    }

    fn exec_subset_pair(
        &self,
        sub: (Value, Option<Value>),
        sup: (Value, Option<Value>),
        wave64: bool,
        memo: &mut HashMap<(Value, Value), bool>,
    ) -> bool {
        if !self.is_subset_dword(sub.0, sup.0, memo) {
            return false;
        }
        if wave64 {
            let (Some(sub_hi), Some(sup_hi)) = (sub.1, sup.1) else {
                return false;
            };
            if !self.is_subset_dword(sub_hi, sup_hi, memo) {
                return false;
            }
        }
        true
    }

    fn exec_subset(
        &self,
        sub_inst: &Inst,
        sup_inst: &Inst,
        wave64: bool,
        memo: &mut HashMap<(Value, Value), bool>,
    ) -> bool {
        let (Some(sub), Some(sup)) = (
            self.exec_mask_pair(sub_inst, wave64),
            self.exec_mask_pair(sup_inst, wave64),
        ) else {
            return false;
        };
        self.exec_subset_pair(sub, sup, wave64, memo)
    }

    fn src_b32(inst: &Inst, op: Option<&Operand>) -> SrcMask {
        match op {
            Some(Operand::Const(128) | Operand::Literal(0)) => SrcMask::Zero,
            Some(Operand::Scalar { code, dwords: 1 }) => inst
                .read(Reg::S(*code))
                .map_or(SrcMask::Opaque, SrcMask::Val),
            _ => SrcMask::Opaque,
        }
    }

    /// Returns `None` in wave64 when a 2-dword scalar operand is not a
    /// validated `pair_hi` mask pair (e.g. assembled via split-half `s_mov_b32`
    /// writes with divergent lo/hi slots).
    fn src_b64(
        &self,
        inst: &Inst,
        op: Option<&Operand>,
        wave64: bool,
    ) -> Option<(SrcMask, SrcMask)> {
        match op {
            Some(Operand::Const(128) | Operand::Literal(0)) => Some((SrcMask::Zero, SrcMask::Zero)),
            Some(Operand::Scalar { code, dwords: 2 }) => {
                let lo = inst.read(Reg::S(*code))?;
                if wave64 {
                    let hi = code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))?;
                    if self.split_wave64_exec || !self.is_valid_pair(lo, hi) {
                        return None;
                    }
                    Some((SrcMask::Val(lo), SrcMask::Val(hi)))
                } else {
                    let hi = code
                        .checked_add(1)
                        .and_then(|c| inst.read(Reg::S(c)))
                        .map_or(SrcMask::Opaque, SrcMask::Val);
                    Some((SrcMask::Val(lo), hi))
                }
            }
            _ => Some((SrcMask::Opaque, SrcMask::Opaque)),
        }
    }

    fn record_inst(&mut self, inst: &Inst, wave64: bool) {
        let name = inst.name();
        let exec_lo = Reg::S(crate::ir::EXEC);
        let exec_hi = Reg::S(crate::ir::EXEC + 1);
        let data_writes: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .copied()
            .filter(|&(r, _)| r != Reg::Scc)
            .collect();

        // Vector compares and carry-outs mask inactive lanes to 0 when EXEC is modelled.
        if (compare_spec(name).is_some()
            && (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")))
            || matches!(
                crate::spirv::wide::wide_op(name),
                Some(crate::spirv::wide::WideOp::Cmp64 { .. })
            )
            || matches!(
                crate::spirv::wide::wide_op(name),
                Some(crate::spirv::wide::WideOp::Carry { .. })
            )
        {
            let mask_writes: Vec<(Reg, Value)> = data_writes
                .iter()
                .copied()
                .filter(|&(r, _)| matches!(r, Reg::S(_)))
                .collect();
            if let Some(&(_, lo_dst)) = mask_writes.first()
                && let Some(e_lo) = inst.read(exec_lo)
            {
                self.set_sub(lo_dst, e_lo);
                if wave64
                    && let Some(&(_, hi_dst)) = mask_writes.get(1)
                    && let Some(e_hi) = inst.read(exec_hi)
                {
                    self.set_sub(hi_dst, e_hi);
                    if !self.split_wave64_exec && self.is_valid_pair(e_lo, e_hi) {
                        self.record_pair(lo_dst, hi_dst);
                    }
                }
            }
            return;
        }

        let Fields::Sop { src, .. } = &inst.fields else {
            return;
        };

        if let Some((op, is_b32)) = saveexec_op(name)
            && (!is_b32 || !wave64)
        {
            let old_lo_v = inst.read(exec_lo);
            let old_hi_v = if wave64 && !is_b32 {
                inst.read(exec_hi)
            } else {
                None
            };
            if wave64 && !is_b32 {
                let Some(olo) = old_lo_v else { return };
                let Some(ohi) = old_hi_v else { return };
                if self.split_wave64_exec || !self.is_valid_pair(olo, ohi) {
                    return;
                }
                if self.src_b64(inst, src.first(), true).is_none() {
                    return;
                }
            }
            let old_lo = old_lo_v.map_or(SrcMask::Opaque, SrcMask::Val);
            let old_hi = old_hi_v.map_or(SrcMask::Opaque, SrcMask::Val);
            let mut saved = data_writes
                .iter()
                .copied()
                .filter(|&(r, _)| !is_exec_reg(r));
            let saved_lo = saved.next().map(|(_, v)| v);
            let saved_hi = if wave64 && !is_b32 {
                saved.next().map(|(_, v)| v)
            } else {
                None
            };
            if let Some(slo) = saved_lo {
                self.set_mov(slo, old_lo);
            }
            if let Some(shi) = saved_hi {
                self.set_mov(shi, old_hi);
            }
            if let (Some(slo), Some(shi)) = (saved_lo, saved_hi) {
                self.record_pair(slo, shi);
            }
            let mut new_exec_lo = None;
            let mut new_exec_hi = None;
            for &(r, w) in &data_writes {
                if !is_exec_reg(r) {
                    continue;
                }
                let (old_h, s_h) = if r == exec_lo {
                    new_exec_lo = Some(w);
                    let sh = if is_b32 {
                        Self::src_b32(inst, src.first())
                    } else {
                        let Some((slo, _)) = self.src_b64(inst, src.first(), wave64) else {
                            return;
                        };
                        slo
                    };
                    (old_lo_v.map_or(SrcMask::Opaque, SrcMask::Val), sh)
                } else if r == exec_hi && wave64 && !is_b32 {
                    new_exec_hi = Some(w);
                    let Some((_, shi)) = self.src_b64(inst, src.first(), true) else {
                        return;
                    };
                    (old_hi_v.map_or(SrcMask::Opaque, SrcMask::Val), shi)
                } else {
                    continue;
                };
                match op {
                    SaveExecOp::And => self.set_and(w, old_h, s_h),
                    SaveExecOp::AndN1 => {
                        if let SrcMask::Val(v) = old_h {
                            self.set_sub(w, v);
                        } else if matches!(old_h, SrcMask::Zero) {
                            self.zeros.insert(w);
                        }
                    }
                    SaveExecOp::AndN2 => {
                        if let SrcMask::Val(v) = s_h {
                            self.set_sub(w, v);
                        } else if matches!(s_h, SrcMask::Zero) {
                            self.zeros.insert(w);
                        }
                    }
                    SaveExecOp::Or | SaveExecOp::Xor => self.set_join(w, old_h, s_h),
                    SaveExecOp::OrN2
                    | SaveExecOp::Nand
                    | SaveExecOp::Nor
                    | SaveExecOp::Xnor
                    | SaveExecOp::OrN1 => {}
                }
            }
            if wave64
                && !is_b32
                && let (Some(nlo), Some(nhi)) = (new_exec_lo, new_exec_hi)
            {
                self.record_pair(nlo, nhi);
            }
            return;
        }

        let dst_lo = data_writes.first().map(|&(_, v)| v);
        let dst_hi = data_writes.get(1).map(|&(_, v)| v);

        match name {
            "s_mov_b32" => {
                if let Some(d) = dst_lo {
                    self.set_mov(d, Self::src_b32(inst, src.first()));
                }
            }
            "s_mov_b64" => {
                let Some((slo, shi)) = self.src_b64(inst, src.first(), wave64) else {
                    return;
                };
                if let Some(d) = dst_lo {
                    self.set_mov(d, slo);
                }
                if let Some(d) = dst_hi {
                    self.set_mov(d, shi);
                }
                if wave64 && let (Some(dlo), Some(dhi)) = (dst_lo, dst_hi) {
                    self.record_pair(dlo, dhi);
                }
            }
            "s_and_b32" => {
                if let Some(d) = dst_lo {
                    self.set_and(
                        d,
                        Self::src_b32(inst, src.first()),
                        Self::src_b32(inst, src.get(1)),
                    );
                }
            }
            "s_and_b64" => {
                let (Some((a_lo, a_hi)), Some((b_lo, b_hi))) = (
                    self.src_b64(inst, src.first(), wave64),
                    self.src_b64(inst, src.get(1), wave64),
                ) else {
                    return;
                };
                if let Some(d) = dst_lo {
                    self.set_and(d, a_lo, b_lo);
                }
                if let Some(d) = dst_hi {
                    self.set_and(d, a_hi, b_hi);
                }
                if wave64 && let (Some(dlo), Some(dhi)) = (dst_lo, dst_hi) {
                    self.record_pair(dlo, dhi);
                }
            }
            "s_andn2_b32" => {
                if let Some(d) = dst_lo {
                    self.set_andn2(
                        d,
                        Self::src_b32(inst, src.first()),
                        Self::src_b32(inst, src.get(1)),
                    );
                }
            }
            "s_andn2_b64" => {
                let (Some((a_lo, a_hi)), Some((b_lo, b_hi))) = (
                    self.src_b64(inst, src.first(), wave64),
                    self.src_b64(inst, src.get(1), wave64),
                ) else {
                    return;
                };
                if let Some(d) = dst_lo {
                    self.set_andn2(d, a_lo, b_lo);
                }
                if let Some(d) = dst_hi {
                    self.set_andn2(d, a_hi, b_hi);
                }
                if wave64 && let (Some(dlo), Some(dhi)) = (dst_lo, dst_hi) {
                    self.record_pair(dlo, dhi);
                }
            }
            "s_or_b32" | "s_xor_b32" => {
                if let Some(d) = dst_lo {
                    self.set_join(
                        d,
                        Self::src_b32(inst, src.first()),
                        Self::src_b32(inst, src.get(1)),
                    );
                }
            }
            "s_or_b64" | "s_xor_b64" => {
                let (Some((a_lo, a_hi)), Some((b_lo, b_hi))) = (
                    self.src_b64(inst, src.first(), wave64),
                    self.src_b64(inst, src.get(1), wave64),
                ) else {
                    return;
                };
                if let Some(d) = dst_lo {
                    self.set_join(d, a_lo, b_lo);
                }
                if let Some(d) = dst_hi {
                    self.set_join(d, a_hi, b_hi);
                }
                if wave64 && let (Some(dlo), Some(dhi)) = (dst_lo, dst_hi) {
                    self.record_pair(dlo, dhi);
                }
            }
            "s_andn1_wrexec_b32" if !wave64 => {
                if let Some(e_lo) = inst.read(exec_lo) {
                    for &(_, w) in &data_writes {
                        self.set_sub(w, e_lo);
                    }
                }
            }
            "s_andn1_wrexec_b64" => {
                let e_lo = inst.read(exec_lo);
                let e_hi = inst.read(exec_hi);
                if wave64 {
                    let (Some(lo), Some(hi)) = (e_lo, e_hi) else {
                        return;
                    };
                    if self.split_wave64_exec || !self.is_valid_pair(lo, hi) {
                        return;
                    }
                }
                let mut pair_lo = None;
                for &(r, w) in &data_writes {
                    let Reg::S(code) = r else { continue };
                    let src_exec = if wave64 && code % 2 == 1 { e_hi } else { e_lo };
                    if let Some(e) = src_exec {
                        self.set_sub(w, e);
                    }
                    if wave64 {
                        if code % 2 == 0 {
                            pair_lo = Some(w);
                        } else if let Some(lo) = pair_lo.take() {
                            self.record_pair(lo, w);
                        }
                    }
                }
            }
            "s_andn2_wrexec_b32" if !wave64 => {
                let s = Self::src_b32(inst, src.first());
                for &(_, w) in &data_writes {
                    if let SrcMask::Val(v) = s {
                        self.set_sub(w, v);
                    } else if matches!(s, SrcMask::Zero) {
                        self.zeros.insert(w);
                    }
                }
            }
            "s_andn2_wrexec_b64" => {
                let Some((s_lo, s_hi)) = self.src_b64(inst, src.first(), wave64) else {
                    return;
                };
                let mut pair_lo = None;
                for &(r, w) in &data_writes {
                    let Reg::S(code) = r else { continue };
                    let s = if wave64 && code % 2 == 1 {
                        &s_hi
                    } else {
                        &s_lo
                    };
                    match *s {
                        SrcMask::Val(v) => self.set_sub(w, v),
                        SrcMask::Zero => {
                            self.zeros.insert(w);
                        }
                        SrcMask::Opaque => {}
                    }
                    if wave64 {
                        if code % 2 == 0 {
                            pair_lo = Some(w);
                        } else if let Some(lo) = pair_lo.take() {
                            self.record_pair(lo, w);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// Strictly lane-local or `EXEC`-guarded consumer allowlist.
///
/// Returns `false` for every cross-lane op (`dpp`, `permlane`, `v_readlane`,
/// `v_readfirstlane`, `v_writelane`, `ds_swizzle`, `ds_bpermute`, `ds_permute`,
/// `v_mbcnt`, quad ops), `movrel`, `exp`, `s_sendmsg`, BVH, Fragment
/// implicit-LOD / bias / `GetLod` / `Gather4` image ops, and any unguarded
/// memory/LDS/image instruction.
fn is_safe_operand_consumer(program: &Program, stage: Stage, inst: &Inst) -> bool {
    if dpp_of(inst).is_some() {
        return false;
    }
    let name = inst.name();
    if is_permlane(name)
        || is_ds_wave_shuffle(name)
        || matches!(
            name,
            "v_readfirstlane_b32"
                | "v_readlane_b32"
                | "v_writelane_b32"
                | "v_mbcnt_lo_u32_b32"
                | "v_mbcnt_hi_u32_b32"
                | "v_movrels_b32"
                | "v_movreld_b32"
                | "v_swap_b32"
                | "exp"
                | "s_sendmsg"
                | "image_bvh_intersect_ray"
                | "image_bvh64_intersect_ray"
        )
    {
        return false;
    }

    // Pure lane-local VALU / compares (compares and carry-outs AND with EXEC).
    if matches!(
        name,
        "v_mov_b32"
            | "v_cndmask_b32"
            | "v_fmac_f32"
            | "v_fmac_legacy_f32"
            | "v_mac_f32"
            | "v_fma_mix_f32"
    ) || alu::is_f64_op(name)
        || alu::is_dot_op(name)
        || alu::is_wide_media_op(name)
        || alu_spec(name).is_some()
        || crate::spirv::wide::is_wide_op(name)
        || crate::spirv::half::is_half_op(name)
        || (compare_spec(name).is_some()
            && (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")))
        || name.starts_with("v_interp_")
    {
        return true;
    }

    // Guarded memory / LDS / image ops: only when EXEC guard is active.
    if !memory_guard_needed(program, inst) {
        return false;
    }
    if parse_global(name).is_some()
        || mubuf_op(inst).is_some()
        || is_runtime_format(inst)
        || parse_scratch(name).is_some()
        || lds_access(name).is_some()
        || lds_addtid(name).is_some()
    {
        return true;
    }
    if let Some(op) = parse_mimg(name) {
        return match op {
            MimgOp::Load { .. } | MimgOp::Store { .. } | MimgOp::Atomic(_) => true,
            MimgOp::Sample(m) => stage != Stage::Fragment && !m.is_implicit_lod(),
            MimgOp::GetLod | MimgOp::Gather4(_) | MimgOp::GetResinfo => false,
        };
    }

    false
}

/// Output of [`analyze_dead_old_lanes`].
#[derive(Default)]
pub(in crate::spirv::emit_stage) struct DeadOldLanes {
    /// Masked VGPR writes whose `EXEC` `OpSelect` (and old-value coercion)
    /// can be elided entirely.
    pub(in crate::spirv::emit_stage) elided: HashSet<Value>,
    /// For a kept `OpSelect` at `(block_idx, inst_idx, vgpr)` whose direct
    /// `old` value was elided via `preserved_old` forwarding, maps to the
    /// nearest non-elided ancestor `old_0` that holds the exact lane values
    /// on `!M_use`.
    pub(in crate::spirv::emit_stage) old_override: HashMap<(usize, usize, u8), Value>,
}

#[allow(clippy::too_many_arguments)]
pub(in crate::spirv::emit_stage) fn analyze_dead_old_lanes(
    program: &Program,
    stage: Stage,
    uses_exec: bool,
    split_wave64_exec: bool,
    efem_entry_exec: bool,
    movrel_used: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    live: &HashSet<Value>,
    slot_pre_referenced: &HashSet<Value>,
    dce_protected: &HashSet<Value>,
    decorated_slot_ids: &BTreeSet<u32>,
    slots: &HashMap<Value, u32>,
    pc_rel: &crate::spirv::pc_rel::PcRelPlan,
    root_ptrs: &HashMap<Value, PtrClass>,
    vgpr_lane_ptrs: &VgprLanePtrs,
) -> DeadOldLanes {
    if !uses_exec || efem_entry_exec || movrel_used {
        return DeadOldLanes::default();
    }

    // Values referenced anywhere as an `OpPhi` arg can escape their defining block.
    let mut phi_used: HashSet<Value> = HashSet::new();
    for block in &program.blocks {
        for phi in &block.phis {
            phi_used.extend(phi.args.iter().copied());
        }
    }

    // Values referenced as a `pc_rel` dead-old-dst replacement are read implicitly.
    let mut pc_old_repls: HashSet<Value> = HashSet::new();
    for repl in pc_rel.dead_pc_old_dst().values().flatten() {
        pc_old_repls.insert(*repl);
    }

    // Index all instruction reads by `(block_idx, inst_idx)`.
    let mut uses_by_val: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.reads {
                let list = uses_by_val.entry(v).or_default();
                if list.last() != Some(&(bi, ii)) {
                    list.push((bi, ii));
                }
            }
        }
    }

    let n = program.blocks.len();
    let dominators = dominators::Dominators::of_uncounted(program);

    // Compute reachability and reverse postorder (RPO) from entry block 0.
    let mut reachable = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    if n > 0 {
        reachable[0] = true;
        let mut walk = vec![(0usize, 0usize)];
        while let Some(top) = walk.last_mut() {
            let (bi, next) = *top;
            let succs = program.blocks[bi].exit.successors();
            if let Some(&to) = succs.get(next) {
                top.1 += 1;
                if to < n && !reachable[to] {
                    reachable[to] = true;
                    walk.push((to, 0));
                }
            } else {
                postorder.push(bi);
                walk.pop();
            }
        }
    }

    // Build a single acyclic inter-block MaskGraph in RPO. Loop-header phis
    // are intentionally omitted so loop back-edge widening stays conservative.
    let mut masks = MaskGraph::new(program, split_wave64_exec);
    for &bi in postorder.iter().rev() {
        let block = &program.blocks[bi];
        let is_loop_header = block
            .preds
            .iter()
            .any(|&pred| pred < n && reachable[pred] && dominators.dominates(bi, pred));
        if !is_loop_header {
            masks.record_non_loop_phis(block, &reachable, program.wave64);
        }
        for inst in &block.insts {
            masks.record_inst(inst, program.wave64);
        }
    }

    // Build dominator-tree postorder (children before parent) so every
    // strictly dominated cross-block use is finalized before its definition.
    let mut dom_postorder = Vec::with_capacity(postorder.len());
    if n > 0 {
        let mut walk = vec![(0usize, 0usize)];
        while let Some(top) = walk.last_mut() {
            let (bi, next) = *top;
            let children = dominators.children(bi);
            if let Some(&child) = children.get(next) {
                top.1 += 1;
                walk.push((child, 0));
            } else {
                dom_postorder.push(bi);
                walk.pop();
            }
        }
    }

    let mut elided: HashSet<Value> = HashSet::new();
    let mut old_override: HashMap<(usize, usize, u8), Value> = HashMap::new();
    let mut memo: HashMap<(Value, Value), bool> = HashMap::new();
    let mut old_reqs: HashMap<Value, Vec<(usize, (Value, Option<Value>))>> = HashMap::new();
    let mut parent_old: HashMap<Value, (usize, Value)> = HashMap::new();

    for bi in dom_postorder {
        let block = &program.blocks[bi];
        let mut has_candidate = false;
        for inst in &block.insts {
            if !exec_is_all_active(program, inst, uses_exec, all_active, hi_all_active)
                && inst.writes.iter().any(|&(r, _)| matches!(r, Reg::V(_)))
            {
                has_candidate = true;
                break;
            }
        }
        if !has_candidate {
            continue;
        }

        // Keep `old_reqs` and `parent_old` alive across the entire
        // `dom_postorder` walk: SSA `Value`s are globally unique, so
        // descendant forwarding links and `M_def ⊆ M_req` requirements must
        // persist until dominating ancestor blocks are analyzed.
        for (def_ii, def_inst) in block.insts.iter().enumerate().rev() {
            if exec_is_all_active(program, def_inst, uses_exec, all_active, hi_all_active) {
                continue;
            }
            let Some(def_mask) = masks.exec_mask_pair(def_inst, program.wave64) else {
                continue;
            };
            // Fragment returning atomics select on an explicit `exec_guard`
            // inside `finish_vector_masked`, not on `EXEC` alone.
            if stage == Stage::Fragment && is_returning_atomic(def_inst) {
                continue;
            }

            let op_consumer_safe_cache =
                |use_inst: &Inst| is_safe_operand_consumer(program, stage, use_inst);

            for &(def_reg, value) in &def_inst.writes {
                let Reg::V(def_r) = def_reg else {
                    continue;
                };
                if phi_used.contains(&value)
                    || slot_pre_referenced.contains(&value)
                    || dce_protected.contains(&value)
                    || pc_rel.is_pc(value)
                    || pc_old_repls.contains(&value)
                    || root_ptrs.contains_key(&value)
                    || vgpr_lane_ptrs.contains_key(&value)
                    || slots
                        .get(&value)
                        .is_some_and(|id| decorated_slot_ids.contains(id))
                {
                    continue;
                }

                let def_old_ok = || -> Option<Value> {
                    if pc_rel.dead_pc_old_dst().contains_key(&(bi, def_ii, def_r)) {
                        return None;
                    }
                    let old_0 = def_inst.read(Reg::V(def_r))?;
                    if pc_rel.is_pc(old_0) || !live.contains(&old_0) {
                        return None;
                    }
                    Some(old_0)
                };

                let mut needed_reqs: Vec<(usize, (Value, Option<Value>))> = Vec::new();
                let mut need_old_forward = false;

                // Any `!M_req` requirement propagated from later kept overwrites
                // through elided writes must originate in the same block `bi`
                // (so `old_override` never skips past an unlifted value across
                // a structurized ladder merge) and satisfy `M_def ⊆ M_req`.
                if let Some(reqs) = old_reqs.get(&value)
                    && !reqs.is_empty()
                {
                    need_old_forward = true;
                    if def_old_ok().is_none()
                        || !reqs.iter().all(|&(req_bi, req_mask)| {
                            req_bi == bi
                                && masks.exec_subset_pair(
                                    def_mask,
                                    req_mask,
                                    program.wave64,
                                    &mut memo,
                                )
                        })
                    {
                        continue;
                    }
                }

                let ok = match uses_by_val.get(&value) {
                    None => true,
                    Some(sites) => sites.iter().all(|&(ubi, uii)| {
                        if ubi == bi {
                            if uii <= def_ii {
                                return false;
                            }
                        } else if !dominators.dominates(bi, ubi) {
                            return false;
                        }
                        let use_inst = &program.blocks[ubi].insts[uii];
                        let mut operand_checked = false;
                        use_inst.reads.iter().all(|&(ureg, uval)| {
                            if uval != value {
                                return true;
                            }
                            let Reg::V(r) = ureg else {
                                return false;
                            };
                            let written_dst = use_inst
                                .writes
                                .iter()
                                .find_map(|&(w, wv)| (w == Reg::V(r)).then_some(wv));
                            if let Some(dst_u) = written_dst
                                && !elided.contains(&dst_u)
                            {
                                // `use_inst` keeps its `OpSelect`: forward `old_0` on `!M_use`
                                // strictly within the same block `ubi == bi`, iff `r == def_r`,
                                // `old_0` is safe, `use_inst` isn't a Fragment returning atomic
                                // or `pc_rel` replacement site, and `M_def ⊆ M_use`.
                                if ubi != bi
                                    || r != def_r
                                    || (stage == Stage::Fragment && is_returning_atomic(use_inst))
                                    || pc_rel.dead_pc_old_dst().contains_key(&(bi, uii, r))
                                    || def_old_ok().is_none()
                                {
                                    return false;
                                }
                                let Some(use_mask) = masks.exec_mask_pair(use_inst, program.wave64)
                                else {
                                    return false;
                                };
                                if !masks.exec_subset_pair(
                                    def_mask,
                                    use_mask,
                                    program.wave64,
                                    &mut memo,
                                ) {
                                    return false;
                                }
                                need_old_forward = true;
                                if !needed_reqs.contains(&(bi, use_mask)) {
                                    needed_reqs.push((bi, use_mask));
                                }
                            }
                            // DPP lowering bakes `old` into dest-disabled and
                            // `bound_ctrl=0` lanes before `finish_vector`, so
                            // any DPP read (even old-dst only) must go through
                            // `is_safe_operand_consumer` (which rejects DPP).
                            let is_op_read = written_dst.is_none()
                                || dpp_of(use_inst).is_some()
                                || uses_destination(program, use_inst, r);
                            if !is_op_read {
                                return true;
                            }
                            if operand_checked {
                                return true;
                            }
                            operand_checked = true;
                            op_consumer_safe_cache(use_inst)
                                && masks.exec_subset(use_inst, def_inst, program.wave64, &mut memo)
                        })
                    }),
                };

                if ok {
                    elided.insert(value);
                    if need_old_forward && let Some(old_0) = def_old_ok() {
                        parent_old.insert(value, (bi, old_0));
                        let prev_reqs = old_reqs.get(&value).cloned();
                        let target_reqs = old_reqs.entry(old_0).or_default();
                        if let Some(prev_reqs) = prev_reqs {
                            for req in prev_reqs {
                                if !target_reqs.contains(&req) {
                                    target_reqs.push(req);
                                }
                            }
                        }
                        for req in needed_reqs {
                            if !target_reqs.contains(&req) {
                                target_reqs.push(req);
                            }
                        }
                    }
                }
            }
        }
    }

    // Resolve `old_override` in a second pass after `elided` and `parent_old`
    // are final across the whole program, so no `old_override` target can ever
    // point at an elided ancestor value.
    for (bi, block) in program.blocks.iter().enumerate() {
        for (uii, use_inst) in block.insts.iter().enumerate() {
            if stage == Stage::Fragment && is_returning_atomic(use_inst) {
                continue;
            }
            for &(wreg, dst_u) in &use_inst.writes {
                let Reg::V(r) = wreg else {
                    continue;
                };
                if elided.contains(&dst_u) || pc_rel.dead_pc_old_dst().contains_key(&(bi, uii, r)) {
                    continue;
                }
                let Some(old_val) = use_inst.read(Reg::V(r)) else {
                    continue;
                };
                if !elided.contains(&old_val) {
                    continue;
                }
                let mut cur = old_val;
                let mut steps = 0usize;
                let limit = parent_old.len();
                while elided.contains(&cur) && steps <= limit {
                    let Some(&(def_bi, next)) = parent_old.get(&cur) else {
                        break;
                    };
                    debug_assert_eq!(
                        def_bi, bi,
                        "old_override crossed block boundary from {bi} into {def_bi} via {cur:?}"
                    );
                    if def_bi != bi {
                        break;
                    }
                    cur = next;
                    steps += 1;
                }
                debug_assert!(
                    !elided.contains(&cur),
                    "old_override resolved to elided value {cur:?} at ({bi}, {uii}, v{r})"
                );
                if !elided.contains(&cur) {
                    old_override.insert((bi, uii, r), cur);
                }
            }
        }
    }

    DeadOldLanes {
        elided,
        old_override,
    }
}
