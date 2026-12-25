//! EXEC, dominator, dead-temp oracle, and scalar/EXEC pair analysis helpers.

use super::super::alu_spec::alu_spec;
use super::super::emit_stage::is_permlane;
use super::super::exec::{SaveExecOp, dpp_of, reads_old_destination_reg, saveexec_op};
use super::super::half::is_half_op;
use super::super::memory_helpers::{
    GlobalOp, MubufOp, ScratchOp, is_ds_wave_shuffle, parse_global, parse_scratch,
};
use super::super::typed_buffer::{mubuf_op, typed_access};
use super::super::wqm::WqmState;
use super::super::{MimgOp, inline_bits, is_exec_reg, is_vcc_reg, parse_mimg};
use super::types::ReduceInput;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ExecState {
    lo: Value,
    hi: Option<Value>,
}

fn cur_exec_of_inst(program: &Program, inst: &Inst) -> Option<ExecState> {
    let lo = inst.read(Reg::S(crate::ir::EXEC))?;
    let hi = if program.wave64 {
        Some(inst.read(Reg::S(crate::ir::EXEC + 1))?)
    } else {
        None
    };
    Some(ExecState { lo, hi })
}

fn compute_dominators(program: &Program) -> Vec<Vec<bool>> {
    let n = program.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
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

fn is_cross_lane_reader(inst: &Inst) -> bool {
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
        || parse_mimg(name).is_some_and(|op| {
            matches!(op, MimgOp::GetLod) || matches!(op, MimgOp::Sample(m) if m.is_implicit_lod())
        })
}

fn is_full_dword_overwrite(inst: &Inst, reg: u8) -> bool {
    let name = inst.name();
    if is_cross_lane_reader(inst) || reads_old_destination_reg(inst, reg) {
        return false;
    }
    if matches!(inst.fields, Fields::Vintrp { .. })
        || name.starts_with("v_interp_")
        || name.starts_with("v_dot")
        || matches!(
            name,
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" | "v_fmac_f16" | "v_pk_fmac_f16"
        )
        || is_half_op(name)
        || matches!(&inst.fields, Fields::Valu(v) if v.sdwa.is_some() || v.dpp.is_some())
    {
        return false;
    }
    if matches!(
        parse_global(name),
        Some(GlobalOp::LoadDwords(_) | GlobalOp::LoadSubword(_))
    ) {
        return true;
    }
    if typed_access(inst).is_none()
        && matches!(
            mubuf_op(inst),
            Some(MubufOp::LoadDwords(_) | MubufOp::LoadSubword(_))
        )
    {
        return true;
    }
    if matches!(
        parse_scratch(name),
        Some(ScratchOp::LoadDwords(_) | ScratchOp::LoadSubword(_))
    ) {
        return true;
    }
    matches!(name, "v_mov_b32" | "v_cndmask_b32" | "v_fma_mix_f32") || alu_spec(name).is_some()
}

pub(super) struct DeadTempOracle<'a> {
    program: &'a Program,
    wqm: &'a WqmState,
    pub(super) canon: HashMap<Value, Value>,
    dom: Vec<Vec<bool>>,
    def_site: HashMap<Value, Option<(usize, Option<usize>)>>,
    phi_uses: HashMap<Value, Vec<(usize, usize)>>,
    inst_uses: HashMap<Value, Vec<(usize, usize, Reg)>>,
    op_reads: Vec<Vec<Vec<Reg>>>,
}

impl<'a> DeadTempOracle<'a> {
    pub(super) fn new(
        program: &'a Program,
        wqm: &'a WqmState,
        canon: HashMap<Value, Value>,
    ) -> Self {
        let dom = compute_dominators(program);
        let mut def_site: HashMap<Value, Option<(usize, Option<usize>)>> = HashMap::new();
        for &(_, val) in &program.inputs {
            def_site.insert(val, None);
        }
        let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        let mut inst_uses: HashMap<Value, Vec<(usize, usize, Reg)>> = HashMap::new();
        let mut op_reads: Vec<Vec<Vec<Reg>>> = Vec::with_capacity(program.blocks.len());
        for (bi, block) in program.blocks.iter().enumerate() {
            for (pi, phi) in block.phis.iter().enumerate() {
                def_site.insert(phi.value, Some((bi, None)));
                for &arg in &phi.args {
                    if arg != phi.value {
                        phi_uses.entry(arg).or_default().push((bi, pi));
                    }
                }
            }
            let mut block_reads = Vec::with_capacity(block.insts.len());
            for (ii, inst) in block.insts.iter().enumerate() {
                for &(_, val) in &inst.writes {
                    def_site.insert(val, Some((bi, Some(ii))));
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
        Self {
            program,
            wqm,
            canon,
            dom,
            def_site,
            phi_uses,
            inst_uses,
            op_reads,
        }
    }

    fn val_strictly_dominates_block(&self, val: Value, target_bi: usize) -> bool {
        let cv = canonical(&self.canon, val);
        match self.def_site.get(&cv).copied() {
            Some(None) => true,
            Some(Some((db, _))) => db != target_bi && self.dom[target_bi][db],
            None => false,
        }
    }

    fn val_dominates_site(&self, val: Value, target_bi: usize, target_ii: usize) -> bool {
        let cv = canonical(&self.canon, val);
        match self.def_site.get(&cv).copied() {
            Some(None) => true,
            Some(Some((db, None))) => self.dom[target_bi][db],
            Some(Some((db, Some(di)))) => {
                (db != target_bi && self.dom[target_bi][db]) || (db == target_bi && di < target_ii)
            }
            None => false,
        }
    }

    fn exec_strictly_dominates_block(&self, exec: ExecState, target_bi: usize) -> bool {
        self.val_strictly_dominates_block(exec.lo, target_bi)
            && exec
                .hi
                .is_none_or(|wh| self.val_strictly_dominates_block(wh, target_bi))
    }

    fn exec_dominates_site(&self, exec: ExecState, target_bi: usize, target_ii: usize) -> bool {
        self.val_dominates_site(exec.lo, target_bi, target_ii)
            && exec
                .hi
                .is_none_or(|wh| self.val_dominates_site(wh, target_bi, target_ii))
    }

    fn exec_subsets(&self, use_exec: ExecState, write_exec: ExecState) -> bool {
        if self.program.wave64 {
            let Some(uh) = use_exec.hi else {
                return false;
            };
            let Some(wh) = write_exec.hi else {
                return false;
            };
            if self.wqm.pair_hi.get(&use_exec.lo) != Some(&uh)
                || self.wqm.pair_hi.get(&write_exec.lo) != Some(&wh)
            {
                return false;
            }
        }
        if self.wqm.sub_of(use_exec.lo, write_exec.lo) {
            return true;
        }
        let cw = canonical(&self.canon, write_exec.lo);
        cw != write_exec.lo
            && (!self.program.wave64 || self.wqm.pair_hi.contains_key(&cw))
            && self.wqm.sub_of(use_exec.lo, cw)
    }

    /// Prove that `root` (a non-full-wave VGPR written inside the candidate
    /// region) cannot affect any active or cross-lane observable read outside
    /// the region, because every reachable use is either:
    /// - an implicit `old_dst` read inside the same absorbed region or another
    ///   assumed-absorbed surviving region,
    /// - a chain of VGPR phis and implicit `old_dst` writes that never reaches
    ///   an explicit outside read, or
    /// - an explicit non-cross-lane read strictly dominated by a full-dword
    ///   overwrite whose `EXEC` dominates and is a superset of the reader's `EXEC`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn is_dead_old_dst_only(
        &self,
        root: Value,
        input: ReduceInput,
        region_bi: usize,
        prefill_start_ii: usize,
        exit_ii: usize,
        absorbed_trailing: &[(usize, usize)],
        assumed_absorbed: &HashSet<(usize, usize)>,
        assumed_inputs: &HashMap<Value, usize>,
    ) -> bool {
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum TempState {
            Unwritten(Value),
            Guarded { val: Value, write_exec: ExecState },
        }

        const MAX_VISITS: usize = 4096;
        let def_ii = match self.def_site.get(&root).copied() {
            Some(Some((db, Some(di)))) if db == region_bi => di,
            _ => return false,
        };
        let in_this_region = |b: usize, i: usize| -> bool {
            (b == region_bi && (prefill_start_ii..=exit_ii).contains(&i))
                || absorbed_trailing.contains(&(b, i))
        };

        let mut seen_unwritten: HashSet<Value> = HashSet::new();
        let mut seen_guarded: HashSet<(Value, ExecState)> = HashSet::new();
        let mut queue: VecDeque<TempState> = VecDeque::new();
        seen_unwritten.insert(root);
        queue.push_back(TempState::Unwritten(root));
        let mut visits = 0usize;

        while let Some(state) = queue.pop_front() {
            visits += 1;
            if visits > MAX_VISITS {
                return false;
            }
            match state {
                TempState::Unwritten(v) => {
                    if input == ReduceInput::Vgpr(v) || assumed_inputs.contains_key(&v) {
                        return false;
                    }
                    if let Some(pus) = self.phi_uses.get(&v) {
                        for &(phi_bi, phi_idx) in pus {
                            let phi = &self.program.blocks[phi_bi].phis[phi_idx];
                            if !matches!(phi.reg, Reg::V(_)) {
                                return false;
                            }
                            if seen_unwritten.insert(phi.value) {
                                queue.push_back(TempState::Unwritten(phi.value));
                            }
                        }
                    }
                    if let Some(ius) = self.inst_uses.get(&v) {
                        for &(ub, ui, reg) in ius {
                            if in_this_region(ub, ui) {
                                if v == root && ub == region_bi && ui > def_ii {
                                    continue;
                                }
                                if !matches!(reg, Reg::V(_)) || self.op_reads[ub][ui].contains(&reg)
                                {
                                    return false;
                                }
                                continue;
                            }
                            if assumed_absorbed.contains(&(ub, ui)) {
                                if !matches!(reg, Reg::V(_)) || self.op_reads[ub][ui].contains(&reg)
                                {
                                    return false;
                                }
                                continue;
                            }
                            let Reg::V(r) = reg else {
                                return false;
                            };
                            if self.op_reads[ub][ui].contains(&reg) {
                                return false;
                            }
                            let inst = &self.program.blocks[ub].insts[ui];
                            let Some(w_dst) = inst.write(reg) else {
                                return false;
                            };
                            if is_full_dword_overwrite(inst, r)
                                && let Some(write_exec) = cur_exec_of_inst(self.program, inst)
                            {
                                if seen_guarded.insert((w_dst, write_exec)) {
                                    queue.push_back(TempState::Guarded {
                                        val: w_dst,
                                        write_exec,
                                    });
                                }
                            } else if seen_unwritten.insert(w_dst) {
                                queue.push_back(TempState::Unwritten(w_dst));
                            }
                        }
                    }
                }
                TempState::Guarded { val: v, write_exec } => {
                    if input == ReduceInput::Vgpr(v) || assumed_inputs.contains_key(&v) {
                        return false;
                    }
                    if let Some(pus) = self.phi_uses.get(&v) {
                        for &(phi_bi, phi_idx) in pus {
                            let phi = &self.program.blocks[phi_bi].phis[phi_idx];
                            if !matches!(phi.reg, Reg::V(_)) {
                                return false;
                            }
                            if self.exec_strictly_dominates_block(write_exec, phi_bi) {
                                if seen_guarded.insert((phi.value, write_exec)) {
                                    queue.push_back(TempState::Guarded {
                                        val: phi.value,
                                        write_exec,
                                    });
                                }
                            } else if seen_unwritten.insert(phi.value) {
                                queue.push_back(TempState::Unwritten(phi.value));
                            }
                        }
                    }
                    if let Some(ius) = self.inst_uses.get(&v) {
                        for &(ub, ui, reg) in ius {
                            if in_this_region(ub, ui) || assumed_absorbed.contains(&(ub, ui)) {
                                if !matches!(reg, Reg::V(_)) || self.op_reads[ub][ui].contains(&reg)
                                {
                                    return false;
                                }
                                continue;
                            }
                            if !matches!(reg, Reg::V(_)) {
                                return false;
                            }
                            let inst = &self.program.blocks[ub].insts[ui];
                            let is_explicit = self.op_reads[ub][ui].contains(&reg);
                            if is_explicit {
                                if is_cross_lane_reader(inst) {
                                    return false;
                                }
                                let Some(use_exec) = cur_exec_of_inst(self.program, inst) else {
                                    return false;
                                };
                                if !self.exec_dominates_site(write_exec, ub, ui)
                                    || !self.exec_subsets(use_exec, write_exec)
                                {
                                    return false;
                                }
                            }
                            if let Some(w_dst) = inst.write(reg)
                                && seen_guarded.insert((w_dst, write_exec))
                            {
                                queue.push_back(TempState::Guarded {
                                    val: w_dst,
                                    write_exec,
                                });
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

/// Visits every IR `Value` read by `inst` (including implicit `old_dst` reads,
/// which [`StageEmit::select_write`] requires to be defined whenever `uses_exec`).
pub(super) fn for_each_inst_read(inst: &Inst, mut visit: impl FnMut(Value)) {
    for &(_, v) in &inst.reads {
        visit(v);
    }
}

/// Count all `Value` reads across `program` identically to [`StageEmit`] liveness.
pub(super) fn count_value_reads(program: &Program) -> HashMap<Value, usize> {
    let mut counts: HashMap<Value, usize> = HashMap::new();
    for block in &program.blocks {
        for phi in &block.phis {
            for &arg in &phi.args {
                if arg != phi.value {
                    *counts.entry(arg).or_insert(0) += 1;
                }
            }
        }
        for inst in &block.insts {
            for_each_inst_read(inst, |v| {
                *counts.entry(v).or_insert(0) += 1;
            });
        }
    }
    counts
}

pub(super) fn value_def_sites(program: &Program) -> HashMap<Value, (usize, usize)> {
    let mut defs = HashMap::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                defs.insert(v, (bi, ii));
            }
        }
    }
    defs
}

pub(super) fn wave_width(program: &Program) -> usize {
    if program.wave64 { 64 } else { 32 }
}

pub(super) fn full_wave_mask(program: &Program) -> u64 {
    if program.wave64 {
        u64::MAX
    } else {
        0xFFFF_FFFF
    }
}

pub(super) fn canonical(canon: &HashMap<Value, Value>, v: Value) -> Value {
    canon.get(&v).copied().unwrap_or(v)
}

pub(super) fn last_exec_writes(inst: &Inst) -> (Option<Value>, Option<Value>) {
    let lo = inst
        .writes
        .iter()
        .rev()
        .find_map(|&(r, v)| (r == Reg::S(crate::ir::EXEC)).then_some(v));
    let hi = inst
        .writes
        .iter()
        .rev()
        .find_map(|&(r, v)| (r == Reg::S(crate::ir::EXEC + 1)).then_some(v));
    (lo, hi)
}

pub(super) fn exec_reads(program: &Program, inst: &Inst) -> Option<(Value, Option<Value>)> {
    let lo = inst.read(Reg::S(crate::ir::EXEC))?;
    let hi = if program.wave64 {
        Some(inst.read(Reg::S(crate::ir::EXEC + 1))?)
    } else {
        None
    };
    Some((lo, hi))
}

pub(super) fn scalar_pair_reads(
    program: &Program,
    inst: &Inst,
    op: Operand,
) -> Option<(Value, Option<Value>)> {
    let Operand::Scalar { code, dwords } = op else {
        return None;
    };
    if code == NULL || code == crate::ir::EXEC + 1 || code == crate::ir::VCC + 1 {
        return None;
    }
    let expected = if program.wave64 { 2 } else { 1 };
    if dwords != expected {
        return None;
    }
    let lo = inst.read(Reg::S(code))?;
    let hi = if program.wave64 {
        Some(inst.read(Reg::S(code.checked_add(1)?))?)
    } else {
        None
    };
    Some((lo, hi))
}

pub(super) fn pair_canon_eq(
    canon: &HashMap<Value, Value>,
    a: (Value, Option<Value>),
    b: (Value, Option<Value>),
) -> bool {
    canonical(canon, a.0) == canonical(canon, b.0)
        && match (a.1, b.1) {
            (Some(ah), Some(bh)) => canonical(canon, ah) == canonical(canon, bh),
            (None, None) => true,
            _ => false,
        }
}

/// Check if `inst` is `s_or_saveexec_b{32,64} s_saved, -1` matching wave mode.
pub(super) fn match_or_saveexec_all_ones(
    program: &Program,
    inst: &Inst,
    const_u32: &HashMap<Value, u32>,
) -> Option<(Value, Option<Value>, Value, Option<Value>)> {
    let (op, is_b32) = saveexec_op(inst.name())?;
    if op != SaveExecOp::Or || is_b32 == program.wave64 {
        return None;
    }
    let Fields::Sop { dst, src, .. } = &inst.fields else {
        return None;
    };
    let Some(Operand::Scalar { code, dwords }) = *dst else {
        return None;
    };
    let expected = if program.wave64 { 2 } else { 1 };
    if dwords != expected || is_exec_reg(Reg::S(code)) || is_vcc_reg(Reg::S(code)) {
        return None;
    }
    let src0 = src.first()?;
    let all_ones = match *src0 {
        Operand::Scalar {
            code: sc,
            dwords: sd,
        } => {
            if sc == NULL || sd != expected {
                false
            } else {
                let lo_ok = inst
                    .read(Reg::S(sc))
                    .and_then(|v| const_u32.get(&v).copied())
                    == Some(u32::MAX);
                let hi_ok = !program.wave64
                    || sc
                        .checked_add(1)
                        .and_then(|c| inst.read(Reg::S(c)))
                        .and_then(|v| const_u32.get(&v).copied())
                        == Some(u32::MAX);
                lo_ok && hi_ok
            }
        }
        // In Wave64, RDNA2 zero-extends a 32-bit literal (`Operand::Literal`)
        // to 64 bits instead of sign-extending `-1`; only inline `-1` (`Const(193)`)
        // sets all 64 bits.
        Operand::Literal(_) => !program.wave64 && inline_bits(src0) == Some(u32::MAX),
        _ => inline_bits(src0) == Some(u32::MAX),
    };
    if !all_ones {
        return None;
    }
    let saved_lo = inst.write(Reg::S(code))?;
    let saved_hi = if program.wave64 {
        Some(inst.write(Reg::S(code + 1))?)
    } else {
        None
    };
    let (old_lo, old_hi) = exec_reads(program, inst)?;
    Some((saved_lo, saved_hi, old_lo, old_hi))
}

pub(super) fn is_exec_mov(program: &Program, inst: &Inst) -> Option<(Value, Option<Value>)> {
    let expect_name = if program.wave64 {
        "s_mov_b64"
    } else {
        "s_mov_b32"
    };
    if inst.name() != expect_name {
        return None;
    }
    let Fields::Sop { dst, src, .. } = &inst.fields else {
        return None;
    };
    let Some(Operand::Scalar { code, dwords }) = *dst else {
        return None;
    };
    let expected = if program.wave64 { 2 } else { 1 };
    if dwords != expected || !is_exec_reg(Reg::S(code)) {
        return None;
    }
    scalar_pair_reads(program, inst, *src.first()?)
}

pub(super) fn is_exec_not(program: &Program, inst: &Inst) -> bool {
    let expect_name = if program.wave64 {
        "s_not_b64"
    } else {
        "s_not_b32"
    };
    if inst.name() != expect_name {
        return false;
    }
    let Fields::Sop { dst, src, .. } = &inst.fields else {
        return false;
    };
    let Some(Operand::Scalar { code, dwords }) = *dst else {
        return false;
    };
    let expected = if program.wave64 { 2 } else { 1 };
    if dwords != expected || !is_exec_reg(Reg::S(code)) {
        return false;
    }
    matches!(
        src.first().copied(),
        Some(Operand::Scalar { code: sc, dwords: sd })
            if sd == expected && is_exec_reg(Reg::S(sc))
    )
}
