use super::local_consts::compute_dominators;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::spirv::exec::{SaveExecOp, UnlaunchedMaskState, saveexec_op};
use crate::spirv::work_count::{self, Work};
use crate::spirv::{inline_bits, is_exec_reg, operands};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ExecState {
    pub(super) lo: Value,
    pub(super) hi: Option<Value>,
}

pub(super) fn cur_exec_of_inst_wave64(wave64: bool, inst: &Inst) -> Option<ExecState> {
    let lo = inst.read(Reg::S(crate::ir::EXEC))?;
    let hi = if wave64 {
        Some(inst.read(Reg::S(crate::ir::EXEC + 1))?)
    } else {
        None
    };
    Some(ExecState { lo, hi })
}

pub(super) fn cur_exec_of_inst(program: &Program, inst: &Inst) -> Option<ExecState> {
    cur_exec_of_inst_wave64(program.wave64, inst)
}

pub(super) fn canon_exec(exec_alias: &HashMap<Value, Value>, mut v: Value) -> Value {
    for _ in 0..32 {
        match exec_alias.get(&v) {
            Some(&next) if next != v => v = next,
            _ => break,
        }
    }
    v
}

pub(super) fn canon_exec_state(exec_alias: &HashMap<Value, Value>, es: ExecState) -> ExecState {
    ExecState {
        lo: canon_exec(exec_alias, es.lo),
        hi: es.hi.map(|h| canon_exec(exec_alias, h)),
    }
}

#[derive(Clone, Debug)]
pub(super) enum ExecDef {
    Zero,
    And(Vec<Value>),
    All {
        phi_bi: Option<usize>,
        args: Vec<Value>,
    },
}

#[derive(Clone, Copy)]
enum HalfSrc {
    Zero,
    Val(Value),
    Other,
}

fn half_src(inst: &Inst, op: Operand, i: usize) -> HalfSrc {
    if inline_bits(&op) == Some(0)
        || matches!(op, Operand::Literal(0))
        || matches!(op, Operand::Scalar { code, .. } if code == NULL)
    {
        return HalfSrc::Zero;
    }
    if let Operand::Literal(bits) = op {
        return if i == 0 && bits == 0 {
            HalfSrc::Zero
        } else if i == 1 {
            HalfSrc::Zero
        } else {
            HalfSrc::Other
        };
    }
    if let Some((lo, hi)) = crate::spirv::wide::inline_int64(&op) {
        let bits = if i == 0 { lo } else { hi };
        return if bits == 0 {
            HalfSrc::Zero
        } else {
            HalfSrc::Other
        };
    }
    if let Operand::Scalar { code, dwords } = op
        && code != NULL
        && (i == 0 || dwords == 2)
    {
        return inst
            .read(Reg::S(code + i as u8))
            .map_or(HalfSrc::Other, HalfSrc::Val);
    }
    HalfSrc::Other
}

#[derive(Clone, Copy, Debug)]
enum ExecBitOp {
    Not(Value),
    AndNot(Value, Value),
    Xor(Value, Value),
}

pub(super) struct ExecDom {
    pub(super) defs: HashMap<Value, ExecDef>,
    bit_ops: HashMap<Value, ExecBitOp>,
    pub(super) alias: HashMap<Value, Value>,
    pub(super) def_block: HashMap<Value, Option<usize>>,
    pub(super) dom: Vec<Vec<bool>>,
    pub(super) cache: HashMap<Value, HashSet<Value>>,
}

pub(super) fn compute_exec_sub_of(
    defs: &HashMap<Value, ExecDef>,
    alias: &HashMap<Value, Value>,
    def_block: &HashMap<Value, Option<usize>>,
    dom: &[Vec<bool>],
    target: Value,
) -> HashSet<Value> {
    let target_canon = canon_exec(alias, target);
    let target_def_block = def_block.get(&target_canon).copied().flatten();
    let strictly_dom = |phi_bi: usize| -> bool {
        match target_def_block {
            None => true,
            Some(db) => {
                db != phi_bi && phi_bi < dom.len() && db < dom[phi_bi].len() && dom[phi_bi][db]
            }
        }
    };
    let mut in_sub: HashSet<Value> = HashSet::new();
    in_sub.insert(target);
    in_sub.insert(target_canon);
    for &v in defs.keys() {
        in_sub.insert(v);
    }
    for &v in alias.keys() {
        in_sub.insert(v);
    }
    loop {
        let prev = in_sub.clone();
        in_sub.retain(|&v| {
            if v == target || v == target_canon {
                return true;
            }
            if let Some(&orig) = alias.get(&v) {
                return prev.contains(&orig);
            }
            match defs.get(&v) {
                Some(ExecDef::Zero) => true,
                Some(ExecDef::And(parents)) => parents.iter().any(|p| prev.contains(p)),
                Some(ExecDef::All { phi_bi, args }) => {
                    phi_bi.is_none_or(strictly_dom)
                        && !args.is_empty()
                        && args.iter().all(|a| prev.contains(a))
                }
                None => false,
            }
        });
        if in_sub.len() == prev.len() {
            break;
        }
    }
    in_sub
}

impl ExecDom {
    fn dword_dominates(&mut self, written: Value, cur: Value) -> bool {
        if written == cur {
            return true;
        }
        let wt = canon_exec(&self.alias, written);
        let ct = canon_exec(&self.alias, cur);
        if wt == ct {
            return true;
        }
        let defs = &self.defs;
        let alias = &self.alias;
        let def_block = &self.def_block;
        let dom = &self.dom;
        self.cache
            .entry(wt)
            .or_insert_with(|| compute_exec_sub_of(defs, alias, def_block, dom, wt))
            .contains(&ct)
    }

    pub(super) fn exec_dominates(&mut self, written: ExecState, cur: ExecState) -> bool {
        self.dword_dominates(written.lo, cur.lo)
            && match (written.hi, cur.hi) {
                (None, None) => true,
                (Some(wh), Some(ch)) => self.dword_dominates(wh, ch),
                _ => false,
            }
    }

    fn dword_side_disjoint(&mut self, x: Value, y: Value, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        let xc = canon_exec(&self.alias, x);
        let yc = canon_exec(&self.alias, y);
        if matches!(self.defs.get(&xc), Some(ExecDef::Zero)) {
            return true;
        }
        if let Some(&op) = self.bit_ops.get(&xc) {
            match op {
                ExecBitOp::Not(inner) => {
                    if self.dword_dominates(inner, yc) {
                        return true;
                    }
                }
                ExecBitOp::AndNot(p, q) => {
                    if self.dword_dominates(q, yc) || self.dword_disjoint(p, yc, depth - 1) {
                        return true;
                    }
                }
                ExecBitOp::Xor(p, q) => {
                    if (self.dword_dominates(p, q) && self.dword_dominates(q, yc))
                        || (self.dword_dominates(q, p) && self.dword_dominates(p, yc))
                    {
                        return true;
                    }
                }
            }
        }
        match self.defs.get(&xc).cloned() {
            Some(ExecDef::And(parents)) => parents
                .into_iter()
                .any(|p| self.dword_disjoint(p, yc, depth - 1)),
            Some(ExecDef::All { args, .. }) => {
                let mut saw_non_self = false;
                for a in args {
                    if canon_exec(&self.alias, a) == xc {
                        continue;
                    }
                    saw_non_self = true;
                    if !self.dword_disjoint(a, yc, depth - 1) {
                        return false;
                    }
                }
                saw_non_self
            }
            _ => false,
        }
    }

    fn dword_disjoint(&mut self, a: Value, b: Value, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        self.dword_side_disjoint(a, b, depth) || self.dword_side_disjoint(b, a, depth)
    }

    pub(super) fn exec_disjoint(&mut self, a: ExecState, b: ExecState) -> bool {
        self.dword_disjoint(a.lo, b.lo, 8)
            && match (a.hi, b.hi) {
                (None, None) => true,
                (Some(ah), Some(bh)) => self.dword_disjoint(ah, bh, 8),
                _ => false,
            }
    }
}

fn dword_dominates_with(
    exec_sub_of: &HashMap<Value, HashSet<Value>>,
    exec_alias: &HashMap<Value, Value>,
    written: Value,
    cur: Value,
) -> bool {
    if written == cur {
        return true;
    }
    let wt = canon_exec(exec_alias, written);
    let ct = canon_exec(exec_alias, cur);
    wt == ct || exec_sub_of.get(&wt).is_some_and(|sub| sub.contains(&ct))
}

pub(super) fn exec_dominates_with(
    exec_sub_of: &HashMap<Value, HashSet<Value>>,
    exec_alias: &HashMap<Value, Value>,
    written: ExecState,
    cur: ExecState,
) -> bool {
    dword_dominates_with(exec_sub_of, exec_alias, written.lo, cur.lo)
        && match (written.hi, cur.hi) {
            (None, None) => true,
            (Some(wh), Some(ch)) => dword_dominates_with(exec_sub_of, exec_alias, wh, ch),
            _ => false,
        }
}

fn is_scc_exec_mask_op(name: &str) -> bool {
    saveexec_op(name).is_some()
        || matches!(
            name,
            "s_and_b32"
                | "s_and_b64"
                | "s_or_b32"
                | "s_or_b64"
                | "s_xor_b32"
                | "s_xor_b64"
                | "s_andn2_b32"
                | "s_andn2_b64"
                | "s_orn2_b32"
                | "s_orn2_b64"
                | "s_nand_b32"
                | "s_nand_b64"
                | "s_nor_b32"
                | "s_nor_b64"
                | "s_xnor_b32"
                | "s_xnor_b64"
                | "s_not_b32"
                | "s_not_b64"
                | "s_wqm_b32"
                | "s_wqm_b64"
                | "s_andn1_wrexec_b32"
                | "s_andn1_wrexec_b64"
                | "s_andn2_wrexec_b32"
                | "s_andn2_wrexec_b64"
        )
}

fn written_exec_state(program: &Program, inst: &Inst) -> Option<ExecState> {
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let lo = inst
        .writes
        .iter()
        .rev()
        .find_map(|&(r, v)| (r == exec_lo).then_some(v))?;
    let hi = if program.wave64 {
        Some(
            inst.writes
                .iter()
                .rev()
                .find_map(|&(r, v)| (r == exec_hi).then_some(v))?,
        )
    } else {
        None
    };
    Some(ExecState { lo, hi })
}

#[derive(Default)]
pub(super) struct NonemptyExec {
    block_out: Vec<HashSet<ExecState>>,
    at_inst: HashSet<(usize, usize, ExecState)>,
}

impl NonemptyExec {
    pub(super) fn is_nonempty_at(&self, bi: usize, ii: usize, canon_state: ExecState) -> bool {
        self.at_inst.contains(&(bi, ii, canon_state))
    }

    #[cfg(test)]
    pub(super) fn block_contains(&self, bi: usize, canon_state: ExecState) -> bool {
        self.block_out
            .get(bi)
            .is_some_and(|set| set.contains(&canon_state))
    }
}

pub(super) fn compute_nonempty_exec(
    program: &Program,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    exec_alias: &HashMap<Value, Value>,
    unlaunched_masks: &UnlaunchedMaskState,
) -> NonemptyExec {
    let n = program.blocks.len();
    if !uses_exec || n == 0 {
        return NonemptyExec {
            block_out: vec![HashSet::new(); n],
            at_inst: HashSet::new(),
        };
    }
    let mut reachable = vec![false; n];
    let mut q = VecDeque::new();
    reachable[0] = true;
    q.push_back(0usize);
    while let Some(bi) = q.pop_front() {
        match program.blocks[bi].exit {
            crate::ir::Exit::Jump(succ) => {
                if succ < n && !reachable[succ] {
                    reachable[succ] = true;
                    q.push_back(succ);
                }
            }
            crate::ir::Exit::Branch { taken, not_taken } => {
                for succ in [taken, not_taken] {
                    if succ < n && !reachable[succ] {
                        reachable[succ] = true;
                        q.push_back(succ);
                    }
                }
            }
            crate::ir::Exit::End | crate::ir::Exit::Indirect => {}
        }
    }

    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let entry_exec = program
        .inputs
        .iter()
        .find(|&&(r, _)| r == exec_lo)
        .and_then(|&(_, lo)| {
            let hi = if program.wave64 {
                Some(
                    program
                        .inputs
                        .iter()
                        .find(|&&(r, _)| r == exec_hi)
                        .map(|&(_, h)| h)?,
                )
            } else {
                None
            };
            Some(ExecState { lo, hi })
        });
    let mut entry_set = HashSet::new();
    if let Some(es) = entry_exec
        && all_active.contains(&es.lo)
        && es.hi.is_none_or(|h| hi_all_active.contains(&h))
    {
        entry_set.insert(canon_exec_state(exec_alias, es));
    }
    let mut in_sets: Vec<Option<HashSet<ExecState>>> = vec![None; n];
    let mut in_exec: Vec<Option<Option<ExecState>>> = vec![None; n];
    let mut out_sets: Vec<HashSet<ExecState>> = vec![HashSet::new(); n];
    let mut edge_sets: HashMap<(usize, usize), HashSet<ExecState>> = HashMap::new();
    let mut edge_exec: HashMap<(usize, usize), Option<ExecState>> = HashMap::new();
    in_sets[0] = Some(entry_set.clone());
    in_exec[0] = Some(entry_exec);
    let state_all_active = |lo: Value, hi: Option<Value>| {
        all_active.contains(&lo) && hi.is_none_or(|hv| hi_all_active.contains(&hv))
    };
    let is_zero_op = |op: &Operand| -> bool {
        matches!(*op, Operand::Const(128) | Operand::Literal(0))
            || matches!(*op, Operand::Scalar { code, .. } if code == NULL)
    };
    let is_all_ones_op = |op: &Operand| -> bool {
        matches!(*op, Operand::Const(193))
            || (!program.wave64 && matches!(*op, Operand::Literal(u32::MAX)))
    };
    let step_block =
        |bi: usize,
         block: &crate::ir::Block,
         out_set: &mut HashSet<ExecState>,
         cur_exec: &mut Option<ExecState>,
         edge_sets: &HashMap<(usize, usize), HashSet<ExecState>>,
         mut snapshot: Option<&mut HashSet<(usize, usize, ExecState)>>| {
            let phi_lo = block.phis.iter().find(|p| p.reg == exec_lo);
            let phi_hi = program
                .wave64
                .then(|| block.phis.iter().find(|p| p.reg == exec_hi))
                .flatten();
            if let Some(pl) = phi_lo {
                *cur_exec = Some(ExecState {
                    lo: pl.value,
                    hi: if program.wave64 {
                        phi_hi
                            .map(|p| p.value)
                            .or_else(|| cur_exec.and_then(|e| e.hi))
                    } else {
                        None
                    },
                });
            } else if let Some(ph) = phi_hi {
                *cur_exec = cur_exec.map(|e| ExecState {
                    lo: e.lo,
                    hi: Some(ph.value),
                });
            }
            if let Some(pl) = phi_lo
                && !pl.args.is_empty()
                && pl.args.len() == block.preds.len()
            {
                let phi_state = ExecState {
                    lo: pl.value,
                    hi: phi_hi.map(|p| p.value),
                };
                let ok = if let Some(ph) = phi_hi {
                    pl.args.len() == ph.args.len()
                        && block
                            .preds
                            .iter()
                            .zip(pl.args.iter().zip(&ph.args))
                            .filter(|&(&pred, _)| reachable[pred])
                            .all(|(&pred, (&al, &ah))| {
                                (al == pl.value && ah == ph.value)
                                    || state_all_active(al, Some(ah))
                                    || edge_sets.get(&(pred, bi)).is_some_and(|es| {
                                        es.contains(&canon_exec_state(
                                            exec_alias,
                                            ExecState {
                                                lo: al,
                                                hi: Some(ah),
                                            },
                                        ))
                                    })
                            })
                } else if !program.wave64 {
                    block
                        .preds
                        .iter()
                        .zip(&pl.args)
                        .filter(|&(&pred, _)| reachable[pred])
                        .all(|(&pred, &a)| {
                            a == pl.value
                                || all_active.contains(&a)
                                || edge_sets.get(&(pred, bi)).is_some_and(|es| {
                                    es.contains(&canon_exec_state(
                                        exec_alias,
                                        ExecState { lo: a, hi: None },
                                    ))
                                })
                        })
                } else {
                    false
                };
                if ok {
                    out_set.insert(canon_exec_state(exec_alias, phi_state));
                }
            }
            // Same-block monotonic widening of EXEC.
            for (ii, inst) in block.insts.iter().enumerate() {
                if let Some(snap) = snapshot.as_deref_mut()
                    && let Some(es) = cur_exec_of_inst(program, inst)
                {
                    let ce = canon_exec_state(exec_alias, es);
                    if state_all_active(es.lo, es.hi) || out_set.contains(&ce) {
                        snap.insert((bi, ii, ce));
                    }
                }
                let new_lo = inst
                    .writes
                    .iter()
                    .rev()
                    .find_map(|&(r, v)| (r == exec_lo).then_some(v));
                let new_hi = if program.wave64 {
                    inst.writes
                        .iter()
                        .rev()
                        .find_map(|&(r, v)| (r == exec_hi).then_some(v))
                } else {
                    None
                };
                if new_lo.is_none() && new_hi.is_none() {
                    continue;
                }
                let old_exec = cur_exec.or_else(|| cur_exec_of_inst(program, inst));
                let next_exec = match old_exec {
                    Some(old) => new_lo.or(Some(old.lo)).and_then(|lo| {
                        let hi = if program.wave64 {
                            Some(new_hi.or(old.hi)?)
                        } else {
                            None
                        };
                        Some(ExecState { lo, hi })
                    }),
                    None => new_lo.and_then(|lo| {
                        let hi = if program.wave64 { Some(new_hi?) } else { None };
                        Some(ExecState { lo, hi })
                    }),
                };
                let old_nz = old_exec.is_some_and(|old| {
                    state_all_active(old.lo, old.hi)
                        || out_set.contains(&canon_exec_state(exec_alias, old))
                });
                if let (Some(old), Some(ne)) = (old_exec, next_exec)
                    && let Fields::Sop { src, .. } = &inst.fields
                {
                    let name = inst.name();
                    let op_proves_nz = |op: &Operand, is_b32: bool| -> bool {
                        if (!program.wave64 || !is_b32) && is_all_ones_op(op) {
                            return true;
                        }
                        if is_b32 {
                            match *op {
                                Operand::Scalar { code, dwords: 1 } if code != NULL => {
                                    let Some(v) = inst.read(Reg::S(code)) else {
                                        return false;
                                    };
                                    if new_lo.is_some()
                                        && new_hi.is_none()
                                        && (v == old.lo
                                            || canon_exec(exec_alias, v)
                                                == canon_exec(exec_alias, old.lo))
                                    {
                                        old_nz
                                    } else if program.wave64
                                        && new_hi.is_some()
                                        && new_lo.is_none()
                                        && old.hi.is_some_and(|oh| {
                                            v == oh
                                                || canon_exec(exec_alias, v)
                                                    == canon_exec(exec_alias, oh)
                                        })
                                    {
                                        old_nz
                                    } else if !program.wave64 && new_lo.is_some() {
                                        all_active.contains(&v)
                                            || out_set.contains(&canon_exec_state(
                                                exec_alias,
                                                ExecState { lo: v, hi: None },
                                            ))
                                    } else {
                                        false
                                    }
                                }
                                _ => false,
                            }
                        } else {
                            let (code, dwords) = match *op {
                                Operand::Scalar { code, dwords } if code != NULL => (code, dwords),
                                _ => return false,
                            };
                            if program.wave64 && dwords != 2 {
                                return false;
                            }
                            let Some(lo) = inst.read(Reg::S(code)) else {
                                return false;
                            };
                            let hi = if program.wave64 {
                                let Some(h) =
                                    code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))
                                else {
                                    return false;
                                };
                                Some(h)
                            } else {
                                None
                            };
                            let op_ce = canon_exec_state(exec_alias, ExecState { lo, hi });
                            (old_nz && op_ce == canon_exec_state(exec_alias, old))
                                || state_all_active(lo, hi)
                                || out_set.contains(&op_ce)
                        }
                    };
                    let widen_nz = if let Some((op, is_b32)) = saveexec_op(name) {
                        match op {
                            SaveExecOp::Or => {
                                old_nz
                                    || ((!program.wave64 || !is_b32)
                                        && src.first().is_some_and(|s| op_proves_nz(s, is_b32)))
                            }
                            SaveExecOp::OrN1 => {
                                old_nz
                                    || ((!program.wave64 || !is_b32)
                                        && src.first().is_some_and(is_zero_op))
                            }
                            SaveExecOp::And => {
                                old_nz
                                    && (!program.wave64 || !is_b32)
                                    && src.first().is_some_and(is_all_ones_op)
                            }
                            _ => false,
                        }
                    } else if matches!(name, "s_or_b32" | "s_or_b64") {
                        let is_b32 = name.ends_with("_b32");
                        src.first().is_some_and(|s| op_proves_nz(s, is_b32))
                            || src.get(1).is_some_and(|s| op_proves_nz(s, is_b32))
                    } else {
                        false
                    };
                    if widen_nz {
                        out_set.insert(canon_exec_state(exec_alias, ne));
                    }
                }
                *cur_exec = next_exec;
            }
        };
    // The reachable predecessors of each block: an edge set exists only for one of these,
    // and asking every block for each edge takes the square of the block count.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, block) in program.blocks.iter().enumerate() {
        if reachable[bi] {
            for succ in block.exit.successors() {
                if succ < n {
                    preds[succ].push(bi);
                }
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            if !reachable[bi] {
                continue;
            }
            let Some(mut out_set) = in_sets[bi].clone() else {
                continue;
            };
            let mut cur_exec = in_exec[bi].flatten();
            step_block(bi, block, &mut out_set, &mut cur_exec, &edge_sets, None);
            if out_sets[bi] != out_set {
                out_sets[bi] = out_set.clone();
                changed = true;
            }
            let merge_edge =
                |pred: usize,
                 succ: usize,
                 edge_set: &HashSet<ExecState>,
                 out_e: Option<ExecState>,
                 sets: &mut [Option<HashSet<ExecState>>],
                 in_exec: &mut [Option<Option<ExecState>>],
                 edge_sets: &mut HashMap<(usize, usize), HashSet<ExecState>>,
                 edge_exec: &mut HashMap<(usize, usize), Option<ExecState>>| {
                    let mut did_change = false;
                    let edge_updated = match edge_sets.entry((pred, succ)) {
                        std::collections::hash_map::Entry::Vacant(v) => {
                            v.insert(edge_set.clone());
                            true
                        }
                        std::collections::hash_map::Entry::Occupied(mut o) => {
                            if o.get() != edge_set {
                                o.insert(edge_set.clone());
                                true
                            } else {
                                false
                            }
                        }
                    };
                    let exec_updated = match edge_exec.entry((pred, succ)) {
                        std::collections::hash_map::Entry::Vacant(v) => {
                            v.insert(out_e);
                            true
                        }
                        std::collections::hash_map::Entry::Occupied(mut o) => {
                            if *o.get() != out_e {
                                o.insert(out_e);
                                true
                            } else {
                                false
                            }
                        }
                    };
                    if edge_updated {
                        did_change = true;
                        let mut next_in: Option<HashSet<ExecState>> =
                            (succ == 0).then(|| entry_set.clone());
                        for &p in &preds[succ] {
                            work_count::count(Work::EdgeSetLookups);
                            if let Some(es) = edge_sets.get(&(p, succ)) {
                                match next_in.as_mut() {
                                    None => next_in = Some(es.clone()),
                                    Some(cur) => cur.retain(|v| es.contains(v)),
                                }
                            }
                        }
                        if sets[succ] != next_in {
                            sets[succ] = next_in;
                        }
                    }
                    if exec_updated {
                        let mut next_exec: Option<Option<ExecState>> =
                            (succ == 0).then_some(entry_exec);
                        for &p in &preds[succ] {
                            work_count::count(Work::EdgeSetLookups);
                            if let Some(&ee) = edge_exec.get(&(p, succ)) {
                                next_exec = match next_exec {
                                    None => Some(ee),
                                    Some(cur) if cur == ee => Some(cur),
                                    Some(_) => Some(None),
                                };
                            }
                        }
                        if in_exec[succ] != next_exec {
                            in_exec[succ] = next_exec;
                            did_change = true;
                        }
                    }
                    did_change
                };
            match block.exit {
                crate::ir::Exit::Jump(succ) => {
                    changed |= merge_edge(
                        bi,
                        succ,
                        &out_set,
                        cur_exec,
                        &mut in_sets,
                        &mut in_exec,
                        &mut edge_sets,
                        &mut edge_exec,
                    );
                }
                crate::ir::Exit::Branch { taken, not_taken } => {
                    let last = block.insts.last();
                    if let Some(inst) = last
                        && matches!(inst.name(), "s_cbranch_execz" | "s_cbranch_execnz")
                        && let Some(es) = cur_exec_of_inst(program, inst)
                    {
                        let ce = canon_exec_state(exec_alias, es);
                        let mut nz_set = out_set.clone();
                        nz_set.insert(ce);
                        let mut z_set = out_set;
                        z_set.remove(&ce);
                        if inst.name() == "s_cbranch_execz" {
                            changed |= merge_edge(
                                bi,
                                taken,
                                &z_set,
                                cur_exec,
                                &mut in_sets,
                                &mut in_exec,
                                &mut edge_sets,
                                &mut edge_exec,
                            );
                            changed |= merge_edge(
                                bi,
                                not_taken,
                                &nz_set,
                                cur_exec,
                                &mut in_sets,
                                &mut in_exec,
                                &mut edge_sets,
                                &mut edge_exec,
                            );
                        } else {
                            changed |= merge_edge(
                                bi,
                                taken,
                                &nz_set,
                                cur_exec,
                                &mut in_sets,
                                &mut in_exec,
                                &mut edge_sets,
                                &mut edge_exec,
                            );
                            changed |= merge_edge(
                                bi,
                                not_taken,
                                &z_set,
                                cur_exec,
                                &mut in_sets,
                                &mut in_exec,
                                &mut edge_sets,
                                &mut edge_exec,
                            );
                        }
                    } else if let Some(br) = last
                        && matches!(br.name(), "s_cbranch_scc0" | "s_cbranch_scc1")
                        && let Some(scc_val) = br.read(Reg::Scc)
                        && let Some((def_ii, def)) = block
                            .insts
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, i)| i.write(Reg::Scc) == Some(scc_val))
                        && matches!(&def.fields, Fields::Sop { .. })
                        && is_scc_exec_mask_op(def.name())
                        && !(program.wave64 && def.name().ends_with("_b32"))
                        && unlaunched_masks.mask_write_unlaunched_zero(program, def, (bi, def_ii))
                        && let Some(written_exec) = written_exec_state(program, def)
                        && !block.insts[def_ii + 1..]
                            .iter()
                            .any(|i| i.writes.iter().any(|&(r, _)| is_exec_reg(r)))
                    {
                        let ce = canon_exec_state(exec_alias, written_exec);
                        let mut nz_set = out_set.clone();
                        nz_set.insert(ce);
                        let mut z_set = out_set;
                        z_set.remove(&ce);
                        if br.name() == "s_cbranch_scc1" {
                            changed |= merge_edge(
                                bi,
                                taken,
                                &nz_set,
                                cur_exec,
                                &mut in_sets,
                                &mut in_exec,
                                &mut edge_sets,
                                &mut edge_exec,
                            );
                            changed |= merge_edge(
                                bi,
                                not_taken,
                                &z_set,
                                cur_exec,
                                &mut in_sets,
                                &mut in_exec,
                                &mut edge_sets,
                                &mut edge_exec,
                            );
                        } else {
                            changed |= merge_edge(
                                bi,
                                taken,
                                &z_set,
                                cur_exec,
                                &mut in_sets,
                                &mut in_exec,
                                &mut edge_sets,
                                &mut edge_exec,
                            );
                            changed |= merge_edge(
                                bi,
                                not_taken,
                                &nz_set,
                                cur_exec,
                                &mut in_sets,
                                &mut in_exec,
                                &mut edge_sets,
                                &mut edge_exec,
                            );
                        }
                    } else {
                        changed |= merge_edge(
                            bi,
                            taken,
                            &out_set,
                            cur_exec,
                            &mut in_sets,
                            &mut in_exec,
                            &mut edge_sets,
                            &mut edge_exec,
                        );
                        changed |= merge_edge(
                            bi,
                            not_taken,
                            &out_set,
                            cur_exec,
                            &mut in_sets,
                            &mut in_exec,
                            &mut edge_sets,
                            &mut edge_exec,
                        );
                    }
                }
                crate::ir::Exit::End | crate::ir::Exit::Indirect => {}
            }
        }
    }
    let mut at_inst = HashSet::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        let Some(mut out_set) = in_sets[bi].clone() else {
            continue;
        };
        let mut cur_exec = in_exec[bi].flatten();
        step_block(
            bi,
            block,
            &mut out_set,
            &mut cur_exec,
            &edge_sets,
            Some(&mut at_inst),
        );
    }
    NonemptyExec {
        block_out: out_sets,
        at_inst,
    }
}

#[cfg(test)]
pub(in crate::spirv) fn block_has_nonempty_exec_for_test(
    program: &Program,
    entry_preheader: bool,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    unlaunched_masks: &UnlaunchedMaskState,
    bi: usize,
    lo: Value,
    hi: Option<Value>,
) -> bool {
    let exec_dom = build_exec_dom(program, uses_exec, entry_preheader);
    let nonempty = compute_nonempty_exec(
        program,
        uses_exec,
        all_active,
        hi_all_active,
        &exec_dom.alias,
        unlaunched_masks,
    );
    nonempty.block_contains(bi, canon_exec_state(&exec_dom.alias, ExecState { lo, hi }))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn inst_has_nonempty_exec_for_test(
    program: &Program,
    entry_preheader: bool,
    uses_exec: bool,
    all_active: &HashSet<Value>,
    hi_all_active: &HashSet<Value>,
    unlaunched_masks: &UnlaunchedMaskState,
    bi: usize,
    ii: usize,
    lo: Value,
    hi: Option<Value>,
) -> bool {
    let exec_dom = build_exec_dom(program, uses_exec, entry_preheader);
    let nonempty = compute_nonempty_exec(
        program,
        uses_exec,
        all_active,
        hi_all_active,
        &exec_dom.alias,
        unlaunched_masks,
    );
    nonempty.is_nonempty_at(
        bi,
        ii,
        canon_exec_state(&exec_dom.alias, ExecState { lo, hi }),
    )
}

pub(super) fn build_exec_dom(program: &Program, uses_exec: bool, entry_preheader: bool) -> ExecDom {
    let mut defs: HashMap<Value, ExecDef> = HashMap::new();
    let mut bit_ops: HashMap<Value, ExecBitOp> = HashMap::new();
    let mut alias: HashMap<Value, Value> = HashMap::new();
    let mut def_block: HashMap<Value, Option<usize>> = HashMap::new();
    let dom = compute_dominators(program);
    if !uses_exec {
        return ExecDom {
            defs,
            bit_ops,
            alias,
            def_block,
            dom,
            cache: HashMap::new(),
        };
    }
    for &(_, val) in &program.inputs {
        def_block.insert(val, None);
    }
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    for (bi, block) in program.blocks.iter().enumerate() {
        for phi in &block.phis {
            def_block.insert(phi.value, Some(bi));
            if !matches!(phi.reg, Reg::S(_)) {
                continue;
            }
            let mut args: Vec<Value> = phi
                .args
                .iter()
                .copied()
                .filter(|&a| a != phi.value)
                .collect();
            if entry_preheader && bi == 0 {
                if let Some(&(_, entry_arg)) =
                    program.inputs.iter().find(|(reg, _)| *reg == phi.reg)
                {
                    args.push(entry_arg);
                } else {
                    continue;
                }
            }
            if !args.is_empty() {
                let first_canon = canon_exec(&alias, args[0]);
                if args.iter().all(|&a| canon_exec(&alias, a) == first_canon)
                    && first_canon != phi.value
                {
                    alias.insert(phi.value, first_canon);
                }
                defs.insert(
                    phi.value,
                    ExecDef::All {
                        phi_bi: Some(bi),
                        args,
                    },
                );
            }
        }
        for inst in &block.insts {
            for &(_, val) in &inst.writes {
                def_block.insert(val, Some(bi));
            }
            let name = inst.name();
            let ops = operands(inst);
            if matches!(name, "s_mov_b32" | "s_mov_b64")
                && let Some(&src) = ops.first()
            {
                let writes: Vec<(Reg, Value)> = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|&(reg, _)| matches!(reg, Reg::S(_)) && reg != Reg::Scc)
                    .collect();
                for (i, (_, dst_val)) in writes.into_iter().enumerate() {
                    match half_src(inst, src, i) {
                        HalfSrc::Zero => {
                            defs.insert(dst_val, ExecDef::Zero);
                        }
                        HalfSrc::Val(sv) => {
                            alias.insert(dst_val, sv);
                        }
                        HalfSrc::Other => {}
                    }
                }
                continue;
            }
            if name == "s_movk_i32"
                && let Fields::Sop { imm: Some(0), .. } = &inst.fields
                && let Some(&(_, dst_val)) = inst
                    .writes
                    .iter()
                    .find(|&&(reg, _)| matches!(reg, Reg::S(_)) && reg != Reg::Scc)
            {
                defs.insert(dst_val, ExecDef::Zero);
                continue;
            }
            if let Some((op, is_b32)) = crate::spirv::exec::saveexec_op(name)
                && (!is_b32 || !program.wave64)
            {
                let old_lo = inst.read(exec_lo);
                let old_hi = (program.wave64 && !is_b32)
                    .then(|| inst.read(exec_hi))
                    .flatten();
                let new_lo = inst.write(exec_lo);
                let new_hi = (program.wave64 && !is_b32)
                    .then(|| inst.write(exec_hi))
                    .flatten();
                let src = ops.first().copied();
                let mut record_saveexec =
                    |i: usize,
                     new_v: Option<Value>,
                     old_v: Option<Value>,
                     defs: &mut HashMap<Value, ExecDef>| {
                        let Some(nv) = new_v else { return };
                        let s = src.map_or(HalfSrc::Other, |op| half_src(inst, op, i));
                        match op {
                            crate::spirv::exec::SaveExecOp::And => {
                                if matches!(s, HalfSrc::Zero) {
                                    defs.insert(nv, ExecDef::Zero);
                                } else {
                                    let mut ps = Vec::new();
                                    if let Some(ov) = old_v {
                                        ps.push(ov);
                                    }
                                    if let HalfSrc::Val(sv) = s {
                                        ps.push(sv);
                                    }
                                    if !ps.is_empty() {
                                        defs.insert(nv, ExecDef::And(ps));
                                    }
                                }
                            }
                            crate::spirv::exec::SaveExecOp::AndN1 => {
                                if let Some(ov) = old_v {
                                    defs.insert(nv, ExecDef::And(vec![ov]));
                                    if let HalfSrc::Val(sv) = s {
                                        bit_ops.insert(nv, ExecBitOp::AndNot(ov, sv));
                                    }
                                }
                            }
                            crate::spirv::exec::SaveExecOp::AndN2 => match s {
                                HalfSrc::Zero => {
                                    defs.insert(nv, ExecDef::Zero);
                                }
                                HalfSrc::Val(sv) => {
                                    defs.insert(nv, ExecDef::And(vec![sv]));
                                    if let Some(ov) = old_v {
                                        bit_ops.insert(nv, ExecBitOp::AndNot(sv, ov));
                                    }
                                }
                                HalfSrc::Other => {}
                            },
                            crate::spirv::exec::SaveExecOp::Or
                            | crate::spirv::exec::SaveExecOp::Xor => {
                                if let Some(ov) = old_v {
                                    match s {
                                        HalfSrc::Zero => {
                                            defs.insert(
                                                nv,
                                                ExecDef::All {
                                                    phi_bi: None,
                                                    args: vec![ov],
                                                },
                                            );
                                        }
                                        HalfSrc::Val(sv) => {
                                            defs.insert(
                                                nv,
                                                ExecDef::All {
                                                    phi_bi: None,
                                                    args: vec![sv, ov],
                                                },
                                            );
                                            if matches!(op, crate::spirv::exec::SaveExecOp::Xor) {
                                                bit_ops.insert(nv, ExecBitOp::Xor(sv, ov));
                                            }
                                        }
                                        HalfSrc::Other => {}
                                    }
                                }
                            }
                            _ => {}
                        }
                    };
                record_saveexec(0, new_lo, old_lo, &mut defs);
                if program.wave64 && !is_b32 {
                    record_saveexec(1, new_hi, old_hi, &mut defs);
                }
                let mut saved = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|&(reg, _)| !is_exec_reg(reg) && reg != Reg::Scc);
                if let (Some((_, sv_lo)), Some(ol)) = (saved.next(), old_lo) {
                    alias.insert(sv_lo, ol);
                }
                if program.wave64
                    && !is_b32
                    && let (Some((_, sv_hi)), Some(oh)) = (saved.next(), old_hi)
                {
                    alias.insert(sv_hi, oh);
                }
                continue;
            }
            if matches!(
                name,
                "s_andn1_wrexec_b32"
                    | "s_andn1_wrexec_b64"
                    | "s_andn2_wrexec_b32"
                    | "s_andn2_wrexec_b64"
            ) && (!name.ends_with("_b32") || !program.wave64)
            {
                let is_b32 = name.ends_with("_b32");
                let is_andn1 = name.starts_with("s_andn1_");
                let old_lo = inst.read(exec_lo);
                let old_hi = (program.wave64 && !is_b32)
                    .then(|| inst.read(exec_hi))
                    .flatten();
                let src = ops.first().copied();
                let mut record_wrexec =
                    |i: usize, dst_val: Value, defs: &mut HashMap<Value, ExecDef>| {
                        if is_andn1 {
                            if let Some(ov) = if i == 0 { old_lo } else { old_hi } {
                                defs.insert(dst_val, ExecDef::And(vec![ov]));
                                if let Some(op) = src
                                    && let HalfSrc::Val(sv) = half_src(inst, op, i)
                                {
                                    bit_ops.insert(dst_val, ExecBitOp::AndNot(ov, sv));
                                }
                            }
                        } else if let Some(op) = src {
                            match half_src(inst, op, i) {
                                HalfSrc::Zero => {
                                    defs.insert(dst_val, ExecDef::Zero);
                                }
                                HalfSrc::Val(sv) => {
                                    defs.insert(dst_val, ExecDef::And(vec![sv]));
                                    if let Some(ov) = if i == 0 { old_lo } else { old_hi } {
                                        bit_ops.insert(dst_val, ExecBitOp::AndNot(sv, ov));
                                    }
                                }
                                HalfSrc::Other => {}
                            }
                        }
                    };
                if let Some(nl) = inst.write(exec_lo) {
                    record_wrexec(0, nl, &mut defs);
                }
                if program.wave64
                    && !is_b32
                    && let Some(nh) = inst.write(exec_hi)
                {
                    record_wrexec(1, nh, &mut defs);
                }
                let mut saved = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|&(reg, _)| !is_exec_reg(reg) && reg != Reg::Scc);
                if let Some((_, sv_lo)) = saved.next() {
                    record_wrexec(0, sv_lo, &mut defs);
                }
                if program.wave64
                    && !is_b32
                    && let Some((_, sv_hi)) = saved.next()
                {
                    record_wrexec(1, sv_hi, &mut defs);
                }
                continue;
            }
            if matches!(name, "s_not_b32" | "s_not_b64")
                && let Some(&src) = ops.first()
            {
                let writes: Vec<(Reg, Value)> = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|&(reg, _)| matches!(reg, Reg::S(_)) && reg != Reg::Scc)
                    .collect();
                for (i, (_, dst_val)) in writes.into_iter().enumerate() {
                    if let HalfSrc::Val(sv) = half_src(inst, src, i) {
                        bit_ops.insert(dst_val, ExecBitOp::Not(sv));
                    }
                }
                continue;
            }
            if matches!(
                name,
                "s_and_b32"
                    | "s_and_b64"
                    | "s_andn2_b32"
                    | "s_andn2_b64"
                    | "s_or_b32"
                    | "s_or_b64"
                    | "s_xor_b32"
                    | "s_xor_b64"
                    | "s_cselect_b32"
                    | "s_cselect_b64"
            ) && ops.len() >= 2
            {
                let writes: Vec<(Reg, Value)> = inst
                    .writes
                    .iter()
                    .copied()
                    .filter(|&(reg, _)| matches!(reg, Reg::S(_)) && reg != Reg::Scc)
                    .collect();
                for (i, (_, dst_val)) in writes.into_iter().enumerate() {
                    let s0 = half_src(inst, ops[0], i);
                    let s1 = half_src(inst, ops[1], i);
                    match name {
                        "s_and_b32" | "s_and_b64" => {
                            if matches!(s0, HalfSrc::Zero) || matches!(s1, HalfSrc::Zero) {
                                defs.insert(dst_val, ExecDef::Zero);
                            } else {
                                let mut ps = Vec::new();
                                if let HalfSrc::Val(v0) = s0 {
                                    ps.push(v0);
                                }
                                if let HalfSrc::Val(v1) = s1 {
                                    ps.push(v1);
                                }
                                if !ps.is_empty() {
                                    defs.insert(dst_val, ExecDef::And(ps));
                                }
                            }
                        }
                        "s_andn2_b32" | "s_andn2_b64" => match s0 {
                            HalfSrc::Zero => {
                                defs.insert(dst_val, ExecDef::Zero);
                            }
                            HalfSrc::Val(v0) => {
                                defs.insert(dst_val, ExecDef::And(vec![v0]));
                                if let HalfSrc::Val(v1) = s1 {
                                    bit_ops.insert(dst_val, ExecBitOp::AndNot(v0, v1));
                                }
                            }
                            HalfSrc::Other => {}
                        },
                        _ => match (s0, s1) {
                            (HalfSrc::Zero, HalfSrc::Zero) => {
                                defs.insert(dst_val, ExecDef::Zero);
                            }
                            (HalfSrc::Zero, HalfSrc::Val(v)) | (HalfSrc::Val(v), HalfSrc::Zero) => {
                                defs.insert(
                                    dst_val,
                                    ExecDef::All {
                                        phi_bi: None,
                                        args: vec![v],
                                    },
                                );
                            }
                            (HalfSrc::Val(v0), HalfSrc::Val(v1)) => {
                                defs.insert(
                                    dst_val,
                                    ExecDef::All {
                                        phi_bi: None,
                                        args: vec![v0, v1],
                                    },
                                );
                                if matches!(name, "s_xor_b32" | "s_xor_b64") {
                                    bit_ops.insert(dst_val, ExecBitOp::Xor(v0, v1));
                                }
                            }
                            _ => {}
                        },
                    }
                }
                continue;
            }
            if name.starts_with("v_cmpx_") {
                if let (Some(ol), Some(nl)) = (inst.read(exec_lo), inst.write(exec_lo)) {
                    defs.insert(nl, ExecDef::And(vec![ol]));
                }
                if program.wave64
                    && let (Some(oh), Some(nh)) = (inst.read(exec_hi), inst.write(exec_hi))
                {
                    defs.insert(nh, ExecDef::And(vec![oh]));
                }
            }
        }
    }
    ExecDom {
        defs,
        bit_ops,
        alias,
        def_block,
        dom,
        cache: HashMap::new(),
    }
}
