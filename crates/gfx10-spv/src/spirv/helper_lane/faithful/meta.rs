//! Precomputed program-wide metadata (`FaithfulMeta`) and waterfall-loop detection.

use super::super::super::alu_spec::Ty;
use super::super::super::exec::{
    ExecKnownNonZero, SaveExecOp, UnlaunchedBits, UnlaunchedMaskState, exec_known_nonzero,
    mask_high_values, readlane_only_tainted_values_excluding, saveexec_op, scalar_operand_value,
};
use super::super::super::is_exec_reg;
use super::super::super::wqm::WqmState;
use super::super::exec_classes::{ExecClass, last_write};
use super::types::HalfFaithful;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(super) struct WaterfallTarget {
    pub(super) block_idx: usize,
    pub(super) inst_idx: usize,
    pub(super) dst_reg: u8,
    pub(super) v_next: Value,
    pub(super) phi_exit: Option<Value>,
}

pub(super) struct WaterfallLoop {
    pub(super) loop_blocks: HashSet<usize>,
    pub(super) exec_w: Value,
    pub(super) exec_w_hi: Option<Value>,
    pub(super) m_iters: HashSet<Value>,
    pub(super) targets: Vec<WaterfallTarget>,
}

/// Precomputed program-wide metadata used by [`compute_helper_faithful`].
pub(in crate::spirv::helper_lane) struct FaithfulMeta<'a> {
    pub(in crate::spirv::helper_lane) program: &'a Program,
    pub(in crate::spirv::helper_lane) wqm: &'a WqmState,
    pub(super) classes: &'a HashMap<Value, ExecClass>,
    entry_preheader: bool,
    pub(in crate::spirv::helper_lane) uses_exec: bool,
    pub(in crate::spirv::helper_lane) const_u32: &'a HashMap<Value, u32>,
    pub(super) static_sampler_groups: &'a BTreeMap<u8, (usize, u32)>,
    pub(super) static_sampler_sites: &'a BTreeMap<(usize, usize), (usize, u32)>,
    promoted_interp: &'a HashSet<(usize, usize)>,
    pub(super) bary_center: &'a HashSet<Value>,
    pub(in crate::spirv::helper_lane) types: HashMap<Value, Ty>,
    pub(super) mask_high: HashSet<Value>,
    pub(in crate::spirv::helper_lane) readlane_tainted: HashSet<Value>,
    pub(super) resource_prov: super::super::super::resource_prov::ResourceProvenance,
    pub(super) canonical_mask: HashMap<Value, Value>,
    pub(in crate::spirv::helper_lane) and_pairs: HashMap<(Value, Value), Value>,
    pub(in crate::spirv::helper_lane) not_mask: HashMap<Value, Value>,
    pub(in crate::spirv::helper_lane) complement_pair: HashMap<Value, Vec<(Value, Value)>>,
    pub(super) wqm_sources: HashMap<Value, Value>,
    pub(super) entry_exec_canon: Vec<Option<Value>>,
    pub(super) execz_skip_edges: HashMap<(usize, usize), Value>,
    pub(super) unlaunched_masks: &'a UnlaunchedMaskState,
    pub(super) exec_nonzero: ExecKnownNonZero,
    pub(super) waterfall_loops: Vec<WaterfallLoop>,
    pub(super) pc_rel: &'a super::super::super::pc_rel::PcRelPlan,
}

impl<'a> FaithfulMeta<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        program: &'a Program,
        wqm: &'a WqmState,
        classes: &'a HashMap<Value, ExecClass>,
        entry_preheader: bool,
        uses_exec: bool,
        const_u32: &'a HashMap<Value, u32>,
        static_sampler_groups: &'a BTreeMap<u8, (usize, u32)>,
        static_sampler_sites: &'a BTreeMap<(usize, usize), (usize, u32)>,
        promoted_interp: &'a HashSet<(usize, usize)>,
        bary_center: &'a HashSet<Value>,
        pc_rel: &'a super::super::super::pc_rel::PcRelPlan,
        sgpr_bindings: &[(Value, super::super::super::root::SgprBinding)],
        readonly_resources: &[super::super::super::ReadOnlyResource],
        unlaunched_masks: &'a UnlaunchedMaskState,
        exempt_readlane: &HashSet<(usize, usize)>,
    ) -> Self {
        let mask_high = mask_high_values(program, true);
        let types =
            super::super::super::alu_spec::value_types(program, &HashSet::new(), true, &mask_high);
        let readlane_tainted = readlane_only_tainted_values_excluding(
            program,
            |v| classes.get(&v) == Some(&ExecClass::HelperOff),
            exempt_readlane,
        );
        let exec_nonzero = exec_known_nonzero(
            program,
            wqm,
            entry_preheader,
            unlaunched_masks,
            super::super::super::Stage::Fragment,
        );
        let resource_prov = super::super::super::resource_prov::ResourceProvenance::build(
            program,
            entry_preheader,
            const_u32,
            &types,
            sgpr_bindings,
            readonly_resources,
        );

        let non_scc_low_write_pair = |inst: &Inst, non_exec_only: bool| -> Option<Value> {
            let c = inst
                .writes
                .iter()
                .filter(|&&(r, _)| r != Reg::Scc && (!non_exec_only || !is_exec_reg(r)))
                .filter_map(|&(r, _)| match r {
                    Reg::S(c) => Some(c),
                    _ => None,
                })
                .min()?;
            let w_lo = last_write(inst, Reg::S(c))?;
            if !program.wave64 {
                return Some(w_lo);
            }
            let w_hi = c
                .checked_add(1)
                .and_then(|c2| last_write(inst, Reg::S(c2)))?;
            (wqm.pair_hi.get(&w_lo) == Some(&w_hi)).then_some(w_lo)
        };
        let is_wrexec = |name: &str| {
            if program.wave64 {
                matches!(name, "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64")
            } else {
                matches!(
                    name,
                    "s_andn1_wrexec_b32"
                        | "s_andn1_wrexec_b64"
                        | "s_andn2_wrexec_b32"
                        | "s_andn2_wrexec_b64"
                )
            }
        };

        // Canonical mask identities (tracking copies + phis of equal masks),
        // `s_and_saveexec(W, P)` pairs (`WqmWide -> M1`), and complements
        // `M2 = W & ~M1` or `W ^ M1`.
        let mut canonical_mask: HashMap<Value, Value> = HashMap::new();
        for &(_, v) in &program.inputs {
            canonical_mask.insert(v, v);
        }
        for block in &program.blocks {
            for inst in &block.insts {
                let name = inst.name();
                let Fields::Sop { src, .. } = &inst.fields else {
                    for &(_, w) in &inst.writes {
                        canonical_mask.entry(w).or_insert(w);
                    }
                    continue;
                };
                match name {
                    "s_mov_b32" | "s_mov_b64" if !program.wave64 || name == "s_mov_b64" => {
                        let copied = src.first().and_then(|op| match *op {
                            Operand::Scalar { code, dwords } if !program.wave64 || dwords == 2 => {
                                let lo = inst.read(Reg::S(code))?;
                                if !program.wave64 {
                                    Some(lo)
                                } else {
                                    let hi =
                                        code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))?;
                                    (wqm.pair_hi.get(&lo) == Some(&hi)).then_some(lo)
                                }
                            }
                            Operand::Const(251) => {
                                let lo = inst.read(Reg::S(crate::ir::VCC))?;
                                if !program.wave64 {
                                    Some(lo)
                                } else {
                                    let hi = inst.read(Reg::S(crate::ir::VCC + 1))?;
                                    (wqm.pair_hi.get(&lo) == Some(&hi)).then_some(lo)
                                }
                            }
                            Operand::Const(252) => {
                                let lo = inst.read(Reg::S(crate::ir::EXEC))?;
                                if !program.wave64 {
                                    Some(lo)
                                } else {
                                    let hi = inst.read(Reg::S(crate::ir::EXEC + 1))?;
                                    (wqm.pair_hi.get(&lo) == Some(&hi)).then_some(lo)
                                }
                            }
                            _ => None,
                        });
                        if let Some(sv) = copied
                            && let Some(w_lo) = non_scc_low_write_pair(inst, false)
                        {
                            let root = canonical_mask.get(&sv).copied().unwrap_or(sv);
                            canonical_mask.insert(w_lo, root);
                            for &(_, w) in &inst.writes {
                                canonical_mask.entry(w).or_insert(w);
                            }
                            continue;
                        }
                    }
                    _ if saveexec_op(name)
                        .is_some_and(|(_, is_b32)| !program.wave64 || !is_b32) =>
                    {
                        if let Some(w_exec) = inst.read(Reg::S(crate::ir::EXEC)) {
                            let exec_hi_ok = !program.wave64
                                || inst
                                    .read(Reg::S(crate::ir::EXEC + 1))
                                    .is_some_and(|hi| wqm.pair_hi.get(&w_exec) == Some(&hi));
                            if exec_hi_ok && let Some(w_dst) = non_scc_low_write_pair(inst, true) {
                                let w_root = canonical_mask.get(&w_exec).copied().unwrap_or(w_exec);
                                canonical_mask.insert(w_dst, w_root);
                            }
                        }
                    }
                    _ if is_wrexec(name) => {
                        if let Some(w_exec_out) = last_write(inst, Reg::S(crate::ir::EXEC)) {
                            let exec_hi_ok = !program.wave64
                                || last_write(inst, Reg::S(crate::ir::EXEC + 1))
                                    .is_some_and(|hi| wqm.pair_hi.get(&w_exec_out) == Some(&hi));
                            if exec_hi_ok {
                                let root = *canonical_mask.entry(w_exec_out).or_insert(w_exec_out);
                                for &(r, w) in &inst.writes {
                                    if r == Reg::S(crate::ir::EXEC) {
                                        canonical_mask.insert(w, root);
                                    }
                                }
                                if let Some(w_dst) = non_scc_low_write_pair(inst, true) {
                                    canonical_mask.insert(w_dst, root);
                                }
                            }
                        }
                    }
                    _ => {}
                }
                for &(_, w) in &inst.writes {
                    canonical_mask.entry(w).or_insert(w);
                }
            }
        }
        // Propagate canonical roots through `s_mov`, `wrexec`, and uniform phis.
        loop {
            let mut changed = false;
            for block in &program.blocks {
                for phi in &block.phis {
                    if !phi.args.is_empty() {
                        let first = phi.args[0];
                        let root0 = canonical_mask.get(&first).copied().unwrap_or(first);
                        let all_same = (!program.wave64
                            || !matches!(phi.reg, Reg::S(_))
                            || wqm.pair_hi.contains_key(&phi.value))
                            && phi.args.iter().all(|&a| {
                                a == phi.value
                                    || (canonical_mask.get(&a).copied().unwrap_or(a) == root0
                                        && (!program.wave64 || wqm.pair_hi.contains_key(&a)))
                            });
                        if all_same && canonical_mask.get(&phi.value).copied() != Some(root0) {
                            canonical_mask.insert(phi.value, root0);
                            changed = true;
                        } else {
                            canonical_mask.entry(phi.value).or_insert(phi.value);
                        }
                    }
                }
                for inst in &block.insts {
                    let name = inst.name();
                    if matches!(name, "s_mov_b32" | "s_mov_b64")
                        && (!program.wave64 || name == "s_mov_b64")
                        && let Fields::Sop { src, .. } = &inst.fields
                        && let Some(op) = src.first()
                        && let Some(sv) = scalar_operand_value(inst, op)
                        && (!program.wave64 || wqm.pair_hi.contains_key(&sv))
                        && let Some(w_lo) = non_scc_low_write_pair(inst, false)
                    {
                        let root = canonical_mask.get(&sv).copied().unwrap_or(sv);
                        if canonical_mask.get(&w_lo).copied() != Some(root) {
                            canonical_mask.insert(w_lo, root);
                            changed = true;
                        }
                    } else if is_wrexec(name)
                        && let Some(w_exec_out) = last_write(inst, Reg::S(crate::ir::EXEC))
                        && (!program.wave64 || wqm.pair_hi.contains_key(&w_exec_out))
                        && let Some(w_dst) = non_scc_low_write_pair(inst, true)
                    {
                        let root = canonical_mask
                            .get(&w_exec_out)
                            .copied()
                            .unwrap_or(w_exec_out);
                        if canonical_mask.get(&w_dst).copied() != Some(root) {
                            canonical_mask.insert(w_dst, root);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let canon = |canonical_mask: &HashMap<Value, Value>, v: Value| -> Value {
            canonical_mask.get(&v).copied().unwrap_or(v)
        };
        let mut wqm_canon_src: HashMap<Value, Value> = HashMap::new();
        for block in &program.blocks {
            for inst in &block.insts {
                if (inst.name() == "s_wqm_b64" || (!program.wave64 && inst.name() == "s_wqm_b32"))
                    && super::super::super::wqm::wqm_mode(inst, program, &types, &mask_high)
                        == super::super::super::wqm::WqmMode::LaneBool
                    && let Fields::Sop { src, .. } = &inst.fields
                    && let Some(op0) = src.first()
                    && let Some(sv) = scalar_operand_value(inst, op0)
                    && (!program.wave64 || wqm.pair_hi.contains_key(&sv))
                    && let Some(w_lo) = non_scc_low_write_pair(inst, false)
                {
                    let src_c = canon(&canonical_mask, sv);
                    wqm_canon_src.insert(canon(&canonical_mask, w_lo), src_c);
                }
            }
        }
        let mut wqm_sources: HashMap<Value, Value> = wqm_canon_src.clone();
        for (&v, &c) in &canonical_mask {
            if let Some(&src_c) = wqm_canon_src.get(&c) {
                wqm_sources.insert(v, src_c);
            }
        }

        let mut saveexec_parent: HashMap<Value, Value> = HashMap::new();
        let mut and_pairs: HashMap<(Value, Value), Value> = HashMap::new();
        let mut and_parents: HashMap<Value, HashSet<Value>> = HashMap::new();
        let mut not_mask: HashMap<Value, Value> = HashMap::new();
        let mut complement_pair: HashMap<Value, Vec<(Value, Value)>> = HashMap::new();

        let lo_val = |inst: &Inst, src: &[Operand], i: usize| -> Option<Value> {
            let code = match src.get(i).copied() {
                Some(Operand::Scalar { code, dwords }) if !program.wave64 || dwords == 2 => code,
                Some(Operand::Const(251)) => crate::ir::VCC,
                Some(Operand::Const(252)) => crate::ir::EXEC,
                _ => return None,
            };
            let lo = inst.read(Reg::S(code))?;
            if !program.wave64 {
                return Some(lo);
            }
            let hi = code.checked_add(1).and_then(|c| inst.read(Reg::S(c)))?;
            (wqm.pair_hi.get(&lo) == Some(&hi)).then_some(lo)
        };

        for block in &program.blocks {
            for inst in &block.insts {
                let name = inst.name();
                let Fields::Sop { src, .. } = &inst.fields else {
                    continue;
                };
                match name {
                    _ if matches!(
                        saveexec_op(name),
                        Some((SaveExecOp::And | SaveExecOp::AndN1, is_b32))
                            if !program.wave64 || !is_b32
                    ) =>
                    {
                        let (op, _) = saveexec_op(name).expect("checked above");
                        if let Some(p_in) = inst.read(Reg::S(crate::ir::EXEC))
                            && let Some(m1_out) = last_write(inst, Reg::S(crate::ir::EXEC))
                            && (!program.wave64
                                || (inst
                                    .read(Reg::S(crate::ir::EXEC + 1))
                                    .is_some_and(|hi| wqm.pair_hi.get(&p_in) == Some(&hi))
                                    && last_write(inst, Reg::S(crate::ir::EXEC + 1))
                                        .is_some_and(|hi| wqm.pair_hi.get(&m1_out) == Some(&hi))))
                        {
                            let p_root = canon(&canonical_mask, p_in);
                            let m1_root = canon(&canonical_mask, m1_out);
                            saveexec_parent.insert(m1_root, p_root);
                            and_parents.entry(m1_root).or_default().insert(p_root);
                            if op == SaveExecOp::And
                                && let Some(cond_v) = lo_val(inst, src, 0)
                            {
                                let c_root = canon(&canonical_mask, cond_v);
                                and_pairs.insert((p_root, c_root), m1_root);
                                and_pairs.insert((c_root, p_root), m1_root);
                                and_parents.entry(m1_root).or_default().insert(c_root);
                            }
                        }
                    }
                    "s_and_b32" | "s_and_b64" if !program.wave64 || name == "s_and_b64" => {
                        if let (Some(v0), Some(v1)) = (lo_val(inst, src, 0), lo_val(inst, src, 1))
                            && let Some(w_lo) = non_scc_low_write_pair(inst, false)
                        {
                            let c0 = canon(&canonical_mask, v0);
                            let c1 = canon(&canonical_mask, v1);
                            let cw = canon(&canonical_mask, w_lo);
                            and_pairs.insert((c0, c1), cw);
                            and_pairs.insert((c1, c0), cw);
                            and_parents.entry(cw).or_default().extend([c0, c1]);
                        }
                    }
                    "s_not_b32" | "s_not_b64" if !program.wave64 || name == "s_not_b64" => {
                        if let Some(v0) = lo_val(inst, src, 0)
                            && let Some(w_lo) = non_scc_low_write_pair(inst, false)
                        {
                            let c0 = canon(&canonical_mask, v0);
                            let cw = canon(&canonical_mask, w_lo);
                            not_mask.insert(cw, c0);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut push_comp = |m2: Value, m1: Value, p: Value| {
            let e2 = complement_pair.entry(m2).or_default();
            if !e2.contains(&(m1, p)) {
                e2.push((m1, p));
            }
            let e1 = complement_pair.entry(m1).or_default();
            if !e1.contains(&(m2, p)) {
                e1.push((m2, p));
            }
        };
        for block in &program.blocks {
            for inst in &block.insts {
                let name = inst.name();
                let Fields::Sop { src, .. } = &inst.fields else {
                    continue;
                };
                let is_sub = |child: Value, parent: Value| {
                    saveexec_parent.get(&child).copied() == Some(parent)
                        || and_parents
                            .get(&child)
                            .is_some_and(|ps| ps.contains(&parent))
                };
                match name {
                    "s_andn2_b32" | "s_andn2_b64" if !program.wave64 || name == "s_andn2_b64" => {
                        if let (Some(v0), Some(v1)) = (lo_val(inst, src, 0), lo_val(inst, src, 1))
                            && let Some(w_lo) = non_scc_low_write_pair(inst, false)
                        {
                            let c0 = canon(&canonical_mask, v0);
                            let c1 = canon(&canonical_mask, v1);
                            let matched = if is_sub(c1, c0) {
                                Some((c1, c0))
                            } else {
                                and_pairs.get(&(c0, c1)).copied().map(|m1| (m1, c0))
                            };
                            if let Some((m1_root, p_root)) = matched {
                                push_comp(canon(&canonical_mask, w_lo), m1_root, p_root);
                            }
                        }
                    }
                    "s_xor_b32" | "s_xor_b64" if !program.wave64 || name == "s_xor_b64" => {
                        if let (Some(v0), Some(v1)) = (lo_val(inst, src, 0), lo_val(inst, src, 1))
                            && let Some(w_lo) = non_scc_low_write_pair(inst, false)
                        {
                            let c0 = canon(&canonical_mask, v0);
                            let c1 = canon(&canonical_mask, v1);
                            let matched = if is_sub(c1, c0) {
                                Some((c1, c0))
                            } else if is_sub(c0, c1) {
                                Some((c0, c1))
                            } else {
                                None
                            };
                            if let Some((m1_root, p_root)) = matched {
                                push_comp(canon(&canonical_mask, w_lo), m1_root, p_root);
                            }
                        }
                    }
                    _ if matches!(
                        saveexec_op(name),
                        Some((SaveExecOp::AndN1 | SaveExecOp::AndN2 | SaveExecOp::Xor, is_b32))
                            if !program.wave64 || !is_b32
                    ) =>
                    {
                        let (op, _) = saveexec_op(name).expect("checked above");
                        if let Some(p_in) = inst.read(Reg::S(crate::ir::EXEC))
                            && let Some(new_exec) = last_write(inst, Reg::S(crate::ir::EXEC))
                            && (!program.wave64
                                || (inst
                                    .read(Reg::S(crate::ir::EXEC + 1))
                                    .is_some_and(|hi| wqm.pair_hi.get(&p_in) == Some(&hi))
                                    && last_write(inst, Reg::S(crate::ir::EXEC + 1))
                                        .is_some_and(|hi| wqm.pair_hi.get(&new_exec) == Some(&hi))))
                            && let Some(v0) = lo_val(inst, src, 0)
                        {
                            let c0 = canon(&canonical_mask, v0);
                            let c_exec = canon(&canonical_mask, p_in);
                            let matched = match op {
                                SaveExecOp::AndN2 => is_sub(c_exec, c0).then_some((c_exec, c0)),
                                SaveExecOp::AndN1 => {
                                    if is_sub(c0, c_exec) {
                                        Some((c0, c_exec))
                                    } else {
                                        and_pairs.get(&(c_exec, c0)).copied().map(|m1| (m1, c_exec))
                                    }
                                }
                                SaveExecOp::Xor => {
                                    if is_sub(c_exec, c0) {
                                        Some((c_exec, c0))
                                    } else if is_sub(c0, c_exec) {
                                        Some((c0, c_exec))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((m1_root, p_root)) = matched {
                                push_comp(canon(&canonical_mask, new_exec), m1_root, p_root);
                            }
                        }
                    }
                    _ if is_wrexec(name) => {
                        if let Some(p_in) = inst.read(Reg::S(crate::ir::EXEC))
                            && let Some(new_exec) = last_write(inst, Reg::S(crate::ir::EXEC))
                            && (!program.wave64
                                || (inst
                                    .read(Reg::S(crate::ir::EXEC + 1))
                                    .is_some_and(|hi| wqm.pair_hi.get(&p_in) == Some(&hi))
                                    && last_write(inst, Reg::S(crate::ir::EXEC + 1))
                                        .is_some_and(|hi| wqm.pair_hi.get(&new_exec) == Some(&hi))))
                            && let Some(v0) = lo_val(inst, src, 0)
                        {
                            let c0 = canon(&canonical_mask, v0);
                            let c_exec = canon(&canonical_mask, p_in);
                            let is_n2 = name.starts_with("s_andn2_");
                            let matched = if is_n2 {
                                is_sub(c_exec, c0).then_some((c_exec, c0))
                            } else if is_sub(c0, c_exec) {
                                Some((c0, c_exec))
                            } else {
                                and_pairs.get(&(c_exec, c0)).copied().map(|m1| (m1, c_exec))
                            };
                            if let Some((m1_root, p_root)) = matched {
                                push_comp(canon(&canonical_mask, new_exec), m1_root, p_root);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Propagate canonical entry EXEC across CFG blocks so `s_cbranch_execz`
        // skip edges know which canonical mask was tested zero.
        let exec_lo = Reg::S(crate::ir::EXEC);
        let entry_in = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == exec_lo)
            .map(|&(_, v)| canon(&canonical_mask, v));
        let n = program.blocks.len();
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum CfgCanon {
            Top,
            One(Value),
            Mixed,
        }
        let meet_c = |a: CfgCanon, b: CfgCanon| -> CfgCanon {
            match (a, b) {
                (CfgCanon::Top, x) | (x, CfgCanon::Top) => x,
                (CfgCanon::One(x), CfgCanon::One(y)) if x == y => CfgCanon::One(x),
                _ => CfgCanon::Mixed,
            }
        };
        let mut ent = vec![CfgCanon::Top; n];
        let mut ex = vec![CfgCanon::Top; n];
        loop {
            let mut ch = false;
            for (bi, block) in program.blocks.iter().enumerate() {
                let ne = if let Some(phi) = block.phis.iter().find(|p| p.reg == exec_lo) {
                    CfgCanon::One(canon(&canonical_mask, phi.value))
                } else {
                    let mut c = if bi == 0 {
                        entry_in.map_or(CfgCanon::Mixed, CfgCanon::One)
                    } else {
                        CfgCanon::Top
                    };
                    for &p in &block.preds {
                        c = meet_c(c, ex[p]);
                    }
                    c
                };
                let nx = if let Some(v) = block
                    .insts
                    .iter()
                    .rev()
                    .find_map(|i| last_write(i, exec_lo))
                {
                    CfgCanon::One(canon(&canonical_mask, v))
                } else {
                    ne
                };
                if ne != ent[bi] || nx != ex[bi] {
                    ent[bi] = ne;
                    ex[bi] = nx;
                    ch = true;
                }
            }
            if !ch {
                break;
            }
        }
        let entry_exec_canon: Vec<Option<Value>> = ent
            .into_iter()
            .map(|c| match c {
                CfgCanon::One(v) => Some(v),
                _ => None,
            })
            .collect();

        let mut execz_skip_edges: HashMap<(usize, usize), Value> = HashMap::new();
        for (bi, block) in program.blocks.iter().enumerate() {
            let Exit::Branch { taken, not_taken } = block.exit else {
                continue;
            };
            let Some(last) = block.insts.last() else {
                continue;
            };
            let skip_target = match last.name() {
                "s_cbranch_execz" => Some(taken),
                "s_cbranch_execnz" => Some(not_taken),
                _ => None,
            };
            if let Some(target) = skip_target {
                let exec_at_br = last
                    .read(exec_lo)
                    .or_else(|| {
                        block.insts[..block.insts.len() - 1]
                            .iter()
                            .rev()
                            .find_map(|i| last_write(i, exec_lo))
                    })
                    .map(|v| canon(&canonical_mask, v))
                    .or(entry_exec_canon[bi]);
                if let Some(ec) = exec_at_br {
                    execz_skip_edges.insert((bi, target), ec);
                }
            }
        }

        // Detect single-header, single-latch waterfall partition loops where:
        // - `exec_w` enters from outside the loop
        // - back-edge `back_exec` retires `m_iter` from `exec_phi` (`back_c` complements `(m_iter, cur_c)`)
        // - every exit edge proves `exec_rem == 0`
        // - a single write to `vreg` dominates `latch` (and feeds `v_phi` if header exits on `exec == 0`).
        let waterfall_loops = if n > 0 {
            let mut def_block: HashMap<Value, usize> = HashMap::new();
            for (bi, block) in program.blocks.iter().enumerate() {
                for phi in &block.phis {
                    def_block.insert(phi.value, bi);
                }
                for inst in &block.insts {
                    for &(_, w) in &inst.writes {
                        def_block.insert(w, bi);
                    }
                }
            }
            let mut reachable = vec![false; n];
            reachable[0] = true;
            let mut rstack = vec![0usize];
            while let Some(b) = rstack.pop() {
                for succ in program.blocks[b].exit.successors() {
                    if succ < n && !reachable[succ] {
                        reachable[succ] = true;
                        rstack.push(succ);
                    }
                }
            }
            let mut dom = vec![vec![false; n]; n];
            for b in 0..n {
                if !reachable[b] {
                    continue;
                }
                if b == 0 {
                    dom[0][0] = true;
                } else {
                    dom[b] = reachable.clone();
                }
            }
            loop {
                let mut ch = false;
                for b in 1..n {
                    if !reachable[b] {
                        continue;
                    }
                    let mut nd = vec![true; n];
                    for &p in &program.blocks[b].preds {
                        if reachable[p] {
                            for i in 0..n {
                                nd[i] &= dom[p][i];
                            }
                        }
                    }
                    nd[b] = true;
                    if nd != dom[b] {
                        dom[b] = nd;
                        ch = true;
                    }
                }
                if !ch {
                    break;
                }
            }
            let mut back_edges_by_header: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (latch, block) in program.blocks.iter().enumerate() {
                if !reachable[latch] {
                    continue;
                }
                for succ in block.exit.successors() {
                    if succ < n && dom[latch][succ] {
                        back_edges_by_header.entry(succ).or_default().push(latch);
                    }
                }
            }

            let exec_at_block_end = |bi: usize| -> Option<Value> {
                program.blocks[bi]
                    .insts
                    .iter()
                    .rev()
                    .find_map(|i| last_write(i, exec_lo).or_else(|| i.read(exec_lo)))
                    .or_else(|| {
                        program.blocks[bi]
                            .phis
                            .iter()
                            .find(|p| p.reg == exec_lo)
                            .map(|p| p.value)
                    })
                    .or(entry_exec_canon[bi])
                    .map(|v| canon(&canonical_mask, v))
            };
            let is_zero_op = |op: &Operand| -> bool {
                matches!(*op, Operand::Const(128) | Operand::Literal(0))
                    || matches!(*op, Operand::Scalar { code, .. } if code == NULL)
            };
            let exit_proves_exec_zero = |u: usize, v: usize, allowed_c: &[Value]| -> bool {
                let Exit::Branch { taken, not_taken } = program.blocks[u].exit else {
                    return false;
                };
                let Some(last) = program.blocks[u].insts.last() else {
                    return false;
                };
                let bname = last.name();
                if bname == "s_cbranch_execz" {
                    return v == taken
                        && exec_at_block_end(u).is_some_and(|c| allowed_c.contains(&c));
                }
                if bname == "s_cbranch_execnz" {
                    return v == not_taken
                        && exec_at_block_end(u).is_some_and(|c| allowed_c.contains(&c));
                }
                if matches!(bname, "s_cbranch_scc0" | "s_cbranch_scc1")
                    && let Some(scc_val) = last.read(Reg::Scc)
                    && let Some(def) = program.blocks[u]
                        .insts
                        .iter()
                        .rev()
                        .find(|i| i.write(Reg::Scc) == Some(scc_val))
                {
                    let scc_zero_edge = (bname == "s_cbranch_scc0" && v == taken)
                        || (bname == "s_cbranch_scc1" && v == not_taken);
                    let scc_one_edge = (bname == "s_cbranch_scc1" && v == taken)
                        || (bname == "s_cbranch_scc0" && v == not_taken);
                    if matches!(def.name(), "s_cmp_eq_u64" | "s_cmp_lg_u64")
                        && let Fields::Sop { src, .. } = &def.fields
                        && src.len() >= 2
                    {
                        let tested = if is_zero_op(&src[1]) {
                            lo_val(def, src, 0)
                        } else if is_zero_op(&src[0]) {
                            lo_val(def, src, 1)
                        } else {
                            None
                        };
                        if tested.is_some_and(|tv| allowed_c.contains(&canon(&canonical_mask, tv)))
                        {
                            return if def.name() == "s_cmp_eq_u64" {
                                scc_one_edge
                            } else {
                                scc_zero_edge
                            };
                        }
                    } else if let Some(ev) = last_write(def, exec_lo)
                        && (!program.wave64
                            || (!def.name().ends_with("_b32")
                                && last_write(def, Reg::S(crate::ir::EXEC + 1))
                                    .is_some_and(|hi| wqm.pair_hi.get(&ev) == Some(&hi))))
                        && (saveexec_op(def.name())
                            .is_some_and(|(_, is_b32)| !program.wave64 || !is_b32)
                            || is_wrexec(def.name())
                            || matches!(
                                def.name(),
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
                            ))
                        && allowed_c.contains(&canon(&canonical_mask, ev))
                    {
                        return scc_zero_edge;
                    }
                }
                false
            };

            let mut found = Vec::new();
            for (header, latches) in back_edges_by_header {
                if latches.len() != 1 {
                    continue;
                }
                let latch = latches[0];
                let mut loop_blocks = HashSet::new();
                loop_blocks.insert(header);
                if latch != header {
                    let mut stk = vec![latch];
                    loop_blocks.insert(latch);
                    while let Some(b) = stk.pop() {
                        for &p in &program.blocks[b].preds {
                            if reachable[p] && loop_blocks.insert(p) {
                                stk.push(p);
                            }
                        }
                    }
                }
                // Single-entry check: no non-header block may have an outside predecessor.
                let single_entry = loop_blocks.iter().all(|&b| {
                    b == header
                        || program.blocks[b]
                            .preds
                            .iter()
                            .all(|p| loop_blocks.contains(p))
                });
                if !single_entry {
                    continue;
                }
                let h_block = &program.blocks[header];
                let Some(exec_phi) = h_block.phis.iter().find(|p| p.reg == exec_lo) else {
                    continue;
                };
                if h_block.preds.len() != exec_phi.args.len() {
                    continue;
                }
                let exec_hi_phi = h_block
                    .phis
                    .iter()
                    .find(|p| p.reg == Reg::S(crate::ir::EXEC + 1));
                if program.wave64
                    && exec_hi_phi.is_none_or(|hp| {
                        hp.args.len() != h_block.preds.len()
                            || wqm.pair_hi.get(&exec_phi.value) != Some(&hp.value)
                    })
                {
                    continue;
                }
                let mut outside_w: Option<(Value, Option<Value>)> = None;
                let mut outside_mixed = false;
                let mut back_exec: Option<Value> = None;
                let mut back_exec_hi: Option<Value> = None;
                for (idx, (&pred, &arg)) in h_block.preds.iter().zip(&exec_phi.args).enumerate() {
                    let ahi = exec_hi_phi.and_then(|hp| hp.args.get(idx).copied());
                    if pred == latch && loop_blocks.contains(&pred) {
                        back_exec = Some(arg);
                        back_exec_hi = ahi;
                    } else if !loop_blocks.contains(&pred) {
                        let ac = canon(&canonical_mask, arg);
                        if program.wave64 && !ahi.is_some_and(|h| wqm.pair_hi.get(&arg) == Some(&h))
                        {
                            outside_mixed = true;
                        }
                        match outside_w {
                            None => outside_w = Some((ac, ahi)),
                            Some((prev, _)) if prev != ac => outside_mixed = true,
                            Some(_) => {}
                        }
                    }
                }
                let (Some((exec_w, exec_w_hi)), Some(back_exec)) = (outside_w, back_exec) else {
                    continue;
                };
                if program.wave64
                    && (exec_w_hi.is_none()
                        || !back_exec_hi.is_some_and(|bh| wqm.pair_hi.get(&back_exec) == Some(&bh)))
                {
                    continue;
                }
                if outside_mixed
                    || def_block
                        .get(&exec_w)
                        .is_some_and(|b| loop_blocks.contains(b))
                {
                    continue;
                }
                let cur_c = canon(&canonical_mask, exec_phi.value);
                let back_c = canon(&canonical_mask, back_exec);
                let m_iters: HashSet<Value> = complement_pair
                    .get(&back_c)
                    .into_iter()
                    .flat_map(|pairs| pairs.iter())
                    .filter_map(|&(m1, p)| (p == cur_c).then_some(m1))
                    .collect();
                if m_iters.is_empty() {
                    continue;
                }
                // Collect every exit edge leaving `loop_blocks`.
                let mut exits: Vec<(usize, usize)> = Vec::new();
                for &u in &loop_blocks {
                    for succ in program.blocks[u].exit.successors() {
                        if !loop_blocks.contains(&succ) {
                            exits.push((u, succ));
                        }
                    }
                }
                if exits.is_empty() {
                    continue;
                }
                // Collect VGPR writes inside `loop_blocks`: single write per reg dominating `latch`.
                let mut writes_by_vreg: BTreeMap<u8, Vec<(usize, usize, Value)>> = BTreeMap::new();
                for &b in &loop_blocks {
                    for (ii, inst) in program.blocks[b].insts.iter().enumerate() {
                        for &(r, w) in &inst.writes {
                            if let Reg::V(vr) = r {
                                writes_by_vreg.entry(vr).or_default().push((b, ii, w));
                            }
                        }
                    }
                }
                let latch_back_idx = h_block.preds.iter().position(|&p| p == latch);
                let mut targets = Vec::new();
                for (vr, ws) in writes_by_vreg {
                    if ws.len() != 1 {
                        continue;
                    }
                    let (b_w, i_w, v_next) = ws[0];
                    if !dom[latch][b_w] {
                        continue;
                    }
                    // Pre-write exits (`!dom[u][b_w]`) must prove `cur_c == 0` ONLY;
                    // post-write exits (`dom[u][b_w]`) must prove `back_c == 0` (or `cur_c == 0`).
                    if !exits.iter().all(|&(u, v)| {
                        if dom[u][b_w] {
                            exit_proves_exec_zero(u, v, &[back_c, cur_c])
                        } else {
                            exit_proves_exec_zero(u, v, &[cur_c])
                        }
                    }) {
                        continue;
                    }
                    let phi_opt = h_block.phis.iter().find(|p| p.reg == Reg::V(vr));
                    if let Some(vp) = phi_opt
                        && latch_back_idx.and_then(|idx| vp.args.get(idx).copied()) != Some(v_next)
                    {
                        continue;
                    }
                    let all_exits_cur_zero = exits
                        .iter()
                        .all(|&(u, v)| exit_proves_exec_zero(u, v, &[cur_c]));
                    let phi_exit = if all_exits_cur_zero {
                        phi_opt.map(|vp| vp.value)
                    } else {
                        None
                    };
                    targets.push(WaterfallTarget {
                        block_idx: b_w,
                        inst_idx: i_w,
                        dst_reg: vr,
                        v_next,
                        phi_exit,
                    });
                }
                if !targets.is_empty() {
                    found.push(WaterfallLoop {
                        loop_blocks,
                        exec_w,
                        exec_w_hi,
                        m_iters,
                        targets,
                    });
                }
            }
            found
        } else {
            Vec::new()
        };

        Self {
            program,
            wqm,
            classes,
            entry_preheader,
            uses_exec,
            const_u32,
            static_sampler_groups,
            static_sampler_sites,
            promoted_interp,
            bary_center,
            types,
            mask_high,
            readlane_tainted,
            resource_prov,
            canonical_mask,
            and_pairs,
            not_mask,
            complement_pair,
            wqm_sources,
            entry_exec_canon,
            execz_skip_edges,
            unlaunched_masks,
            exec_nonzero,
            waterfall_loops,
            pc_rel,
        }
    }

    pub(in crate::spirv::helper_lane) fn valu_src_need(
        &self,
        inst: &Inst,
        v: &crate::gfx10::Valu,
        src_idx: usize,
        dst_need: HalfFaithful,
    ) -> HalfFaithful {
        HalfFaithful::from_half_mask(super::super::super::half_live::valu_src_half_demand(
            inst,
            v,
            src_idx,
            dst_need.to_half_mask(),
            self.const_u32,
            !self.uses_exec,
        ))
    }

    pub(super) fn canon(&self, v: Value) -> Value {
        self.canonical_mask.get(&v).copied().unwrap_or(v)
    }

    pub(super) fn exec_scope_key(&self, raw_ev: Value) -> Value {
        let c = self.canon(raw_ev);
        if !self.program.wave64 || self.wqm.sub_of(raw_ev, c) {
            c
        } else {
            raw_ev
        }
    }

    fn exec_val_at(&self, bi: usize, ii: usize) -> Option<Value> {
        let exec_lo = Reg::S(crate::ir::EXEC);
        let block = &self.program.blocks[bi];
        block.insts[ii]
            .read(exec_lo)
            .or_else(|| {
                block.insts[..ii]
                    .iter()
                    .rev()
                    .find_map(|prev| last_write(prev, exec_lo))
            })
            .or_else(|| {
                block
                    .phis
                    .iter()
                    .find(|p| p.reg == exec_lo)
                    .map(|p| p.value)
            })
    }

    fn exec_faithful_at(
        &self,
        bi: usize,
        ii: usize,
        masks: &HashSet<Value>,
        entry_exec_faithful: &[bool],
    ) -> bool {
        let exec_lo = Reg::S(crate::ir::EXEC);
        let exec_hi = Reg::S(crate::ir::EXEC + 1);
        let block = &self.program.blocks[bi];
        let inst = &block.insts[ii];
        if let Some(v_lo) = inst.read(exec_lo) {
            return masks.contains(&v_lo)
                && (!self.program.wave64
                    || inst.read(exec_hi).is_some_and(|v_hi| masks.contains(&v_hi)))
                && self
                    .unlaunched_masks
                    .read_exec_unlaunched_zero(self.program, inst, (bi, ii));
        }
        let w32_hi_ok = self.program.wave64
            || self.unlaunched_masks.wave32_exec_hi_at.get(&(bi, ii))
                == Some(&UnlaunchedBits::Zero);
        if let Some(prev) = block.insts[..ii]
            .iter()
            .rev()
            .find(|p| last_write(p, exec_lo).is_some())
        {
            return last_write(prev, exec_lo).is_some_and(|v_lo| {
                let v_hi = last_write(prev, exec_hi);
                masks.contains(&v_lo)
                    && (!self.program.wave64 || v_hi.is_some_and(|hi| masks.contains(&hi)))
                    && w32_hi_ok
                    && self
                        .unlaunched_masks
                        .partial_active
                        .as_ref()
                        .is_none_or(|partial| {
                            partial.get(&v_lo) == Some(&UnlaunchedBits::Zero)
                                && (!self.program.wave64
                                    || v_hi.is_some_and(|hi| {
                                        partial.get(&hi) == Some(&UnlaunchedBits::Zero)
                                    }))
                        })
            });
        }
        entry_exec_faithful[bi] && w32_hi_ok
    }
}
