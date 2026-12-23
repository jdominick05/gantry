//! Whole-wave idempotent reduction recognizer (`Stage::Fragment`).
//!
//! Recognizes single-block reductions bracketed by
//! `s_or_saveexec_b{32,64} s_saved, -1` ... `s_mov_b{32,64} exec, s_saved`
//! (with either an internal `v_cndmask_b32` seed or a `set.inactive`-style
//! pre-fill, plus optional trailing `v_readlane_b32`), proves via a symbolic
//! `u64` lane-support bitset over every lane `0..wave_width` that all
//! live-outs equal the wave reduction of one idempotent operation, and provides
//! the metadata required to lower the entire region directly to Vulkan 1.3
//! `OpGroupNonUniform*` arithmetic.

use super::alu_spec::alu_spec;
use super::emit_stage::is_permlane;
use super::exec::{
    SaveExecOp, UnlaunchedMaskState, canonical_scalar_map, dpp_of, may_have_demote_at,
    reads_old_destination_reg, saveexec_op, scc_value_is_read,
};
use super::half::is_half_op;
use super::half_live::static_const_u32;
use super::helper_lane::{ExecClass, FragmentExecClasses, HalfFaithful, HelperFaithful};
use super::memory_helpers::{
    GlobalOp, MubufOp, ScratchOp, is_ds_wave_shuffle, parse_global, parse_scratch,
};
use super::typed_buffer::{mubuf_op, typed_access};
use super::wqm::WqmState;
use super::{MimgOp, inline_bits, is_exec_reg, is_vcc_reg, parse_mimg};
use crate::gfx10::{Dpp, Fields, NULL, Operand, Valu};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{HashMap, HashSet, VecDeque};

/// Supported idempotent reduction operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ReduceOp {
    UMin,
    UMax,
    SMin,
    SMax,
    BitwiseOr,
    BitwiseAnd,
}

impl ReduceOp {
    pub(super) fn from_valu(name: &str) -> Option<Self> {
        match name {
            "v_min_u32" => Some(Self::UMin),
            "v_max_u32" => Some(Self::UMax),
            "v_min_i32" => Some(Self::SMin),
            "v_max_i32" => Some(Self::SMax),
            "v_or_b32" => Some(Self::BitwiseOr),
            "v_and_b32" => Some(Self::BitwiseAnd),
            _ => None,
        }
    }

    pub(super) fn from_salu(name: &str) -> Option<Self> {
        match name {
            "s_min_u32" => Some(Self::UMin),
            "s_max_u32" => Some(Self::UMax),
            "s_min_i32" => Some(Self::SMin),
            "s_max_i32" => Some(Self::SMax),
            "s_or_b32" => Some(Self::BitwiseOr),
            "s_and_b32" => Some(Self::BitwiseAnd),
            _ => None,
        }
    }

    pub(super) fn identity(self) -> u32 {
        match self {
            Self::UMin | Self::BitwiseAnd => u32::MAX,
            Self::UMax | Self::BitwiseOr => 0,
            Self::SMin => i32::MAX as u32,
            Self::SMax => i32::MIN as u32,
        }
    }

    pub(super) fn eval(self, a: u32, b: u32) -> u32 {
        match self {
            Self::UMin => a.min(b),
            Self::UMax => a.max(b),
            Self::SMin => (a as i32).min(b as i32) as u32,
            Self::SMax => (a as i32).max(b as i32) as u32,
            Self::BitwiseOr => a | b,
            Self::BitwiseAnd => a & b,
        }
    }

    pub(super) fn spirv_opcode(self) -> u32 {
        match self {
            Self::SMin => super::OP_GROUP_NON_UNIFORM_S_MIN,
            Self::UMin => super::OP_GROUP_NON_UNIFORM_U_MIN,
            Self::SMax => super::OP_GROUP_NON_UNIFORM_S_MAX,
            Self::UMax => super::OP_GROUP_NON_UNIFORM_U_MAX,
            Self::BitwiseAnd => super::OP_GROUP_NON_UNIFORM_BITWISE_AND,
            Self::BitwiseOr => super::OP_GROUP_NON_UNIFORM_BITWISE_OR,
        }
    }
}

/// Source value fed by active lanes into the reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ReduceInput {
    Vgpr(Value),
    Sgpr(Value),
    Const(u32),
}

/// Soundness case selected for emitting one verified region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReductionCase {
    /// `s_active` has `ExecClass::HelperOff` and `!may_have_demote_at`.
    CoveredOnlyA1,
    /// `s_active` is `WqmWide` (or faithful `masks.contains`),
    /// `!may_have_demote_at`, and `input` is faithful on `s_active`.
    QuadPreReduceA2,
}

/// One verified single-block whole-wave reduction region.
#[derive(Clone, Debug)]
pub(super) struct WaveReductionRegion {
    pub(super) bi: usize,
    pub(super) prefill_start_ii: usize,
    pub(super) save_ii: usize,
    pub(super) exit_ii: usize,
    pub(super) op: ReduceOp,
    pub(super) input: ReduceInput,
    /// `EXEC` SSA value active before `prefill_start_ii` (always defined prior
    /// to any absorbed instruction).
    pub(super) active_exec_lo: Value,
    pub(super) active_exec_hi: Option<Value>,
    /// Mask SSA value whose bits select `input` vs `op.identity()`.
    pub(super) active_mask_lo: Value,
    pub(super) active_mask_hi: Option<Value>,
    /// Optional second pre-region mask operand when the region computes
    /// `s_mask = active_mask & active_mask_and` via `s_and_b{32,64}`.
    pub(super) active_mask_and: Option<(Value, Option<Value>)>,
    /// Original mask `Value` verified by `ExecClass` / `HelperFaithful` /
    /// `UnlaunchedMaskState` (equals `s_mask` for intersected masks, else
    /// `active_mask_lo`/`active_mask_hi`).
    pub(super) proof_mask_lo: Value,
    pub(super) proof_mask_hi: Option<Value>,
    pub(super) exit_exec_writes: Vec<(bool, Value)>,
    pub(super) saved_live_out_writes: Vec<(bool, Value)>,
    pub(super) live_out_vgprs: Vec<Value>,
    pub(super) live_out_sgprs: Vec<Value>,
    /// VGPRs written inside the region whose only outside reads are unobservable
    /// `old_dst` overwrites or absorbed loop-carried `old_dst` phis.
    pub(super) dead_temp_vgprs: Vec<Value>,
    pub(super) absorbed_trailing_readlanes: Vec<(usize, usize)>,
    pub(super) exempt_exec_values: Vec<Value>,
    pub(super) exempt_readlane_sites: Vec<(usize, usize)>,
    pub(super) case: ReductionCase,
}

/// All verified Fragment whole-wave reduction regions in one program.
#[derive(Clone, Debug, Default)]
pub(super) struct WaveReductionPlan {
    pub(super) regions: Vec<WaveReductionRegion>,
    site_to_region: HashMap<(usize, usize), usize>,
    pub(super) exempt_exec_values: HashSet<Value>,
    pub(super) exempt_readlane_sites: HashSet<(usize, usize)>,
    pub(super) extra_faithful_values: HashSet<Value>,
}

impl WaveReductionPlan {
    pub(super) fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    pub(super) fn is_absorbed(&self, bi: usize, ii: usize) -> bool {
        self.site_to_region.contains_key(&(bi, ii))
    }

    pub(super) fn region_at(&self, bi: usize, ii: usize) -> Option<&WaveReductionRegion> {
        self.site_to_region
            .get(&(bi, ii))
            .map(|&idx| &self.regions[idx])
    }

    pub(super) fn is_emit_site(&self, r: &WaveReductionRegion, bi: usize, ii: usize) -> bool {
        r.bi == bi && r.exit_ii == ii
    }

    pub(super) fn needs_quad_cap(&self) -> bool {
        !self.regions.is_empty()
    }

    pub(super) fn needs_helper_inv(&self) -> bool {
        !self.regions.is_empty()
    }

    pub(super) fn rebuild_indices(&mut self) {
        self.site_to_region.clear();
        self.exempt_exec_values.clear();
        self.exempt_readlane_sites.clear();
        self.extra_faithful_values.clear();
        for (idx, r) in self.regions.iter().enumerate() {
            for ii in r.prefill_start_ii..=r.exit_ii {
                self.site_to_region.insert((r.bi, ii), idx);
            }
            for &(tb, ti) in &r.absorbed_trailing_readlanes {
                self.site_to_region.insert((tb, ti), idx);
            }
            for &v in &r.exempt_exec_values {
                self.exempt_exec_values.insert(v);
            }
            for &site in &r.exempt_readlane_sites {
                self.exempt_readlane_sites.insert(site);
            }
            for &v in &r.live_out_vgprs {
                self.extra_faithful_values.insert(v);
            }
            for &v in &r.live_out_sgprs {
                self.extra_faithful_values.insert(v);
            }
        }
    }

    /// Analyze provisional whole-wave reduction candidates before `HelperFaithful`.
    /// Case A1 candidates without cross-region A2 dependencies are finalized by
    /// [`WaveReductionCandidates::initial_confirmed_a1`]; Case A2 candidates (and
    /// any A1 candidate depending on them) are confirmed via
    /// [`WaveReductionCandidates::confirm_step`] once `HelperFaithful` finishes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn analyze_candidates<'a>(
        program: &'a Program,
        uses_exec: bool,
        wqm: &'a WqmState,
        unlaunched_masks: &UnlaunchedMaskState,
        exec_classes: &FragmentExecClasses,
        const_u32: &HashMap<Value, u32>,
        live: &HashSet<Value>,
        is_fragment: bool,
    ) -> WaveReductionCandidates<'a> {
        let canon = canonical_scalar_map(program);
        let dead_temp_oracle = DeadTempOracle::new(program, wqm, canon);
        if !is_fragment || !uses_exec {
            return WaveReductionCandidates {
                regions: Vec::new(),
                dead_temp_oracle,
            };
        }
        let read_counts = count_value_reads(program);
        let def_sites = value_def_sites(program);

        let mut regions = Vec::new();
        for (bi, block) in program.blocks.iter().enumerate() {
            let mut ii = 0;
            while ii < block.insts.len() {
                if let Some(region) = try_match_region(
                    program,
                    uses_exec,
                    wqm,
                    unlaunched_masks,
                    exec_classes,
                    const_u32,
                    &dead_temp_oracle.canon,
                    live,
                    &read_counts,
                    &def_sites,
                    bi,
                    ii,
                ) {
                    let next = region
                        .absorbed_trailing_readlanes
                        .iter()
                        .map(|&(_, ti)| ti + 1)
                        .max()
                        .unwrap_or(region.exit_ii + 1);
                    regions.push(region);
                    ii = next;
                } else {
                    ii += 1;
                }
            }
        }
        WaveReductionCandidates {
            regions,
            dead_temp_oracle,
        }
    }
}

/// Structurally valid provisional reduction candidates paired with the dead-temp
/// oracle used for greatest-fixpoint confirmation across regions.
pub(super) struct WaveReductionCandidates<'a> {
    regions: Vec<WaveReductionRegion>,
    dead_temp_oracle: DeadTempOracle<'a>,
}

impl WaveReductionCandidates<'_> {
    /// Confirm Case A1 candidates via greatest-fixpoint dead-temp pruning over
    /// Case A1 candidates only (no Case A2 region may justify an A1 temp before
    /// Case A2 faithfulness is proven).
    pub(super) fn initial_confirmed_a1(&self) -> HashSet<(usize, usize)> {
        let mut active: Vec<bool> = self
            .regions
            .iter()
            .map(|r| r.case == ReductionCase::CoveredOnlyA1)
            .collect();
        self.greatest_fixpoint_prune(&mut active);
        self.regions
            .iter()
            .zip(&active)
            .filter_map(|(r, &keep)| keep.then_some((r.bi, r.save_ii)))
            .collect()
    }

    /// Return a plan containing only confirmed regions (used to feed
    /// `extra_faithful_values` cleanly without circular Case A2 self-seeding).
    pub(super) fn plan_for(&self, confirmed: &HashSet<(usize, usize)>) -> WaveReductionPlan {
        let regions = self
            .regions
            .iter()
            .filter(|r| confirmed.contains(&(r.bi, r.save_ii)))
            .cloned()
            .collect();
        let mut plan = WaveReductionPlan {
            regions,
            ..Default::default()
        };
        plan.rebuild_indices();
        plan
    }

    /// Run one confirmation step against `helper_faithful` and `readlane_tainted`:
    /// take `confirmed ∪ unconfirmed A1 ∪ currently-faithful A2`, prune via
    /// greatest-fixpoint dead-temp checking, and mark surviving regions confirmed.
    pub(super) fn confirm_step(
        &self,
        faithful: &HelperFaithful,
        exec_classes: &FragmentExecClasses,
        wqm: &WqmState,
        readlane_tainted: &HashSet<Value>,
        confirmed: &mut HashSet<(usize, usize)>,
    ) -> (WaveReductionPlan, bool) {
        let mut active: Vec<bool> = self
            .regions
            .iter()
            .map(|r| {
                confirmed.contains(&(r.bi, r.save_ii))
                    || match r.case {
                        ReductionCase::CoveredOnlyA1 => true,
                        ReductionCase::QuadPreReduceA2 => {
                            is_valid_a2(r, faithful, exec_classes, wqm, readlane_tainted)
                        }
                    }
            })
            .collect();
        self.greatest_fixpoint_prune(&mut active);
        let mut newly_confirmed = false;
        let mut kept = Vec::new();
        for (r, &keep) in self.regions.iter().zip(&active) {
            if keep {
                newly_confirmed |= confirmed.insert((r.bi, r.save_ii));
                kept.push(r.clone());
            }
        }
        let mut plan = WaveReductionPlan {
            regions: kept,
            ..Default::default()
        };
        plan.rebuild_indices();
        (plan, newly_confirmed)
    }

    fn greatest_fixpoint_prune(&self, active: &mut [bool]) {
        let mut assumed_absorbed: HashSet<(usize, usize)> = HashSet::new();
        let mut assumed_inputs: HashMap<Value, usize> = HashMap::new();
        for (r, &keep) in self.regions.iter().zip(active.iter()) {
            if keep {
                for_each_absorbed_site(r, |site| {
                    assumed_absorbed.insert(site);
                });
                if let ReduceInput::Vgpr(v) = r.input {
                    *assumed_inputs.entry(v).or_insert(0) += 1;
                }
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (i, r) in self.regions.iter().enumerate() {
                if !active[i] || r.dead_temp_vgprs.is_empty() {
                    continue;
                }
                let ok = r.dead_temp_vgprs.iter().all(|&v| {
                    self.dead_temp_oracle.is_dead_old_dst_only(
                        v,
                        r.input,
                        r.bi,
                        r.prefill_start_ii,
                        r.exit_ii,
                        &r.absorbed_trailing_readlanes,
                        &assumed_absorbed,
                        &assumed_inputs,
                    )
                });
                if !ok {
                    active[i] = false;
                    for_each_absorbed_site(r, |site| {
                        assumed_absorbed.remove(&site);
                    });
                    if let ReduceInput::Vgpr(v) = r.input
                        && let Some(cnt) = assumed_inputs.get_mut(&v)
                    {
                        *cnt -= 1;
                        if *cnt == 0 {
                            assumed_inputs.remove(&v);
                        }
                    }
                    changed = true;
                }
            }
        }
    }
}

fn for_each_absorbed_site(r: &WaveReductionRegion, mut visit: impl FnMut((usize, usize))) {
    for ii in r.prefill_start_ii..=r.exit_ii {
        visit((r.bi, ii));
    }
    for &site in &r.absorbed_trailing_readlanes {
        visit(site);
    }
}

fn is_valid_a2(
    r: &WaveReductionRegion,
    faithful: &HelperFaithful,
    exec_classes: &FragmentExecClasses,
    wqm: &WqmState,
    readlane_tainted: &HashSet<Value>,
) -> bool {
    let lo_ok = exec_classes.class_of(r.proof_mask_lo) == ExecClass::WqmWide
        || faithful.is_mask(r.proof_mask_lo);
    let hi_ok = r
        .proof_mask_hi
        .is_none_or(|hi| exec_classes.class_of(hi) == ExecClass::WqmWide || faithful.is_mask(hi));
    if !(lo_ok && hi_ok) {
        return false;
    }
    match r.input {
        ReduceInput::Const(_) => true,
        ReduceInput::Sgpr(s) => {
            !readlane_tainted.contains(&s) && faithful.has_at(s, HalfFaithful::FULL, r.bi)
        }
        ReduceInput::Vgpr(v) => {
            faithful.is_faithful_on_at(v, HalfFaithful::FULL, r.proof_mask_lo, wqm, r.bi)
        }
    }
}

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

struct DeadTempOracle<'a> {
    program: &'a Program,
    wqm: &'a WqmState,
    canon: HashMap<Value, Value>,
    dom: Vec<Vec<bool>>,
    def_site: HashMap<Value, Option<(usize, Option<usize>)>>,
    phi_uses: HashMap<Value, Vec<(usize, usize)>>,
    inst_uses: HashMap<Value, Vec<(usize, usize, Reg)>>,
    op_reads: Vec<Vec<Vec<Reg>>>,
}

impl<'a> DeadTempOracle<'a> {
    fn new(program: &'a Program, wqm: &'a WqmState, canon: HashMap<Value, Value>) -> Self {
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
    fn is_dead_old_dst_only(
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
fn for_each_inst_read(inst: &Inst, mut visit: impl FnMut(Value)) {
    for &(_, v) in &inst.reads {
        visit(v);
    }
}

/// Count all `Value` reads across `program` identically to [`StageEmit`] liveness.
fn count_value_reads(program: &Program) -> HashMap<Value, usize> {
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

fn value_def_sites(program: &Program) -> HashMap<Value, (usize, usize)> {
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

fn wave_width(program: &Program) -> usize {
    if program.wave64 { 64 } else { 32 }
}

fn full_wave_mask(program: &Program) -> u64 {
    if program.wave64 {
        u64::MAX
    } else {
        0xFFFF_FFFF
    }
}

fn canonical(canon: &HashMap<Value, Value>, v: Value) -> Value {
    canon.get(&v).copied().unwrap_or(v)
}

fn last_exec_writes(inst: &Inst) -> (Option<Value>, Option<Value>) {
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

fn exec_reads(program: &Program, inst: &Inst) -> Option<(Value, Option<Value>)> {
    let lo = inst.read(Reg::S(crate::ir::EXEC))?;
    let hi = if program.wave64 {
        Some(inst.read(Reg::S(crate::ir::EXEC + 1))?)
    } else {
        None
    };
    Some((lo, hi))
}

fn scalar_pair_reads(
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

fn pair_canon_eq(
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
fn match_or_saveexec_all_ones(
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

fn is_exec_mov(program: &Program, inst: &Inst) -> Option<(Value, Option<Value>)> {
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

fn is_exec_not(program: &Program, inst: &Inst) -> bool {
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

struct PrefillSeed {
    prefill_start_ii: usize,
    active_exec_lo: Value,
    active_exec_hi: Option<Value>,
    not_ii: usize,
    v_acc_seed: Value,
    v_x: Value,
    id: u32,
    exec_restored: bool,
    exempt_exec: Vec<Value>,
}

/// Match `set.inactive`-style pre-fill immediately before `save_ii`:
/// - `not_ii`: `s_not_b{32,64} exec, exec`
/// - `mov_ii`: `v_mov_b32 v_acc, ID` (reads `old_dst = v_x`)
/// - optional `restore_ii = save_ii - 1`: `s_not_b{32,64} exec, exec` OR `s_mov_b{32,64} exec, s_active`
fn match_prefill_before(
    program: &Program,
    block: &crate::ir::Block,
    save_ii: usize,
    const_u32: &HashMap<Value, u32>,
    canon: &HashMap<Value, Value>,
) -> Option<PrefillSeed> {
    if save_ii < 2 {
        return None;
    }
    let check_layout =
        |not_ii: usize, mov_ii: usize, restore_ii: Option<usize>| -> Option<PrefillSeed> {
            let not_inst = &block.insts[not_ii];
            if !is_exec_not(program, not_inst) {
                return None;
            }
            let (active_lo, active_hi) = exec_reads(program, not_inst)?;
            let mov_inst = &block.insts[mov_ii];
            if mov_inst.name() != "v_mov_b32" {
                return None;
            }
            let Fields::Valu(v) = &mov_inst.fields else {
                return None;
            };
            if !valu_has_no_mods(v) || v.dpp.is_some() || v.src.len() != 1 {
                return None;
            }
            let Some(Operand::Vector {
                reg: dst_reg,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            let id = static_const_u32(mov_inst, &v.src[0], const_u32, false)?;
            let v_x = mov_inst.read(Reg::V(dst_reg))?;
            let v_acc_seed = mov_inst.write(Reg::V(dst_reg))?;

            let mut exempt_exec = Vec::new();
            let (not_lo, not_hi) = last_exec_writes(not_inst);
            if let Some(lo) = not_lo {
                exempt_exec.push(lo);
            }
            if let Some(hi) = not_hi {
                exempt_exec.push(hi);
            }

            let exec_restored = if let Some(rii) = restore_ii {
                let r_inst = &block.insts[rii];
                if is_exec_not(program, r_inst) {
                    let (r_lo, r_hi) = last_exec_writes(r_inst);
                    if let Some(lo) = r_lo {
                        exempt_exec.push(lo);
                    }
                    if let Some(hi) = r_hi {
                        exempt_exec.push(hi);
                    }
                    true
                } else if let Some(src_pair) = is_exec_mov(program, r_inst) {
                    if !pair_canon_eq(canon, src_pair, (active_lo, active_hi)) {
                        return None;
                    }
                    let (r_lo, r_hi) = last_exec_writes(r_inst);
                    if let Some(lo) = r_lo {
                        exempt_exec.push(lo);
                    }
                    if let Some(hi) = r_hi {
                        exempt_exec.push(hi);
                    }
                    true
                } else {
                    return None;
                }
            } else {
                false
            };

            Some(PrefillSeed {
                prefill_start_ii: not_ii,
                active_exec_lo: active_lo,
                active_exec_hi: active_hi,
                not_ii,
                v_acc_seed,
                v_x,
                id,
                exec_restored,
                exempt_exec,
            })
        };

    if save_ii >= 3
        && let Some(p) = check_layout(save_ii - 3, save_ii - 2, Some(save_ii - 1))
    {
        return Some(p);
    }
    check_layout(save_ii - 2, save_ii - 1, None)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaneSym {
    Poison,
    Const(u32),
    Bits {
        op: Option<ReduceOp>,
        input: ReduceInput,
        bits: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarSym {
    Const(u32),
    Bits {
        op: Option<ReduceOp>,
        input: ReduceInput,
        bits: u64,
    },
}

#[derive(Clone, Copy)]
struct LaneVec([LaneSym; 64]);

impl LaneVec {
    fn poison() -> Self {
        Self([LaneSym::Poison; 64])
    }

    fn splat(sym: LaneSym) -> Self {
        Self([sym; 64])
    }
}

fn combine_lane_sym(a: LaneSym, b: LaneSym, op: ReduceOp) -> Option<LaneSym> {
    match (a, b) {
        (LaneSym::Poison, _) | (_, LaneSym::Poison) => None,
        (
            LaneSym::Bits {
                op: oa,
                input: ia,
                bits: ba,
            },
            LaneSym::Bits {
                op: ob,
                input: ib,
                bits: bb,
            },
        ) => {
            if ia == ib && (oa.is_none() || oa == Some(op)) && (ob.is_none() || ob == Some(op)) {
                Some(LaneSym::Bits {
                    op: Some(op),
                    input: ia,
                    bits: ba | bb,
                })
            } else {
                None
            }
        }
        (LaneSym::Bits { op: o, input, bits }, LaneSym::Const(c))
        | (LaneSym::Const(c), LaneSym::Bits { op: o, input, bits }) => {
            if (o.is_none() || o == Some(op)) && c == op.identity() {
                Some(LaneSym::Bits {
                    op: Some(op),
                    input,
                    bits,
                })
            } else {
                None
            }
        }
        (LaneSym::Const(c1), LaneSym::Const(c2)) => Some(LaneSym::Const(op.eval(c1, c2))),
    }
}

fn lane_to_scalar(sym: LaneSym) -> Option<ScalarSym> {
    match sym {
        LaneSym::Poison => None,
        LaneSym::Const(c) => Some(ScalarSym::Const(c)),
        LaneSym::Bits { op, input, bits } => Some(ScalarSym::Bits { op, input, bits }),
    }
}

fn scalar_to_lane(sym: ScalarSym) -> LaneSym {
    match sym {
        ScalarSym::Const(c) => LaneSym::Const(c),
        ScalarSym::Bits { op, input, bits } => LaneSym::Bits { op, input, bits },
    }
}

/// Exact DPP16 source lane index `0..width` for destination `lane` (`None` = OOB).
/// Supports RDNA2 DPP16 controls only (matching `emit_stage/wave.rs::dpp16`).
fn dpp16_src_lane(ctrl: u16, lane: usize) -> Option<usize> {
    let row = lane & !15;
    let in_row = lane & 15;
    match ctrl {
        0x000..=0x0FF => {
            let q = lane & 3;
            let sel = usize::from((ctrl >> (2 * q)) & 3);
            Some((lane & !3) | sel)
        }
        0x101..=0x10F => {
            let n = usize::from(ctrl & 0xF);
            (in_row + n < 16).then_some(row | (in_row + n))
        }
        0x111..=0x11F => {
            let n = usize::from(ctrl & 0xF);
            (in_row >= n).then(|| row | (in_row - n))
        }
        0x121..=0x12F => {
            let n = usize::from(ctrl & 0xF);
            Some(row | ((in_row + 16 - n) & 15))
        }
        0x140 => Some(row | (in_row ^ 15)),
        0x141 => Some(row | (in_row ^ 7)),
        0x150..=0x15F => {
            let n = usize::from(ctrl & 0xF);
            Some(row | n)
        }
        0x160..=0x16F => {
            let n = usize::from(ctrl & 0xF);
            Some(row | (in_row ^ n))
        }
        _ => None,
    }
}

fn dpp16_supported(ctrl: u16) -> bool {
    matches!(
        ctrl,
        0x000..=0x0FF | 0x101..=0x10F | 0x111..=0x11F | 0x121..=0x12F | 0x140..=0x141 | 0x150..=0x16F
    )
}

fn apply_dpp_read(
    src_lanes: &LaneVec,
    old_dst: &LaneVec,
    dpp: Dpp,
    width: usize,
) -> Option<LaneVec> {
    let mut out = LaneVec::poison();
    match dpp {
        Dpp::Lanes { sel, .. } => {
            for l in 0..width {
                let sub = ((sel >> (3 * (l & 7))) & 7) as usize;
                let k = (l & !7) | sub;
                out.0[l] = src_lanes.0[k];
            }
            Some(out)
        }
        Dpp::Row {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            ..
        } => {
            if !dpp16_supported(ctrl) {
                return None;
            }
            for l in 0..width {
                let row = l >> 4;
                let bank = (l >> 2) & 3;
                let en = ((row_mask >> row) & 1 != 0) && ((bank_mask >> bank) & 1 != 0);
                if !en {
                    out.0[l] = old_dst.0[l];
                } else if let Some(k) = dpp16_src_lane(ctrl, l) {
                    out.0[l] = src_lanes.0[k];
                } else if bound_ctrl {
                    out.0[l] = LaneSym::Const(0);
                } else {
                    out.0[l] = old_dst.0[l];
                }
            }
            Some(out)
        }
    }
}

fn static_permlane_sel(
    inst: &Inst,
    op: Operand,
    const_u32: &HashMap<Value, u32>,
    scalar_syms: &HashMap<Value, ScalarSym>,
) -> Option<u32> {
    match op {
        Operand::Scalar { code, .. } if code == NULL => Some(0),
        Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)).and_then(|v| {
            const_u32
                .get(&v)
                .copied()
                .or_else(|| match scalar_syms.get(&v) {
                    Some(&ScalarSym::Const(c)) => Some(c),
                    _ => None,
                })
        }),
        _ => inline_bits(&op),
    }
}

fn valu_has_no_mods(v: &Valu) -> bool {
    v.sdwa.is_none()
        && v.abs == 0
        && v.neg == 0
        && v.neg_hi == 0
        && !v.clamp
        && v.omod == 0
        && v.opsel == 0
        && v.opsel_hi == 0
}

fn is_nop_or_waitcnt(name: &str) -> bool {
    name == "s_nop" || name == "v_nop" || name.starts_with("s_waitcnt")
}

#[allow(clippy::too_many_arguments)]
fn try_match_region(
    program: &Program,
    uses_exec: bool,
    wqm: &WqmState,
    unlaunched_masks: &UnlaunchedMaskState,
    exec_classes: &FragmentExecClasses,
    const_u32: &HashMap<Value, u32>,
    canon: &HashMap<Value, Value>,
    live: &HashSet<Value>,
    read_counts: &HashMap<Value, usize>,
    def_sites: &HashMap<Value, (usize, usize)>,
    bi: usize,
    save_ii: usize,
) -> Option<WaveReductionRegion> {
    let block = &program.blocks[bi];
    let save_inst = &block.insts[save_ii];
    let (saved_lo, saved_hi, save_old_lo, save_old_hi) =
        match_or_saveexec_all_ones(program, save_inst, const_u32)?;
    let prefill = match_prefill_before(program, block, save_ii, const_u32, canon);

    // Search forward in the same block for the matching EXEC restore.
    let mut exit_ii = None;
    for ii in (save_ii + 1)..block.insts.len() {
        let inst = &block.insts[ii];
        if let Some(src_pair) = is_exec_mov(program, inst) {
            let saved_is_active = prefill.as_ref().is_none_or(|p| p.exec_restored);
            let matches_saved =
                saved_is_active && pair_canon_eq(canon, src_pair, (saved_lo, saved_hi));
            let matches_prefill_active = prefill.as_ref().is_some_and(|p| {
                !p.exec_restored
                    && pair_canon_eq(canon, src_pair, (p.active_exec_lo, p.active_exec_hi))
            });
            if matches_saved || matches_prefill_active {
                exit_ii = Some(ii);
                break;
            }
            return None;
        }
        if inst.writes.iter().any(|&(r, _)| is_exec_reg(r)) {
            return None;
        }
    }
    let exit_ii = exit_ii?;

    // Neither Case A1 nor Case A2 can emit when a prior `exp ... done` demote
    // could have cleared active bits in Vulkan while `s_active` still holds 1.
    if may_have_demote_at(program, uses_exec, wqm, (bi, save_ii)) {
        return None;
    }

    // Determine active_exec (defined before prefill_start_ii), prefill_start_ii,
    // and check SCC liveness across all absorbed instructions.
    let prefill_start_ii = prefill.as_ref().map_or(save_ii, |p| p.prefill_start_ii);
    let (active_exec_lo, active_exec_hi) =
        prefill.as_ref().map_or((save_old_lo, save_old_hi), |p| {
            (p.active_exec_lo, p.active_exec_hi)
        });
    let unlaunched_check = prefill.as_ref().map_or_else(
        || unlaunched_masks.read_exec_unlaunched_zero(program, save_inst, (bi, save_ii)),
        |p| {
            unlaunched_masks.read_exec_unlaunched_zero(
                program,
                &block.insts[p.not_ii],
                (bi, p.not_ii),
            )
        },
    );
    if !unlaunched_check {
        return None;
    }

    for ii in prefill_start_ii..=exit_ii {
        if let Some(scc) = block.insts[ii].write(Reg::Scc)
            && scc_value_is_read(program, scc)
        {
            return None;
        }
    }

    // If `prefill` had no restore before `save_ii`, `saved` holds `!s_active`
    // and must NOT be live outside the region.
    let saved_is_inverted = prefill.as_ref().is_some_and(|p| !p.exec_restored);
    if saved_is_inverted
        && (live.contains(&saved_lo) || saved_hi.is_some_and(|h| live.contains(&h)))
    {
        return None;
    }

    let width = wave_width(program);
    let full = full_wave_mask(program);

    let mut vgpr_syms: HashMap<Value, LaneVec> = HashMap::new();
    let mut scalar_syms: HashMap<Value, ScalarSym> = HashMap::new();
    let mut vgpr_aliases: HashMap<Value, Value> = HashMap::new();
    let mut readlane_sites: Vec<(usize, usize)> = Vec::new();

    let mut chosen_mask: Option<(Value, Option<Value>)> = prefill
        .as_ref()
        .map(|p| (p.active_exec_lo, p.active_exec_hi));
    let mut chosen_input: Option<ReduceInput> = prefill.as_ref().map(|p| ReduceInput::Vgpr(p.v_x));
    let mut seed_identity: Option<u32> = prefill.as_ref().map(|p| p.id);
    if let Some(p) = &prefill {
        let mut vec = LaneVec::poison();
        for l in 0..width {
            vec.0[l] = LaneSym::Bits {
                op: None,
                input: ReduceInput::Vgpr(p.v_x),
                bits: 1u64 << l,
            };
        }
        vgpr_syms.insert(p.v_acc_seed, vec);
    }

    // Record `s_not_b{32,64}` in this block up to `exit_ii` so
    // `v_cndmask_b32 v_acc, v_x, ID, s_not_active` resolves cleanly, and
    // track `s_and_b{32,64}` exact-mask intersections inside the region.
    let mut not_source_of: HashMap<(Value, Option<Value>), (Value, Option<Value>)> = HashMap::new();
    let mut and_source_of: HashMap<
        (Value, Option<Value>),
        ((Value, Option<Value>), (Value, Option<Value>)),
    > = HashMap::new();
    let expected_snot = if program.wave64 {
        "s_not_b64"
    } else {
        "s_not_b32"
    };
    let expected_sand = if program.wave64 {
        "s_and_b64"
    } else {
        "s_and_b32"
    };
    let expected_dwords = if program.wave64 { 2 } else { 1 };
    for inst in &block.insts[..exit_ii] {
        if inst.name() == expected_snot
            && let Fields::Sop { dst, src, .. } = &inst.fields
            && let (
                Some(Operand::Scalar {
                    code: dc,
                    dwords: dd,
                }),
                Some(src_op),
            ) = (*dst, src.first().copied())
            && dd == expected_dwords
            && !is_exec_reg(Reg::S(dc))
            && dc != crate::ir::VCC + 1
            && let Some(src_pair) = scalar_pair_reads(program, inst, src_op)
            && let Some(dlo) = inst.write(Reg::S(dc))
        {
            let dhi = if program.wave64 {
                inst.write(Reg::S(dc + 1))
            } else {
                None
            };
            not_source_of.insert(
                (canonical(canon, dlo), dhi.map(|h| canonical(canon, h))),
                src_pair,
            );
        }
    }

    let lookup_scalar_sym =
        |inst: &Inst, op: Operand, scalar_syms: &HashMap<Value, ScalarSym>| -> Option<ScalarSym> {
            if let Some(c) = static_const_u32(inst, &op, const_u32, false) {
                return Some(ScalarSym::Const(c));
            }
            if let Operand::Scalar { code, dwords: 1 } = op {
                return inst
                    .read(Reg::S(code))
                    .and_then(|v| scalar_syms.get(&v).copied());
            }
            None
        };

    let lookup_vgpr_lanes = |inst: &Inst,
                             op: Operand,
                             vgpr_syms: &HashMap<Value, LaneVec>,
                             scalar_syms: &HashMap<Value, ScalarSym>|
     -> Option<LaneVec> {
        match op {
            Operand::Vector { reg, dwords: 1 } => {
                let v = inst.read(Reg::V(reg))?;
                vgpr_syms.get(&v).copied()
            }
            Operand::Scalar { .. } => {
                lookup_scalar_sym(inst, op, scalar_syms).map(|s| LaneVec::splat(scalar_to_lane(s)))
            }
            _ => inline_bits(&op).map(|c| LaneVec::splat(LaneSym::Const(c))),
        }
    };

    let resolve_input = |inst: &Inst,
                         op: Operand,
                         const_u32: &HashMap<Value, u32>,
                         scalar_syms: &HashMap<Value, ScalarSym>,
                         vgpr_aliases: &HashMap<Value, Value>|
     -> Option<ReduceInput> {
        if let Some(c) = static_const_u32(inst, &op, const_u32, false) {
            return Some(ReduceInput::Const(c));
        }
        match op {
            Operand::Vector { reg, dwords: 1 } => {
                let v = inst.read(Reg::V(reg))?;
                let root = vgpr_aliases.get(&v).copied().unwrap_or(v);
                if let Some(&(db, di)) = def_sites.get(&root)
                    && db == bi
                    && di >= prefill_start_ii
                    && di <= exit_ii
                {
                    return None;
                }
                Some(ReduceInput::Vgpr(root))
            }
            Operand::Scalar { code, dwords: 1 } if code != NULL && !is_exec_reg(Reg::S(code)) => {
                let s = inst.read(Reg::S(code))?;
                if let Some(&ScalarSym::Const(c)) = scalar_syms.get(&s) {
                    return Some(ReduceInput::Const(c));
                }
                if let Some(&(db, di)) = def_sites.get(&s)
                    && db == bi
                    && di >= prefill_start_ii
                    && di <= exit_ii
                {
                    return None;
                }
                Some(ReduceInput::Sgpr(s))
            }
            _ => None,
        }
    };

    let mut matched_op: Option<ReduceOp> = None;

    for ii in (save_ii + 1)..exit_ii {
        let inst = &block.insts[ii];
        let name = inst.name();
        if is_nop_or_waitcnt(name) {
            continue;
        }

        if let Fields::Sop { dst, src, .. } = &inst.fields {
            if name == expected_sand
                && let Some(Operand::Scalar { code, dwords }) = *dst
                && dwords == expected_dwords
                && !is_exec_reg(Reg::S(code))
                && code != crate::ir::VCC + 1
                && src.len() >= 2
                && !(ReduceOp::from_salu(name).is_some()
                    && lookup_scalar_sym(inst, src[0], &scalar_syms).is_some()
                    && lookup_scalar_sym(inst, src[1], &scalar_syms).is_some())
                && let (Some(pair_a), Some(pair_b)) = (
                    scalar_pair_reads(program, inst, src[0]),
                    scalar_pair_reads(program, inst, src[1]),
                )
            {
                let resolve_mask_pair =
                    |pair: (Value, Option<Value>)| -> Option<(Value, Option<Value>)> {
                        let resolved = if !saved_is_inverted
                            && pair_canon_eq(canon, pair, (saved_lo, saved_hi))
                        {
                            (active_exec_lo, active_exec_hi)
                        } else {
                            pair
                        };
                        let defined_inside = [Some(resolved.0), resolved.1]
                            .into_iter()
                            .flatten()
                            .any(|v| {
                                def_sites.get(&v).is_some_and(|&(db, di)| {
                                    db == bi && di >= prefill_start_ii && di <= exit_ii
                                })
                            });
                        (!defined_inside).then_some(resolved)
                    };
                if let (Some(res_a), Some(res_b)) =
                    (resolve_mask_pair(pair_a), resolve_mask_pair(pair_b))
                    && let Some(dlo) = inst.write(Reg::S(code))
                {
                    let dhi = if program.wave64 {
                        Some(inst.write(Reg::S(code + 1))?)
                    } else {
                        None
                    };
                    and_source_of.insert(
                        (canonical(canon, dlo), dhi.map(|h| canonical(canon, h))),
                        (res_a, res_b),
                    );
                    continue;
                }
            }
            if let Some(op) = ReduceOp::from_salu(name) {
                if let Some(prev) = matched_op
                    && prev != op
                {
                    return None;
                }
                if let Some(id) = seed_identity
                    && id != op.identity()
                {
                    return None;
                }
                matched_op = Some(op);
                let Some(Operand::Scalar { code, dwords: 1 }) = *dst else {
                    return None;
                };
                if is_exec_reg(Reg::S(code)) {
                    return None;
                }
                let s0 = lookup_scalar_sym(inst, *src.first()?, &scalar_syms)?;
                let s1 = lookup_scalar_sym(inst, *src.get(1)?, &scalar_syms)?;
                let res = combine_lane_sym(scalar_to_lane(s0), scalar_to_lane(s1), op)
                    .and_then(lane_to_scalar)?;
                let dval = inst.write(Reg::S(code))?;
                scalar_syms.insert(dval, res);
                continue;
            }
            if name == "s_mov_b32"
                && let Some(Operand::Scalar { code, dwords: 1 }) = *dst
                && !is_exec_reg(Reg::S(code))
                && let Some(sym) = lookup_scalar_sym(inst, *src.first()?, &scalar_syms)
            {
                let dval = inst.write(Reg::S(code))?;
                scalar_syms.insert(dval, sym);
                continue;
            }
            if (name == "s_mov_b64" || name == expected_snot || name == "s_mov_b32")
                && let Some(Operand::Scalar { code, .. }) = *dst
                && !is_exec_reg(Reg::S(code))
            {
                continue;
            }
            return None;
        }

        if name == "v_readlane_b32" {
            let Fields::Valu(v) = &inst.fields else {
                return None;
            };
            if !valu_has_no_mods(v) || v.dpp.is_some() || v.src.len() != 2 {
                return None;
            }
            let Some(Operand::Scalar {
                code: dc,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            if is_exec_reg(Reg::S(dc)) || is_vcc_reg(Reg::S(dc)) {
                return None;
            }
            let k = static_const_u32(inst, &v.src[1], const_u32, false)?;
            let k = usize::try_from(k).ok()?;
            if k >= width {
                return None;
            }
            let lanes = lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms)?;
            let ssym = lane_to_scalar(lanes.0[k])?;
            let dval = inst.write(Reg::S(dc))?;
            scalar_syms.insert(dval, ssym);
            readlane_sites.push((bi, ii));
            continue;
        }

        let Fields::Valu(v) = &inst.fields else {
            return None;
        };

        if name == "v_cndmask_b32" {
            if !valu_has_no_mods(v) || v.dpp.is_some() || !(v.src.len() == 2 || v.src.len() == 3) {
                return None;
            }
            let Some(Operand::Vector {
                reg: dst_reg,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            let mask_op = if v.src.len() == 3 {
                v.src[2]
            } else {
                Operand::Scalar {
                    code: crate::ir::VCC,
                    dwords: expected_dwords,
                }
            };
            let mask_pair = scalar_pair_reads(program, inst, mask_op)?;
            let canon_mask = (
                canonical(canon, mask_pair.0),
                mask_pair.1.map(|h| canonical(canon, h)),
            );

            let uniform_const_vgpr = |lanes: &LaneVec| -> Option<u32> {
                match lanes.0[0] {
                    LaneSym::Const(c) if (1..width).all(|i| lanes.0[i] == LaneSym::Const(c)) => {
                        Some(c)
                    }
                    _ => None,
                }
            };
            let const0 = static_const_u32(inst, &v.src[0], const_u32, false).or_else(|| {
                lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms)
                    .and_then(|l| uniform_const_vgpr(&l))
            });
            let const1 = static_const_u32(inst, &v.src[1], const_u32, false).or_else(|| {
                lookup_vgpr_lanes(inst, v.src[1], &vgpr_syms, &scalar_syms)
                    .and_then(|l| uniform_const_vgpr(&l))
            });

            let (id, x_op, active_pair) = if let Some(id) = const0 {
                (id, v.src[1], mask_pair)
            } else if let Some(id) = const1
                && let Some(&orig) = not_source_of.get(&canon_mask)
            {
                (id, v.src[0], orig)
            } else {
                return None;
            };

            if let Some(op) = matched_op
                && id != op.identity()
            {
                return None;
            }
            if let Some(prev_id) = seed_identity
                && prev_id != id
            {
                return None;
            }
            let input = resolve_input(inst, x_op, const_u32, &scalar_syms, &vgpr_aliases)?;
            if let Some(prev_input) = chosen_input
                && prev_input != input
            {
                return None;
            }
            if let Some(prev_mask) = chosen_mask
                && !pair_canon_eq(canon, prev_mask, active_pair)
            {
                return None;
            }
            seed_identity = Some(id);
            chosen_input = Some(input);
            chosen_mask = Some(active_pair);

            let dval = inst.write(Reg::V(dst_reg))?;
            let mut vec = LaneVec::poison();
            for l in 0..width {
                vec.0[l] = LaneSym::Bits {
                    op: None,
                    input,
                    bits: 1u64 << l,
                };
            }
            vgpr_syms.insert(dval, vec);
            continue;
        }

        if name == "v_mov_b32" {
            if !valu_has_no_mods(v) || v.src.len() != 1 {
                return None;
            }
            let Some(Operand::Vector {
                reg: dst_reg,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            let dval = inst.write(Reg::V(dst_reg))?;
            if let Some(dpp) = v.dpp {
                let src_lanes = lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms)?;
                let old_dst = inst
                    .read(Reg::V(dst_reg))
                    .and_then(|ov| vgpr_syms.get(&ov).copied())
                    .unwrap_or_else(LaneVec::poison);
                let out = apply_dpp_read(&src_lanes, &old_dst, dpp, width)?;
                vgpr_syms.insert(dval, out);
                continue;
            }
            if let Some(lanes) = lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms) {
                vgpr_syms.insert(dval, lanes);
                continue;
            }
            if let Operand::Vector {
                reg: sreg,
                dwords: 1,
            } = v.src[0]
                && let Some(sv) = inst.read(Reg::V(sreg))
            {
                let root = vgpr_aliases.get(&sv).copied().unwrap_or(sv);
                vgpr_aliases.insert(dval, root);
                continue;
            }
            return None;
        }

        if name == "v_permlane16_b32" || name == "v_permlanex16_b32" {
            if v.dpp.is_some()
                || v.sdwa.is_some()
                || v.abs != 0
                || v.neg != 0
                || v.neg_hi != 0
                || v.opsel_hi != 0
                || v.clamp
                || v.omod != 0
                || v.src.len() != 3
            {
                return None;
            }
            let Some(Operand::Vector {
                reg: dst_reg,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            let is_x16 = name == "v_permlanex16_b32";
            let s1 = static_permlane_sel(inst, v.src[1], const_u32, &scalar_syms)?;
            let s2 = static_permlane_sel(inst, v.src[2], const_u32, &scalar_syms)?;
            let src_lanes = lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms)?;
            let mut out = LaneVec::poison();
            for l in 0..width {
                let place = l & 15;
                let word = if place < 8 { s1 } else { s2 };
                let nib = ((word >> (4 * (place & 7))) & 0xF) as usize;
                let row_base = if is_x16 { (l & !15) ^ 16 } else { l & !15 };
                let k = row_base | nib;
                out.0[l] = src_lanes.0[k];
            }
            let dval = inst.write(Reg::V(dst_reg))?;
            vgpr_syms.insert(dval, out);
            continue;
        }

        if let Some(op) = ReduceOp::from_valu(name) {
            if !valu_has_no_mods(v) || v.src.len() != 2 {
                return None;
            }
            if let Some(prev) = matched_op
                && prev != op
            {
                return None;
            }
            if let Some(id) = seed_identity
                && id != op.identity()
            {
                return None;
            }
            matched_op = Some(op);
            let Some(Operand::Vector {
                reg: dst_reg,
                dwords: 1,
            }) = v.dst
            else {
                return None;
            };
            let dval = inst.write(Reg::V(dst_reg))?;

            let s0_raw = lookup_vgpr_lanes(inst, v.src[0], &vgpr_syms, &scalar_syms)?;
            let old_dst = inst
                .read(Reg::V(dst_reg))
                .and_then(|ov| vgpr_syms.get(&ov).copied())
                .unwrap_or_else(LaneVec::poison);
            let s1 = lookup_vgpr_lanes(inst, v.src[1], &vgpr_syms, &scalar_syms)?;

            let mut out = LaneVec::poison();
            match v.dpp {
                None => {
                    for l in 0..width {
                        out.0[l] = combine_lane_sym(s0_raw.0[l], s1.0[l], op)?;
                    }
                }
                Some(Dpp::Lanes { sel, .. }) => {
                    for l in 0..width {
                        let sub = ((sel >> (3 * (l & 7))) & 7) as usize;
                        let k = (l & !7) | sub;
                        out.0[l] = combine_lane_sym(s0_raw.0[k], s1.0[l], op)?;
                    }
                }
                Some(Dpp::Row {
                    ctrl,
                    row_mask,
                    bank_mask,
                    bound_ctrl,
                    ..
                }) => {
                    if !dpp16_supported(ctrl) {
                        return None;
                    }
                    for l in 0..width {
                        let row = l >> 4;
                        let bank = (l >> 2) & 3;
                        let en = ((row_mask >> row) & 1 != 0) && ((bank_mask >> bank) & 1 != 0);
                        if !en {
                            out.0[l] = old_dst.0[l];
                        } else if let Some(k) = dpp16_src_lane(ctrl, l) {
                            out.0[l] = combine_lane_sym(s0_raw.0[k], s1.0[l], op)?;
                        } else if bound_ctrl {
                            out.0[l] = combine_lane_sym(LaneSym::Const(0), s1.0[l], op)?;
                        } else {
                            out.0[l] = old_dst.0[l];
                        }
                    }
                }
            }
            vgpr_syms.insert(dval, out);
            continue;
        }

        return None;
    }

    let op = matched_op?;
    let input = chosen_input?;
    let (mut proof_mask_lo, mut proof_mask_hi) = chosen_mask?;
    let canon_chosen = (
        canonical(canon, proof_mask_lo),
        proof_mask_hi.map(|h| canonical(canon, h)),
    );
    let (mut active_mask_lo, mut active_mask_hi, active_mask_and) =
        if let Some(&(pair_a, pair_b)) = and_source_of.get(&canon_chosen) {
            (pair_a.0, pair_a.1, Some(pair_b))
        } else {
            (proof_mask_lo, proof_mask_hi, None)
        };
    if !saved_is_inverted
        && pair_canon_eq(canon, (proof_mask_lo, proof_mask_hi), (saved_lo, saved_hi))
    {
        proof_mask_lo = active_exec_lo;
        proof_mask_hi = active_exec_hi;
        active_mask_lo = active_exec_lo;
        active_mask_hi = active_exec_hi;
    } else if active_mask_and.is_none()
        && [Some(active_mask_lo), active_mask_hi]
            .into_iter()
            .flatten()
            .any(|v| {
                def_sites
                    .get(&v)
                    .is_some_and(|&(db, di)| db == bi && di >= prefill_start_ii && di <= exit_ii)
            })
    {
        return None;
    }
    if let Some(id) = seed_identity
        && id != op.identity()
    {
        return None;
    }

    if program.wave64
        && (!proof_mask_hi.is_some_and(|hi| wqm.pair_hi.get(&proof_mask_lo) == Some(&hi))
            || !active_mask_hi.is_some_and(|hi| wqm.pair_hi.get(&active_mask_lo) == Some(&hi))
            || !active_mask_and
                .is_none_or(|(alo, ahi)| ahi.is_some_and(|h| wqm.pair_hi.get(&alo) == Some(&h)))
            || !active_exec_hi.is_some_and(|hi| wqm.pair_hi.get(&active_exec_lo) == Some(&hi)))
    {
        return None;
    }

    let mask_unlaunched_ok =
        unlaunched_masks.pair_values_unlaunched_zero(program, proof_mask_lo, proof_mask_hi)
            || unlaunched_masks.pair_values_unlaunched_zero(
                program,
                active_mask_lo,
                active_mask_hi,
            )
            || active_mask_and.is_some_and(|(alo, ahi)| {
                unlaunched_masks.pair_values_unlaunched_zero(program, alo, ahi)
            });
    if !pair_canon_eq(
        canon,
        (proof_mask_lo, proof_mask_hi),
        (active_exec_lo, active_exec_hi),
    ) && !mask_unlaunched_ok
    {
        return None;
    }

    // Absorb consecutive trailing `v_readlane_b32 s_out, v_acc, K` immediately after `exit_ii`.
    let mut absorbed_trailing = Vec::new();
    let mut scan_ii = exit_ii + 1;
    while scan_ii < block.insts.len() {
        let inst = &block.insts[scan_ii];
        if inst.name() != "v_readlane_b32" {
            break;
        }
        let Fields::Valu(v) = &inst.fields else {
            break;
        };
        if !valu_has_no_mods(v) || v.dpp.is_some() || v.src.len() != 2 {
            break;
        }
        let Some(Operand::Scalar {
            code: dc,
            dwords: 1,
        }) = v.dst
        else {
            break;
        };
        if is_exec_reg(Reg::S(dc)) || is_vcc_reg(Reg::S(dc)) {
            break;
        }
        let Some(k) = static_const_u32(inst, &v.src[1], const_u32, false)
            .and_then(|c| usize::try_from(c).ok())
            .filter(|&k| k < width)
        else {
            break;
        };
        let Operand::Vector {
            reg: sreg,
            dwords: 1,
        } = v.src[0]
        else {
            break;
        };
        let Some(v_src) = inst.read(Reg::V(sreg)) else {
            break;
        };
        let Some(lanes) = vgpr_syms.get(&v_src) else {
            break;
        };
        if let Some(ssym) = lane_to_scalar(lanes.0[k])
            && let Some(dval) = inst.write(Reg::S(dc))
        {
            scalar_syms.insert(dval, ssym);
            readlane_sites.push((bi, scan_ii));
            absorbed_trailing.push((bi, scan_ii));
            scan_ii += 1;
        } else {
            break;
        }
    }

    let mut internal_reads: HashMap<Value, usize> = HashMap::new();
    for ii in prefill_start_ii..=exit_ii {
        for_each_inst_read(&block.insts[ii], |rv| {
            *internal_reads.entry(rv).or_insert(0) += 1;
        });
    }
    for &(_, ti) in &absorbed_trailing {
        for_each_inst_read(&block.insts[ti], |rv| {
            *internal_reads.entry(rv).or_insert(0) += 1;
        });
    }

    let is_live_outside = |v: Value| -> bool {
        let total = read_counts.get(&v).copied().unwrap_or(0);
        let inside = internal_reads.get(&v).copied().unwrap_or(0);
        total > inside
    };

    let mut exempt_exec = prefill.map_or_else(Vec::new, |p| p.exempt_exec);
    let (save_elo, save_ehi) = last_exec_writes(save_inst);
    if let Some(v) = save_elo {
        exempt_exec.push(v);
    }
    if let Some(v) = save_ehi {
        exempt_exec.push(v);
    }
    let exit_inst = &block.insts[exit_ii];
    let mut exit_exec_writes = Vec::new();
    let (exit_elo, exit_ehi) = last_exec_writes(exit_inst);
    if let Some(v) = exit_elo {
        exit_exec_writes.push((false, v));
        exempt_exec.push(v);
    }
    if let Some(v) = exit_ehi {
        exit_exec_writes.push((true, v));
        exempt_exec.push(v);
    }

    let mut saved_live_out_writes = Vec::new();
    if is_live_outside(saved_lo) {
        saved_live_out_writes.push((false, saved_lo));
    }
    if let Some(sh) = saved_hi
        && is_live_outside(sh)
    {
        saved_live_out_writes.push((true, sh));
    }

    let is_full_lane = |sym: LaneSym| -> bool {
        matches!(
            sym,
            LaneSym::Bits { op: o, input: i, bits }
                if (o.is_none() || o == Some(op)) && i == input && bits == full
        )
    };
    let is_full_scalar = |sym: ScalarSym| -> bool {
        matches!(
            sym,
            ScalarSym::Bits { op: o, input: i, bits }
                if (o.is_none() || o == Some(op)) && i == input && bits == full
        )
    };

    let mut live_out_vgprs = Vec::new();
    let mut live_out_sgprs = Vec::new();
    let mut dead_temp_vgprs = Vec::new();
    let exempt_exec_set: HashSet<Value> = exempt_exec.iter().copied().collect();
    let mut saved_set = HashSet::new();
    saved_set.insert(saved_lo);
    if let Some(h) = saved_hi {
        saved_set.insert(h);
    }

    let all_region_sites =
        (prefill_start_ii..=exit_ii).chain(absorbed_trailing.iter().map(|&(_, ti)| ti));
    for site_ii in all_region_sites {
        for &(reg, v) in &block.insts[site_ii].writes {
            if reg == Reg::Scc || exempt_exec_set.contains(&v) || saved_set.contains(&v) {
                continue;
            }
            if !is_live_outside(v) {
                continue;
            }
            match reg {
                Reg::V(_) => {
                    if let Some(lanes) = vgpr_syms.get(&v)
                        && (0..width).all(|l| is_full_lane(lanes.0[l]))
                    {
                        live_out_vgprs.push(v);
                    } else {
                        dead_temp_vgprs.push(v);
                    }
                }
                Reg::S(_) => {
                    let sym = scalar_syms.get(&v)?;
                    if !is_full_scalar(*sym) {
                        return None;
                    }
                    live_out_sgprs.push(v);
                }
                _ => return None,
            }
        }
    }

    if live_out_vgprs.is_empty() && live_out_sgprs.is_empty() {
        return None;
    }

    for &(_, ti) in &absorbed_trailing {
        if let Some(dval) = block.insts[ti]
            .writes
            .iter()
            .find_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))
        {
            let sym = scalar_syms.get(&dval)?;
            if !is_full_scalar(*sym) {
                return None;
            }
        }
    }

    let mask_is_helper_off = exec_classes.is_helper_off(proof_mask_lo)
        && proof_mask_hi.is_none_or(|h| exec_classes.is_helper_off(h));
    let case = if mask_is_helper_off {
        ReductionCase::CoveredOnlyA1
    } else {
        ReductionCase::QuadPreReduceA2
    };

    Some(WaveReductionRegion {
        bi,
        prefill_start_ii,
        save_ii,
        exit_ii,
        op,
        input,
        active_exec_lo,
        active_exec_hi,
        active_mask_lo,
        active_mask_hi,
        active_mask_and,
        proof_mask_lo,
        proof_mask_hi,
        exit_exec_writes,
        saved_live_out_writes,
        live_out_vgprs,
        live_out_sgprs,
        dead_temp_vgprs,
        absorbed_trailing_readlanes: absorbed_trailing,
        exempt_exec_values: exempt_exec,
        exempt_readlane_sites: readlane_sites,
        case,
    })
}
