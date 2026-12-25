//! Exported whole-wave reduction plan, region, and candidate types.

use super::super::exec::{UnlaunchedMaskState, canonical_scalar_map};
use super::super::helper_lane::{ExecClass, FragmentExecClasses, HalfFaithful, HelperFaithful};
use super::super::wqm::WqmState;
use super::analysis::{DeadTempOracle, count_value_reads, value_def_sites};
use super::match_region::try_match_region;
use crate::ir::{Program, Value};
use std::collections::{HashMap, HashSet};

/// Supported idempotent reduction operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::spirv) enum ReduceOp {
    UMin,
    UMax,
    SMin,
    SMax,
    BitwiseOr,
    BitwiseAnd,
}

impl ReduceOp {
    pub(in crate::spirv) fn from_valu(name: &str) -> Option<Self> {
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

    pub(in crate::spirv) fn from_salu(name: &str) -> Option<Self> {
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

    pub(in crate::spirv) fn identity(self) -> u32 {
        match self {
            Self::UMin | Self::BitwiseAnd => u32::MAX,
            Self::UMax | Self::BitwiseOr => 0,
            Self::SMin => i32::MAX as u32,
            Self::SMax => i32::MIN as u32,
        }
    }

    pub(in crate::spirv) fn eval(self, a: u32, b: u32) -> u32 {
        match self {
            Self::UMin => a.min(b),
            Self::UMax => a.max(b),
            Self::SMin => (a as i32).min(b as i32) as u32,
            Self::SMax => (a as i32).max(b as i32) as u32,
            Self::BitwiseOr => a | b,
            Self::BitwiseAnd => a & b,
        }
    }

    pub(in crate::spirv) fn spirv_opcode(self) -> u32 {
        match self {
            Self::SMin => super::super::OP_GROUP_NON_UNIFORM_S_MIN,
            Self::UMin => super::super::OP_GROUP_NON_UNIFORM_U_MIN,
            Self::SMax => super::super::OP_GROUP_NON_UNIFORM_S_MAX,
            Self::UMax => super::super::OP_GROUP_NON_UNIFORM_U_MAX,
            Self::BitwiseAnd => super::super::OP_GROUP_NON_UNIFORM_BITWISE_AND,
            Self::BitwiseOr => super::super::OP_GROUP_NON_UNIFORM_BITWISE_OR,
        }
    }
}

/// Source value fed by active lanes into the reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::spirv) enum ReduceInput {
    Vgpr(Value),
    Sgpr(Value),
    Const(u32),
}

/// Soundness case selected for emitting one verified region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::spirv) enum ReductionCase {
    /// `s_active` has `ExecClass::HelperOff` and `!may_have_demote_at`.
    CoveredOnlyA1,
    /// `s_active` is `WqmWide` (or faithful `masks.contains`),
    /// `!may_have_demote_at`, and `input` is faithful on `s_active`.
    QuadPreReduceA2,
}

/// One verified single-block whole-wave reduction region.
#[derive(Clone, Debug)]
pub(in crate::spirv) struct WaveReductionRegion {
    pub(in crate::spirv) bi: usize,
    pub(in crate::spirv) prefill_start_ii: usize,
    pub(in crate::spirv) save_ii: usize,
    pub(in crate::spirv) exit_ii: usize,
    pub(in crate::spirv) op: ReduceOp,
    pub(in crate::spirv) input: ReduceInput,
    /// `EXEC` SSA value active before `prefill_start_ii` (always defined prior
    /// to any absorbed instruction).
    pub(in crate::spirv) active_exec_lo: Value,
    pub(in crate::spirv) active_exec_hi: Option<Value>,
    /// Mask SSA value whose bits select `input` vs `op.identity()`.
    pub(in crate::spirv) active_mask_lo: Value,
    pub(in crate::spirv) active_mask_hi: Option<Value>,
    /// Optional second pre-region mask operand when the region computes
    /// `s_mask = active_mask & active_mask_and` via `s_and_b{32,64}`.
    pub(in crate::spirv) active_mask_and: Option<(Value, Option<Value>)>,
    /// Original mask `Value` verified by `ExecClass` / `HelperFaithful` /
    /// `UnlaunchedMaskState` (equals `s_mask` for intersected masks, else
    /// `active_mask_lo`/`active_mask_hi`).
    pub(in crate::spirv) proof_mask_lo: Value,
    pub(in crate::spirv) proof_mask_hi: Option<Value>,
    pub(in crate::spirv) exit_exec_writes: Vec<(bool, Value)>,
    pub(in crate::spirv) saved_live_out_writes: Vec<(bool, Value)>,
    pub(in crate::spirv) live_out_vgprs: Vec<Value>,
    pub(in crate::spirv) live_out_sgprs: Vec<Value>,
    /// VGPRs written inside the region whose only outside reads are unobservable
    /// `old_dst` overwrites or absorbed loop-carried `old_dst` phis.
    pub(in crate::spirv) dead_temp_vgprs: Vec<Value>,
    pub(in crate::spirv) absorbed_trailing_readlanes: Vec<(usize, usize)>,
    pub(in crate::spirv) exempt_exec_values: Vec<Value>,
    pub(in crate::spirv) exempt_readlane_sites: Vec<(usize, usize)>,
    pub(in crate::spirv) case: ReductionCase,
}

/// All verified Fragment whole-wave reduction regions in one program.
#[derive(Clone, Debug, Default)]
pub(in crate::spirv) struct WaveReductionPlan {
    pub(in crate::spirv) regions: Vec<WaveReductionRegion>,
    site_to_region: HashMap<(usize, usize), usize>,
    pub(in crate::spirv) exempt_exec_values: HashSet<Value>,
    pub(in crate::spirv) exempt_readlane_sites: HashSet<(usize, usize)>,
    pub(in crate::spirv) extra_faithful_values: HashSet<Value>,
}

impl WaveReductionPlan {
    pub(in crate::spirv) fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    pub(in crate::spirv) fn is_absorbed(&self, bi: usize, ii: usize) -> bool {
        self.site_to_region.contains_key(&(bi, ii))
    }

    pub(in crate::spirv) fn region_at(&self, bi: usize, ii: usize) -> Option<&WaveReductionRegion> {
        self.site_to_region
            .get(&(bi, ii))
            .map(|&idx| &self.regions[idx])
    }

    pub(in crate::spirv) fn is_emit_site(
        &self,
        r: &WaveReductionRegion,
        bi: usize,
        ii: usize,
    ) -> bool {
        r.bi == bi && r.exit_ii == ii
    }

    pub(in crate::spirv) fn needs_quad_cap(&self) -> bool {
        !self.regions.is_empty()
    }

    pub(in crate::spirv) fn needs_helper_inv(&self) -> bool {
        !self.regions.is_empty()
    }

    pub(in crate::spirv) fn rebuild_indices(&mut self) {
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
    pub(in crate::spirv) fn analyze_candidates<'a>(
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
pub(in crate::spirv) struct WaveReductionCandidates<'a> {
    regions: Vec<WaveReductionRegion>,
    dead_temp_oracle: DeadTempOracle<'a>,
}

impl WaveReductionCandidates<'_> {
    /// Confirm Case A1 candidates via greatest-fixpoint dead-temp pruning over
    /// Case A1 candidates only (no Case A2 region may justify an A1 temp before
    /// Case A2 faithfulness is proven).
    pub(in crate::spirv) fn initial_confirmed_a1(&self) -> HashSet<(usize, usize)> {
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
    pub(in crate::spirv) fn plan_for(
        &self,
        confirmed: &HashSet<(usize, usize)>,
    ) -> WaveReductionPlan {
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
    pub(in crate::spirv) fn confirm_step(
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
