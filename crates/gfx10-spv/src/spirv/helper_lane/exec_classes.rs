//! Pixel-stage `EXEC` execution-class (`ExecClass`) and `HelperUniform` analyses.

use super::faithful::{HelperFaithful, compute_helper_faithful};
use super::super::alu_spec::Ty;
use super::super::exec::{
    UnlaunchedMaskState, is_vcc_compare, pruned_greatest_fixpoint,
    readlane_tainted_values_excluding, scalar_operand_value, uniform_mov_k, unlaunched_mask_state,
};
use super::super::wqm::WqmState;
use super::super::is_exec_reg;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

/// The class of one EXEC-pair value for pixel helper-lane checks (RFC 0007
/// section 6.5): `HelperOff` when the helper lanes' bit is provably clear on
/// the console, `WqmWide` when the value is an `s_wqm` result (or a copy or
/// phi of one) whose source `wave_wqm` replaces with `OpConstantTrue`, and
/// `Unsafe` for everything else (inverted masks, unknown states, any
/// instruction the class pass does not model).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::spirv) enum ExecClass {
    HelperOff,
    WqmWide,
    Unsafe,
}

/// Wave-uniform constant or SSA value provably held identically across all
/// initial helper lanes of a Fragment wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::spirv) enum HelperUniform {
    Const(u32),
    Value(Value),
}

/// Last SSA value written to `reg` by `inst` (instructions like
/// `s_andn2_wrexec_b64` push `EXEC` twice and SSA forwards the last write).
pub(super) fn last_write(inst: &Inst, reg: Reg) -> Option<Value> {
    inst.writes
        .iter()
        .rev()
        .find_map(|&(r, v)| (r == reg).then_some(v))
}

/// Precomputed per-value, per-block-entry EXEC classes, and helper-uniform
/// VGPR tracking for `Stage::Fragment`.
pub(in crate::spirv) struct FragmentExecClasses {
    classes: HashMap<Value, ExecClass>,
    entry_classes: Vec<ExecClass>,
    helper_uniform: HashMap<Value, HelperUniform>,
}

impl FragmentExecClasses {
    pub(in crate::spirv) fn new(program: &Program, wqm: &WqmState, entry_preheader: bool) -> Self {
        let classes = exec_classes(program, wqm, entry_preheader);
        let entry_classes = exec_entry_classes(program, &classes);
        Self {
            classes,
            entry_classes,
            helper_uniform: HashMap::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::spirv) fn with_helper_uniform_exempt(
        mut self,
        program: &Program,
        entry_preheader: bool,
        const_u32: &HashMap<Value, u32>,
        lane_varying: &HashSet<Value>,
        defined: &HashSet<Value>,
        types: &HashMap<Value, Ty>,
        mask_high: &HashSet<Value>,
        fill_writes: &HashMap<Value, (HelperUniform, bool)>,
        exempt_readlane: &HashSet<(usize, usize)>,
    ) -> Self {
        self.helper_uniform = compute_helper_uniform(
            program,
            &self.classes,
            &self.entry_classes,
            entry_preheader,
            const_u32,
            lane_varying,
            defined,
            types,
            mask_high,
            fill_writes,
            exempt_readlane,
        );
        self
    }

    pub(in crate::spirv) fn exec_class_at(&self, program: &Program, site: (usize, usize)) -> ExecClass {
        exec_class_at(program, &self.classes, &self.entry_classes, site.0, site.1)
    }

    pub(in crate::spirv) fn is_helper_off(&self, value: Value) -> bool {
        self.classes.get(&value) == Some(&ExecClass::HelperOff)
    }

    pub(in crate::spirv) fn class_of(&self, value: Value) -> ExecClass {
        self.classes
            .get(&value)
            .copied()
            .unwrap_or(ExecClass::Unsafe)
    }

    pub(in crate::spirv) fn helper_uniform(&self, value: Value) -> Option<HelperUniform> {
        self.helper_uniform.get(&value).copied()
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::spirv) fn helper_faithful_with(
        &self,
        program: &Program,
        wqm: &WqmState,
        entry_preheader: bool,
        uses_exec: bool,
        faithful_vgpr_seeds: &HashSet<Value>,
        const_u32: &HashMap<Value, u32>,
        static_sampler_groups: &BTreeMap<u8, (usize, u32)>,
        static_sampler_sites: &BTreeMap<(usize, usize), (usize, u32)>,
        promoted_interp: &HashSet<(usize, usize)>,
        bary_center: &HashSet<Value>,
        fill_writes: &HashMap<Value, (HelperUniform, bool)>,
        pc_rel: &super::super::pc_rel::PcRelPlan,
        sgpr_bindings: &[(Value, super::super::root::SgprBinding)],
        readonly_resources: &[super::super::ReadOnlyResource],
        unlaunched_masks: &UnlaunchedMaskState,
    ) -> HelperFaithful {
        let empty_sites = HashSet::new();
        let empty_vals = HashSet::new();
        self.helper_faithful_with_wave_reduce(
            program,
            wqm,
            entry_preheader,
            uses_exec,
            faithful_vgpr_seeds,
            const_u32,
            static_sampler_groups,
            static_sampler_sites,
            promoted_interp,
            bary_center,
            fill_writes,
            pc_rel,
            sgpr_bindings,
            readonly_resources,
            unlaunched_masks,
            &empty_sites,
            &empty_vals,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::spirv) fn helper_faithful_with_wave_reduce(
        &self,
        program: &Program,
        wqm: &WqmState,
        entry_preheader: bool,
        uses_exec: bool,
        faithful_vgpr_seeds: &HashSet<Value>,
        const_u32: &HashMap<Value, u32>,
        static_sampler_groups: &BTreeMap<u8, (usize, u32)>,
        static_sampler_sites: &BTreeMap<(usize, usize), (usize, u32)>,
        promoted_interp: &HashSet<(usize, usize)>,
        bary_center: &HashSet<Value>,
        fill_writes: &HashMap<Value, (HelperUniform, bool)>,
        pc_rel: &super::super::pc_rel::PcRelPlan,
        sgpr_bindings: &[(Value, super::super::root::SgprBinding)],
        readonly_resources: &[super::super::ReadOnlyResource],
        unlaunched_masks: &UnlaunchedMaskState,
        exempt_readlane: &HashSet<(usize, usize)>,
        extra_faithful_values: &HashSet<Value>,
    ) -> HelperFaithful {
        compute_helper_faithful(
            program,
            wqm,
            &self.classes,
            &self.entry_classes,
            entry_preheader,
            uses_exec,
            faithful_vgpr_seeds,
            const_u32,
            static_sampler_groups,
            static_sampler_sites,
            promoted_interp,
            bary_center,
            fill_writes,
            pc_rel,
            sgpr_bindings,
            readonly_resources,
            unlaunched_masks,
            exempt_readlane,
            extra_faithful_values,
        )
    }

    pub(in crate::spirv) fn helper_exact_data_values(
        &self,
        program: &Program,
        wqm: &WqmState,
        entry_preheader: bool,
        defined: &HashSet<Value>,
    ) -> HashSet<Value> {
        let empty_sites = HashSet::new();
        let empty_vals = HashSet::new();
        self.helper_exact_data_values_with(
            program,
            wqm,
            entry_preheader,
            defined,
            &empty_sites,
            &empty_vals,
        )
    }

    pub(in crate::spirv) fn helper_exact_data_values_with(
        &self,
        program: &Program,
        wqm: &WqmState,
        entry_preheader: bool,
        defined: &HashSet<Value>,
        promoted_interp: &HashSet<(usize, usize)>,
        bary_center: &HashSet<Value>,
    ) -> HashSet<Value> {
        let uses_exec = super::super::exec::program_uses_exec(program);
        let empty_u32 = HashMap::new();
        let empty_samplers = BTreeMap::new();
        let empty_static_sites = BTreeMap::new();
        let empty_fills = HashMap::new();
        let empty_pc_rel = super::super::pc_rel::PcRelPlan::default();
        let unlaunched_masks = unlaunched_mask_state(
            program,
            &empty_u32,
            entry_preheader,
            None,
            super::super::Stage::Fragment,
        );
        self.helper_faithful_with(
            program,
            wqm,
            entry_preheader,
            uses_exec,
            defined,
            &empty_u32,
            &empty_samplers,
            &empty_static_sites,
            promoted_interp,
            bary_center,
            &empty_fills,
            &empty_pc_rel,
            &[],
            &[],
            &unlaunched_masks,
        )
        .full_values()
    }
}

/// Lattice for CFG-level EXEC class propagation across blocks without EXEC
/// phis/writes: `Top > { HelperOff, WqmWide } > Unsafe`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CfgClass {
    Top,
    Class(ExecClass),
}

fn meet_cfg_class(a: CfgClass, b: CfgClass) -> CfgClass {
    match (a, b) {
        (CfgClass::Top, x) | (x, CfgClass::Top) => x,
        (CfgClass::Class(x), CfgClass::Class(y)) if x == y => CfgClass::Class(x),
        _ => CfgClass::Class(ExecClass::Unsafe),
    }
}

/// Per-block entry EXEC class via CFG dataflow over `Block::preds` (never
/// `Exit::successors()`, since `Exit::Indirect` has none):
/// - if `bi` has an EXEC phi `phi`, `entry_class[bi] = classes[phi.value]`;
/// - otherwise meet `exit_class[p]` over all `p` in `block.preds`, and for
///   `bi == 0` also meet with `classes[entry_exec]` (so a block-0 loop header /
///   `entry_preheader` meets both entry EXEC and any back-edge predecessor);
/// - `exit_class[bi]` is `classes[last_exec_write]` if `bi` writes `EXEC_LO`,
///   else `entry_class[bi]`.
/// Residual `Top` (unreachable blocks) maps to `Unsafe`.
fn exec_entry_classes(program: &Program, classes: &HashMap<Value, ExecClass>) -> Vec<ExecClass> {
    let exec_lo = Reg::S(crate::ir::EXEC);
    let class_of = |v: Value| classes.get(&v).copied().unwrap_or(ExecClass::Unsafe);
    let entry_exec_class = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == exec_lo)
        .map(|&(_, v)| class_of(v))
        .unwrap_or(ExecClass::Unsafe);
    let n = program.blocks.len();
    let mut entry_class = vec![CfgClass::Top; n];
    let mut exit_class = vec![CfgClass::Top; n];
    loop {
        let mut changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            let new_entry = if let Some(phi) = block.phis.iter().find(|p| p.reg == exec_lo) {
                CfgClass::Class(class_of(phi.value))
            } else {
                let mut c = if bi == 0 {
                    CfgClass::Class(entry_exec_class)
                } else {
                    CfgClass::Top
                };
                for &p in &block.preds {
                    c = meet_cfg_class(c, exit_class[p]);
                }
                c
            };
            let new_exit = if let Some(v) = block
                .insts
                .iter()
                .rev()
                .find_map(|i| last_write(i, exec_lo))
            {
                CfgClass::Class(class_of(v))
            } else {
                new_entry
            };
            if new_entry != entry_class[bi] || new_exit != exit_class[bi] {
                entry_class[bi] = new_entry;
                exit_class[bi] = new_exit;
                changed = true;
            }
        }
        if !changed {
            return entry_class
                .into_iter()
                .map(|c| match c {
                    CfgClass::Top => ExecClass::Unsafe,
                    CfgClass::Class(x) => x,
                })
                .collect();
        }
    }
}

/// The class of the EXEC in force at block `bi`, instruction `ii`: the value
/// the instruction reads, or — for SOP/SMEM instructions the IR records no
/// EXEC read on — the last EXEC write before it in the block, or the
/// CFG-propagated block entry class `entry_classes[bi]`.
fn exec_class_at(
    program: &Program,
    classes: &HashMap<Value, ExecClass>,
    entry_classes: &[ExecClass],
    bi: usize,
    ii: usize,
) -> ExecClass {
    let block = &program.blocks[bi];
    let exec_lo = Reg::S(crate::ir::EXEC);
    if let Some(v) = block.insts[ii].read(exec_lo) {
        return classes.get(&v).copied().unwrap_or(ExecClass::Unsafe);
    }
    for prev in block.insts[..ii].iter().rev() {
        if let Some(v) = last_write(prev, exec_lo) {
            return classes.get(&v).copied().unwrap_or(ExecClass::Unsafe);
        }
    }
    entry_classes[bi]
}

/// One class per EXEC SSA value, computed by independent closed pruned greatest
/// fixpoints for `HelperOff` and `WqmWide`; any value absent from both sets is
/// `Unsafe`.
fn exec_classes(
    program: &Program,
    wqm: &WqmState,
    entry_preheader: bool,
) -> HashMap<Value, ExecClass> {
    let exec_lo = Reg::S(crate::ir::EXEC);
    let helper_off_seeds: HashSet<Value> = program
        .inputs
        .iter()
        .filter(|(reg, _)| is_exec_reg(*reg))
        .map(|&(_, v)| v)
        .collect();
    let helper_off_set = pruned_greatest_fixpoint(
        program,
        entry_preheader,
        &helper_off_seeds,
        |inst, premise, out| {
            let name = inst.name();
            let helper_exec_in = inst.read(exec_lo).is_some_and(|v| premise.contains(&v))
                && (!program.wave64
                    || inst
                        .read(Reg::S(crate::ir::EXEC + 1))
                        .is_some_and(|v| premise.contains(&v)));
            if name.starts_with("v_cmpx_") || is_vcc_compare(inst) || super::super::wide::is_carry_op(name)
            {
                if helper_exec_in {
                    for &(reg, written) in &inst.writes {
                        if matches!(reg, Reg::S(_)) {
                            out.push(written);
                        }
                    }
                }
                return;
            }
            let Fields::Sop { src, .. } = &inst.fields else {
                return;
            };
            let helper_src_in = |i: usize| {
                let (code, dwords) = match src.get(i).copied() {
                    Some(Operand::Scalar { code, dwords }) => (code, dwords),
                    Some(Operand::Const(251)) => {
                        (crate::ir::VCC, if program.wave64 { 2 } else { 1 })
                    }
                    Some(Operand::Const(252)) => {
                        (crate::ir::EXEC, if program.wave64 { 2 } else { 1 })
                    }
                    _ => return false,
                };
                let lo_ok = inst
                    .read(Reg::S(code))
                    .is_some_and(|v| premise.contains(&v));
                let hi_ok = !program.wave64
                    || dwords != 2
                    || code
                        .checked_add(1)
                        .and_then(|c| inst.read(Reg::S(c)))
                        .is_some_and(|v| premise.contains(&v));
                lo_ok && hi_ok
            };
            let is_zero = |i: usize| matches!(src.get(i), Some(Operand::Const(128)));
            let is_all_ones = |i: usize| matches!(src.get(i), Some(Operand::Const(193)));
            match name {
                "s_mov_b32" | "s_mov_b64" => {
                    if helper_src_in(0) || is_zero(0) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_and_b32" | "s_and_b64" => {
                    if is_zero(0) || is_zero(1) || helper_src_in(0) || helper_src_in(1) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" | "s_cselect_b32"
                | "s_cselect_b64" => {
                    if (helper_src_in(0) || is_zero(0)) && (helper_src_in(1) || is_zero(1)) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_andn2_b32" | "s_andn2_b64" => {
                    if is_zero(0) || is_all_ones(1) || helper_src_in(0) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_orn2_b32" | "s_orn2_b64" => {
                    if (helper_src_in(0) || is_zero(0)) && is_all_ones(1) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                _ if super::super::exec::saveexec_op(inst.name()).is_some() => {
                    let (op, _) = super::super::exec::saveexec_op(inst.name()).expect("checked above");
                    let exec_new = match op {
                        super::super::exec::SaveExecOp::And => {
                            helper_exec_in || helper_src_in(0) || is_zero(0)
                        }
                        super::super::exec::SaveExecOp::Or | super::super::exec::SaveExecOp::Xor => {
                            helper_exec_in && (helper_src_in(0) || is_zero(0))
                        }
                        super::super::exec::SaveExecOp::AndN1 => helper_exec_in || is_all_ones(0),
                        super::super::exec::SaveExecOp::AndN2 => helper_src_in(0) || is_zero(0),
                        super::super::exec::SaveExecOp::OrN2
                        | super::super::exec::SaveExecOp::Nand
                        | super::super::exec::SaveExecOp::Nor
                        | super::super::exec::SaveExecOp::Xnor
                        | super::super::exec::SaveExecOp::OrN1 => false,
                    };
                    for &(reg, written) in &inst.writes {
                        if reg == Reg::Scc {
                            continue;
                        }
                        if is_exec_reg(reg) {
                            if exec_new {
                                out.push(written);
                            }
                        } else if helper_exec_in {
                            out.push(written);
                        }
                    }
                }
                "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" => {
                    if helper_exec_in || is_all_ones(0) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => {
                    if helper_src_in(0) || is_zero(0) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                _ => {}
            }
        },
    );

    let is_wqm_seed = |inst: &Inst| {
        matches!(inst.name(), "s_wqm_b32" | "s_wqm_b64")
            && matches!(
                &inst.fields,
                Fields::Sop { src, .. }
                    if src
                        .first()
                        .and_then(|op| scalar_operand_value(inst, op))
                        .is_some_and(|v| wqm.all_active.contains(&v))
            )
    };
    let wqm_wide_seeds: HashSet<Value> = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|inst| is_wqm_seed(inst))
        .flat_map(|inst| {
            inst.writes
                .iter()
                .filter(|&&(r, _)| r != Reg::Scc)
                .map(|&(_, v)| v)
        })
        .collect();
    let wqm_wide_set = pruned_greatest_fixpoint(
        program,
        entry_preheader,
        &wqm_wide_seeds,
        |inst, premise, out| {
            let Fields::Sop { src, .. } = &inst.fields else {
                return;
            };
            let src_in = |i: usize| {
                src.get(i)
                    .and_then(|op| scalar_operand_value(inst, op))
                    .is_some_and(|v| premise.contains(&v))
            };
            let helper_src_in = |i: usize| {
                src.get(i)
                    .and_then(|op| scalar_operand_value(inst, op))
                    .is_some_and(|v| helper_off_set.contains(&v))
            };
            let is_zero = |i: usize| matches!(src.get(i), Some(Operand::Const(128)));
            let is_all_ones = |i: usize| matches!(src.get(i), Some(Operand::Const(193)));
            let old_in = inst.read(exec_lo).is_some_and(|v| premise.contains(&v));
            match inst.name() {
                "s_wqm_b32" | "s_wqm_b64" => {
                    if is_wqm_seed(inst) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_mov_b32" | "s_mov_b64" => {
                    if src_in(0) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_cselect_b32" | "s_cselect_b64" => {
                    if src_in(0) && src_in(1) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_and_b32" | "s_and_b64" => {
                    if (src_in(0) && src_in(1))
                        || (src_in(0) && is_all_ones(1))
                        || (src_in(1) && is_all_ones(0))
                    {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_or_b32" | "s_or_b64" => {
                    if (src_in(0) && (src_in(1) || is_zero(1) || helper_src_in(1)))
                        || (src_in(1) && (is_zero(0) || helper_src_in(0)))
                    {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_xor_b32" | "s_xor_b64" => {
                    if (src_in(0) && is_zero(1)) || (src_in(1) && is_zero(0)) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                "s_andn2_b32" | "s_andn2_b64" => {
                    if src_in(0) && is_zero(1) {
                        for &(reg, written) in &inst.writes {
                            if reg != Reg::Scc {
                                out.push(written);
                            }
                        }
                    }
                }
                _ if super::super::exec::saveexec_op(inst.name()).is_some() => {
                    let (op, _) = super::super::exec::saveexec_op(inst.name()).expect("checked above");
                    let exec_new = op == super::super::exec::SaveExecOp::And
                        && old_in
                        && (src_in(0) || is_all_ones(0));
                    for &(reg, written) in &inst.writes {
                        if reg == Reg::Scc {
                            continue;
                        }
                        if is_exec_reg(reg) {
                            if exec_new {
                                out.push(written);
                            }
                        } else if old_in {
                            out.push(written);
                        }
                    }
                }
                _ => {}
            }
        },
    );

    let mut classes = HashMap::new();
    for v in wqm_wide_set {
        classes.insert(v, ExecClass::WqmWide);
    }
    for v in helper_off_set {
        classes.insert(v, ExecClass::HelperOff);
    }
    classes
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UniformState {
    Top,
    Uniform(HelperUniform),
    Bottom,
}

fn meet_uniform(a: UniformState, b: UniformState) -> UniformState {
    match (a, b) {
        (UniformState::Top, x) | (x, UniformState::Top) => x,
        (UniformState::Uniform(x), UniformState::Uniform(y)) if x == y => UniformState::Uniform(x),
        _ => UniformState::Bottom,
    }
}

/// VGPRs provably holding a single wave-uniform constant or SGPR SSA value
/// identically across all initial helper lanes of a Fragment wave (e.g.,
/// `v_mov_b32 v, K` under `WqmWide` followed only by `HelperOff` writes,
/// propagating through moves and phis).
#[allow(clippy::too_many_arguments)]
fn compute_helper_uniform(
    program: &Program,
    classes: &HashMap<Value, ExecClass>,
    entry_classes: &[ExecClass],
    entry_preheader: bool,
    const_u32: &HashMap<Value, u32>,
    lane_varying: &HashSet<Value>,
    defined: &HashSet<Value>,
    types: &HashMap<Value, Ty>,
    mask_high: &HashSet<Value>,
    fill_writes: &HashMap<Value, (HelperUniform, bool)>,
    exempt_readlane: &HashSet<(usize, usize)>,
) -> HashMap<Value, HelperUniform> {
    // Lane-read SGPR producers (`v_readfirstlane_b32`, `v_readlane_b32`) can
    // inspect helper lanes if executed under WQM when Vulkan excludes helpers.
    // Exclude them and phis fed by them from wave-uniform fallback values.
    let readlane_tainted = readlane_tainted_values_excluding(
        program,
        |v| classes.get(&v) == Some(&ExecClass::HelperOff),
        exempt_readlane,
    );

    let is_uniform_sgpr = |v: Value| -> bool {
        defined.contains(&v)
            && !lane_varying.contains(&v)
            && types.get(&v).copied() != Some(Ty::Bool)
            && !mask_high.contains(&v)
            && !readlane_tainted.contains(&v)
    };

    let mut states: HashMap<Value, UniformState> = HashMap::new();
    for &(_, v) in &program.inputs {
        states.insert(v, UniformState::Bottom);
    }
    for block in &program.blocks {
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_)) {
                states.insert(phi.value, UniformState::Top);
            }
        }
        for inst in &block.insts {
            for &(reg, v) in &inst.writes {
                if matches!(reg, Reg::V(_)) {
                    states.insert(v, UniformState::Top);
                }
            }
        }
    }

    let state_of = |states: &HashMap<Value, UniformState>, v: Value| {
        states.get(&v).copied().unwrap_or(UniformState::Bottom)
    };

    loop {
        let mut changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                let next = if (entry_preheader && bi == 0) || phi.args.is_empty() {
                    UniformState::Bottom
                } else {
                    let mut acc = UniformState::Top;
                    for &arg in &phi.args {
                        if arg != phi.value {
                            acc = meet_uniform(acc, state_of(&states, arg));
                        }
                    }
                    acc
                };
                if next != state_of(&states, phi.value) {
                    states.insert(phi.value, next);
                    changed = true;
                }
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                if !inst.writes.iter().any(|(r, _)| matches!(r, Reg::V(_))) {
                    continue;
                }
                let exec_class = exec_class_at(program, classes, entry_classes, bi, ii);
                match exec_class {
                    ExecClass::HelperOff => {
                        let ignores_exec = inst.name() == "v_writelane_b32";
                        for &(reg, written) in &inst.writes {
                            if !matches!(reg, Reg::V(_)) {
                                continue;
                            }
                            let next = if let Some(&(k, _)) = fill_writes.get(&written) {
                                UniformState::Uniform(k)
                            } else if ignores_exec {
                                UniformState::Bottom
                            } else {
                                inst.read(reg)
                                    .map_or(UniformState::Bottom, |old| state_of(&states, old))
                            };
                            if next != state_of(&states, written) {
                                states.insert(written, next);
                                changed = true;
                            }
                        }
                    }
                    ExecClass::WqmWide => {
                        let mov_state = if let Some(k) =
                            uniform_mov_k(inst, const_u32, &is_uniform_sgpr)
                        {
                            UniformState::Uniform(k)
                        } else if inst.name() == "v_mov_b32"
                            && !super::super::valu_unsupported_modifier(inst)
                            && matches!(
                                &inst.fields,
                                Fields::Valu(v)
                                    if v.sdwa.is_none()
                                        && v.dpp.is_none()
                                        && v.abs == 0
                                        && v.neg == 0
                                        && !v.clamp
                                        && v.omod == 0
                                        && (v.opsel & 0xF) == 0
                            )
                            && let Fields::Valu(v) = &inst.fields
                            && let Some(Operand::Vector { reg, dwords: 1 }) = v.src.first().copied()
                        {
                            inst.read(Reg::V(reg))
                                .map_or(UniformState::Bottom, |vv| state_of(&states, vv))
                        } else {
                            UniformState::Bottom
                        };
                        for &(reg, written) in &inst.writes {
                            if !matches!(reg, Reg::V(_)) {
                                continue;
                            }
                            let next = fill_writes
                                .get(&written)
                                .map_or(mov_state, |&(k, _)| UniformState::Uniform(k));
                            if next != state_of(&states, written) {
                                states.insert(written, next);
                                changed = true;
                            }
                        }
                    }
                    ExecClass::Unsafe => {
                        for &(reg, written) in &inst.writes {
                            if !matches!(reg, Reg::V(_)) {
                                continue;
                            }
                            let next = fill_writes
                                .get(&written)
                                .map_or(UniformState::Bottom, |&(k, _)| UniformState::Uniform(k));
                            if next != state_of(&states, written) {
                                states.insert(written, next);
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            return states
                .into_iter()
                .filter_map(|(v, st)| match st {
                    UniformState::Uniform(k) => Some((v, k)),
                    UniformState::Top | UniformState::Bottom => None,
                })
                .collect();
        }
    }
}
