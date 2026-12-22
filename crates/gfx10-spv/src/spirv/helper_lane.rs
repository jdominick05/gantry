//! Fragment helper-lane analyses (`ExecClass`, `helper_faithful` coupled
//! mask/half dataflow, `helper_uniform`, quad-local `v_permlane16_b32` /
//! DPP / `ds_swizzle` classification, and DPP helper-lane refusal checking).

use super::alu_spec::Ty;
use super::exec::{
    ExecKnownNonZero, SaveExecOp, UnlaunchedBits, UnlaunchedMaskState, dpp_of, exec_known_nonzero,
    is_exec_write_form, is_quad_local_dpp, is_vcc_compare, mask_high_values,
    pruned_greatest_fixpoint, readlane_only_tainted_values_excluding,
    readlane_tainted_values_excluding, reads_old_destination_reg, saveexec_op,
    scalar_operand_value, uniform_mov_k, unlaunched_mask_state, uses_destination,
};
use super::half::{HalfOp, half_op};
use super::memory_helpers::{GlobalOp, MubufOp, ScratchOp, parse_global, parse_scratch};
use super::typed_buffer::mubuf_op;
use super::wqm::WqmState;
use super::{ImageShape, MimgOp, is_exec_reg, is_vcc_reg, parse_mimg};
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

/// The class of one EXEC-pair value for pixel helper-lane checks (RFC 0007
/// section 6.5): `HelperOff` when the helper lanes' bit is provably clear on
/// the console, `WqmWide` when the value is an `s_wqm` result (or a copy or
/// phi of one) whose source `wave_wqm` replaces with `OpConstantTrue`, and
/// `Unsafe` for everything else (inverted masks, unknown states, any
/// instruction the class pass does not model).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExecClass {
    HelperOff,
    WqmWide,
    Unsafe,
}

/// Wave-uniform constant or SSA value provably held identically across all
/// initial helper lanes of a Fragment wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum HelperUniform {
    Const(u32),
    Value(Value),
}

/// Static quad-local `v_permlane16_b32` selector classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PermlaneQuadLocal {
    pub(super) s1: u32,
    pub(super) s2: u32,
    pub(super) quad_uniform: bool,
}

impl PermlaneQuadLocal {
    /// Within-quad source lane index `0..4` for `place` in `0..16`.
    pub(super) fn lane_in_quad(self, place: u32) -> u32 {
        let word = if place < 8 { self.s1 } else { self.s2 };
        ((word >> (4 * (place & 7))) & 0xF) & 3
    }

    /// Whether `OpGroupNonUniformQuadBroadcast` lowering needs
    /// `SubgroupLocalInvocationId` (false when every lane reads the same
    /// within-quad lane).
    pub(super) fn needs_lane(self) -> bool {
        if !self.quad_uniform {
            return true;
        }
        let q0 = self.lane_in_quad(0);
        (1..4).any(|p| self.lane_in_quad(p) != q0)
    }
}

fn static_permlane_selector(
    inst: &Inst,
    op: Operand,
    const_u32: &HashMap<Value, u32>,
) -> Option<u32> {
    match op {
        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
        Operand::Scalar { code, dwords: 1 } => inst
            .read(Reg::S(code))
            .and_then(|v| const_u32.get(&v).copied()),
        _ => super::inline_bits(&op),
    }
}

/// Last SSA value written to `reg` by `inst` (instructions like
/// `s_andn2_wrexec_b64` push `EXEC` twice and SSA forwards the last write).
fn last_write(inst: &Inst, reg: Reg) -> Option<Value> {
    inst.writes
        .iter()
        .rev()
        .find_map(|&(r, v)| (r == reg).then_some(v))
}

/// Classify `v_permlane16_b32` with static `u32` selectors whose lanes never
/// cross a 4-lane quad boundary: `forall i in 0..16, (nib(i) >> 2) == (i >> 2)`.
/// `v_permlanex16_b32` always swaps across 16-lane rows and returns `None`.
pub(super) fn permlane_quad_local(
    inst: &Inst,
    const_u32: &HashMap<Value, u32>,
) -> Option<PermlaneQuadLocal> {
    if inst.name() != "v_permlane16_b32" {
        return None;
    }
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    if v.src.len() != 3 {
        return None;
    }
    let s1 = static_permlane_selector(inst, v.src[1], const_u32)?;
    let s2 = static_permlane_selector(inst, v.src[2], const_u32)?;
    let nib = |i: u32| -> u32 {
        let word = if i < 8 { s1 } else { s2 };
        (word >> (4 * (i & 7))) & 0xF
    };
    if !(0..16).all(|i| (nib(i) >> 2) == (i >> 2)) {
        return None;
    }
    let quad_uniform = (0..16).all(|i| (nib(i) & 3) == (nib(i & 3) & 3));
    Some(PermlaneQuadLocal {
        s1,
        s2,
        quad_uniform,
    })
}

/// Precomputed per-value, per-block-entry EXEC classes, and helper-uniform
/// VGPR tracking for `Stage::Fragment`.
pub(super) struct FragmentExecClasses {
    classes: HashMap<Value, ExecClass>,
    entry_classes: Vec<ExecClass>,
    helper_uniform: HashMap<Value, HelperUniform>,
}

impl FragmentExecClasses {
    pub(super) fn new(program: &Program, wqm: &WqmState, entry_preheader: bool) -> Self {
        let classes = exec_classes(program, wqm, entry_preheader);
        let entry_classes = exec_entry_classes(program, &classes);
        Self {
            classes,
            entry_classes,
            helper_uniform: HashMap::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_helper_uniform_exempt(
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

    pub(super) fn exec_class_at(&self, program: &Program, site: (usize, usize)) -> ExecClass {
        exec_class_at(program, &self.classes, &self.entry_classes, site.0, site.1)
    }

    pub(super) fn is_helper_off(&self, value: Value) -> bool {
        self.classes.get(&value) == Some(&ExecClass::HelperOff)
    }

    pub(super) fn class_of(&self, value: Value) -> ExecClass {
        self.classes
            .get(&value)
            .copied()
            .unwrap_or(ExecClass::Unsafe)
    }

    pub(super) fn helper_uniform(&self, value: Value) -> Option<HelperUniform> {
        self.helper_uniform.get(&value).copied()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn helper_faithful_with(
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
        pc_rel: &super::pc_rel::PcRelPlan,
        sgpr_bindings: &[(Value, super::root::SgprBinding)],
        readonly_resources: &[super::ReadOnlyResource],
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
    pub(super) fn helper_faithful_with_wave_reduce(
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
        pc_rel: &super::pc_rel::PcRelPlan,
        sgpr_bindings: &[(Value, super::root::SgprBinding)],
        readonly_resources: &[super::ReadOnlyResource],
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

    pub(super) fn helper_exact_data_values(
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

    pub(super) fn helper_exact_data_values_with(
        &self,
        program: &Program,
        wqm: &WqmState,
        entry_preheader: bool,
        defined: &HashSet<Value>,
        promoted_interp: &HashSet<(usize, usize)>,
        bary_center: &HashSet<Value>,
    ) -> HashSet<Value> {
        let uses_exec = super::exec::program_uses_exec(program);
        let empty_u32 = HashMap::new();
        let empty_samplers = BTreeMap::new();
        let empty_static_sites = BTreeMap::new();
        let empty_fills = HashMap::new();
        let empty_pc_rel = super::pc_rel::PcRelPlan::default();
        let unlaunched_masks = unlaunched_mask_state(
            program,
            &empty_u32,
            entry_preheader,
            None,
            super::Stage::Fragment,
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
            if name.starts_with("v_cmpx_") || is_vcc_compare(inst) || super::wide::is_carry_op(name)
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
                _ if super::exec::saveexec_op(inst.name()).is_some() => {
                    let (op, _) = super::exec::saveexec_op(inst.name()).expect("checked above");
                    let exec_new = match op {
                        super::exec::SaveExecOp::And => {
                            helper_exec_in || helper_src_in(0) || is_zero(0)
                        }
                        super::exec::SaveExecOp::Or | super::exec::SaveExecOp::Xor => {
                            helper_exec_in && (helper_src_in(0) || is_zero(0))
                        }
                        super::exec::SaveExecOp::AndN1 => helper_exec_in || is_all_ones(0),
                        super::exec::SaveExecOp::AndN2 => helper_src_in(0) || is_zero(0),
                        super::exec::SaveExecOp::OrN2
                        | super::exec::SaveExecOp::Nand
                        | super::exec::SaveExecOp::Nor
                        | super::exec::SaveExecOp::Xnor
                        | super::exec::SaveExecOp::OrN1 => false,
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
                _ if super::exec::saveexec_op(inst.name()).is_some() => {
                    let (op, _) = super::exec::saveexec_op(inst.name()).expect("checked above");
                    let exec_new = op == super::exec::SaveExecOp::And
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
                            && !super::valu_unsupported_modifier(inst)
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

/// Per-half helper-lane faithfulness bitmask (`LO = 1, HI = 2, FULL = 3`).
/// A value's half is faithful when EFEM's translation and RDNA 2 hardware
/// hold the exact same 16 bits on every lane of every launched 2x2 quad
/// (covered AND initial helper).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub(super) struct HalfFaithful(u8);

impl HalfFaithful {
    pub(super) const NONE: Self = Self(0);
    pub(super) const LO: Self = Self(1);
    pub(super) const HI: Self = Self(2);
    pub(super) const FULL: Self = Self(3);

    pub(super) fn contains(self, need: Self) -> bool {
        (self.0 & need.0) == need.0
    }

    pub(super) fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub(super) fn is_full(self) -> bool {
        self.0 == Self::FULL.0
    }

    pub(super) fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(super) fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub(super) fn complement(self) -> Self {
        Self((!self.0) & Self::FULL.0)
    }

    pub(super) fn from_high(high: bool) -> Self {
        if high { Self::HI } else { Self::LO }
    }

    pub(super) fn from_lo_hi(lo: bool, hi: bool) -> Self {
        Self(u8::from(lo) | (u8::from(hi) << 1))
    }

    pub(super) fn from_half_mask(mask: super::half_live::HalfMask) -> Self {
        Self(mask.raw())
    }

    pub(super) fn to_half_mask(self) -> super::half_live::HalfMask {
        super::half_live::HalfMask::from_lo_hi(self.contains(Self::LO), self.contains(Self::HI))
    }
}

/// Coupled helper-lane faithfulness state computed for `Stage::Fragment`:
/// - `values`: per-value globally faithful `HalfFaithful` bits (`LO`, `HI`, `FULL`);
/// - `masks`: boolean mask SSA values whose per-lane bit on all 4 quad lanes
///   (covered and initial helper) in EFEM matches hardware bit-for-bit;
/// - `scoped_lo` / `scoped_hi`: widest faithful mask `M` (when not globally
///   faithful) on which `v`'s LO / HI 16-bit half matches hardware bit-for-bit;
/// - `wqm_sources`: `LaneBool` `s_wqm` destination -> source mask (`src <= dst`).
#[derive(Clone, Debug, Default)]
pub(super) struct HelperFaithful {
    pub(super) values: HashMap<Value, HalfFaithful>,
    pub(super) masks: HashSet<Value>,
    pub(super) scoped_lo: HashMap<Value, Value>,
    pub(super) scoped_hi: HashMap<Value, Value>,
    pub(super) wqm_sources: HashMap<Value, Value>,
    pub(super) canonical_mask: HashMap<Value, Value>,
    pub(super) entry_exec_canon: Vec<Option<Value>>,
    /// Post-loop faithfulness grants from waterfall-loop partition invariants:
    /// `v_next -> (loop_blocks, scope_opt, halves)` valid outside `loop_blocks`.
    pub(super) waterfall_grants: HashMap<Value, (HashSet<usize>, Option<Value>, HalfFaithful)>,
}

impl HelperFaithful {
    pub(super) fn get(&self, value: Value) -> HalfFaithful {
        self.values
            .get(&value)
            .copied()
            .unwrap_or(HalfFaithful::NONE)
    }

    pub(super) fn get_at(&self, value: Value, bi: usize) -> HalfFaithful {
        let mut out = self.get(value);
        if let Some((loop_blocks, None, halves)) = self.waterfall_grants.get(&value)
            && !loop_blocks.contains(&bi)
        {
            out = out.union(*halves);
        }
        out
    }

    pub(super) fn has(&self, value: Value, need: HalfFaithful) -> bool {
        self.get(value).contains(need)
    }

    pub(super) fn has_at(&self, value: Value, need: HalfFaithful, bi: usize) -> bool {
        self.get_at(value, bi).contains(need)
    }

    pub(super) fn is_full(&self, value: Value) -> bool {
        self.get(value).is_full()
    }

    pub(super) fn is_full_at(&self, value: Value, bi: usize) -> bool {
        self.get_at(value, bi).is_full()
    }

    pub(super) fn is_mask(&self, value: Value) -> bool {
        self.masks.contains(&value)
    }

    pub(super) fn full_values(&self) -> HashSet<Value> {
        self.values
            .iter()
            .filter_map(|(&v, &bits)| bits.is_full().then_some(v))
            .collect()
    }

    pub(super) fn mask_sub_of(&self, x: Value, target: Value, wqm: &WqmState) -> bool {
        if wqm.sub_of(x, target) {
            return true;
        }
        let mut cur = target;
        for _ in 0..8 {
            let Some(&src) = self.wqm_sources.get(&cur) else {
                break;
            };
            if wqm.sub_of(x, src) {
                return true;
            }
            cur = src;
        }
        false
    }

    pub(super) fn scoped_of(&self, half: HalfFaithful, value: Value) -> Option<Value> {
        if half == HalfFaithful::LO {
            self.scoped_lo.get(&value).copied()
        } else if half == HalfFaithful::HI {
            self.scoped_hi.get(&value).copied()
        } else {
            None
        }
    }

    pub(super) fn waterfall_grant_scope(
        &self,
        half: HalfFaithful,
        value: Value,
        bi: usize,
    ) -> Option<Value> {
        if let Some((loop_blocks, Some(scope), halves)) = self.waterfall_grants.get(&value)
            && !loop_blocks.contains(&bi)
            && halves.contains(half)
        {
            return Some(*scope);
        }
        None
    }

    pub(super) fn scoped_of_at(
        &self,
        half: HalfFaithful,
        value: Value,
        bi: usize,
        wqm: &WqmState,
    ) -> Option<Value> {
        match (
            self.scoped_of(half, value),
            self.waterfall_grant_scope(half, value, bi),
        ) {
            (Some(s), Some(ws)) => {
                if self.mask_sub_of(s, ws, wqm) {
                    Some(ws)
                } else {
                    Some(s)
                }
            }
            (Some(s), None) => Some(s),
            (None, ws) => ws,
        }
    }

    pub(super) fn is_faithful_on(
        &self,
        value: Value,
        need: HalfFaithful,
        req_mask: Value,
        wqm: &WqmState,
    ) -> bool {
        let lo_ok = !need.contains(HalfFaithful::LO)
            || self.has(value, HalfFaithful::LO)
            || self
                .scoped_lo
                .get(&value)
                .is_some_and(|&scope_m| self.mask_sub_of(req_mask, scope_m, wqm));
        let hi_ok = !need.contains(HalfFaithful::HI)
            || self.has(value, HalfFaithful::HI)
            || self
                .scoped_hi
                .get(&value)
                .is_some_and(|&scope_m| self.mask_sub_of(req_mask, scope_m, wqm));
        lo_ok && hi_ok
    }

    pub(super) fn is_faithful_on_at(
        &self,
        value: Value,
        need: HalfFaithful,
        req_mask: Value,
        wqm: &WqmState,
        bi: usize,
    ) -> bool {
        let half_ok = |half: HalfFaithful| -> bool {
            !need.contains(half)
                || self.has_at(value, half, bi)
                || self
                    .scoped_of(half, value)
                    .is_some_and(|scope_m| self.mask_sub_of(req_mask, scope_m, wqm))
                || self
                    .waterfall_grant_scope(half, value, bi)
                    .is_some_and(|scope_m| self.mask_sub_of(req_mask, scope_m, wqm))
        };
        half_ok(HalfFaithful::LO) && half_ok(HalfFaithful::HI)
    }

    pub(super) fn faithful_halves_on(
        &self,
        value: Value,
        req_mask: Option<Value>,
        wqm: &WqmState,
    ) -> HalfFaithful {
        let mut out = self.get(value);
        if let Some(m) = req_mask {
            if !out.contains(HalfFaithful::LO)
                && self
                    .scoped_lo
                    .get(&value)
                    .is_some_and(|&s| self.mask_sub_of(m, s, wqm))
            {
                out = out.union(HalfFaithful::LO);
            }
            if !out.contains(HalfFaithful::HI)
                && self
                    .scoped_hi
                    .get(&value)
                    .is_some_and(|&s| self.mask_sub_of(m, s, wqm))
            {
                out = out.union(HalfFaithful::HI);
            }
        }
        out
    }

    pub(super) fn faithful_halves_on_at(
        &self,
        value: Value,
        req_mask: Option<Value>,
        wqm: &WqmState,
        bi: usize,
    ) -> HalfFaithful {
        let mut out = self.get_at(value, bi);
        if let Some(m) = req_mask {
            for half in [HalfFaithful::LO, HalfFaithful::HI] {
                if !out.contains(half)
                    && (self
                        .scoped_of(half, value)
                        .is_some_and(|s| self.mask_sub_of(m, s, wqm))
                        || self
                            .waterfall_grant_scope(half, value, bi)
                            .is_some_and(|s| self.mask_sub_of(m, s, wqm)))
                {
                    out = out.union(half);
                }
            }
        }
        out
    }

    pub(super) fn enclosing_quad_uniform_on(
        &self,
        value: Value,
        need: HalfFaithful,
        exec_mask: Value,
        wqm: &WqmState,
    ) -> bool {
        self.has(value, need)
            || wqm.quad_uniform.iter().any(|&q| {
                self.is_mask(q)
                    && self.mask_sub_of(exec_mask, q, wqm)
                    && self.is_faithful_on(value, need, q, wqm)
            })
    }

    pub(super) fn enclosing_quad_uniform_on_at(
        &self,
        value: Value,
        need: HalfFaithful,
        exec_mask: Value,
        wqm: &WqmState,
        bi: usize,
    ) -> bool {
        self.has_at(value, need, bi)
            || wqm.quad_uniform.iter().any(|&q| {
                self.is_mask(q)
                    && self.mask_sub_of(exec_mask, q, wqm)
                    && self.is_faithful_on_at(value, need, q, wqm, bi)
            })
    }

    fn exec_scope_key(&self, program: &Program, wqm: &WqmState, raw_ev: Value) -> Value {
        let c = self.canonical_mask.get(&raw_ev).copied().unwrap_or(raw_ev);
        if !program.wave64 || wqm.sub_of(raw_ev, c) {
            c
        } else {
            raw_ev
        }
    }

    pub(super) fn exec_scope_at(
        &self,
        program: &Program,
        wqm: &WqmState,
        bi: usize,
        ii: usize,
    ) -> Option<Value> {
        let exec_lo = Reg::S(crate::ir::EXEC);
        let block = &program.blocks[bi];
        let raw = block.insts[ii]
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
            });
        raw.map(|ev| self.exec_scope_key(program, wqm, ev))
            .or_else(|| self.entry_exec_canon.get(bi).copied().flatten())
    }
}

/// If `inst` is `ds_swizzle_b32` in valid quad mode (`(offset16 & 0xFF00) == 0x8000`),
/// returns the 8-bit quad permutation control word.
pub(super) fn ds_swizzle_quad_perm(inst: &Inst) -> Option<u32> {
    if inst.name() != "ds_swizzle_b32" {
        return None;
    }
    let Fields::Ds {
        offset0, offset1, ..
    } = &inst.fields
    else {
        return None;
    };
    let offset16 = (u32::from(*offset1) << 8) | u32::from(*offset0);
    ((offset16 & 0xFF00) == 0x8000).then_some(offset16 & 0xFF)
}

struct WaterfallTarget {
    block_idx: usize,
    inst_idx: usize,
    dst_reg: u8,
    v_next: Value,
    phi_exit: Option<Value>,
}

struct WaterfallLoop {
    loop_blocks: HashSet<usize>,
    exec_w: Value,
    exec_w_hi: Option<Value>,
    m_iters: HashSet<Value>,
    targets: Vec<WaterfallTarget>,
}

/// Precomputed program-wide metadata used by [`compute_helper_faithful`].
struct FaithfulMeta<'a> {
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
    types: HashMap<Value, Ty>,
    mask_high: HashSet<Value>,
    readlane_tainted: HashSet<Value>,
    resource_prov: super::resource_prov::ResourceProvenance,
    canonical_mask: HashMap<Value, Value>,
    and_pairs: HashMap<(Value, Value), Value>,
    not_mask: HashMap<Value, Value>,
    complement_pair: HashMap<Value, Vec<(Value, Value)>>,
    wqm_sources: HashMap<Value, Value>,
    entry_exec_canon: Vec<Option<Value>>,
    execz_skip_edges: HashMap<(usize, usize), Value>,
    unlaunched_masks: &'a UnlaunchedMaskState,
    exec_nonzero: ExecKnownNonZero,
    waterfall_loops: Vec<WaterfallLoop>,
    pc_rel: &'a super::pc_rel::PcRelPlan,
}

impl<'a> FaithfulMeta<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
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
        pc_rel: &'a super::pc_rel::PcRelPlan,
        sgpr_bindings: &[(Value, super::root::SgprBinding)],
        readonly_resources: &[super::ReadOnlyResource],
        unlaunched_masks: &'a UnlaunchedMaskState,
        exempt_readlane: &HashSet<(usize, usize)>,
    ) -> Self {
        let mask_high = mask_high_values(program, true);
        let types = super::alu_spec::value_types(program, &HashSet::new(), true, &mask_high);
        let readlane_tainted = readlane_only_tainted_values_excluding(
            program,
            |v| classes.get(&v) == Some(&ExecClass::HelperOff),
            exempt_readlane,
        );
        let exec_nonzero = exec_known_nonzero(program, wqm, entry_preheader, unlaunched_masks);
        let resource_prov = super::resource_prov::ResourceProvenance::build(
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
                    && super::wqm::wqm_mode(inst, program, &types, &mask_high)
                        == super::wqm::WqmMode::LaneBool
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

    fn valu_src_need(
        &self,
        inst: &Inst,
        v: &crate::gfx10::Valu,
        src_idx: usize,
        dst_need: HalfFaithful,
    ) -> HalfFaithful {
        HalfFaithful::from_half_mask(super::half_live::valu_src_half_demand(
            inst,
            v,
            src_idx,
            dst_need.to_half_mask(),
            self.const_u32,
            !self.uses_exec,
        ))
    }

    fn canon(&self, v: Value) -> Value {
        self.canonical_mask.get(&v).copied().unwrap_or(v)
    }

    fn exec_scope_key(&self, raw_ev: Value) -> Value {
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

fn compute_entry_exec_faithful(
    program: &Program,
    masks: &HashSet<Value>,
    classes: &HashMap<Value, ExecClass>,
    unlaunched_masks: &UnlaunchedMaskState,
) -> Vec<bool> {
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let pair_ok = |lo: Value, inst_hi: Option<Value>| -> bool {
        classes.get(&lo).is_some_and(|&c| c != ExecClass::Unsafe)
            || (masks.contains(&lo)
                && (!program.wave64 || inst_hi.is_some_and(|hi| masks.contains(&hi)))
                && unlaunched_masks
                    .partial_active
                    .as_ref()
                    .is_none_or(|partial| {
                        partial.get(&lo) == Some(&UnlaunchedBits::Zero)
                            && (!program.wave64
                                || inst_hi.is_some_and(|hi| {
                                    partial.get(&hi) == Some(&UnlaunchedBits::Zero)
                                }))
                    }))
    };
    let entry_ok = program
        .inputs
        .iter()
        .find(|(r, _)| *r == exec_lo)
        .is_some_and(|&(_, lo)| {
            let hi = program
                .inputs
                .iter()
                .find(|(r, _)| *r == exec_hi)
                .map(|&(_, h)| h);
            pair_ok(lo, hi)
        });
    let n = program.blocks.len();
    let mut ent = vec![true; n];
    let mut ex = vec![true; n];
    loop {
        let mut ch = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            let ne = if let Some(phi) = block.phis.iter().find(|p| p.reg == exec_lo) {
                let phi_hi = block
                    .phis
                    .iter()
                    .find(|p| p.reg == exec_hi)
                    .map(|p| p.value);
                pair_ok(phi.value, phi_hi)
            } else {
                (bi != 0 || entry_ok) && block.preds.iter().all(|&p| ex[p])
            };
            let nx = if let Some(prev) = block
                .insts
                .iter()
                .rev()
                .find(|i| last_write(i, exec_lo).is_some())
            {
                let lo = last_write(prev, exec_lo).expect("checked");
                pair_ok(lo, last_write(prev, exec_hi))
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
            return ent;
        }
    }
}

fn scalar_op_in_masks(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: &Operand,
    masks: &HashSet<Value>,
    get_val: &dyn Fn(Value) -> HalfFaithful,
    zero_ok: bool,
    ones_ok: bool,
) -> bool {
    let wave64 = meta.program.wave64;
    match *op {
        Operand::Const(128) => zero_ok,
        Operand::Const(193) => ones_ok,
        Operand::Const(251) => {
            let dwords = if wave64 { 2 } else { 1 };
            reg_pair_in_masks(inst, crate::ir::VCC, dwords, wave64, masks)
        }
        Operand::Const(252) => {
            let dwords = if wave64 { 2 } else { 1 };
            reg_pair_in_masks(inst, crate::ir::EXEC, dwords, wave64, masks)
        }
        Operand::Const(_) => super::inline_bits(op).is_some(),
        Operand::Literal(bits) => {
            if bits == 0 {
                zero_ok
            } else if !wave64 && bits == u32::MAX {
                ones_ok
            } else {
                true
            }
        }
        Operand::Scalar { code, .. } if code == NULL => zero_ok,
        Operand::Scalar { code, dwords } => {
            reg_pair_in_masks(inst, code, dwords, wave64, masks)
                || (!is_exec_reg(Reg::S(code))
                    && !is_vcc_reg(Reg::S(code))
                    && (0..dwords).all(|k| {
                        code.checked_add(k)
                            .and_then(|c| inst.read(Reg::S(c)))
                            .is_some_and(|v| {
                                !is_mask_value(meta, v)
                                    && !meta.readlane_tainted.contains(&v)
                                    && get_val(v).is_full()
                            })
                    }))
        }
        _ => false,
    }
}

fn reg_pair_in_masks(
    inst: &Inst,
    code: u8,
    dwords: u8,
    wave64: bool,
    masks: &HashSet<Value>,
) -> bool {
    let lo_ok = inst.read(Reg::S(code)).is_some_and(|v| masks.contains(&v));
    let hi_ok = !wave64
        || dwords != 2
        || code
            .checked_add(1)
            .and_then(|c| inst.read(Reg::S(c)))
            .is_some_and(|v| masks.contains(&v));
    lo_ok && hi_ok
}

fn is_mask_operand(inst: &Inst, op: &Operand, types: &HashMap<Value, Ty>) -> bool {
    matches!(
        op,
        Operand::Scalar {
            code: 126 | 127,
            ..
        } | Operand::Const(251 | 252)
    ) || matches!(*op, Operand::Scalar { code, dwords }
    if (0..dwords).any(|i| {
        code.checked_add(i)
            .and_then(|c| inst.read(Reg::S(c)))
            .and_then(|v| types.get(&v).copied())
            == Some(Ty::Bool)
    }))
}

fn is_wave_reduction_op(name: &str) -> bool {
    matches!(name, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32")
        || name.starts_with("s_bcnt1")
        || name.starts_with("s_ff1")
        || name.starts_with("s_flbit")
}

/// Checks whether a scalar operand (SGPR or Const or inline) is faithful,
/// returning `None` if not a scalar/const operand or `Some(bool)`.
fn scalar_data_ok(
    inst: &Inst,
    op: &Operand,
    readlane_tainted: &HashSet<Value>,
    types: &HashMap<Value, Ty>,
    get_val: &dyn Fn(Value) -> HalfFaithful,
    allow_mask: bool,
) -> bool {
    if !allow_mask && is_mask_operand(inst, op, types) {
        return false;
    }
    match *op {
        Operand::Const(_) | Operand::Literal(_) => true,
        Operand::Scalar { code, .. } if code == NULL => true,
        Operand::Scalar { code, dwords } => (0..dwords).all(|k| {
            code.checked_add(k)
                .and_then(|c| inst.read(Reg::S(c)))
                .is_some_and(|v| !readlane_tainted.contains(&v) && get_val(v).is_full())
        }),
        Operand::Vector { .. } | Operand::Attr { .. } => false,
    }
}

/// Which halves a VALU instruction overwrites (under full WQM write), and
/// whether unused halves / bytes preserve `old_dst`.
/// Returns `(written_halves, preserves_other_half, subhalf_preserves_written)`.
fn valu_write_shape(name: &str, v: &crate::gfx10::Valu) -> (HalfFaithful, bool, bool) {
    if let Some(sdwa) = v.sdwa {
        if sdwa.dst_sel == 6 || sdwa.dst_unused != 2 {
            return (HalfFaithful::FULL, false, false);
        }
        return match sdwa.dst_sel {
            4 => (HalfFaithful::LO, true, false),
            5 => (HalfFaithful::HI, true, false),
            _ => (HalfFaithful::NONE, true, true),
        };
    }
    if name == "v_cvt_f16_f32" {
        return (HalfFaithful::from_high(v.opsel & 8 != 0), true, false);
    }
    if let Some(hop) = half_op(name) {
        return match hop {
            HalfOp::F16 { packed: false, .. }
            | HalfOp::Int { packed: false, .. }
            | HalfOp::CvtF16 { .. }
            | HalfOp::CvtInt { .. } => (HalfFaithful::from_high(v.opsel & 8 != 0), true, false),
            HalfOp::Fmac | HalfOp::Rcp | HalfOp::Rsq => (HalfFaithful::LO, true, false),
            HalfOp::Mix { high } => (HalfFaithful::from_high(high), true, false),
            HalfOp::F16 { packed: true, .. }
            | HalfOp::Int { packed: true, .. }
            | HalfOp::PkFmac
            | HalfOp::MadU32 { .. }
            | HalfOp::CvtPk { .. }
            | HalfOp::PkNorm { .. } => (HalfFaithful::FULL, false, false),
        };
    }
    (HalfFaithful::FULL, false, false)
}

/// Required `HalfFaithful` bits for packed coordinate VGPR `i`: under `a16`,
/// an odd trailing coordinate dword needs only `LO` unless `lod` or `clamp`
/// shares its `HI` half (`2 * i + 1 == mimg_coords && has_lod_or_clamp`).
pub(super) fn coord_half_need(
    a16: bool,
    mimg_coords: u8,
    has_lod_or_clamp: bool,
    i: usize,
) -> HalfFaithful {
    if a16 && 2 * i + 1 >= usize::from(mimg_coords) {
        if 2 * i + 1 == usize::from(mimg_coords) && has_lod_or_clamp {
            HalfFaithful::FULL
        } else {
            HalfFaithful::LO
        }
    } else {
        HalfFaithful::FULL
    }
}

/// Check VGPR/SGPR operands for a read-only `image_*` instruction
/// (`image_sample*`, `image_gather4*`, `image_load*`, `image_get_lod`,
/// `image_get_resinfo`). `image_get_lod` and `image_get_resinfo` never read
/// texel memory and are exempt from `!has_image_writes`.
fn image_load_operands_faithful(
    meta: &FaithfulMeta<'_>,
    site: (usize, usize),
    inst: &Inst,
    state: &HelperFaithful,
    exec_m: Option<Value>,
) -> bool {
    let name = inst.name();
    let Some(mimg_op) = parse_mimg(name) else {
        return false;
    };
    if !matches!(
        mimg_op,
        MimgOp::Sample(_)
            | MimgOp::Gather4(_)
            | MimgOp::Load { .. }
            | MimgOp::GetLod
            | MimgOp::GetResinfo
    ) {
        return false;
    }
    let Fields::Image {
        addr,
        rsrc,
        sampler,
        dim,
        unorm,
        a16,
        tfe,
        lwe,
        ..
    } = &inst.fields
    else {
        return false;
    };
    if *tfe
        || *lwe
        || !meta
            .resource_prov
            .is_readonly_mimg(inst, mimg_op, *dim, rsrc)
    {
        return false;
    }
    let desc_ok = |op: &Operand, is_sampler: bool| match *op {
        Operand::Scalar { code, dwords: 4 }
            if is_sampler
                && (meta.static_sampler_sites.contains_key(&site)
                    || meta.static_sampler_groups.contains_key(&code)) =>
        {
            true
        }
        Operand::Scalar { code, dwords } => (0..dwords).all(|k| {
            code.checked_add(k)
                .and_then(|c| inst.read(Reg::S(c)))
                .is_some_and(|v| !meta.readlane_tainted.contains(&v) && state.is_full_at(v, site.0))
        }),
        _ => false,
    };
    if !desc_ok(rsrc, false) || !sampler.as_ref().is_none_or(|s| desc_ok(s, true)) {
        return false;
    }
    let shape = if u32::from(*dim) == super::IMAGE_DIM_CUBE {
        if !mimg_op.allows_cube() || *unorm {
            return false;
        }
        ImageShape::Cube
    } else if let Some(shape) = ImageShape::from_mimg_dim(*dim) {
        shape
    } else {
        return false;
    };
    let mimg_coords_u8 = shape.mimg_coords();
    let mimg_coords = usize::from(mimg_coords_u8);
    let has_lod_or_clamp =
        matches!(mimg_op, MimgOp::Sample(mods) | MimgOp::Gather4(mods) if mods.lod || mods.clamp);
    // Compute how many leading non-coord VGPRs precede the packed coords:
    // - Sample/Gather4/GetLod: offset, bias, compare, 2*grad_dwords
    // - Load / GetResinfo: `a16` only affects Load's coords (`mimg_coords` starting at 0).
    let (coord_start, coord_dwords) = match mimg_op {
        MimgOp::Sample(mods) | MimgOp::Gather4(mods) => {
            let grad_dwords_per_axis = if mods.grad {
                let g = shape.mimg_grad_components();
                usize::from(if *a16 { g.div_ceil(2) } else { g })
            } else {
                0
            };
            let start = usize::from(mods.offset)
                + usize::from(mods.bias)
                + usize::from(mods.compare)
                + 2 * grad_dwords_per_axis;
            let count = if *a16 {
                mimg_coords.div_ceil(2)
            } else {
                mimg_coords
            };
            (start, count)
        }
        MimgOp::GetLod => (
            0,
            if *a16 {
                mimg_coords.div_ceil(2)
            } else {
                mimg_coords
            },
        ),
        MimgOp::Load { .. } => (
            0,
            if *a16 {
                mimg_coords.div_ceil(2)
            } else {
                mimg_coords
            },
        ),
        MimgOp::GetResinfo => (0, 0),
        _ => return false,
    };
    // Gather all VGPR registers from `addr` in order.
    let mut addr_regs = Vec::new();
    for op in addr {
        if let Operand::Vector { reg, dwords } = *op {
            for k in 0..dwords {
                addr_regs.push(reg + k);
            }
        } else {
            return false;
        }
    }
    let implicit_lod = matches!(mimg_op, MimgOp::GetLod)
        || matches!(mimg_op, MimgOp::Sample(m) if m.is_implicit_lod());
    let mut coord_reqs: Vec<(Value, HalfFaithful)> = Vec::new();
    for (idx, &vr) in addr_regs.iter().enumerate() {
        let is_coord = idx >= coord_start && idx < coord_start + coord_dwords;
        let need = if is_coord {
            coord_half_need(*a16, mimg_coords_u8, has_lod_or_clamp, idx - coord_start)
        } else if *a16 && has_lod_or_clamp && idx == coord_start + coord_dwords {
            HalfFaithful::LO
        } else {
            HalfFaithful::FULL
        };
        let Some(v) = inst.read(Reg::V(vr)) else {
            return false;
        };
        if meta.readlane_tainted.contains(&v) {
            return false;
        }
        if is_coord && implicit_lod {
            coord_reqs.push((v, need));
        } else if !state.has_at(v, need, site.0)
            && !exec_m.is_some_and(|m| state.is_faithful_on_at(v, need, m, meta.wqm, site.0))
        {
            return false;
        }
    }
    if coord_reqs.is_empty()
        || coord_reqs
            .iter()
            .all(|&(v, need)| state.has_at(v, need, site.0))
    {
        return true;
    }
    let Some(m) = exec_m else {
        return false;
    };
    let coords_on = |q: Value| {
        coord_reqs
            .iter()
            .all(|&(v, need)| state.is_faithful_on_at(v, need, q, meta.wqm, site.0))
    };
    meta.wqm
        .enclosing_quad_uniform(m, &state.masks)
        .is_some_and(coords_on)
        || meta.wqm.quad_uniform.iter().any(|&q| {
            state.is_mask(q)
                && (!meta.program.wave64
                    || meta
                        .wqm
                        .pair_hi
                        .get(&q)
                        .is_some_and(|hi| state.is_mask(*hi)))
                && state.mask_sub_of(m, q, meta.wqm)
                && coords_on(q)
        })
}

fn mem_load_vgpr_write_shape(
    inst: &Inst,
    vreg: u8,
    default_shape: (HalfFaithful, bool),
) -> (HalfFaithful, bool) {
    let Some(op) = super::typed_buffer::parse_typed_buffer(inst.name()) else {
        return default_shape;
    };
    if op.store || !op.d16 {
        return default_shape;
    }
    let Fields::Buffer {
        data: Some(Operand::Vector { reg, .. }),
        ..
    } = &inst.fields
    else {
        return default_shape;
    };
    match op.comps {
        1 => (HalfFaithful::from_high(op.d16_hi), true),
        3 if vreg == *reg + 1 => (HalfFaithful::LO, true),
        _ => (HalfFaithful::FULL, false),
    }
}

/// Checks a read-only `global_load*`, `buffer_load*`, or `tbuffer_load*`
/// instruction when `has_mem_writes == false` (or when targeting an immutable
/// `.rodata` island via `pc_rel`), returning `(ops_ok, d16_write_shape)`.
fn mem_load_faithful(
    meta: &FaithfulMeta<'_>,
    site: (usize, usize),
    inst: &Inst,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> Option<(bool, (HalfFaithful, bool))> {
    let name = inst.name();
    let is_rodata = meta.pc_rel.is_rodata_mem_load(site);
    if name.starts_with("global_load") {
        let _ = parse_global(name)
            .filter(|op| matches!(op, GlobalOp::LoadDwords(_) | GlobalOp::LoadSubword(_)))?;
        let Fields::Flat { addr, saddr, .. } = &inst.fields else {
            return Some((false, (HalfFaithful::FULL, false)));
        };
        if !is_rodata && !meta.resource_prov.is_readonly_global(inst, saddr.as_ref()) {
            return Some((false, (HalfFaithful::FULL, false)));
        }
        let saddr_ok = saddr.as_ref().is_none_or(|op| {
            scalar_data_ok(
                inst,
                op,
                &meta.readlane_tainted,
                &meta.types,
                get_val,
                false,
            )
        });
        let vaddr_ok = addr.is_some_and(|op| match op {
            Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
                inst.read(Reg::V(reg + k))
                    .is_some_and(|v| !meta.readlane_tainted.contains(&v) && get_val(v).is_full())
            }),
            _ => false,
        });
        return Some((saddr_ok && vaddr_ok, (HalfFaithful::FULL, false)));
    }
    if name.starts_with("buffer_load") || name.starts_with("tbuffer_load") {
        let Fields::Buffer {
            addr,
            rsrc,
            soffset,
            offen,
            idxen,
            tfe,
            lds,
            ..
        } = &inst.fields
        else {
            return Some((false, (HalfFaithful::FULL, false)));
        };
        if *tfe || *lds || (!is_rodata && !meta.resource_prov.is_readonly_buffer(inst, rsrc)) {
            return Some((false, (HalfFaithful::FULL, false)));
        }
        let write_shape = match mubuf_op(inst) {
            Some(MubufOp::LoadSubwordD16 { high, .. }) => (HalfFaithful::from_high(high), true),
            _ => (HalfFaithful::FULL, false),
        };
        let rsrc_ok = scalar_data_ok(
            inst,
            rsrc,
            &meta.readlane_tainted,
            &meta.types,
            get_val,
            false,
        );
        let soffset_ok = scalar_data_ok(
            inst,
            soffset,
            &meta.readlane_tainted,
            &meta.types,
            get_val,
            false,
        );
        let addr_ok = (!*offen && !*idxen)
            || match *addr {
                Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
                    inst.read(Reg::V(reg + k)).is_some_and(|v| {
                        !meta.readlane_tainted.contains(&v) && get_val(v).is_full()
                    })
                }),
                Operand::Const(128) => true,
                Operand::Scalar { code, .. } if code == NULL => true,
                _ => false,
            };
        return Some((rsrc_ok && soffset_ok && addr_ok, write_shape));
    }
    None
}

fn flat_scratch_operand_ok(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: Operand,
    get_val: &dyn Fn(Value) -> HalfFaithful,
    allow_null_scalar: bool,
) -> bool {
    match op {
        Operand::Scalar { code, .. } if allow_null_scalar && code == NULL => true,
        Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
            inst.read(Reg::V(reg + k))
                .is_some_and(|v| !meta.readlane_tainted.contains(&v) && get_val(v).is_full())
        }),
        _ => scalar_data_ok(
            inst,
            &op,
            &meta.readlane_tainted,
            &meta.types,
            get_val,
            false,
        ),
    }
}

fn scratch_store_operands_ok(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> bool {
    let Fields::Flat {
        addr, data, saddr, ..
    } = &inst.fields
    else {
        return false;
    };
    addr.as_ref()
        .is_none_or(|&op| flat_scratch_operand_ok(meta, inst, op, get_val, false))
        && saddr
            .as_ref()
            .is_none_or(|&op| flat_scratch_operand_ok(meta, inst, op, get_val, true))
        && data
            .as_ref()
            .is_some_and(|&op| flat_scratch_operand_ok(meta, inst, op, get_val, false))
}

fn scratch_load_operands_ok(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> bool {
    let Fields::Flat { addr, saddr, .. } = &inst.fields else {
        return false;
    };
    addr.as_ref()
        .is_none_or(|&op| flat_scratch_operand_ok(meta, inst, op, get_val, false))
        && saddr
            .as_ref()
            .is_none_or(|&op| flat_scratch_operand_ok(meta, inst, op, get_val, true))
}

fn is_mask_value(meta: &FaithfulMeta<'_>, v: Value) -> bool {
    meta.types.get(&v).copied() == Some(Ty::Bool) || meta.mask_high.contains(&v)
}

fn eval_vgpr_phi_scope(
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

pub(super) fn insert_scoped(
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

/// Computes coupled helper-faithful masks and per-half VGPR/SGPR values using
/// a pruned greatest fixpoint for cyclic phis and scoped mask tracking.
#[allow(clippy::too_many_arguments)]
fn compute_helper_faithful(
    program: &Program,
    wqm: &WqmState,
    classes: &HashMap<Value, ExecClass>,
    entry_classes: &[ExecClass],
    entry_preheader: bool,
    uses_exec: bool,
    faithful_seeds: &HashSet<Value>,
    const_u32: &HashMap<Value, u32>,
    static_sampler_groups: &BTreeMap<u8, (usize, u32)>,
    static_sampler_sites: &BTreeMap<(usize, usize), (usize, u32)>,
    promoted_interp: &HashSet<(usize, usize)>,
    bary_center: &HashSet<Value>,
    fill_writes: &HashMap<Value, (HelperUniform, bool)>,
    pc_rel: &super::pc_rel::PcRelPlan,
    sgpr_bindings: &[(Value, super::root::SgprBinding)],
    readonly_resources: &[super::ReadOnlyResource],
    unlaunched_masks: &UnlaunchedMaskState,
    exempt_readlane: &HashSet<(usize, usize)>,
    extra_faithful_values: &HashSet<Value>,
) -> HelperFaithful {
    let meta = FaithfulMeta::new(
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
        pc_rel,
        sgpr_bindings,
        readonly_resources,
        unlaunched_masks,
        exempt_readlane,
    );
    let exec_lo = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let m0 = Reg::S(crate::ir::M0);

    // Base seeds: entry EXEC for `masks`, declared SGPR/Fragment inputs for `values`.
    let mut seed_masks: HashSet<Value> = HashSet::new();
    for &(reg, v) in &program.inputs {
        if is_exec_reg(reg) {
            seed_masks.insert(v);
        }
    }
    for (&v, &cls) in classes {
        if cls != ExecClass::Unsafe {
            seed_masks.insert(v);
        }
    }

    let mut seed_values: HashMap<Value, HalfFaithful> = HashMap::new();
    for &(reg, v) in &program.inputs {
        if !is_exec_reg(reg) && !is_vcc_reg(reg) && faithful_seeds.contains(&v) {
            seed_values.insert(v, HalfFaithful::FULL);
        }
    }
    for &v in faithful_seeds {
        if !meta.readlane_tainted.contains(&v)
            && !is_mask_value(&meta, v)
            && !program
                .inputs
                .iter()
                .any(|&(r, iv)| iv == v && (is_exec_reg(r) || is_vcc_reg(r)))
        {
            seed_values.insert(v, HalfFaithful::FULL);
        }
    }

    for &v in extra_faithful_values {
        seed_values.insert(v, HalfFaithful::FULL);
    }

    // Active phis in the pruned greatest fixpoint:
    // - `active_mask_phis`: boolean/EXEC/VCC phis.
    // - `phi_budget`: per-value `HalfFaithful` budget for global data phis.
    // - `phi_scope_lo` / `phi_scope_hi`: per-half scoped mask budgets for VGPR phis.
    let mut active_mask_phis: HashSet<Value> = HashSet::new();
    let mut phi_budget: HashMap<Value, HalfFaithful> = HashMap::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        for phi in &block.phis {
            if meta.readlane_tainted.contains(&phi.value) {
                continue;
            }
            if is_exec_reg(phi.reg)
                || (matches!(phi.reg, Reg::S(_)) && is_mask_value(&meta, phi.value))
            {
                let ep_ok = !(entry_preheader && bi == 0)
                    || program
                        .inputs
                        .iter()
                        .any(|&(r, v)| r == phi.reg && seed_masks.contains(&v));
                if ep_ok && !phi.args.is_empty() {
                    active_mask_phis.insert(phi.value);
                }
            } else {
                let ep_ok = !(entry_preheader && bi == 0)
                    || program
                        .inputs
                        .iter()
                        .any(|&(r, v)| r == phi.reg && seed_values.contains_key(&v));
                if ep_ok && !phi.args.is_empty() {
                    phi_budget.insert(phi.value, HalfFaithful::FULL);
                }
            }
        }
    }

    // Precompute per-instruction EXEC metadata and scratch store sites once
    // before `run_forward` to avoid `O(L^2)` backward scans and full-program
    // scratch rescans on every fixpoint pass.
    #[derive(Clone, Copy)]
    enum ExecFaithfulSource {
        Never,
        Pair { lo: Value, hi: Option<Value> },
        Entry,
    }
    let num_blocks = program.blocks.len();
    let mut pre_exec_class: Vec<Vec<ExecClass>> = Vec::with_capacity(num_blocks);
    let mut pre_exec_m: Vec<Vec<Option<Value>>> = Vec::with_capacity(num_blocks);
    let mut pre_exec_faithful: Vec<Vec<ExecFaithfulSource>> = Vec::with_capacity(num_blocks);
    let mut scratch_stores: Vec<(usize, usize)> = Vec::new();
    for (bi, block) in program.blocks.iter().enumerate() {
        let len = block.insts.len();
        let mut block_ec = Vec::with_capacity(len);
        let mut block_em = Vec::with_capacity(len);
        let mut block_ef = Vec::with_capacity(len);
        let mut cur_class = entry_classes[bi];
        let phi_exec = block
            .phis
            .iter()
            .find(|p| p.reg == exec_lo)
            .map(|p| p.value);
        let mut last_exec_val: Option<Value> = None;
        let mut last_exec_pair: Option<(Value, Option<Value>)> = None;
        for (ii, inst) in block.insts.iter().enumerate() {
            if matches!(
                parse_scratch(inst.name()),
                Some(ScratchOp::StoreDwords(_) | ScratchOp::StoreSubword { .. })
            ) {
                scratch_stores.push((bi, ii));
            }
            let read_lo = inst.read(exec_lo);
            let ec = if let Some(v) = read_lo {
                classes.get(&v).copied().unwrap_or(ExecClass::Unsafe)
            } else {
                cur_class
            };
            block_ec.push(ec);

            let em = read_lo
                .or(last_exec_val)
                .or(phi_exec)
                .map(|ev| meta.exec_scope_key(ev))
                .or(meta.entry_exec_canon[bi]);
            block_em.push(em);

            let ef = if let Some(v_lo) = read_lo {
                let v_hi = inst.read(exec_hi);
                let ok = (!program.wave64 || v_hi.is_some())
                    && unlaunched_masks.read_exec_unlaunched_zero(program, inst, (bi, ii));
                if ok {
                    ExecFaithfulSource::Pair { lo: v_lo, hi: v_hi }
                } else {
                    ExecFaithfulSource::Never
                }
            } else {
                let w32_hi_ok = program.wave64
                    || unlaunched_masks.wave32_exec_hi_at.get(&(bi, ii))
                        == Some(&UnlaunchedBits::Zero);
                if !w32_hi_ok {
                    ExecFaithfulSource::Never
                } else if let Some((prev_lo, prev_hi)) = last_exec_pair {
                    let partial_ok =
                        unlaunched_masks
                            .partial_active
                            .as_ref()
                            .is_none_or(|partial| {
                                partial.get(&prev_lo) == Some(&UnlaunchedBits::Zero)
                                    && (!program.wave64
                                        || prev_hi.is_some_and(|hi| {
                                            partial.get(&hi) == Some(&UnlaunchedBits::Zero)
                                        }))
                            });
                    if partial_ok && (!program.wave64 || prev_hi.is_some()) {
                        ExecFaithfulSource::Pair {
                            lo: prev_lo,
                            hi: prev_hi,
                        }
                    } else {
                        ExecFaithfulSource::Never
                    }
                } else {
                    ExecFaithfulSource::Entry
                }
            };
            block_ef.push(ef);

            if let Some(v_lo) = last_write(inst, exec_lo) {
                cur_class = classes.get(&v_lo).copied().unwrap_or(ExecClass::Unsafe);
                last_exec_val = Some(v_lo);
                last_exec_pair = Some((v_lo, last_write(inst, exec_hi)));
            }
        }
        pre_exec_class.push(block_ec);
        pre_exec_m.push(block_em);
        pre_exec_faithful.push(block_ef);
    }
    let exec_faithful_pre =
        |bi: usize, ii: usize, masks: &HashSet<Value>, entry_exec_faithful: &[bool]| -> bool {
            match pre_exec_faithful[bi][ii] {
                ExecFaithfulSource::Never => false,
                ExecFaithfulSource::Pair { lo, hi } => {
                    masks.contains(&lo)
                        && (!program.wave64 || hi.is_some_and(|h| masks.contains(&h)))
                }
                ExecFaithfulSource::Entry => entry_exec_faithful[bi],
            }
        };

    // Inner monotone evaluation parameterized by current phi budgets/scopes.
    // When `use_phi_budgets == false`, phis start empty (non-cyclic base reachability).
    let run_forward = |active_mask_phis: &HashSet<Value>,
                       phi_budget: &HashMap<Value, HalfFaithful>,
                       phi_scope_lo: Option<&HashMap<Value, Value>>,
                       phi_scope_hi: Option<&HashMap<Value, Value>>,
                       use_phi_budgets: bool|
     -> HelperFaithful {
        let mut state = HelperFaithful {
            values: seed_values.clone(),
            masks: seed_masks.clone(),
            scoped_lo: HashMap::new(),
            scoped_hi: HashMap::new(),
            waterfall_grants: HashMap::new(),
            wqm_sources: meta.wqm_sources.clone(),
            canonical_mask: meta.canonical_mask.clone(),
            entry_exec_canon: meta.entry_exec_canon.clone(),
        };
        let mut scc_faithful: HashSet<Value> = HashSet::new();
        let mut visited_scopes: HashMap<(Value, HalfFaithful), HashSet<Value>> = HashMap::new();
        if use_phi_budgets {
            state.masks.extend(active_mask_phis.iter().copied());
            for (&p, &bits) in phi_budget {
                if !bits.is_empty() {
                    state.values.insert(p, bits);
                }
            }
            if let Some(slo) = phi_scope_lo {
                for (&p, &s) in slo {
                    if !state.has(p, HalfFaithful::LO) {
                        state.scoped_lo.insert(p, s);
                        visited_scopes
                            .entry((p, HalfFaithful::LO))
                            .or_default()
                            .insert(s);
                    }
                }
            }
            if let Some(shi) = phi_scope_hi {
                for (&p, &s) in shi {
                    if !state.has(p, HalfFaithful::HI) {
                        state.scoped_hi.insert(p, s);
                        visited_scopes
                            .entry((p, HalfFaithful::HI))
                            .or_default()
                            .insert(s);
                    }
                }
            }
        }

        loop {
            let mut changed = false;
            let entry_exec_faithful =
                compute_entry_exec_faithful(program, &state.masks, classes, unlaunched_masks);
            let scratch_all_faithful = scratch_stores.iter().all(|&(bi, ii)| {
                let inst = &program.blocks[bi].insts[ii];
                let ec = pre_exec_class[bi][ii];
                let exec_ok = ec == ExecClass::WqmWide
                    || (uses_exec && exec_faithful_pre(bi, ii, &state.masks, &entry_exec_faithful));
                let exec_m = pre_exec_m[bi][ii];
                let get_v = |v| state.faithful_halves_on_at(v, exec_m, meta.wqm, bi);
                exec_ok && scratch_store_operands_ok(&meta, inst, &get_v)
            });

            for (bi, block) in program.blocks.iter().enumerate() {
                for phi in &block.phis {
                    if meta.readlane_tainted.contains(&phi.value) || phi.args.is_empty() {
                        continue;
                    }
                    let budget = phi_budget
                        .get(&phi.value)
                        .copied()
                        .unwrap_or(HalfFaithful::NONE);
                    let mut entry_mask_ok = true;
                    if entry_preheader && bi == 0 {
                        entry_mask_ok = program
                            .inputs
                            .iter()
                            .any(|&(r, v)| r == phi.reg && seed_masks.contains(&v));
                    }
                    if active_mask_phis.contains(&phi.value) {
                        let reach = if use_phi_budgets {
                            entry_mask_ok && phi.args.iter().all(|a| state.masks.contains(a))
                        } else {
                            entry_mask_ok && phi.args.iter().any(|a| state.masks.contains(a))
                        };
                        if reach {
                            changed |= state.masks.insert(phi.value);
                        }
                    }
                    if !budget.is_empty() {
                        let mut bits = if entry_preheader && bi == 0 {
                            program
                                .inputs
                                .iter()
                                .find(|&(r, _)| *r == phi.reg)
                                .and_then(|&(_, v)| seed_values.get(&v).copied())
                                .unwrap_or(HalfFaithful::NONE)
                        } else {
                            HalfFaithful::FULL
                        };
                        let arg_bits = |idx: usize, arg: Value| -> HalfFaithful {
                            let mut g = state.get_at(arg, bi);
                            if let Some(pred_bi) = block.preds.get(idx).copied()
                                && let Some(&sk) = meta.execz_skip_edges.get(&(pred_bi, bi))
                                && let Some(pairs) = meta.complement_pair.get(&sk)
                            {
                                for &(m1, p) in pairs {
                                    if meta.classes.get(&p) == Some(&ExecClass::WqmWide) {
                                        g = g.union(state.faithful_halves_on_at(
                                            arg,
                                            Some(m1),
                                            meta.wqm,
                                            bi,
                                        ));
                                    }
                                }
                            }
                            g
                        };
                        if use_phi_budgets {
                            for (idx, &arg) in phi.args.iter().enumerate() {
                                bits = bits.intersect(arg_bits(idx, arg));
                            }
                            bits = bits.intersect(budget);
                        } else {
                            let mut any_reach = HalfFaithful::NONE;
                            for (idx, &arg) in phi.args.iter().enumerate() {
                                if arg != phi.value {
                                    any_reach = any_reach.union(arg_bits(idx, arg));
                                }
                            }
                            bits = bits.intersect(any_reach).intersect(budget);
                        }
                        if !bits.is_empty() {
                            let prev = state.get(phi.value);
                            let next = prev.union(bits);
                            if next != prev {
                                state.values.insert(phi.value, next);
                                changed = true;
                            }
                        }
                    }

                    // Synchronized per-half scoped VGPR phi propagation.
                    if matches!(phi.reg, Reg::V(_))
                        && !(entry_preheader && bi == 0)
                        && block.preds.len() == phi.args.len()
                    {
                        for (half, scope_budget) in [
                            (HalfFaithful::LO, phi_scope_lo),
                            (HalfFaithful::HI, phi_scope_hi),
                        ] {
                            if state.has(phi.value, half) {
                                continue;
                            }
                            let cap = match scope_budget {
                                Some(map) => match map.get(&phi.value).copied() {
                                    Some(c) => Some(c),
                                    None => continue,
                                },
                                None => None,
                            };
                            if let Some(cand) = eval_vgpr_phi_scope(
                                &meta,
                                &state,
                                bi,
                                phi.value,
                                &phi.args,
                                half,
                                use_phi_budgets,
                                cap,
                            ) {
                                changed |= insert_scoped(
                                    &mut state,
                                    &mut visited_scopes,
                                    half,
                                    phi.value,
                                    cand,
                                    meta.wqm,
                                );
                            }
                        }
                    }
                }

                for (ii, inst) in block.insts.iter().enumerate() {
                    let name = inst.name();
                    if inst
                        .writes
                        .iter()
                        .all(|&(_, w)| meta.readlane_tainted.contains(&w))
                    {
                        continue;
                    }
                    let ec = pre_exec_class[bi][ii];
                    let exec_faithful = ec != ExecClass::Unsafe
                        || exec_faithful_pre(bi, ii, &state.masks, &entry_exec_faithful);
                    let exec_m = pre_exec_m[bi][ii];
                    let m2_canon = exec_m.map(|em| meta.canon(em));

                    // 1. Mask producers (`helper_faithful_mask`) & scalar/SCC ops.
                    if name.starts_with("v_cmpx_")
                        || is_vcc_compare(inst)
                        || super::wide::is_carry_op(name)
                    {
                        let ops_ok = if ec == ExecClass::HelperOff {
                            true
                        } else if !exec_faithful {
                            false
                        } else {
                            valu_data_and_mask_halves_ok(&meta, inst, &state, exec_m, bi).0
                        };
                        if ops_ok {
                            for &(reg, written) in &inst.writes {
                                if matches!(reg, Reg::S(_)) && reg != Reg::Scc {
                                    changed |= state.masks.insert(written);
                                }
                            }
                        }
                    } else if matches!(name, "s_wqm_b32" | "s_wqm_b64")
                        && let Fields::Sop { src, .. } = &inst.fields
                    {
                        let ok = src.first().is_some_and(|op0| {
                            let get_v =
                                |v: Value| state.faithful_halves_on_at(v, exec_m, meta.wqm, bi);
                            scalar_op_in_masks(&meta, inst, op0, &state.masks, &get_v, true, false)
                        });
                        if ok {
                            for &(reg, written) in &inst.writes {
                                if reg != Reg::Scc {
                                    changed |= state.masks.insert(written);
                                }
                            }
                        }
                    } else if let Fields::Sop { src, .. } = &inst.fields {
                        let m_in = |i: usize, z: bool, o: bool| {
                            src.get(i).is_some_and(|op| {
                                let get_v =
                                    |v: Value| state.faithful_halves_on_at(v, exec_m, meta.wqm, bi);
                                scalar_op_in_masks(&meta, inst, op, &state.masks, &get_v, z, o)
                            })
                        };
                        let exec_pair_in =
                            inst.read(exec_lo).is_some_and(|v| state.masks.contains(&v))
                                && (!program.wave64
                                    || inst
                                        .read(Reg::S(crate::ir::EXEC + 1))
                                        .is_some_and(|v| state.masks.contains(&v)));
                        let exec_helper_off = exec_pair_in
                            && classes.get(&inst.read(exec_lo).expect("ok"))
                                == Some(&ExecClass::HelperOff);
                        let is_z = |i: usize| matches!(src.get(i), Some(Operand::Const(128)));
                        let is_ones = |i: usize| matches!(src.get(i), Some(Operand::Const(193)));

                        enum MaskWrite {
                            None,
                            AllNonScc,
                            SaveExec {
                                new_exec_ok: bool,
                                exec_pair_in: bool,
                            },
                        }
                        let write_kind = match name {
                            "s_mov_b32" | "s_mov_b64" if m_in(0, true, true) => {
                                MaskWrite::AllNonScc
                            }
                            "s_and_b32" | "s_and_b64"
                                if is_z(0)
                                    || is_z(1)
                                    || (exec_helper_off
                                        && (m_in(0, false, false) || m_in(1, false, false)))
                                    || (m_in(0, true, true)
                                        && m_in(1, true, true)
                                        && !(is_ones(0) && is_ones(1))) =>
                            {
                                MaskWrite::AllNonScc
                            }
                            "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" | "s_nand_b32"
                            | "s_nand_b64" | "s_nor_b32" | "s_nor_b64" | "s_xnor_b32"
                            | "s_xnor_b64" | "s_orn2_b32" | "s_orn2_b64"
                                if m_in(0, true, true) && m_in(1, true, true) =>
                            {
                                MaskWrite::AllNonScc
                            }
                            "s_not_b32" | "s_not_b64" if m_in(0, true, true) => {
                                MaskWrite::AllNonScc
                            }
                            "s_cselect_b32" | "s_cselect_b64"
                                if inst
                                    .read(Reg::Scc)
                                    .is_some_and(|sv| scc_faithful.contains(&sv))
                                    && m_in(0, true, true)
                                    && m_in(1, true, true) =>
                            {
                                MaskWrite::AllNonScc
                            }
                            "s_andn2_b32" | "s_andn2_b64"
                                if is_z(0)
                                    || is_ones(1)
                                    || (m_in(0, true, true) && m_in(1, true, true)) =>
                            {
                                MaskWrite::AllNonScc
                            }
                            _ if saveexec_op(name).is_some() => {
                                let (op, _) = saveexec_op(name).expect("checked above");
                                let new_exec_ok = match op {
                                    SaveExecOp::And => {
                                        is_z(0)
                                            || (exec_helper_off && exec_pair_in)
                                            || (exec_pair_in && m_in(0, true, true))
                                    }
                                    SaveExecOp::AndN1 => {
                                        is_ones(0)
                                            || exec_helper_off
                                            || (exec_pair_in && m_in(0, true, true))
                                    }
                                    SaveExecOp::AndN2 => {
                                        is_z(0) || (exec_pair_in && m_in(0, true, true))
                                    }
                                    SaveExecOp::Or => exec_pair_in && m_in(0, true, false),
                                    SaveExecOp::Xor
                                    | SaveExecOp::OrN2
                                    | SaveExecOp::Nand
                                    | SaveExecOp::Nor
                                    | SaveExecOp::Xnor
                                    | SaveExecOp::OrN1 => exec_pair_in && m_in(0, true, true),
                                };
                                MaskWrite::SaveExec {
                                    new_exec_ok,
                                    exec_pair_in,
                                }
                            }
                            "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64"
                                if is_ones(0)
                                    || exec_helper_off
                                    || (exec_pair_in && m_in(0, true, true)) =>
                            {
                                MaskWrite::AllNonScc
                            }
                            "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64"
                                if is_z(0) || (exec_pair_in && m_in(0, true, true)) =>
                            {
                                MaskWrite::AllNonScc
                            }
                            _ => MaskWrite::None,
                        };
                        match write_kind {
                            MaskWrite::None => {}
                            MaskWrite::AllNonScc => {
                                for &(reg, w) in &inst.writes {
                                    if reg != Reg::Scc {
                                        changed |= state.masks.insert(w);
                                    }
                                }
                            }
                            MaskWrite::SaveExec {
                                new_exec_ok,
                                exec_pair_in,
                            } => {
                                for &(reg, w) in &inst.writes {
                                    if reg == Reg::Scc {
                                        continue;
                                    }
                                    if is_exec_reg(reg) {
                                        if new_exec_ok {
                                            changed |= state.masks.insert(w);
                                        }
                                    } else if exec_pair_in {
                                        changed |= state.masks.insert(w);
                                    }
                                }
                            }
                        }
                    }

                    // 2. Scalar data writes (`s_load*`, `s_buffer_load*`, scalar SOP ALU, `Reg::Scc`).
                    let is_scalar_load =
                        name.starts_with("s_load") || name.starts_with("s_buffer_load");
                    if is_scalar_load {
                        let ops_ok = !is_wave_reduction_op(name)
                            && inst.reads.iter().all(|(_, v)| {
                                !meta.readlane_tainted.contains(v)
                                    && !is_mask_value(&meta, *v)
                                    && state
                                        .faithful_halves_on_at(*v, exec_m, meta.wqm, bi)
                                        .is_full()
                            });
                        if ops_ok {
                            for &(_, w) in &inst.writes {
                                let prev = state.get(w);
                                if prev != HalfFaithful::FULL {
                                    state.values.insert(w, HalfFaithful::FULL);
                                    changed = true;
                                }
                            }
                        }
                        continue;
                    }
                    if let Fields::Sop { src, .. } = &inst.fields {
                        // Track `Reg::Scc` faithfulness and scalar data SOP ALU (`s_add`, non-mask `s_not`, etc.).
                        let scc_written = inst.write(Reg::Scc);
                        let is_mask_sop = is_exec_write_form(name)
                            || inst.writes.iter().any(|&(r, w)| {
                                r != Reg::Scc && (is_exec_reg(r) || is_mask_value(&meta, w))
                            });
                        if !is_wave_reduction_op(name) {
                            let all_scalar_data_ok = !is_mask_sop
                                && !reads_mask_as_data_strict(inst, &meta.types)
                                && inst.reads.iter().all(|(r, v)| {
                                    *r == exec_lo
                                        || (program.wave64 && *r == Reg::S(crate::ir::EXEC + 1))
                                        || (*r == Reg::Scc && scc_faithful.contains(v))
                                        || (!meta.readlane_tainted.contains(v)
                                            && state
                                                .faithful_halves_on_at(*v, exec_m, meta.wqm, bi)
                                                .is_full())
                                });
                            if all_scalar_data_ok {
                                for &(reg, w) in &inst.writes {
                                    if reg == Reg::Scc {
                                        changed |= scc_faithful.insert(w);
                                    } else {
                                        let prev = state.get(w);
                                        if prev != HalfFaithful::FULL {
                                            state.values.insert(w, HalfFaithful::FULL);
                                            changed = true;
                                        }
                                    }
                                }
                            } else if let Some(scc_val) = scc_written {
                                let cmp_zero_scc_ok = matches!(
                                    name,
                                    "s_cmp_eq_u64" | "s_cmp_lg_u64"
                                ) && src.len() >= 2
                                    && {
                                        let is_z = |op: &Operand| {
                                            matches!(*op, Operand::Const(128) | Operand::Literal(0))
                                                || matches!(*op, Operand::Scalar { code, .. } if code == NULL)
                                        };
                                        let mask_op = if is_z(&src[1]) {
                                            Some(&src[0])
                                        } else if is_z(&src[0]) {
                                            Some(&src[1])
                                        } else {
                                            None
                                        };
                                        mask_op.is_some_and(|op| {
                                            let (code, dwords) = match *op {
                                                Operand::Scalar { code, dwords } => (code, dwords),
                                                Operand::Const(251) => (crate::ir::VCC, 2),
                                                Operand::Const(252) => (crate::ir::EXEC, 2),
                                                _ => return false,
                                            };
                                            if dwords != 2 {
                                                return false;
                                            }
                                            let Some(lo) = inst.read(Reg::S(code)) else {
                                                return false;
                                            };
                                            let hi = code
                                                .checked_add(1)
                                                .and_then(|c| inst.read(Reg::S(c)));
                                            reg_pair_in_masks(
                                                inst,
                                                code,
                                                if program.wave64 { 2 } else { 1 },
                                                program.wave64,
                                                &state.masks,
                                            ) && meta.unlaunched_masks.pair_is_unlaunched_zero(
                                                program,
                                                (bi, ii),
                                                code,
                                                lo,
                                                hi,
                                            )
                                        })
                                    };
                                // `s_and_saveexec`/`s_or_saveexec` test the new `EXEC` (`exec_lo`/`exec_hi`),
                                // whereas other mask SOP ops test their regular mask destination; in all
                                // cases unlaunched bits of the tested mask must be zero to trust `SCC`.
                                let mask_scc_ok = cmp_zero_scc_ok
                                    || ((if is_exec_write_form(name) {
                                        last_write(inst, exec_lo)
                                            .is_some_and(|w| state.masks.contains(&w))
                                            && (!program.wave64
                                                || last_write(inst, Reg::S(crate::ir::EXEC + 1))
                                                    .is_some_and(|w| state.masks.contains(&w)))
                                    } else {
                                        inst.writes
                                            .iter()
                                            .find(|(r, _)| *r != Reg::Scc)
                                            .is_some_and(|&(_, w)| state.masks.contains(&w))
                                    }) && meta.unlaunched_masks.mask_write_unlaunched_zero(
                                        program,
                                        inst,
                                        (bi, ii),
                                    ));
                                if mask_scc_ok {
                                    changed |= scc_faithful.insert(scc_val);
                                }
                            }
                        }
                        continue;
                    }

                    // Lookup faithfulness visible on lanes active under this instruction's EXEC.
                    let get_val = |v: Value| -> HalfFaithful {
                        state.faithful_halves_on_at(v, exec_m, meta.wqm, bi)
                    };

                    // Coupled `v_readfirstlane_b32` untainting (only when quad propagation is active,
                    // i.e., NOT `HelperOffNoQuad`, plus `!may_have_demote`, unlaunched `EXEC` bits
                    // zero, `exec_known_nonzero`, `exec_faithful`, and `src0` helper-exact on `exec_m`).
                    if name == "v_readfirstlane_b32" {
                        let quad_propagated = ec != ExecClass::HelperOff
                            || fragment_needs_quad_rf_prop(program, meta.wqm);
                        if quad_propagated
                            && let Fields::Valu(valu) = &inst.fields
                            && valu.dpp.is_none()
                            && valu.sdwa.is_none()
                            && valu.abs == 0
                            && valu.neg == 0
                            && !valu.clamp
                            && valu.omod == 0
                            && exec_faithful
                            && !reads_mask_as_data_strict(inst, &meta.types)
                            && !super::exec::may_have_demote_at(
                                program,
                                uses_exec,
                                meta.wqm,
                                (bi, ii),
                            )
                            && meta.unlaunched_masks.read_exec_unlaunched_zero(
                                program,
                                inst,
                                (bi, ii),
                            )
                            && meta.exec_nonzero.is_nonzero_at(bi, ii)
                            && valu.src.first().is_some_and(|op0| {
                                valu_single_op_ok(&meta, inst, op0, HalfFaithful::FULL, &get_val)
                            })
                        {
                            for &(r, w) in &inst.writes {
                                if r != Reg::Scc {
                                    let prev = state.get(w);
                                    if prev != HalfFaithful::FULL {
                                        state.values.insert(w, HalfFaithful::FULL);
                                        changed = true;
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // 3. Vector instructions (VALU, MIMG, Global, Buffer, Scratch, DS).
                    let Some(&(Reg::V(dst_reg), _)) =
                        inst.writes.iter().find(|(r, _)| matches!(r, Reg::V(_)))
                    else {
                        continue;
                    };
                    let old_m_bits = inst
                        .read(Reg::V(dst_reg))
                        .map(&get_val)
                        .unwrap_or(HalfFaithful::NONE);

                    let promoted = promoted_interp.contains(&(bi, ii));
                    let is_p1 = !promoted && name.starts_with("v_interp_p1");

                    // Compute `(ops_ok, (wh, preserves_other_half, subhalf_preserves_written))`
                    // under the assumption that lanes are active.
                    let outcome: Option<(bool, (HalfFaithful, bool, bool))> = if (!promoted
                        && name == "v_interp_p2_f32")
                        || name == "v_interp_mov_f32"
                    {
                        Some((true, (HalfFaithful::FULL, false, false)))
                    } else if promoted && name == "v_interp_p2_f32" {
                        let ops_ok = inst.reads.iter().all(|(r, v)| {
                            *r == exec_lo
                                || (program.wave64 && *r == Reg::S(crate::ir::EXEC + 1))
                                || *r == m0
                                || meta.bary_center.contains(v)
                                || (!meta.readlane_tainted.contains(v) && get_val(*v).is_full())
                        });
                        Some((ops_ok, (HalfFaithful::FULL, false, false)))
                    } else if name == "v_interp_p2_f16" {
                        let Fields::Valu(valu) = &inst.fields else {
                            continue;
                        };
                        let wh = HalfFaithful::from_high((valu.opsel & 8) != 0);
                        let ops_ok = if !promoted {
                            true
                        } else {
                            // `v_interp_p2_f16` explicitly reads `vj` (`src[1]`) and `vp1`
                            // (`src[2]`, the f32 addend to FMA). Check `vp1` even when it
                            // aliases `dst_reg`; only the preserved kept half of `old_dst`
                            // is exempted via `preserves_other`.
                            let vj_ok = valu.src.get(1).is_some_and(|op| match *op {
                                Operand::Vector { reg, dwords: 1 } => {
                                    inst.read(Reg::V(reg)).is_some_and(|v| {
                                        meta.bary_center.contains(&v)
                                            || (!meta.readlane_tainted.contains(&v)
                                                && get_val(v).is_full())
                                    })
                                }
                                _ => scalar_data_ok(
                                    inst,
                                    op,
                                    &meta.readlane_tainted,
                                    &meta.types,
                                    &get_val,
                                    false,
                                ),
                            });
                            let vp1_ok = valu.src.get(2).is_some_and(|op| match *op {
                                Operand::Vector { reg, dwords: 1 } => {
                                    inst.read(Reg::V(reg)).is_some_and(|v| {
                                        !meta.readlane_tainted.contains(&v) && get_val(v).is_full()
                                    })
                                }
                                _ => scalar_data_ok(
                                    inst,
                                    op,
                                    &meta.readlane_tainted,
                                    &meta.types,
                                    &get_val,
                                    false,
                                ),
                            });
                            vj_ok && vp1_ok
                        };
                        Some((ops_ok, (wh, true, false)))
                    } else if promoted && name == "v_interp_p1lv_f16" {
                        let Fields::Valu(valu) = &inst.fields else {
                            continue;
                        };
                        let clean_mods = valu.opsel & 15 == 0
                            && valu.abs == 0
                            && valu.neg == 0
                            && !valu.clamp
                            && valu.omod == 0
                            && valu.sdwa.is_none()
                            && valu.dpp.is_none();
                        let word_hi = valu
                            .src
                            .first()
                            .is_some_and(|a| matches!(*a, Operand::Attr { high, .. } if high));
                        let need2 = if clean_mods {
                            HalfFaithful::from_high(word_hi)
                        } else {
                            HalfFaithful::FULL
                        };
                        let ij_ok = valu.src.get(1).is_some_and(|op| match *op {
                            Operand::Vector { reg, dwords: 1 } => {
                                inst.read(Reg::V(reg)).is_some_and(|v| {
                                    meta.bary_center.contains(&v)
                                        || (!meta.readlane_tainted.contains(&v)
                                            && get_val(v).is_full())
                                })
                            }
                            _ => scalar_data_ok(
                                inst,
                                op,
                                &meta.readlane_tainted,
                                &meta.types,
                                &get_val,
                                false,
                            ),
                        });
                        let p0_ok = valu.src.get(2).is_some_and(|op| {
                            !is_mask_operand(inst, op, &meta.types)
                                && valu_single_op_ok(&meta, inst, op, need2, &get_val)
                        });
                        Some((
                            clean_mods && ij_ok && p0_ok,
                            (HalfFaithful::FULL, false, false),
                        ))
                    } else if promoted && name.starts_with("v_interp_p1") {
                        let ops_ok = inst.reads.iter().all(|(r, v)| {
                            *r == exec_lo
                                || (program.wave64 && *r == Reg::S(crate::ir::EXEC + 1))
                                || *r == m0
                                || meta.bary_center.contains(v)
                                || (!uses_destination(program, inst, dst_reg)
                                    && *r == Reg::V(dst_reg))
                                || (!meta.readlane_tainted.contains(v) && get_val(*v).is_full())
                        });
                        Some((ops_ok, (HalfFaithful::FULL, false, false)))
                    } else if is_p1 || name == "v_writelane_b32" || is_wave_reduction_op(name) {
                        None
                    } else if let Some(dpp) = dpp_of(inst) {
                        if is_quad_local_dpp(dpp) {
                            Some(valu_dpp_operands_ok(
                                program, &meta, inst, dpp, dst_reg, &state, exec_m, bi,
                            ))
                        } else if !matches!(
                            dpp,
                            Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. }
                        ) && ec == ExecClass::HelperOff
                            && uses_exec
                        {
                            Some((false, (HalfFaithful::NONE, true, false)))
                        } else {
                            None
                        }
                    } else if super::emit_stage::is_permlane(name) {
                        let fi = matches!(&inst.fields, Fields::Valu(v) if (v.opsel & 1) != 0);
                        if permlane_quad_local(inst, meta.const_u32).is_some() {
                            let Fields::Valu(v) = &inst.fields else {
                                continue;
                            };
                            let src0_ok = matches!(v.src.first(), Some(Operand::Vector { reg, .. })
                            if inst.read(Reg::V(*reg)).is_some_and(|sv| {
                                !meta.readlane_tainted.contains(&sv)
                                    && if fi {
                                        exec_m.is_some_and(|em| {
                                            state.enclosing_quad_uniform_on_at(
                                                sv,
                                                HalfFaithful::FULL,
                                                em,
                                                meta.wqm,
                                                bi,
                                            )
                                        }) || state.is_full_at(sv, bi)
                                    } else {
                                        get_val(sv).is_full()
                                    }
                            }));
                            let bc = (v.opsel & 2) != 0;
                            let old_ok = !fi && !bc;
                            let ops_ok = src0_ok && (!old_ok || old_m_bits.is_full());
                            if fi && !src0_ok {
                                None
                            } else {
                                Some((ops_ok, (HalfFaithful::FULL, false, false)))
                            }
                        } else if !fi && ec == ExecClass::HelperOff && uses_exec {
                            Some((false, (HalfFaithful::NONE, true, false)))
                        } else {
                            None
                        }
                    } else if name == "ds_swizzle_b32" {
                        if ds_swizzle_quad_perm(inst).is_some() {
                            let ops_ok = match &inst.fields {
                                Fields::Ds {
                                    addr: Some(Operand::Vector { reg, .. }),
                                    ..
                                } => inst.read(Reg::V(*reg)).is_some_and(|sv| {
                                    !meta.readlane_tainted.contains(&sv)
                                        && (state.is_full_at(sv, bi)
                                            || exec_m.is_some_and(|em| {
                                                state.enclosing_quad_uniform_on_at(
                                                    sv,
                                                    HalfFaithful::FULL,
                                                    em,
                                                    meta.wqm,
                                                    bi,
                                                )
                                            }))
                                }),
                                _ => false,
                            };
                            Some((ops_ok, (HalfFaithful::FULL, false, false)))
                        } else if ec == ExecClass::HelperOff && uses_exec {
                            Some((false, (HalfFaithful::NONE, true, false)))
                        } else {
                            None
                        }
                    } else if matches!(name, "ds_bpermute_b32") || name.starts_with("ds_read") {
                        None
                    } else if name.starts_with("image_") {
                        let ops_ok =
                            image_load_operands_faithful(&meta, (bi, ii), inst, &state, exec_m);
                        Some((ops_ok, (HalfFaithful::FULL, false, false)))
                    } else if let Some((ops_ok, (wh, pres))) =
                        mem_load_faithful(&meta, (bi, ii), inst, &get_val)
                    {
                        Some((ops_ok, (wh, pres, false)))
                    } else if matches!(
                        parse_scratch(name),
                        Some(ScratchOp::LoadDwords(_) | ScratchOp::LoadSubword(_))
                    ) {
                        let ops_ok =
                            scratch_all_faithful && scratch_load_operands_ok(&meta, inst, &get_val);
                        Some((ops_ok, (HalfFaithful::FULL, false, false)))
                    } else if matches!(
                        name,
                        "v_movrels_b32"
                            | "v_movreld_b32"
                            | "v_movrelsd_b32"
                            | "v_movrelsd_2_b32"
                            | "v_swaprel_b32"
                    ) {
                        // Relative VGPR moves/swaps expand `inst.reads` across `M0`,
                        // every possible indexed VGPR, and (for `v_movrels_b32`) VGPR0;
                        // check all expanded reads rather than just `v.src`.
                        let src_base = match &inst.fields {
                            Fields::Valu(v) if name == "v_movrels_b32" => match v.src.first() {
                                Some(Operand::Vector { reg, .. }) => Some(*reg),
                                _ => None,
                            },
                            _ => None,
                        };
                        let ops_ok = inst.reads.iter().all(|(r, val)| {
                            *r == exec_lo
                                || (program.wave64 && *r == Reg::S(crate::ir::EXEC + 1))
                                || matches!(
                                    (src_base, *r),
                                    (Some(base), Reg::V(vr)) if vr == dst_reg && vr != 0 && vr < base
                                )
                                || (!meta.readlane_tainted.contains(val)
                                    && !is_mask_value(&meta, *val)
                                    && get_val(*val).is_full())
                        });
                        Some((ops_ok, (HalfFaithful::FULL, false, false)))
                    } else if let Fields::Valu(v) = &inst.fields {
                        let (ops_ok, (wh, pres, sub_pres)) =
                            valu_data_and_mask_halves_ok(&meta, inst, &state, exec_m, bi);
                        // Also check `old_dst` when `uses_destination` reads it inside `wh`,
                        // `v_swap_b32`'s exchanged destination, and `VCC` on `v_div_fmas_*`.
                        let swap_ok = name != "v_swap_b32"
                            || v.dst.as_ref().is_some_and(|op| {
                                !is_mask_operand(inst, op, &meta.types)
                                    && valu_single_op_ok(
                                        &meta,
                                        inst,
                                        op,
                                        HalfFaithful::FULL,
                                        &get_val,
                                    )
                            });
                        let div_fmas_ok = !matches!(name, "v_div_fmas_f32" | "v_div_fmas_f64")
                            || reg_pair_in_masks(
                                inst,
                                crate::ir::VCC,
                                2,
                                program.wave64,
                                &state.masks,
                            );
                        let ops_ok = ops_ok
                            && swap_ok
                            && div_fmas_ok
                            && (!reads_old_destination_reg(inst, dst_reg)
                                || pres
                                || old_m_bits.contains(wh))
                            && (!matches!(half_op(name), Some(HalfOp::Fmac | HalfOp::PkFmac))
                                || old_m_bits.contains(wh));
                        Some((ops_ok, (wh, pres, sub_pres)))
                    } else {
                        None
                    };

                    let is_mem_load = name.starts_with("global_load")
                        || name.starts_with("buffer_load")
                        || name.starts_with("tbuffer_load");
                    let Some((ops_ok, (wh, preserves_other, sub_pres))) = outcome else {
                        continue;
                    };

                    // Global & scoped promotion per written VGPR:
                    // - WqmWide: `new_on_active` globally (preserved halves keep `old_global` or `old_scoped`)
                    // - HelperOff (with `uses_exec`): EFEM `select` keeps `old` on helpers!
                    // - Narrowed faithful `M`: intersects `old_global`, preserves enclosing `P >= M`,
                    //   and joins `complement_pair` arms to parent `P` (or global if `P` is `WqmWide`).
                    for &(r, w) in &inst.writes {
                        let Reg::V(vr) = r else {
                            continue;
                        };
                        let (r_wh, r_preserves) = if is_mem_load {
                            mem_load_vgpr_write_shape(inst, vr, (wh, preserves_other))
                        } else {
                            (wh, preserves_other)
                        };
                        let old_v = inst.read(r);
                        let old_global_r = old_v
                            .map(|ov| state.get_at(ov, bi))
                            .unwrap_or(HalfFaithful::NONE);
                        let old_m_r = old_v
                            .map(|ov| state.faithful_halves_on_at(ov, exec_m, meta.wqm, bi))
                            .unwrap_or(HalfFaithful::NONE);
                        let wrote = if ops_ok { r_wh } else { HalfFaithful::NONE };
                        let new_on_active_r = if sub_pres {
                            if ops_ok { old_m_r } else { HalfFaithful::NONE }
                        } else if r_preserves {
                            wrote.union(old_m_r.intersect(r_wh.complement()))
                        } else {
                            wrote
                        };

                        let global_bits = if let Some(&(_, is_or_saveexec)) = fill_writes.get(&w) {
                            let active_ok = is_or_saveexec
                                || old_v.is_some_and(|ov| {
                                    !meta.readlane_tainted.contains(&ov)
                                        && !(program.inputs.iter().any(|&(ir_r, iv)| {
                                            matches!(ir_r, Reg::V(_)) && iv == ov
                                        }) && !faithful_seeds.contains(&ov))
                                });
                            if ops_ok && active_ok {
                                HalfFaithful::FULL
                            } else {
                                HalfFaithful::NONE
                            }
                        } else if ec == ExecClass::WqmWide {
                            if r_preserves {
                                if sub_pres {
                                    if ops_ok {
                                        old_global_r
                                    } else {
                                        HalfFaithful::NONE
                                    }
                                } else {
                                    wrote.union(old_global_r.intersect(r_wh.complement()))
                                }
                            } else {
                                new_on_active_r
                            }
                        } else if ec == ExecClass::HelperOff && uses_exec {
                            old_global_r
                        } else if exec_faithful {
                            let mut g = new_on_active_r.intersect(old_global_r);
                            if let Some(m2_c) = m2_canon
                                && let Some(pairs) = meta.complement_pair.get(&m2_c)
                                && let Some(ov) = old_v
                            {
                                for &(m1_c, p_c) in pairs {
                                    if meta.classes.get(&p_c) == Some(&ExecClass::WqmWide) {
                                        let old_m1 = state.faithful_halves_on_at(
                                            ov,
                                            Some(m1_c),
                                            meta.wqm,
                                            bi,
                                        );
                                        g = g.union(new_on_active_r.intersect(old_m1));
                                    }
                                }
                            }
                            g
                        } else {
                            HalfFaithful::NONE
                        };
                        if !global_bits.is_empty() {
                            let prev = state.get(w);
                            let next = prev.union(global_bits);
                            if next != prev {
                                state.values.insert(w, next);
                                if next.contains(HalfFaithful::LO) {
                                    state.scoped_lo.remove(&w);
                                }
                                if next.contains(HalfFaithful::HI) {
                                    state.scoped_hi.remove(&w);
                                }
                                changed = true;
                            }
                        }

                        // Per-half scoped faithfulness when not globally faithful on that half.
                        for half in [HalfFaithful::LO, HalfFaithful::HI] {
                            if state.has(w, half) {
                                continue;
                            }
                            let preserved = r_preserves
                                && if sub_pres {
                                    ops_ok
                                } else {
                                    !r_wh.contains(half)
                                };
                            if ec == ExecClass::WqmWide {
                                if preserved
                                    && let Some(ov) = old_v
                                    && let Some(p_old) = state.scoped_of_at(half, ov, bi, meta.wqm)
                                {
                                    changed |= insert_scoped(
                                        &mut state,
                                        &mut visited_scopes,
                                        half,
                                        w,
                                        p_old,
                                        meta.wqm,
                                    );
                                }
                            } else if ec == ExecClass::HelperOff && uses_exec {
                                if let Some(ov) = old_v
                                    && let Some(p_old) = state.scoped_of_at(half, ov, bi, meta.wqm)
                                {
                                    changed |= insert_scoped(
                                        &mut state,
                                        &mut visited_scopes,
                                        half,
                                        w,
                                        p_old,
                                        meta.wqm,
                                    );
                                }
                                if new_on_active_r.contains(half)
                                    && let Some(cm) = exec_m
                                {
                                    changed |= insert_scoped(
                                        &mut state,
                                        &mut visited_scopes,
                                        half,
                                        w,
                                        cm,
                                        meta.wqm,
                                    );
                                }
                            } else if exec_faithful {
                                if !sub_pres
                                    && preserved
                                    && let Some(ov) = old_v
                                    && let Some(p_old) = state.scoped_of_at(half, ov, bi, meta.wqm)
                                {
                                    changed |= insert_scoped(
                                        &mut state,
                                        &mut visited_scopes,
                                        half,
                                        w,
                                        p_old,
                                        meta.wqm,
                                    );
                                }
                                if new_on_active_r.contains(half)
                                    && let Some(cm) = exec_m
                                {
                                    let mut cands: Vec<Value> = vec![cm];
                                    if let Some(ov) = old_v {
                                        if let Some(p_old) =
                                            state.scoped_of_at(half, ov, bi, meta.wqm)
                                            && state.mask_sub_of(cm, p_old, meta.wqm)
                                        {
                                            cands.push(p_old);
                                        }
                                        if let Some(m2_c) = m2_canon
                                            && let Some(pairs) = meta.complement_pair.get(&m2_c)
                                        {
                                            for &(m1_c, p_c) in pairs {
                                                if state
                                                    .is_faithful_on_at(ov, half, m1_c, meta.wqm, bi)
                                                {
                                                    cands.push(p_c);
                                                }
                                            }
                                        }
                                    }
                                    let widest = cands
                                        .iter()
                                        .copied()
                                        .find(|&c| {
                                            !cands.iter().any(|&other| {
                                                other != c
                                                    && !state.mask_sub_of(other, c, meta.wqm)
                                                    && state.mask_sub_of(c, other, meta.wqm)
                                            })
                                        })
                                        .unwrap_or(cm);
                                    changed |= insert_scoped(
                                        &mut state,
                                        &mut visited_scopes,
                                        half,
                                        w,
                                        widest,
                                        meta.wqm,
                                    );
                                }
                            }
                        }

                        // Waterfall partition invariant grant (outside `loop_blocks` only, unless
                        // `v_next` has zero instruction reads inside `loop_blocks`).
                        if !sub_pres
                            && exec_faithful
                            && !wrote.is_empty()
                            && let Some(m_c) = m2_canon
                        {
                            for wf in &meta.waterfall_loops {
                                if !wf.m_iters.contains(&m_c)
                                    || !state.is_mask(wf.exec_w)
                                    || !wf.exec_w_hi.is_none_or(|h| state.is_mask(h))
                                {
                                    continue;
                                }
                                for tgt in &wf.targets {
                                    if tgt.block_idx != bi
                                        || tgt.inst_idx != ii
                                        || tgt.dst_reg != vr
                                        || tgt.v_next != w
                                    {
                                        continue;
                                    }
                                    let grant_scope = (meta.classes.get(&wf.exec_w)
                                        != Some(&ExecClass::WqmWide))
                                    .then_some(wf.exec_w);
                                    let grant_vals = [Some(w), tgt.phi_exit];
                                    for gv in grant_vals.into_iter().flatten() {
                                        let entry =
                                            state.waterfall_grants.entry(gv).or_insert_with(|| {
                                                (
                                                    wf.loop_blocks.clone(),
                                                    grant_scope,
                                                    HalfFaithful::NONE,
                                                )
                                            });
                                        let next_h = entry.2.union(wrote);
                                        if next_h != entry.2 {
                                            entry.2 = next_h;
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !changed {
                return state;
            }
        }
    };

    // Initialize VGPR phi scope candidates from non-cyclic base reachability.
    let mut phi_scope_lo: HashMap<Value, Value> = HashMap::new();
    let mut phi_scope_hi: HashMap<Value, Value> = HashMap::new();
    let init_reach = run_forward(&active_mask_phis, &phi_budget, None, None, false);
    for (bi, block) in program.blocks.iter().enumerate() {
        for phi in &block.phis {
            if meta.readlane_tainted.contains(&phi.value)
                || !matches!(phi.reg, Reg::V(_))
                || (entry_preheader && bi == 0)
                || phi.args.is_empty()
            {
                continue;
            }
            if let Some(s) = eval_vgpr_phi_scope(
                &meta,
                &init_reach,
                bi,
                phi.value,
                &phi.args,
                HalfFaithful::LO,
                false,
                None,
            ) {
                phi_scope_lo.insert(phi.value, s);
            }
            if let Some(s) = eval_vgpr_phi_scope(
                &meta,
                &init_reach,
                bi,
                phi.value,
                &phi.args,
                HalfFaithful::HI,
                false,
                None,
            ) {
                phi_scope_hi.insert(phi.value, s);
            }
        }
    }

    // Seed seen-scope history for the lifetime of `compute_helper_faithful` so
    // non-transitive cycles in `mask_sub_of` can never oscillate the outer loop.
    let mut seen_phi_scopes: HashMap<(Value, HalfFaithful), HashSet<Value>> = HashMap::new();
    for (&p, &s) in &phi_scope_lo {
        seen_phi_scopes
            .entry((p, HalfFaithful::LO))
            .or_default()
            .insert(s);
    }
    for (&p, &s) in &phi_scope_hi {
        seen_phi_scopes
            .entry((p, HalfFaithful::HI))
            .or_default()
            .insert(s);
    }

    // Pruned greatest fixpoint outer loop.
    loop {
        let conv = run_forward(
            &active_mask_phis,
            &phi_budget,
            Some(&phi_scope_lo),
            Some(&phi_scope_hi),
            true,
        );
        let reach = run_forward(
            &active_mask_phis,
            &phi_budget,
            Some(&phi_scope_lo),
            Some(&phi_scope_hi),
            false,
        );

        let mut pruned = false;
        active_mask_phis.retain(|p| {
            let keep = conv.masks.contains(p) && reach.masks.contains(p);
            if !keep {
                pruned = true;
            }
            keep
        });

        let mut next_budget = HashMap::new();
        for (&p, &old_b) in &phi_budget {
            let conv_b = conv.get(p);
            let reach_b = reach.get(p);
            let b = old_b.intersect(conv_b).intersect(reach_b);
            if b != old_b {
                pruned = true;
            }
            if !b.is_empty() {
                next_budget.insert(p, b);
            }
        }
        let mut next_scope_lo = phi_scope_lo.clone();
        let mut next_scope_hi = phi_scope_hi.clone();

        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if active_mask_phis.contains(&phi.value) {
                    let all_ok = phi.args.iter().all(|a| conv.masks.contains(a));
                    if !all_ok {
                        active_mask_phis.remove(&phi.value);
                        pruned = true;
                    }
                    continue;
                }
                if let Some(&old_b) = next_budget.get(&phi.value) {
                    let mut b = old_b;
                    for (idx, &arg) in phi.args.iter().enumerate() {
                        let mut g = conv.get_at(arg, bi);
                        if let Some(pred_bi) = block.preds.get(idx).copied()
                            && let Some(&sk) = meta.execz_skip_edges.get(&(pred_bi, bi))
                            && let Some(pairs) = meta.complement_pair.get(&sk)
                        {
                            for &(m1, p) in pairs {
                                if meta.classes.get(&p) == Some(&ExecClass::WqmWide) {
                                    g = g.union(conv.faithful_halves_on_at(
                                        arg,
                                        Some(m1),
                                        meta.wqm,
                                        bi,
                                    ));
                                }
                            }
                        }
                        b = b.intersect(g);
                    }
                    if b != old_b {
                        pruned = true;
                        if b.is_empty() {
                            next_budget.remove(&phi.value);
                        } else {
                            next_budget.insert(phi.value, b);
                        }
                    }
                }
                if matches!(phi.reg, Reg::V(_)) {
                    for (half, scope_map) in [
                        (HalfFaithful::LO, &mut next_scope_lo),
                        (HalfFaithful::HI, &mut next_scope_hi),
                    ] {
                        let Some(&old_s) = scope_map.get(&phi.value) else {
                            continue;
                        };
                        if next_budget
                            .get(&phi.value)
                            .is_some_and(|b| b.contains(half))
                            && conv.has_at(phi.value, half, bi)
                            && reach.has_at(phi.value, half, bi)
                        {
                            continue;
                        }
                        let arm_s = eval_vgpr_phi_scope(
                            &meta,
                            &conv,
                            bi,
                            phi.value,
                            &phi.args,
                            half,
                            true,
                            Some(old_s),
                        );
                        let reach_s = if reach.has_at(phi.value, half, bi) {
                            Some(old_s)
                        } else {
                            reach.scoped_of_at(half, phi.value, bi, meta.wqm)
                        };
                        let next_s = match (arm_s, reach_s) {
                            (Some(a), Some(r)) if conv.mask_sub_of(a, r, meta.wqm) => Some(a),
                            (Some(a), Some(r)) if conv.mask_sub_of(r, a, meta.wqm) => Some(r),
                            _ => None,
                        };
                        match next_s {
                            Some(ns)
                                if ns == old_s
                                    || (conv.mask_sub_of(ns, old_s, meta.wqm)
                                        && conv.mask_sub_of(old_s, ns, meta.wqm)) => {}
                            Some(ns)
                                if conv.mask_sub_of(ns, old_s, meta.wqm)
                                    && !conv.mask_sub_of(old_s, ns, meta.wqm) =>
                            {
                                if seen_phi_scopes
                                    .entry((phi.value, half))
                                    .or_default()
                                    .insert(ns)
                                {
                                    scope_map.insert(phi.value, ns);
                                    pruned = true;
                                } else {
                                    scope_map.remove(&phi.value);
                                    pruned = true;
                                }
                            }
                            _ => {
                                scope_map.remove(&phi.value);
                                pruned = true;
                            }
                        }
                    }
                }
            }
        }
        phi_budget = next_budget;
        phi_scope_lo = next_scope_lo;
        phi_scope_hi = next_scope_hi;
        if !pruned {
            return conv;
        }
    }
}

fn valu_single_op_halves(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: &Operand,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> HalfFaithful {
    match *op {
        Operand::Const(_) | Operand::Literal(_) => HalfFaithful::FULL,
        Operand::Scalar { code, .. } if code == NULL => HalfFaithful::FULL,
        Operand::Scalar { .. } => {
            if scalar_data_ok(
                inst,
                op,
                &meta.readlane_tainted,
                &meta.types,
                get_val,
                false,
            ) {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        Operand::Vector { reg, dwords: 1 } => inst
            .read(Reg::V(reg))
            .filter(|v| !meta.readlane_tainted.contains(v))
            .map(get_val)
            .unwrap_or(HalfFaithful::NONE),
        Operand::Vector { reg, dwords } => {
            if (0..dwords).all(|k| {
                inst.read(Reg::V(reg + k))
                    .is_some_and(|v| !meta.readlane_tainted.contains(&v) && get_val(v).is_full())
            }) {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        Operand::Attr { .. } => HalfFaithful::NONE,
    }
}

/// Returns `(false_scopes, true_scopes)` on which `op0` (`pred == 0`) and `op1` (`pred == 1`)
/// suffice when `v_cndmask_b32`'s predicate mask is in `state.masks`.
fn cndmask_pred_branch_scopes(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    v: &crate::gfx10::Valu,
    exec_m: Option<Value>,
    state: &HelperFaithful,
) -> (Vec<Value>, Vec<Value>) {
    let pred_val = match v.src.get(2) {
        Some(Operand::Scalar { code, dwords }) => (!meta.program.wave64 || *dwords == 2)
            .then(|| inst.read(Reg::S(*code)))
            .flatten()
            .filter(|&lo| {
                !meta.program.wave64
                    || code
                        .checked_add(1)
                        .and_then(|c| inst.read(Reg::S(c)))
                        .is_some_and(|hi| meta.wqm.pair_hi.get(&lo) == Some(&hi))
            }),
        Some(Operand::Const(251)) => inst.read(Reg::S(crate::ir::VCC)).filter(|&lo| {
            !meta.program.wave64
                || inst
                    .read(Reg::S(crate::ir::VCC + 1))
                    .is_some_and(|hi| meta.wqm.pair_hi.get(&lo) == Some(&hi))
        }),
        Some(Operand::Const(252)) => inst.read(Reg::S(crate::ir::EXEC)).filter(|&lo| {
            !meta.program.wave64
                || inst
                    .read(Reg::S(crate::ir::EXEC + 1))
                    .is_some_and(|hi| meta.wqm.pair_hi.get(&lo) == Some(&hi))
        }),
        Some(_) => None,
        None => inst.read(Reg::S(crate::ir::VCC)).filter(|&lo| {
            !meta.program.wave64
                || inst
                    .read(Reg::S(crate::ir::VCC + 1))
                    .is_some_and(|hi| meta.wqm.pair_hi.get(&lo) == Some(&hi))
        }),
    };
    let mut false_scopes = Vec::new();
    let mut true_scopes = Vec::new();
    if let Some(em) = exec_m {
        false_scopes.push(em);
        true_scopes.push(em);
    }
    let Some(pv) = pred_val else {
        return (false_scopes, true_scopes);
    };
    let pred_c = state.exec_scope_key(meta.program, meta.wqm, pv);
    let exec_c = exec_m.map(|em| state.exec_scope_key(meta.program, meta.wqm, em));

    let push_comp_of = |key: Value, ec: Value, dst: &mut Vec<Value>| {
        if let Some(pairs) = meta.complement_pair.get(&key) {
            for &(m2, p) in pairs {
                if state.mask_sub_of(ec, p, meta.wqm) {
                    dst.push(m2);
                }
            }
        }
    };

    true_scopes.push(pred_c);
    if let Some(ec) = exec_c {
        if let Some(&and_p) = meta.and_pairs.get(&(ec, pred_c)) {
            true_scopes.push(and_p);
        }
        if let Some(&inner) = meta.not_mask.get(&pred_c) {
            push_comp_of(inner, ec, &mut true_scopes);
            if let Some(&and_p) = meta.and_pairs.get(&(ec, inner)) {
                push_comp_of(and_p, ec, &mut true_scopes);
            }
        }
    }

    if let Some(ec) = exec_c {
        push_comp_of(pred_c, ec, &mut false_scopes);
        if let Some(&and_p) = meta.and_pairs.get(&(ec, pred_c)) {
            push_comp_of(and_p, ec, &mut false_scopes);
        }
    }
    if let Some(&inner) = meta.not_mask.get(&pred_c) {
        false_scopes.push(inner);
        if let Some(ec) = exec_c
            && let Some(&and_p) = meta.and_pairs.get(&(ec, inner))
        {
            false_scopes.push(and_p);
        }
    }
    (false_scopes, true_scopes)
}

fn cndmask_op_halves_on(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: &Operand,
    scopes: &[Value],
    state: &HelperFaithful,
    bi: usize,
) -> HalfFaithful {
    let mut acc = {
        let get_global = |val: Value| state.faithful_halves_on_at(val, None, meta.wqm, bi);
        valu_single_op_halves(meta, inst, op, &get_global)
    };
    for &s in scopes {
        let get_s = |val: Value| state.faithful_halves_on_at(val, Some(s), meta.wqm, bi);
        acc = acc.union(valu_single_op_halves(meta, inst, op, &get_s));
    }
    acc
}

fn cndmask_op_ok_on(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: &Operand,
    need: HalfFaithful,
    scopes: &[Value],
    state: &HelperFaithful,
    bi: usize,
) -> bool {
    let get_global = |val: Value| state.faithful_halves_on_at(val, None, meta.wqm, bi);
    valu_single_op_ok(meta, inst, op, need, &get_global)
        || scopes.iter().any(|&s| {
            let get_s = |val: Value| state.faithful_halves_on_at(val, Some(s), meta.wqm, bi);
            valu_single_op_ok(meta, inst, op, need, &get_s)
        })
}

/// Checks whether non-mask VALU operands have required halves (with per-half
/// propagation through plain `v_mov_b32` and `v_cndmask_b32`) AND any mask
/// operand (on `v_cndmask_b32` or carry-in ops) is in `state.masks`.
/// Returns `(ops_ok, (written_halves, preserves_other_half, subhalf_preserves_written))`.
fn valu_data_and_mask_halves_ok(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    state: &HelperFaithful,
    exec_m: Option<Value>,
    bi: usize,
) -> (bool, (HalfFaithful, bool, bool)) {
    let name = inst.name();
    let Fields::Valu(v) = &inst.fields else {
        return (false, (HalfFaithful::NONE, false, false));
    };
    if is_wave_reduction_op(name) {
        return (false, (HalfFaithful::NONE, false, false));
    }
    let get_val = |val: Value| state.faithful_halves_on_at(val, exec_m, meta.wqm, bi);

    if super::half_live::is_plain_mov_no_mods(inst) {
        let Some(op0) = v.src.first() else {
            return (false, (HalfFaithful::NONE, false, false));
        };
        if is_mask_operand(inst, op0, &meta.types) {
            return (false, (HalfFaithful::NONE, false, false));
        }
        let halves = valu_single_op_halves(meta, inst, op0, &get_val);
        return (!halves.is_empty(), (halves, false, false));
    }

    if name == "v_cndmask_b32" {
        let (Some(op0), Some(op1)) = (v.src.first(), v.src.get(1)) else {
            return (false, (HalfFaithful::NONE, false, false));
        };
        if is_mask_operand(inst, op0, &meta.types) || is_mask_operand(inst, op1, &meta.types) {
            return (false, (HalfFaithful::NONE, false, false));
        }
        let pred_ok = if let Some(pred) = v.src.get(2) {
            scalar_op_in_masks(meta, inst, pred, &state.masks, &get_val, true, true)
        } else {
            reg_pair_in_masks(
                inst,
                crate::ir::VCC,
                if meta.program.wave64 { 2 } else { 1 },
                meta.program.wave64,
                &state.masks,
            )
        };
        if !pred_ok {
            return (false, (HalfFaithful::NONE, false, false));
        }
        let (false_scopes, true_scopes) = cndmask_pred_branch_scopes(meta, inst, v, exec_m, state);
        if v.abs == 0 && v.neg == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() {
            let h0 = cndmask_op_halves_on(meta, inst, op0, &false_scopes, state, bi);
            let h1 = cndmask_op_halves_on(meta, inst, op1, &true_scopes, state, bi);
            let halves = h0.intersect(h1);
            return (!halves.is_empty(), (halves, false, false));
        }
        let ok = cndmask_op_ok_on(
            meta,
            inst,
            op0,
            meta.valu_src_need(inst, v, 0, HalfFaithful::FULL),
            &false_scopes,
            state,
            bi,
        ) && cndmask_op_ok_on(
            meta,
            inst,
            op1,
            meta.valu_src_need(inst, v, 1, HalfFaithful::FULL),
            &true_scopes,
            state,
            bi,
        );
        return (ok, valu_write_shape(name, v));
    }

    if matches!(
        name,
        "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32"
    ) {
        let ok = (0..2).all(|i| {
            v.src.get(i).is_some_and(|op| {
                !is_mask_operand(inst, op, &meta.types)
                    && valu_single_op_ok(
                        meta,
                        inst,
                        op,
                        meta.valu_src_need(inst, v, i, HalfFaithful::FULL),
                        &get_val,
                    )
            })
        }) && if let Some(pred) = v.src.get(2) {
            scalar_op_in_masks(meta, inst, pred, &state.masks, &get_val, true, true)
        } else {
            reg_pair_in_masks(
                inst,
                crate::ir::VCC,
                if meta.program.wave64 { 2 } else { 1 },
                meta.program.wave64,
                &state.masks,
            )
        };
        return (ok, valu_write_shape(name, v));
    }

    if let Some(res) = valu_forward_halves(meta, inst, v, &get_val) {
        return res;
    }

    let ok = v.src.iter().enumerate().all(|(idx, op)| {
        !is_mask_operand(inst, op, &meta.types)
            && valu_single_op_ok(
                meta,
                inst,
                op,
                meta.valu_src_need(inst, v, idx, HalfFaithful::FULL),
                &get_val,
            )
    });
    (ok, valu_write_shape(name, v))
}

fn valu_forward_halves(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    v: &crate::gfx10::Valu,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> Option<(bool, (HalfFaithful, bool, bool))> {
    if !super::half_live::valu_no_mods_no_dpp(v) {
        return None;
    }
    let name = inst.name();
    let check_no_masks = || {
        !v.src
            .iter()
            .any(|op| is_mask_operand(inst, op, &meta.types))
    };
    let const_of = |idx: usize| {
        v.src.get(idx).and_then(|op| {
            super::half_live::static_const_u32(inst, op, meta.const_u32, !meta.uses_exec)
        })
    };
    let op_halves = |idx: usize| valu_single_op_halves(meta, inst, &v.src[idx], get_val);
    let demand = |idx: usize, dst_need: HalfFaithful| meta.valu_src_need(inst, v, idx, dst_need);
    let bits_half = |b: u32| HalfFaithful::from_half_mask(super::half_live::bits_to_half(b));

    let out = match name {
        "v_and_b32" if v.src.len() >= 2 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if let Some(m) = const_of(1) {
                op_halves(0).union(bits_half(m).complement())
            } else if let Some(m) = const_of(0) {
                op_halves(1).union(bits_half(m).complement())
            } else {
                op_halves(0).intersect(op_halves(1))
            }
        }
        "v_or_b32" if v.src.len() >= 2 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if let Some(m) = const_of(1) {
                op_halves(0).union(bits_half(!m).complement())
            } else if let Some(m) = const_of(0) {
                op_halves(1).union(bits_half(!m).complement())
            } else {
                op_halves(0).intersect(op_halves(1))
            }
        }
        "v_xor_b32" if v.src.len() >= 2 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            op_halves(0).intersect(op_halves(1))
        }
        "v_not_b32" if !v.src.is_empty() => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            op_halves(0)
        }
        "v_lshrrev_b32" | "v_ashrrev_i32" | "v_lshlrev_b32" if v.src.len() >= 2 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if const_of(0).is_some() {
                let h1 = op_halves(1);
                HalfFaithful::from_lo_hi(
                    h1.contains(demand(1, HalfFaithful::LO)),
                    h1.contains(demand(1, HalfFaithful::HI)),
                )
            } else if op_halves(0).is_full() && op_halves(1).is_full() {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        "v_bfe_u32" | "v_bfe_i32" if v.src.len() >= 3 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if const_of(1).is_some() && const_of(2).is_some() {
                let h0 = op_halves(0);
                HalfFaithful::from_lo_hi(
                    h0.contains(demand(0, HalfFaithful::LO)),
                    h0.contains(demand(0, HalfFaithful::HI)),
                )
            } else if op_halves(0).is_full() && op_halves(1).is_full() && op_halves(2).is_full() {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        "v_perm_b32" | "v_alignbit_b32" | "v_alignbyte_b32" if v.src.len() >= 3 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if const_of(2).is_some() {
                let (h0, h1) = (op_halves(0), op_halves(1));
                let lo = h0.contains(demand(0, HalfFaithful::LO))
                    && h1.contains(demand(1, HalfFaithful::LO));
                let hi = h0.contains(demand(0, HalfFaithful::HI))
                    && h1.contains(demand(1, HalfFaithful::HI));
                HalfFaithful::from_lo_hi(lo, hi)
            } else if op_halves(0).is_full() && op_halves(1).is_full() && op_halves(2).is_full() {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        "v_bfi_b32" if v.src.len() >= 3 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            if const_of(0).is_some() {
                let (h1, h2) = (op_halves(1), op_halves(2));
                let lo = h1.contains(demand(1, HalfFaithful::LO))
                    && h2.contains(demand(2, HalfFaithful::LO));
                let hi = h1.contains(demand(1, HalfFaithful::HI))
                    && h2.contains(demand(2, HalfFaithful::HI));
                HalfFaithful::from_lo_hi(lo, hi)
            } else {
                op_halves(0).intersect(op_halves(1)).intersect(op_halves(2))
            }
        }
        "v_and_or_b32" if v.src.len() >= 3 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            let and_out = if let Some(m) = const_of(1) {
                op_halves(0).union(bits_half(m).complement())
            } else if let Some(m) = const_of(0) {
                op_halves(1).union(bits_half(m).complement())
            } else {
                op_halves(0).intersect(op_halves(1))
            };
            if let Some(c2) = const_of(2) {
                and_out.union(bits_half(!c2).complement())
            } else {
                and_out.intersect(op_halves(2))
            }
        }
        "v_lshl_or_b32" if v.src.len() >= 3 => {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            let shl_out = if const_of(1).is_some() {
                let h0 = op_halves(0);
                HalfFaithful::from_lo_hi(
                    h0.contains(demand(0, HalfFaithful::LO)),
                    h0.contains(demand(0, HalfFaithful::HI)),
                )
            } else if op_halves(0).is_full() && op_halves(1).is_full() {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            };
            if let Some(c2) = const_of(2) {
                shl_out.union(bits_half(!c2).complement())
            } else {
                shl_out.intersect(op_halves(2))
            }
        }
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3"
            if !v.src.is_empty() =>
        {
            if !check_no_masks() {
                return Some((false, (HalfFaithful::NONE, false, false)));
            }
            let need = demand(0, HalfFaithful::FULL);
            if op_halves(0).contains(need) {
                HalfFaithful::FULL
            } else {
                HalfFaithful::NONE
            }
        }
        _ => return None,
    };
    Some((!out.is_empty(), (out, false, false)))
}

fn valu_single_op_ok(
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    op: &Operand,
    need: HalfFaithful,
    get_val: &dyn Fn(Value) -> HalfFaithful,
) -> bool {
    match *op {
        Operand::Const(_) | Operand::Literal(_) => true,
        Operand::Scalar { code, .. } if code == NULL => true,
        Operand::Scalar { .. } => scalar_data_ok(
            inst,
            op,
            &meta.readlane_tainted,
            &meta.types,
            get_val,
            false,
        ),
        Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
            let n = if dwords > 1 { HalfFaithful::FULL } else { need };
            inst.read(Reg::V(reg + k))
                .is_some_and(|v| !meta.readlane_tainted.contains(&v) && get_val(v).contains(n))
        }),
        Operand::Attr { .. } => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn valu_dpp_operands_ok(
    program: &Program,
    meta: &FaithfulMeta<'_>,
    inst: &Inst,
    dpp: Dpp,
    dst_reg: u8,
    state: &HelperFaithful,
    exec_m: Option<Value>,
    bi: usize,
) -> (bool, (HalfFaithful, bool, bool)) {
    let name = inst.name();
    if super::emit_stage::dpp_base(name).is_none() {
        return (false, (HalfFaithful::NONE, false, false));
    }
    let Fields::Valu(v) = &inst.fields else {
        return (false, (HalfFaithful::NONE, false, false));
    };
    let Some(Operand::Vector { reg: s0, .. }) = v.src.first().copied() else {
        return (false, (HalfFaithful::NONE, false, false));
    };
    let Some(sv) = inst.read(Reg::V(s0)) else {
        return (false, (HalfFaithful::NONE, false, false));
    };
    if meta.readlane_tainted.contains(&sv) {
        return (false, (HalfFaithful::NONE, false, false));
    }
    let fi = matches!(dpp, Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. });
    let bc = matches!(
        dpp,
        Dpp::Row {
            bound_ctrl: true,
            ..
        }
    );
    let old_flows = match dpp {
        Dpp::Row {
            row_mask,
            bank_mask,
            ..
        } => {
            let rows: u8 = if program.wave64 { 0xF } else { 0x3 };
            (row_mask & rows) != rows || bank_mask != 0xF
        }
        Dpp::Lanes { .. } => false,
    };
    let get_val = |val: Value| state.faithful_halves_on_at(val, exec_m, meta.wqm, bi);
    let src0_ok_for = |need: HalfFaithful| -> bool {
        if fi {
            state.has_at(sv, need, bi)
                || exec_m.is_some_and(|em| {
                    state.enclosing_quad_uniform_on_at(sv, need, em, meta.wqm, bi)
                })
        } else {
            get_val(sv).contains(need)
        }
    };
    let old_needed_base = old_flows || (!fi && !bc);
    if super::half_live::is_plain_mov_no_mods(inst) {
        let mut out = HalfFaithful::NONE;
        for half in [HalfFaithful::LO, HalfFaithful::HI] {
            let old_ok = !old_needed_base
                || inst
                    .read(Reg::V(dst_reg))
                    .is_some_and(|ov| get_val(ov).contains(half));
            if src0_ok_for(half) && old_ok {
                out = out.union(half);
            }
        }
        return (!out.is_empty(), (out, false, false));
    }

    let need0 = meta.valu_src_need(inst, v, 0, HalfFaithful::FULL);
    let (wh, pres, sub_pres) = valu_write_shape(name, v);
    if !src0_ok_for(need0) {
        return (false, (wh, pres, sub_pres));
    }
    let is_fmac = matches!(
        name,
        "v_fmac_f32" | "v_mac_f32" | "v_fmac_f16" | "v_pk_fmac_f16"
    );
    if (old_needed_base || is_fmac)
        && !inst
            .read(Reg::V(dst_reg))
            .is_some_and(|ov| get_val(ov).contains(if pres { wh } else { HalfFaithful::FULL }))
    {
        return (false, (wh, pres, sub_pres));
    }
    let rest_ok = if name == "v_cndmask_b32" {
        let pred_ok = if let Some(pred) = v.src.get(2) {
            scalar_op_in_masks(meta, inst, pred, &state.masks, &get_val, true, true)
        } else {
            reg_pair_in_masks(
                inst,
                crate::ir::VCC,
                if program.wave64 { 2 } else { 1 },
                program.wave64,
                &state.masks,
            )
        };
        let (_, true_scopes) = cndmask_pred_branch_scopes(meta, inst, v, exec_m, state);
        let s1_ok = v.src.get(1).is_some_and(|op| {
            !is_mask_operand(inst, op, &meta.types)
                && cndmask_op_ok_on(meta, inst, op, HalfFaithful::FULL, &true_scopes, state, bi)
        });
        s1_ok && pred_ok
    } else {
        v.src[1..].iter().enumerate().all(|(idx, op)| {
            !is_mask_operand(inst, op, &meta.types)
                && valu_single_op_ok(
                    meta,
                    inst,
                    op,
                    meta.valu_src_need(inst, v, idx + 1, HalfFaithful::FULL),
                    &get_val,
                )
        })
    };
    (rest_ok, (wh, pres, sub_pres))
}

fn reads_mask_as_data_strict(inst: &Inst, types: &HashMap<Value, Ty>) -> bool {
    let mut ops: Vec<&Operand> = Vec::new();
    match &inst.fields {
        Fields::Sop { src, .. } => ops.extend(src.iter()),
        Fields::Valu(valu) => ops.extend(valu.src.iter()),
        _ => {}
    }
    ops.iter().any(|op| is_mask_operand(inst, op, types))
}

/// The helper-exact (`HalfFaithful::FULL`) data values for unit tests.
pub(super) fn helper_exact_data_values(
    program: &Program,
    wqm: &WqmState,
    entry_preheader: bool,
    defined: &HashSet<Value>,
) -> HashSet<Value> {
    FragmentExecClasses::new(program, wqm, entry_preheader).helper_exact_data_values(
        program,
        wqm,
        entry_preheader,
        defined,
    )
}

/// The offset of the first pixel-stage DPP (`fi = 1` or `fi = 0`) the
/// helper-lane rule refuses (RFC 0007 section 6.5, #345, #469, #505), given
/// precomputed `classes`, `faithful`, `half_live`, and `wqm`.
pub(super) fn fragment_dpp_helper_refusal_with(
    program: &Program,
    classes: &FragmentExecClasses,
    faithful: &HelperFaithful,
    half_live: &super::half_live::HalfLive,
    wqm: &WqmState,
    unlaunched_uniform: Option<&HashMap<Value, HelperUniform>>,
    unlaunched_masks: &UnlaunchedMaskState,
) -> Option<usize> {
    fragment_dpp_helper_refusal_with_exempt(
        program,
        classes,
        faithful,
        half_live,
        wqm,
        unlaunched_uniform,
        unlaunched_masks,
        |_, _| false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fragment_dpp_helper_refusal_with_exempt(
    program: &Program,
    classes: &FragmentExecClasses,
    faithful: &HelperFaithful,
    half_live: &super::half_live::HalfLive,
    wqm: &WqmState,
    unlaunched_uniform: Option<&HashMap<Value, HelperUniform>>,
    unlaunched_masks: &UnlaunchedMaskState,
    exempt: impl Fn(usize, usize) -> bool,
) -> Option<usize> {
    let exec_lo = Reg::S(crate::ir::EXEC);
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if exempt(bi, ii) {
                continue;
            }
            let Some(dpp) = dpp_of(inst) else {
                continue;
            };
            let offset = inst.machine.offset;
            let fi = matches!(dpp, Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. });
            let Fields::Valu(valu) = &inst.fields else {
                return Some(offset);
            };
            let need = if super::half_live::is_plain_mov_no_mods(inst) {
                let dst_v = inst
                    .writes
                    .iter()
                    .find(|(r, _)| matches!(r, Reg::V(_)))
                    .map(|&(_, w)| w);
                match dst_v.map(|v| half_live.needed(v)) {
                    Some(super::half_live::HalfMask::LO) => HalfFaithful::LO,
                    Some(super::half_live::HalfMask::HI) => HalfFaithful::HI,
                    _ => HalfFaithful::FULL,
                }
            } else {
                HalfFaithful::from_half_mask(super::half_live::valu_src_half_demand(
                    inst,
                    valu,
                    0,
                    super::half_live::HalfMask::FULL,
                    &HashMap::new(),
                    false,
                ))
            };
            let exec_m = faithful.exec_scope_at(program, wqm, bi, ii);
            if fi {
                let Some(Operand::Vector { reg, .. }) = valu.src.first() else {
                    return Some(offset);
                };
                let Some(src0_ir) = inst.read(Reg::V(*reg)) else {
                    return Some(offset);
                };
                if !is_quad_local_dpp(dpp) {
                    let allowed = classes.helper_uniform(src0_ir).is_some_and(|k| {
                        unlaunched_uniform.is_some_and(|uu| uu.get(&src0_ir) == Some(&k))
                    });
                    if !allowed {
                        return Some(offset);
                    }
                } else {
                    let ok = faithful.has_at(src0_ir, need, bi)
                        || exec_m.is_some_and(|em| {
                            faithful.enclosing_quad_uniform_on_at(src0_ir, need, em, wqm, bi)
                        });
                    if !ok {
                        return Some(offset);
                    }
                }
            } else {
                let ec = classes.exec_class_at(program, (bi, ii));
                if !is_quad_local_dpp(dpp) {
                    // Cross-quad `fi = 0` DPP is sound ONLY under `ExecClass::HelperOff`
                    // (EFEM keeps helper `EXEC` bits clear). Under `WqmWide` or
                    // `Unsafe`, `Ballot(EXEC)` may exclude never-covered helper lanes (#345).
                    if ec != ExecClass::HelperOff {
                        return Some(offset);
                    }
                } else if ec != ExecClass::HelperOff {
                    let exec_faithful =
                        inst.read(exec_lo).is_some_and(|v_lo| {
                            faithful.is_mask(v_lo)
                                && (!program.wave64
                                    || inst
                                        .read(Reg::S(crate::ir::EXEC + 1))
                                        .is_some_and(|v_hi| faithful.is_mask(v_hi)))
                        }) && unlaunched_masks.read_exec_unlaunched_zero(program, inst, (bi, ii));
                    let src0_ok = match valu.src.first() {
                        Some(Operand::Vector { reg, .. }) => {
                            inst.read(Reg::V(*reg)).is_some_and(|v| {
                                faithful.has_at(v, need, bi)
                                    || exec_m.is_some_and(|em| {
                                        faithful.is_faithful_on_at(v, need, em, wqm, bi)
                                    })
                            })
                        }
                        _ => false,
                    };
                    if !(exec_faithful && src0_ok) {
                        return Some(offset);
                    }
                }
            }
        }
    }
    None
}

/// Lowering mode for `v_readfirstlane_b32`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ReadfirstlaneMode {
    /// Non-fragment stages: standard subgroup ballot / lane 0 broadcast.
    Standard,
    /// Fragment `HelperOff` without WQM/DPP/quad/sample consumers: emits zero
    /// `GroupNonUniformQuad` ops (ballot `!HelperInvocation` if `!uses_exec`)
    /// and stays untrusted in `helper_lane`.
    HelperOffNoQuad,
    /// Fragment `HelperOff` in a shader with WQM/DPP/quad/sample consumers:
    /// ballots covered lanes and propagates the covered result across each
    /// quad via `OpGroupNonUniformQuadBroadcast`.
    HelperOffQuad,
    /// Fragment `WqmWide` or non-`HelperOff` sites: helper-only active quads are
    /// supported via `OpGroupNonUniformQuadBroadcast` in both gather and propagation.
    QuadSafeWqm,
}

/// Whether a fragment program has WQM, quad/DPP/permlane, or image-sampling
/// consumers that require covered-to-helper quad propagation on `v_readfirstlane_b32`.
pub(super) fn fragment_needs_quad_rf_prop(program: &Program, wqm: &WqmState) -> bool {
    wqm.uses_quad_wqm
        || program.blocks.iter().any(|b| {
            b.insts.iter().any(|inst| {
                dpp_of(inst).is_some()
                    || super::emit_stage::is_permlane(inst.name())
                    || ds_swizzle_quad_perm(inst).is_some()
                    || matches!(
                        parse_mimg(inst.name()),
                        Some(MimgOp::Sample(_) | MimgOp::GetLod | MimgOp::Gather4(_))
                    )
            })
        })
}

/// Classifies the `v_readfirstlane_b32` lowering mode for `stage` at `site`.
pub(super) fn fragment_readfirstlane_mode(
    stage: super::Stage,
    program: &Program,
    wqm: &WqmState,
    classes: Option<&FragmentExecClasses>,
    site: (usize, usize),
) -> ReadfirstlaneMode {
    if stage != super::Stage::Fragment {
        return ReadfirstlaneMode::Standard;
    }
    match classes {
        Some(cls) if cls.exec_class_at(program, site) == ExecClass::HelperOff => {
            if fragment_needs_quad_rf_prop(program, wqm) {
                ReadfirstlaneMode::HelperOffQuad
            } else {
                ReadfirstlaneMode::HelperOffNoQuad
            }
        }
        _ => ReadfirstlaneMode::QuadSafeWqm,
    }
}

/// Whether the program has any `v_readfirstlane_b32` instruction.
pub(super) fn program_has_fragment_readfirstlane(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| i.name() == "v_readfirstlane_b32"))
}

/// Whether any `v_readfirstlane_b32` in the fragment program emits quad propagation.
pub(super) fn program_has_fragment_readfirstlane_quad(
    program: &Program,
    wqm: &WqmState,
    classes: Option<&FragmentExecClasses>,
) -> bool {
    for (bi, block) in program.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if inst.name() == "v_readfirstlane_b32"
                && matches!(
                    fragment_readfirstlane_mode(
                        super::Stage::Fragment,
                        program,
                        wqm,
                        classes,
                        (bi, ii)
                    ),
                    ReadfirstlaneMode::HelperOffQuad | ReadfirstlaneMode::QuadSafeWqm
                )
            {
                return true;
            }
        }
    }
    false
}

/// The offset of the first pixel-stage DPP (`fi = 1` or `fi = 0`) the
/// helper-lane rule refuses (RFC 0007 section 6.5, #345, #469, #505), if any.
#[cfg(test)]
pub(super) fn fragment_dpp_helper_refusal(
    program: &Program,
    wqm: &WqmState,
    entry_preheader: bool,
    defined: &HashSet<Value>,
) -> Option<usize> {
    let classes = FragmentExecClasses::new(program, wqm, entry_preheader);
    let empty_u32 = HashMap::new();
    let empty_samplers = BTreeMap::new();
    let empty_static_sites = BTreeMap::new();
    let empty_sites = HashSet::new();
    let empty_vals = HashSet::new();
    let uses_exec = super::exec::program_uses_exec(program);
    let empty_fills = HashMap::new();
    let empty_pc_rel = super::pc_rel::PcRelPlan::default();
    let unlaunched_masks = unlaunched_mask_state(
        program,
        &empty_u32,
        entry_preheader,
        None,
        super::Stage::Fragment,
    );
    let faithful = classes.helper_faithful_with(
        program,
        wqm,
        entry_preheader,
        uses_exec,
        defined,
        &empty_u32,
        &empty_samplers,
        &empty_static_sites,
        &empty_sites,
        &empty_vals,
        &empty_fills,
        &empty_pc_rel,
        &[],
        &[],
        &unlaunched_masks,
    );
    let half_live = super::half_live::HalfLive::build(program, uses_exec, defined, &HashSet::new());
    fragment_dpp_helper_refusal_with(
        program,
        &classes,
        &faithful,
        &half_live,
        wqm,
        None,
        &unlaunched_masks,
    )
}
