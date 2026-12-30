use super::alu_spec::Ty;
use super::helper_lane::{ExecClass, FragmentExecClasses, HelperUniform};
use super::liveness::{is_exec_write_b32, is_exec_write_form, mask_high_values};
use super::queries::{
    ReadValues, SaveExecOp, cselect_const_form, pruned_greatest_fixpoint, saveexec_op, select_name,
    select_sources, writes_mask_pair_result, xor_mixed_form,
};
use super::uniformity::{canonical_scalar_map, readlane_tainted_values, uniform_mov_k};
use super::{is_exec_reg, is_vcc_reg};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Abstract state of unlaunched mask bits (either wave32 upper 32 bits `32..64`
/// or unlaunched lanes `t..wave_width` in a partial wave). `SCC = (mask != 0)`
/// matches the subgroup ballot only when every unlaunched bit is `Zero`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::spirv) enum UnlaunchedBits {
    Zero,
    AllOnes,
    Unknown,
}

/// The `(low, high)` dword bits of each 64-bit mask result that has a `NULL`
/// destination, by `(block_idx, inst_idx)`.
pub(in crate::spirv) type NullBits = HashMap<(usize, usize), (UnlaunchedBits, UnlaunchedBits)>;

/// Abstract state maps for unlaunched mask bits across a shader.
pub(in crate::spirv) struct UnlaunchedMaskState {
    pub(in crate::spirv) wave32_upper: HashMap<Value, UnlaunchedBits>,
    /// Tracked hardware `EXEC_HI` (`32..64`) state at each `(block_idx, inst_idx)`
    /// in wave32, immune to `ir.rs` leaving `Reg::S(EXEC + 1)` unwritten on
    /// `_b64` `saveexec`/`wrexec` instructions.
    pub(in crate::spirv) wave32_exec_hi_at: HashMap<(usize, usize), UnlaunchedBits>,
    pub(in crate::spirv) partial_active: Option<HashMap<Value, UnlaunchedBits>>,
    /// The upper dword of `NULL`-destination results in wave32.
    wave32_null_upper: NullBits,
    /// `NULL`-destination results in a partial wave.
    partial_null: NullBits,
    pub(in crate::spirv) set_inactive: SetInactiveAnalysis,
}

/// Abstract unlaunched-lane data state for a VGPR SSA `Value` in a partial wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::spirv) enum UnlaunchedUniformState {
    Top,
    Unwritten,
    Uniform(HelperUniform),
    Conflict,
}

/// Strictly scoped pure `set.inactive` uniform fill recognition and
/// `unlaunched_uniform` tracking across a shader.
#[derive(Default)]
pub(in crate::spirv) struct SetInactiveAnalysis {
    pub(in crate::spirv) pure_fill_exec_values: HashSet<Value>,
    /// Maps VGPR `Value` written inside a pure `set.inactive` fill to
    /// `(K, is_or_saveexec)`.
    pub(in crate::spirv) pure_fill_writes: HashMap<Value, (HelperUniform, bool)>,
    pub(in crate::spirv) unlaunched_states: HashMap<Value, UnlaunchedUniformState>,
    pub(in crate::spirv) unlaunched_uniform: HashMap<Value, HelperUniform>,
}

impl UnlaunchedMaskState {
    /// Whether any EXEC input, phi, or write *outside* strictly scoped pure
    /// `set.inactive` uniform fills (plus `extra_exempt`) may enable an unlaunched lane.
    pub(in crate::spirv) fn exec_may_enable_unlaunched_outside_fills_with(
        &self,
        program: &Program,
        extra_exempt: &HashSet<Value>,
    ) -> bool {
        let Some(partial) = &self.partial_active else {
            return false;
        };
        let unsafe_value = |value: &Value| partial.get(value) != Some(&UnlaunchedBits::Zero);
        program
            .inputs
            .iter()
            .filter(|(reg, _)| is_exec_reg(*reg))
            .any(|(_, value)| unsafe_value(value))
            || program.blocks.iter().any(|block| {
                block
                    .phis
                    .iter()
                    .any(|phi| is_exec_reg(phi.reg) && unsafe_value(&phi.value))
                    || block.insts.iter().any(|inst| {
                        inst.writes.iter().any(|(reg, value)| {
                            is_exec_reg(*reg)
                                && !self.set_inactive.pure_fill_exec_values.contains(value)
                                && !extra_exempt.contains(value)
                                && unsafe_value(value)
                        })
                    })
            })
    }

    /// Whether a mask value (and optional high dword in Wave64) has zero unlaunched bits.
    pub(in crate::spirv) fn pair_values_unlaunched_zero(
        &self,
        program: &Program,
        lo: Value,
        hi: Option<Value>,
    ) -> bool {
        self.partial_active.as_ref().is_none_or(|partial| {
            partial.get(&lo) == Some(&UnlaunchedBits::Zero)
                && (!program.wave64
                    || hi.is_some_and(|hv| partial.get(&hv) == Some(&UnlaunchedBits::Zero)))
        })
    }

    pub(in crate::spirv) fn unlaunched_state(&self, value: Value) -> UnlaunchedUniformState {
        if self.partial_active.is_none() {
            return UnlaunchedUniformState::Unwritten;
        }
        self.set_inactive
            .unlaunched_states
            .get(&value)
            .copied()
            .unwrap_or(UnlaunchedUniformState::Conflict)
    }

    pub(in crate::spirv) fn unlaunched_uniform(&self, value: Value) -> Option<HelperUniform> {
        self.set_inactive.unlaunched_uniform.get(&value).copied()
    }

    /// Whether the `EXEC` register read by `inst` at `site` has provably zero
    /// unlaunched bits (`32..64` in wave32 and `t..wave_width` in partial waves).
    pub(in crate::spirv) fn read_exec_unlaunched_zero(
        &self,
        program: &Program,
        inst: &Inst,
        site: (usize, usize),
    ) -> bool {
        let partial_ok = self.partial_active.as_ref().is_none_or(|partial| {
            let lo_ok = inst
                .read(Reg::S(crate::ir::EXEC))
                .is_some_and(|v| partial.get(&v) == Some(&UnlaunchedBits::Zero));
            let hi_ok = !program.wave64
                || inst
                    .read(Reg::S(crate::ir::EXEC + 1))
                    .is_some_and(|v| partial.get(&v) == Some(&UnlaunchedBits::Zero));
            lo_ok && hi_ok
        });
        let w32_hi_ok =
            program.wave64 || self.wave32_exec_hi_at.get(&site) == Some(&UnlaunchedBits::Zero);
        partial_ok && w32_hi_ok
    }

    /// Whether a 2-dword mask operand `(code, lo, hi)` at `site` has provably
    /// zero unlaunched bits (matching hardware `SCC` on 64-bit compares/ballots).
    pub(in crate::spirv) fn pair_is_unlaunched_zero(
        &self,
        program: &Program,
        site: (usize, usize),
        code: u8,
        lo: Value,
        hi: Option<Value>,
    ) -> bool {
        let partial_ok = self.partial_active.as_ref().is_none_or(|partial| {
            partial.get(&lo) == Some(&UnlaunchedBits::Zero)
                && (!program.wave64
                    || hi.is_some_and(|hv| partial.get(&hv) == Some(&UnlaunchedBits::Zero)))
        });
        let w32_hi_ok = program.wave64
            || if is_exec_reg(Reg::S(code)) {
                self.wave32_exec_hi_at.get(&site) == Some(&UnlaunchedBits::Zero)
            } else {
                hi.is_some_and(|hv| self.wave32_upper.get(&hv) == Some(&UnlaunchedBits::Zero))
            };
        partial_ok && w32_hi_ok
    }

    /// Whether the mask a wave32 instruction at `site` computes for a `NULL`
    /// destination has every bit of its upper dword set.
    pub(in crate::spirv) fn null_upper_all_ones(&self, site: (usize, usize)) -> bool {
        self.wave32_null_upper
            .get(&site)
            .is_some_and(|&(_, hi)| hi == UnlaunchedBits::AllOnes)
    }

    /// Whether a mask-writing SOP instruction at `site` writes a mask whose
    /// unlaunched bits are provably zero (matching `wave.rs::write_mask_scc`).
    pub(in crate::spirv) fn mask_write_unlaunched_zero(
        &self,
        program: &Program,
        inst: &Inst,
        site: (usize, usize),
    ) -> bool {
        let name = inst.name();
        let is_saveexec = is_exec_write_form(name);
        let is_b32_mask = is_exec_write_b32(name)
            || (!program.wave64 && (name.ends_with("_b32") || name == "s_ashr_i32"));
        if !is_b32_mask && inst.writes.iter().all(|&(reg, _)| reg == Reg::Scc) {
            let zero = |bits| bits == UnlaunchedBits::Zero;
            let upper = program.wave64
                || self
                    .wave32_null_upper
                    .get(&site)
                    .is_some_and(|&(_, hi)| zero(hi));
            let partial = self.partial_active.is_none()
                || self
                    .partial_null
                    .get(&site)
                    .is_some_and(|&(lo, hi)| zero(lo) && (!program.wave64 || zero(hi)));
            return upper && partial;
        }
        if !program.wave64 && !is_b32_mask {
            let result_hi = if is_saveexec {
                inst.writes
                    .iter()
                    .filter(|(reg, _)| is_exec_reg(*reg))
                    .map(|(_, val)| *val)
                    .last()
            } else {
                inst.writes
                    .iter()
                    .filter(|(reg, _)| *reg != Reg::Scc)
                    .map(|(_, val)| *val)
                    .last()
            };
            if result_hi
                .is_none_or(|val| self.wave32_upper.get(&val) != Some(&UnlaunchedBits::Zero))
            {
                return false;
            }
        }
        let needed = if program.wave64 && !is_b32_mask { 2 } else { 1 };
        if let Some(partial) = &self.partial_active {
            let checked: Vec<Value> = inst
                .writes
                .iter()
                .filter(|(reg, _)| *reg != Reg::Scc && (!is_saveexec || is_exec_reg(*reg)))
                .map(|(_, val)| *val)
                .take(needed)
                .collect();
            if checked.len() != needed
                || !checked
                    .iter()
                    .all(|val| partial.get(val) == Some(&UnlaunchedBits::Zero))
            {
                return false;
            }
        }
        if !program.wave64 && is_saveexec && !is_b32_mask {
            return self.wave32_exec_hi_at.get(&site) == Some(&UnlaunchedBits::Zero);
        }
        true
    }
}

#[derive(Clone, Copy)]
enum UnlaunchedPass {
    Wave32Upper,
    PartialActive {
        lo_unlaunched: bool,
        quad_aligned: bool,
    },
}

fn join_unlaunched(a: Option<UnlaunchedBits>, b: Option<UnlaunchedBits>) -> Option<UnlaunchedBits> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) if x == y => Some(x),
        _ => Some(UnlaunchedBits::Unknown),
    }
}

fn join_hi_valid(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(true), Some(true)) => Some(true),
        _ => Some(false),
    }
}

#[derive(Clone, PartialEq, Eq)]
struct VgprLaneLat<T: Copy + PartialEq> {
    default: Option<T>,
    lanes: BTreeMap<u32, Option<T>>,
}

impl<T: Copy + PartialEq> VgprLaneLat<T> {
    fn top() -> Self {
        Self {
            default: None,
            lanes: BTreeMap::new(),
        }
    }

    fn bottom(bot: T) -> Self {
        Self {
            default: Some(bot),
            lanes: BTreeMap::new(),
        }
    }

    fn get(&self, lane: u32) -> Option<T> {
        self.lanes.get(&lane).copied().unwrap_or(self.default)
    }

    fn set(&mut self, lane: u32, val: Option<T>) {
        if val == self.default {
            self.lanes.remove(&lane);
        } else {
            self.lanes.insert(lane, val);
        }
    }

    fn join(&self, other: &Self, join_fn: fn(Option<T>, Option<T>) -> Option<T>) -> Self {
        let default = join_fn(self.default, other.default);
        let mut lanes = BTreeMap::new();
        for &k in self.lanes.keys().chain(other.lanes.keys()) {
            let joined = join_fn(self.get(k), other.get(k));
            if joined != default {
                lanes.insert(k, joined);
            }
        }
        Self { default, lanes }
    }
}

fn resolve_const_lane(
    inst: &Inst,
    op: &Operand,
    const_u32: &HashMap<Value, u32>,
    wave64: bool,
) -> Option<u32> {
    let raw = super::inline_bits(op).or_else(|| match *op {
        Operand::Scalar { code, .. } if code == NULL => Some(0),
        Operand::Scalar { code, dwords: 1 }
            if !is_vcc_reg(Reg::S(code)) && !is_exec_reg(Reg::S(code)) && code != crate::ir::M0 =>
        {
            inst.read(Reg::S(code))
                .and_then(|v| const_u32.get(&v).copied())
        }
        _ => None,
    })?;
    let mask = if wave64 { 63 } else { 31 };
    Some(raw & mask)
}

fn not_unlaunched(a: UnlaunchedBits) -> UnlaunchedBits {
    match a {
        UnlaunchedBits::Zero => UnlaunchedBits::AllOnes,
        UnlaunchedBits::AllOnes => UnlaunchedBits::Zero,
        UnlaunchedBits::Unknown => UnlaunchedBits::Unknown,
    }
}

fn and_unlaunched(a: UnlaunchedBits, b: UnlaunchedBits) -> UnlaunchedBits {
    match (a, b) {
        (UnlaunchedBits::Zero, _) | (_, UnlaunchedBits::Zero) => UnlaunchedBits::Zero,
        (UnlaunchedBits::AllOnes, x) | (x, UnlaunchedBits::AllOnes) => x,
        _ => UnlaunchedBits::Unknown,
    }
}

fn or_unlaunched(a: UnlaunchedBits, b: UnlaunchedBits) -> UnlaunchedBits {
    match (a, b) {
        (UnlaunchedBits::Zero, x) | (x, UnlaunchedBits::Zero) => x,
        (UnlaunchedBits::AllOnes, _) | (_, UnlaunchedBits::AllOnes) => UnlaunchedBits::AllOnes,
        _ => UnlaunchedBits::Unknown,
    }
}

fn xor_unlaunched(a: UnlaunchedBits, b: UnlaunchedBits) -> UnlaunchedBits {
    match (a, b) {
        (UnlaunchedBits::Zero, x) | (x, UnlaunchedBits::Zero) => x,
        (UnlaunchedBits::AllOnes, UnlaunchedBits::AllOnes) => UnlaunchedBits::Zero,
        _ => UnlaunchedBits::Unknown,
    }
}

fn eval_saveexec_unlaunched(
    op: SaveExecOp,
    src: UnlaunchedBits,
    old: UnlaunchedBits,
) -> UnlaunchedBits {
    match op {
        SaveExecOp::And => and_unlaunched(src, old),
        SaveExecOp::Or => or_unlaunched(src, old),
        SaveExecOp::Xor => xor_unlaunched(src, old),
        SaveExecOp::AndN2 => and_unlaunched(src, not_unlaunched(old)),
        SaveExecOp::OrN2 => or_unlaunched(src, not_unlaunched(old)),
        SaveExecOp::Nand => not_unlaunched(and_unlaunched(src, old)),
        SaveExecOp::Nor => not_unlaunched(or_unlaunched(src, old)),
        SaveExecOp::Xnor => not_unlaunched(xor_unlaunched(src, old)),
        SaveExecOp::AndN1 => and_unlaunched(not_unlaunched(src), old),
        SaveExecOp::OrN1 => or_unlaunched(not_unlaunched(src), old),
    }
}

fn eval_mask_unlaunched(
    name: &str,
    a: Option<UnlaunchedBits>,
    b: Option<UnlaunchedBits>,
) -> Option<UnlaunchedBits> {
    match name {
        // `s_wqm` preserves unlaunched bits only when nibbles cannot straddle
        // the launched boundary (Wave32Upper at bit 32, Fragment quads, or
        // Compute/Mesh with `total_threads % 4 == 0`); non-quad-aligned partial
        // waves are handled explicitly by `wqm_unlaunched` in `run_unlaunched_pass`.
        "s_mov_b64" | "s_wqm_b64" => a,
        "s_not_b64" => a.map(not_unlaunched),
        "s_and_b64" => a.zip(b).map(|(x, y)| and_unlaunched(x, y)),
        "s_or_b64" => a.zip(b).map(|(x, y)| or_unlaunched(x, y)),
        "s_xor_b64" => a.zip(b).map(|(x, y)| xor_unlaunched(x, y)),
        "s_andn2_b64" => a.zip(b).map(|(x, y)| and_unlaunched(x, not_unlaunched(y))),
        "s_orn2_b64" => a.zip(b).map(|(x, y)| or_unlaunched(x, not_unlaunched(y))),
        "s_nand_b64" => a.zip(b).map(|(x, y)| not_unlaunched(and_unlaunched(x, y))),
        "s_nor_b64" => a.zip(b).map(|(x, y)| not_unlaunched(or_unlaunched(x, y))),
        "s_xnor_b64" => a.zip(b).map(|(x, y)| not_unlaunched(xor_unlaunched(x, y))),
        // A mask `s_cselect_b64` picks either source by SCC: its
        // unlaunched bits are known only when both sources agree.
        "s_cselect_b64" => Some(match (a, b) {
            (Some(x), Some(y)) if x == y => x,
            _ => UnlaunchedBits::Unknown,
        }),
        _ => Some(UnlaunchedBits::Unknown),
    }
}

fn is_const_zero_dword(
    const_u32: &HashMap<Value, u32>,
    inst: &Inst,
    op: &Operand,
    high: bool,
) -> bool {
    if high {
        if let Some((_, hi)) = super::wide::inline_int64(op) {
            return hi == 0;
        }
        return matches!(*op, Operand::Scalar { code, dwords: 2 }
            if inst.read(Reg::S(code + 1)).is_some_and(|v| const_u32.get(&v) == Some(&0)));
    }
    if let Some(bits) = super::inline_bits(op) {
        return bits == 0;
    }
    matches!(*op, Operand::Scalar { code, .. }
        if inst.read(Reg::S(code)).is_some_and(|v| const_u32.get(&v) == Some(&0)))
}

/// The instructions the unlaunched-bit passes model. `s_wqm_b64` is modelled by
/// both passes (the wave32 upper dword of a widened mask is the source's, since
/// bit 32 is quad-aligned), while `s_wqm_b32` is modelled by the partial-wave
/// pass alone (the only one tracking the low dword). When `!quad_aligned`,
/// nibble-OR can cross the launched boundary and enable unlaunched bits unless
/// the source dword is provably zero.
fn is_modeled_unlaunched_inst(inst: &Inst, pass: UnlaunchedPass, wave64: bool) -> bool {
    let name = select_name(inst.name());
    let writes_exec = inst.writes.iter().any(|&(r, _)| is_exec_reg(r));
    name == "s_wqm_b64"
        || (((!wave64 && name == "s_wqm_b32")
            || ((!wave64 || writes_exec)
                && matches!(
                    name,
                    "s_and_b32"
                        | "s_or_b32"
                        | "s_xor_b32"
                        | "s_andn2_b32"
                        | "s_orn2_b32"
                        | "s_nand_b32"
                        | "s_nor_b32"
                        | "s_xnor_b32"
                        | "s_not_b32"
                        | "s_cselect_b32"
                        | "s_bitset0_b32"
                ))
            || (wave64 && writes_exec && name == "s_bitset1_b32")
            || name == "v_readlane_b32")
            && matches!(pass, UnlaunchedPass::PartialActive { .. }))
        || name.starts_with("v_cmpx_")
        || is_vcc_compare_name(name)
        || super::wide::is_carry_op(name)
        || saveexec_op(name).is_some()
        || matches!(
            name,
            "s_mov_b32"
                | "s_mov_b64"
                | "s_not_b64"
                | "s_and_b64"
                | "s_or_b64"
                | "s_xor_b64"
                | "s_andn2_b64"
                | "s_orn2_b64"
                | "s_nand_b64"
                | "s_nor_b64"
                | "s_xnor_b64"
                | "s_andn1_wrexec_b32"
                | "s_andn1_wrexec_b64"
                | "s_andn2_wrexec_b32"
                | "s_andn2_wrexec_b64"
                | "s_cselect_b64"
        )
}

fn is_vcc_compare_name(name: &str) -> bool {
    name.starts_with("v_cmp") && !name.starts_with("v_cmpx")
}

fn run_unlaunched_pass(
    program: &Program,
    const_u32: &HashMap<Value, u32>,
    mask_high: &HashSet<Value>,
    entry_preheader: bool,
    pass: UnlaunchedPass,
    is_graphics: bool,
) -> (
    HashMap<Value, UnlaunchedBits>,
    HashMap<(usize, usize), UnlaunchedBits>,
    NullBits,
) {
    let mut null_at_site = NullBits::new();
    // Only the mask-pair forms of `s_xor_b64`/`s_cselect_b64` are modelled
    // below; their integer-pair forms keep the seeded Unknown state.
    let types = super::alu_spec::value_types(program, &HashSet::new(), is_graphics, mask_high);
    let mut state: HashMap<Value, UnlaunchedBits> = HashMap::new();
    for &(reg, value) in &program.inputs {
        let initial = if is_exec_reg(reg) {
            UnlaunchedBits::Zero
        } else {
            UnlaunchedBits::Unknown
        };
        state.insert(value, initial);
    }
    for (&value, &bits) in const_u32 {
        let known = match bits {
            0 => UnlaunchedBits::Zero,
            u32::MAX => UnlaunchedBits::AllOnes,
            _ => UnlaunchedBits::Unknown,
        };
        state.insert(value, known);
    }
    let track_vgpr_lanes = matches!(pass, UnlaunchedPass::PartialActive { .. });
    let has_writelane = track_vgpr_lanes
        && program
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.name() == "v_writelane_b32"));
    let track_hi_valid = program.wave64 && matches!(pass, UnlaunchedPass::PartialActive { .. });
    let hi_valid: HashSet<Value> = if track_hi_valid {
        let mut hi_seeds: HashSet<Value> = const_u32.keys().copied().collect();
        for &(reg, value) in &program.inputs {
            if reg == Reg::S(crate::ir::EXEC + 1) {
                hi_seeds.insert(value);
            }
        }
        let mut active_readlanes: HashSet<Value> = HashSet::new();
        if has_writelane {
            for block in &program.blocks {
                for inst in &block.insts {
                    if inst.name() != "v_readlane_b32"
                        || !super::emit_stage::valu_plain_no_mods(inst)
                    {
                        continue;
                    }
                    let sources = super::operands(inst);
                    if sources.len() >= 2
                        && resolve_const_lane(inst, &sources[1], const_u32, program.wave64)
                            .is_some()
                        && let Operand::Vector { reg, dwords: 1 } = sources[0]
                        && inst.read(Reg::V(reg)).is_some()
                    {
                        for &(dst_reg, dst_val) in &inst.writes {
                            if matches!(dst_reg, Reg::S(_)) && !is_exec_reg(dst_reg) {
                                active_readlanes.insert(dst_val);
                            }
                        }
                    }
                }
            }
        }
        loop {
            let seeds: HashSet<Value> = hi_seeds
                .iter()
                .chain(active_readlanes.iter())
                .copied()
                .collect();
            let valid =
                pruned_greatest_fixpoint(program, entry_preheader, &seeds, |inst, premise, out| {
                    let name = select_name(inst.name());
                    if name.starts_with("v_cmpx_") {
                        for &(reg, val) in &inst.writes {
                            if reg == Reg::S(crate::ir::EXEC + 1) {
                                out.push(val);
                            }
                        }
                        return;
                    }
                    if is_vcc_compare_name(name) || super::wide::is_carry_op(name) {
                        if let Some((_, val)) = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|(reg, _)| matches!(reg, Reg::S(_)))
                            .nth(1)
                        {
                            out.push(val);
                        }
                        return;
                    }
                    let Some(src) = select_sources(inst) else {
                        return;
                    };
                    match name {
                        "s_mov_b32" => {
                            if let [(Reg::S(dst), dst_val)] = inst.writes.as_slice() {
                                if *dst == crate::ir::EXEC + 1 {
                                    out.push(*dst_val);
                                } else if !is_exec_reg(Reg::S(*dst))
                                    && !is_vcc_reg(Reg::S(*dst))
                                    && let Some(Operand::Scalar { code, .. }) = src.first()
                                    && let Some(src_val) = inst.read(Reg::S(*code))
                                    && premise.contains(&src_val)
                                {
                                    out.push(*dst_val);
                                }
                            }
                        }
                        "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
                        | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_not_b32"
                        | "s_cselect_b32" | "s_bitset0_b32" => {
                            for &(reg, val) in &inst.writes {
                                if reg == Reg::S(crate::ir::EXEC + 1) {
                                    out.push(val);
                                }
                            }
                        }
                        "s_mov_b64" | "s_wqm_b64" | "s_not_b64" | "s_and_b64" | "s_or_b64"
                        | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64" | "s_nand_b64"
                        | "s_nor_b64" | "s_xnor_b64" | "s_cselect_b64" => {
                            if !matches!(
                                name,
                                "s_xor_b64"
                                    | "s_nand_b64"
                                    | "s_nor_b64"
                                    | "s_xnor_b64"
                                    | "s_cselect_b64"
                            ) || writes_mask_pair_result(inst, &types)
                                || cselect_const_form(inst, &types, const_u32)
                                || xor_mixed_form(inst, &types)
                            {
                                if let Some((_, val)) = inst
                                    .writes
                                    .iter()
                                    .copied()
                                    .filter(|(reg, _)| *reg != Reg::Scc)
                                    .nth(1)
                                {
                                    out.push(val);
                                }
                            }
                        }
                        name if matches!(saveexec_op(name), Some((_, false)))
                            || matches!(name, "s_andn1_wrexec_b64" | "s_andn2_wrexec_b64") =>
                        {
                            if let Some((_, val)) = inst
                                .writes
                                .iter()
                                .copied()
                                .filter(|(reg, _)| *reg != Reg::Scc && !is_exec_reg(*reg))
                                .nth(1)
                            {
                                out.push(val);
                            }
                            for &(reg, val) in &inst.writes {
                                if reg == Reg::S(crate::ir::EXEC + 1) {
                                    out.push(val);
                                }
                            }
                        }
                        _ => {}
                    }
                });
            if active_readlanes.is_empty() {
                break valid;
            }
            let mut vgpr_hi: HashMap<Value, VgprLaneLat<bool>> = HashMap::new();
            for block in &program.blocks {
                for phi in &block.phis {
                    if matches!(phi.reg, Reg::V(_)) {
                        vgpr_hi.insert(phi.value, VgprLaneLat::top());
                    }
                }
                for inst in &block.insts {
                    if inst.name() == "v_writelane_b32"
                        && let Some((_, dst_val)) =
                            inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
                    {
                        vgpr_hi.insert(*dst_val, VgprLaneLat::top());
                    }
                }
            }
            let vgpr_hi_of = |map: &HashMap<Value, VgprLaneLat<bool>>, val: Value| {
                map.get(&val)
                    .cloned()
                    .unwrap_or_else(|| VgprLaneLat::bottom(false))
            };
            let mut lane_changed = true;
            while lane_changed {
                lane_changed = false;
                for (block_idx, block) in program.blocks.iter().enumerate() {
                    let is_entry = entry_preheader && block_idx == 0;
                    for phi in &block.phis {
                        if !matches!(phi.reg, Reg::V(_)) {
                            continue;
                        }
                        let mut next = if is_entry || phi.args.is_empty() {
                            VgprLaneLat::bottom(false)
                        } else {
                            VgprLaneLat::top()
                        };
                        for &arg in &phi.args {
                            if arg != phi.value {
                                next = next.join(&vgpr_hi_of(&vgpr_hi, arg), join_hi_valid);
                            }
                        }
                        if vgpr_hi.get(&phi.value) != Some(&next) {
                            vgpr_hi.insert(phi.value, next);
                            lane_changed = true;
                        }
                    }
                    for inst in &block.insts {
                        if inst.name() != "v_writelane_b32" {
                            continue;
                        }
                        let Some(&(Reg::V(dst_vgpr), dst_val)) =
                            inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
                        else {
                            continue;
                        };
                        let sources = super::operands(inst);
                        let next = if super::emit_stage::valu_plain_no_mods(inst)
                            && sources.len() >= 2
                            && let Some(k) =
                                resolve_const_lane(inst, &sources[1], const_u32, program.wave64)
                        {
                            let mut lat = inst.read(Reg::V(dst_vgpr)).map_or_else(
                                || VgprLaneLat::bottom(false),
                                |old| vgpr_hi_of(&vgpr_hi, old),
                            );
                            let src_valid = if super::inline_bits(&sources[0]).is_some()
                                || matches!(sources[0], Operand::Scalar { code, .. } if code == NULL)
                            {
                                Some(true)
                            } else if let Operand::Scalar { code, .. } = sources[0] {
                                Some(inst.read(Reg::S(code)).is_some_and(|v| valid.contains(&v)))
                            } else {
                                Some(false)
                            };
                            lat.set(k, src_valid);
                            lat
                        } else {
                            VgprLaneLat::bottom(false)
                        };
                        if vgpr_hi.get(&dst_val) != Some(&next) {
                            vgpr_hi.insert(dst_val, next);
                            lane_changed = true;
                        }
                    }
                }
            }
            let mut pruned = false;
            for block in &program.blocks {
                for inst in &block.insts {
                    if inst.name() != "v_readlane_b32"
                        || !super::emit_stage::valu_plain_no_mods(inst)
                    {
                        continue;
                    }
                    let sources = super::operands(inst);
                    if sources.len() < 2 {
                        continue;
                    }
                    let Some(k) = resolve_const_lane(inst, &sources[1], const_u32, program.wave64)
                    else {
                        continue;
                    };
                    let Operand::Vector { reg, dwords: 1 } = sources[0] else {
                        continue;
                    };
                    let Some(src_val) = inst.read(Reg::V(reg)) else {
                        continue;
                    };
                    if vgpr_hi_of(&vgpr_hi, src_val).get(k) != Some(true) {
                        for &(_, dst_val) in &inst.writes {
                            pruned |= active_readlanes.remove(&dst_val);
                        }
                    }
                }
            }
            if !pruned {
                break valid;
            }
        }
    } else {
        HashSet::new()
    };

    for block in &program.blocks {
        for inst in &block.insts {
            if is_modeled_unlaunched_inst(inst, pass, program.wave64)
                && (!matches!(
                    select_name(inst.name()),
                    "s_xor_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_cselect_b64"
                ) || writes_mask_pair_result(inst, &types)
                    || cselect_const_form(inst, &types, const_u32)
                    || xor_mixed_form(inst, &types))
            {
                continue;
            }
            for &(_, value) in &inst.writes {
                state.entry(value).or_insert(UnlaunchedBits::Unknown);
            }
        }
    }

    let read_pair_dword = |state: &HashMap<Value, UnlaunchedBits>,
                           exec_hi_override: Option<UnlaunchedBits>,
                           inst: &Inst,
                           op: &Operand,
                           high: bool|
     -> Option<Option<UnlaunchedBits>> {
        if let UnlaunchedPass::PartialActive {
            lo_unlaunched: false,
            ..
        } = pass
            && !high
        {
            return Some(Some(UnlaunchedBits::Zero));
        }
        if high
            && let Some(hi) = exec_hi_override
            && matches!(
                *op,
                Operand::Scalar { code, dwords: 2 } if code == crate::ir::EXEC
            )
        {
            return Some(Some(hi));
        }
        // A flag's bits are those of 0 or 1, not those of its mask.
        if super::super::mask_flag(op) {
            return Some(Some(UnlaunchedBits::Unknown));
        }
        // An inline integer constant's dword: all-zero bits are provably
        // zero at every unlaunched position, all-ones likewise; a mixed
        // constant is unknown there.
        if let Some((lo, hi)) = super::wide::inline_int64(op) {
            let bits = if high { hi } else { lo };
            return Some(Some(match bits {
                0 => UnlaunchedBits::Zero,
                u32::MAX => UnlaunchedBits::AllOnes,
                _ => UnlaunchedBits::Unknown,
            }));
        }
        let reg = match *op {
            Operand::Scalar { code, dwords: 2 } => {
                if !high {
                    inst.read(Reg::S(code))
                } else if code == crate::ir::EXEC {
                    inst.read(Reg::S(crate::ir::EXEC + 1))
                        .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                } else {
                    inst.read(Reg::S(code + 1))
                }
            }
            Operand::Scalar { code, dwords: 1 } if !high => inst.read(Reg::S(code)),
            _ => None,
        };
        reg.map(|val| {
            if high && track_hi_valid && !hi_valid.contains(&val) {
                Some(UnlaunchedBits::Unknown)
            } else {
                state.get(&val).copied()
            }
        })
    };
    let read_dword_unlaunched = |state: &HashMap<Value, UnlaunchedBits>,
                                 exec_hi_override: Option<UnlaunchedBits>,
                                 inst: &Inst,
                                 op: &Operand|
     -> Option<UnlaunchedBits> {
        if let UnlaunchedPass::PartialActive {
            lo_unlaunched: false,
            ..
        } = pass
        {
            return Some(UnlaunchedBits::Zero);
        }
        if let Some(bits) = super::inline_bits(op) {
            return Some(match bits {
                0 => UnlaunchedBits::Zero,
                u32::MAX => UnlaunchedBits::AllOnes,
                _ => UnlaunchedBits::Unknown,
            });
        }
        if matches!(*op, Operand::Scalar { code, .. } if code == NULL) {
            return Some(UnlaunchedBits::Zero);
        }
        if let Some(hi) = exec_hi_override
            && matches!(*op, Operand::Scalar { code, .. } if code == crate::ir::EXEC + 1)
        {
            return Some(hi);
        }
        let reg = match *op {
            Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
            _ => return Some(UnlaunchedBits::Unknown),
        };
        reg.map_or(Some(UnlaunchedBits::Unknown), |val| {
            state.get(&val).copied()
        })
    };
    // Reads the tracked `UnlaunchedBits` of a scalar source spilled into a VGPR
    // lane via `v_writelane_b32` without short-circuiting `lo_unlaunched == false`,
    // so Wave64 high-half values keep their actual unlaunched state across spill/reload.
    let read_spill_dword_unlaunched = |state: &HashMap<Value, UnlaunchedBits>,
                                       inst: &Inst,
                                       op: &Operand|
     -> Option<UnlaunchedBits> {
        if let Some(bits) = super::inline_bits(op) {
            return Some(match bits {
                0 => UnlaunchedBits::Zero,
                u32::MAX => UnlaunchedBits::AllOnes,
                _ => UnlaunchedBits::Unknown,
            });
        }
        match *op {
            Operand::Scalar { code, .. } if code == NULL => Some(UnlaunchedBits::Zero),
            Operand::Scalar { code, .. } if !program.wave64 && code == crate::ir::EXEC + 1 => {
                Some(UnlaunchedBits::Unknown)
            }
            Operand::Scalar { code, .. } => inst
                .read(Reg::S(code))
                .map_or(Some(UnlaunchedBits::Unknown), |val| {
                    state.get(&val).copied()
                }),
            _ => Some(UnlaunchedBits::Unknown),
        }
    };
    let read_w64_half_unlaunched = |state: &HashMap<Value, UnlaunchedBits>,
                                    inst: &Inst,
                                    op: &Operand,
                                    target_is_hi: bool|
     -> UnlaunchedBits {
        if let Some(bits) = super::inline_bits(op) {
            return match bits {
                0 => UnlaunchedBits::Zero,
                u32::MAX => UnlaunchedBits::AllOnes,
                _ => UnlaunchedBits::Unknown,
            };
        }
        let Operand::Scalar { code, .. } = *op else {
            return UnlaunchedBits::Unknown;
        };
        if code == crate::gfx10::NULL {
            return UnlaunchedBits::Zero;
        }
        let Some(val) = inst.read(Reg::S(code)) else {
            return UnlaunchedBits::Unknown;
        };
        if let Some(&bits) = const_u32.get(&val) {
            return match bits {
                0 => UnlaunchedBits::Zero,
                u32::MAX => UnlaunchedBits::AllOnes,
                _ => UnlaunchedBits::Unknown,
            };
        }
        if types.get(&val) == Some(&Ty::Bool) || is_exec_reg(Reg::S(code)) {
            let src_is_hi = code == crate::ir::EXEC + 1
                || code == crate::ir::VCC + 1
                || mask_high.contains(&val);
            if src_is_hi == target_is_hi {
                state.get(&val).copied().unwrap_or(UnlaunchedBits::Unknown)
            } else {
                UnlaunchedBits::Unknown
            }
        } else {
            UnlaunchedBits::Unknown
        }
    };
    let set_state = |state: &mut HashMap<Value, UnlaunchedBits>,
                     val: Value,
                     next: Option<UnlaunchedBits>,
                     changed: &mut bool| {
        if let Some(next) = next
            && state.get(&val).copied() != Some(next)
        {
            state.insert(val, next);
            *changed = true;
        }
    };

    let track_exec_hi = !program.wave64;
    let mut exec_hi_out: Vec<Option<UnlaunchedBits>> = vec![None; program.blocks.len()];
    let mut exec_hi_at_site: HashMap<(usize, usize), UnlaunchedBits> = HashMap::new();

    let mut changed = true;
    while changed {
        changed = false;
        for (block_idx, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                let mut next: Option<UnlaunchedBits> = None;
                if entry_preheader && block_idx == 0 {
                    let entry_state = program
                        .inputs
                        .iter()
                        .find(|(reg, _)| *reg == phi.reg)
                        .and_then(|&(_, val)| state.get(&val).copied())
                        .or(Some(UnlaunchedBits::Unknown));
                    next = join_unlaunched(next, entry_state);
                }
                for &arg in &phi.args {
                    next = join_unlaunched(next, state.get(&arg).copied());
                }
                set_state(&mut state, phi.value, next, &mut changed);
            }
            let mut cur_exec_hi_opt = if track_exec_hi {
                let mut joined = if block_idx == 0 {
                    Some(UnlaunchedBits::Zero)
                } else {
                    None
                };
                for &pred in &block.preds {
                    joined = join_unlaunched(joined, exec_hi_out[pred]);
                }
                joined
            } else {
                None
            };
            for (inst_idx, inst) in block.insts.iter().enumerate() {
                let before_hi = cur_exec_hi_opt.unwrap_or(UnlaunchedBits::Unknown);
                if track_exec_hi
                    && matches!(pass, UnlaunchedPass::Wave32Upper)
                    && cur_exec_hi_opt.is_some()
                    && exec_hi_at_site.get(&(block_idx, inst_idx)).copied() != Some(before_hi)
                {
                    exec_hi_at_site.insert((block_idx, inst_idx), before_hi);
                    changed = true;
                }
                let exec_hi_override = track_exec_hi.then_some(before_hi);
                let name = select_name(inst.name());
                if name.starts_with("v_cmpx_") {
                    let incoming_lo = inst
                        .read(Reg::S(crate::ir::EXEC))
                        .and_then(|v| state.get(&v).copied())
                        .or(Some(UnlaunchedBits::Unknown));
                    let incoming_hi = exec_hi_override.or_else(|| {
                        inst.read(Reg::S(crate::ir::EXEC + 1))
                            .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                            .and_then(|v| state.get(&v).copied())
                            .or(Some(UnlaunchedBits::Unknown))
                    });
                    for &(reg, val) in &inst.writes {
                        match (pass, reg) {
                            (UnlaunchedPass::Wave32Upper, r) if is_exec_reg(r) => {
                                set_state(&mut state, val, incoming_hi, &mut changed);
                            }
                            (UnlaunchedPass::PartialActive { lo_unlaunched, .. }, Reg::S(c))
                                if c == crate::ir::EXEC =>
                            {
                                let next = if lo_unlaunched {
                                    incoming_lo
                                } else {
                                    Some(UnlaunchedBits::Zero)
                                };
                                set_state(&mut state, val, next, &mut changed);
                            }
                            (UnlaunchedPass::PartialActive { .. }, Reg::S(c))
                                if c == crate::ir::EXEC + 1 =>
                            {
                                set_state(&mut state, val, incoming_hi, &mut changed);
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                if is_vcc_compare_name(name) || super::wide::is_carry_op(name) {
                    let exec_lo = inst
                        .read(Reg::S(crate::ir::EXEC))
                        .and_then(|v| state.get(&v).copied())
                        .or(Some(UnlaunchedBits::Unknown));
                    let exec_hi = exec_hi_override.or_else(|| {
                        inst.read(Reg::S(crate::ir::EXEC + 1))
                            .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                            .and_then(|v| state.get(&v).copied())
                            .or(Some(UnlaunchedBits::Unknown))
                    });
                    let mask_writes: Vec<(Reg, Value)> = inst
                        .writes
                        .iter()
                        .copied()
                        .filter(|(reg, _)| matches!(reg, Reg::S(_)))
                        .collect();
                    match pass {
                        UnlaunchedPass::Wave32Upper => {
                            for &(_, val) in &mask_writes {
                                set_state(
                                    &mut state,
                                    val,
                                    Some(UnlaunchedBits::Unknown),
                                    &mut changed,
                                );
                            }
                        }
                        UnlaunchedPass::PartialActive { lo_unlaunched, .. } => {
                            // Per RDNA2 ISA, `v_cmp_*` and `v_*_co*` compute
                            // `EXEC & op` and zero inactive/unlaunched lanes.
                            for (idx, &(_, val)) in mask_writes.iter().enumerate() {
                                let next = if idx == 0 && !lo_unlaunched {
                                    Some(UnlaunchedBits::Zero)
                                } else {
                                    let exec_bits = if idx == 0 { exec_lo } else { exec_hi };
                                    exec_bits.map(|x| and_unlaunched(x, UnlaunchedBits::Unknown))
                                };
                                set_state(&mut state, val, next, &mut changed);
                            }
                        }
                    }
                    continue;
                }
                let writes_exec_hi = inst
                    .writes
                    .iter()
                    .any(|(reg, _)| *reg == Reg::S(crate::ir::EXEC + 1));
                let Some(src) = select_sources(inst) else {
                    if track_exec_hi && writes_exec_hi {
                        cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                    }
                    continue;
                };
                if matches!(
                    name,
                    "s_xor_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_cselect_b64"
                ) && !writes_mask_pair_result(inst, &types)
                    && !cselect_const_form(inst, &types, const_u32)
                    && !xor_mixed_form(inst, &types)
                {
                    if track_exec_hi && writes_exec_hi {
                        cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                    }
                    continue;
                }
                match name {
                    "s_mov_b32" => {
                        if track_exec_hi && writes_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                        }
                        if const_u32
                            .get(&inst.writes.first().map(|w| w.1).unwrap_or(Value(u32::MAX)))
                            .is_some()
                        {
                            continue;
                        }
                        if let [(Reg::S(dst), dst_val)] = inst.writes.as_slice() {
                            if is_exec_reg(Reg::S(*dst)) || is_vcc_reg(Reg::S(*dst)) {
                                let next = match pass {
                                    UnlaunchedPass::PartialActive { lo_unlaunched, .. }
                                        if program.wave64 && is_exec_reg(Reg::S(*dst)) =>
                                    {
                                        let target_is_hi = *dst == crate::ir::EXEC + 1;
                                        if !target_is_hi && !lo_unlaunched {
                                            Some(UnlaunchedBits::Zero)
                                        } else {
                                            Some(src.first().map_or(UnlaunchedBits::Unknown, |s| {
                                                read_w64_half_unlaunched(
                                                    &state,
                                                    inst,
                                                    s,
                                                    target_is_hi,
                                                )
                                            }))
                                        }
                                    }
                                    UnlaunchedPass::PartialActive { .. }
                                        if !program.wave64
                                            && (*dst == crate::ir::EXEC
                                                || *dst == crate::ir::VCC) =>
                                    {
                                        src.first().map_or(Some(UnlaunchedBits::Unknown), |s| {
                                            read_dword_unlaunched(&state, exec_hi_override, inst, s)
                                        })
                                    }
                                    _ => Some(UnlaunchedBits::Unknown),
                                };
                                set_state(&mut state, *dst_val, next, &mut changed);
                            } else if let Some(Operand::Scalar { code, .. }) = src.first()
                                && let Some(src_val) = inst.read(Reg::S(*code))
                            {
                                let next = if let Some(hi) = exec_hi_override
                                    && *code == crate::ir::EXEC + 1
                                {
                                    Some(hi)
                                } else if matches!(pass, UnlaunchedPass::Wave32Upper)
                                    && (*code == crate::ir::EXEC || *code == crate::ir::VCC)
                                {
                                    Some(UnlaunchedBits::Unknown)
                                } else {
                                    state.get(&src_val).copied()
                                };
                                set_state(&mut state, *dst_val, next, &mut changed);
                            } else if !program.wave64
                                && matches!(pass, UnlaunchedPass::PartialActive { .. })
                                && let Some(s) = src.first()
                            {
                                let next = read_dword_unlaunched(&state, exec_hi_override, inst, s);
                                set_state(&mut state, *dst_val, next, &mut changed);
                            } else {
                                set_state(
                                    &mut state,
                                    *dst_val,
                                    Some(UnlaunchedBits::Unknown),
                                    &mut changed,
                                );
                            }
                        }
                    }
                    "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
                    | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_not_b32" | "s_cselect_b32" => {
                        let writes_exec = inst.writes.iter().any(|&(r, _)| is_exec_reg(r));
                        if (!program.wave64 || writes_exec)
                            && let UnlaunchedPass::PartialActive { lo_unlaunched, .. } = pass
                        {
                            let target_is_hi = inst
                                .writes
                                .iter()
                                .any(|&(r, _)| r == Reg::S(crate::ir::EXEC + 1));
                            let next = if !target_is_hi && !lo_unlaunched {
                                Some(UnlaunchedBits::Zero)
                            } else {
                                let (a, b) = if program.wave64 {
                                    (
                                        src.first().map(|s| {
                                            read_w64_half_unlaunched(&state, inst, s, target_is_hi)
                                        }),
                                        src.get(1).map(|s| {
                                            read_w64_half_unlaunched(&state, inst, s, target_is_hi)
                                        }),
                                    )
                                } else {
                                    (
                                        src.first().and_then(|s| {
                                            read_dword_unlaunched(&state, exec_hi_override, inst, s)
                                        }),
                                        src.get(1).and_then(|s| {
                                            read_dword_unlaunched(&state, exec_hi_override, inst, s)
                                        }),
                                    )
                                };
                                match name {
                                    "s_not_b32" => a.map(not_unlaunched),
                                    "s_and_b32" => a.zip(b).map(|(x, y)| and_unlaunched(x, y)),
                                    "s_or_b32" => a.zip(b).map(|(x, y)| or_unlaunched(x, y)),
                                    "s_xor_b32" => a.zip(b).map(|(x, y)| xor_unlaunched(x, y)),
                                    "s_andn2_b32" => {
                                        a.zip(b).map(|(x, y)| and_unlaunched(x, not_unlaunched(y)))
                                    }
                                    "s_orn2_b32" => {
                                        a.zip(b).map(|(x, y)| or_unlaunched(x, not_unlaunched(y)))
                                    }
                                    "s_nand_b32" => {
                                        a.zip(b).map(|(x, y)| not_unlaunched(and_unlaunched(x, y)))
                                    }
                                    "s_nor_b32" => {
                                        a.zip(b).map(|(x, y)| not_unlaunched(or_unlaunched(x, y)))
                                    }
                                    "s_xnor_b32" => {
                                        a.zip(b).map(|(x, y)| not_unlaunched(xor_unlaunched(x, y)))
                                    }
                                    _ => a.zip(b).map(|(x, y)| {
                                        if x == y { x } else { UnlaunchedBits::Unknown }
                                    }),
                                }
                            };
                            for &(reg, val) in &inst.writes {
                                if reg != Reg::Scc {
                                    set_state(&mut state, val, next, &mut changed);
                                }
                            }
                        }
                        if track_exec_hi && writes_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                        }
                    }
                    "s_bitset0_b32" | "s_bitset1_b32" => {
                        let writes_exec = inst.writes.iter().any(|&(r, _)| is_exec_reg(r));
                        if (!program.wave64 || writes_exec)
                            && let UnlaunchedPass::PartialActive { lo_unlaunched, .. } = pass
                        {
                            let target_is_hi = inst
                                .writes
                                .iter()
                                .any(|&(r, _)| r == Reg::S(crate::ir::EXEC + 1));
                            let next = if !target_is_hi && !lo_unlaunched {
                                Some(UnlaunchedBits::Zero)
                            } else if name == "s_bitset0_b32"
                                && let Fields::Sop {
                                    dst: Some(dst_op), ..
                                } = &inst.fields
                            {
                                let old = if program.wave64 {
                                    read_w64_half_unlaunched(&state, inst, dst_op, target_is_hi)
                                } else {
                                    read_dword_unlaunched(&state, exec_hi_override, inst, dst_op)
                                        .unwrap_or(UnlaunchedBits::Unknown)
                                };
                                Some(match old {
                                    UnlaunchedBits::Zero => UnlaunchedBits::Zero,
                                    UnlaunchedBits::AllOnes | UnlaunchedBits::Unknown => {
                                        UnlaunchedBits::Unknown
                                    }
                                })
                            } else {
                                Some(UnlaunchedBits::Unknown)
                            };
                            for &(reg, val) in &inst.writes {
                                if reg != Reg::Scc {
                                    set_state(&mut state, val, next, &mut changed);
                                }
                            }
                        }
                        if track_exec_hi && writes_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                        }
                    }
                    "s_mov_b64" | "s_wqm_b64" | "s_not_b64" | "s_and_b64" | "s_or_b64"
                    | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64" | "s_nand_b64" | "s_nor_b64"
                    | "s_xnor_b64" | "s_cselect_b64" => {
                        let a_hi = src.first().and_then(|s| {
                            read_pair_dword(&state, exec_hi_override, inst, s, true).flatten()
                        });
                        let b_hi = src.get(1).and_then(|s| {
                            read_pair_dword(&state, exec_hi_override, inst, s, true).flatten()
                        });
                        let wqm_quad_aligned = match pass {
                            UnlaunchedPass::Wave32Upper => true,
                            UnlaunchedPass::PartialActive { quad_aligned, .. } => quad_aligned,
                        };
                        let res_hi = if name == "s_wqm_b64" && !wqm_quad_aligned {
                            if src
                                .first()
                                .is_some_and(|s| is_const_zero_dword(const_u32, inst, s, true))
                            {
                                Some(UnlaunchedBits::Zero)
                            } else {
                                Some(UnlaunchedBits::Unknown)
                            }
                        } else {
                            eval_mask_unlaunched(name, a_hi, b_hi)
                        };
                        let res_lo = match pass {
                            UnlaunchedPass::Wave32Upper => Some(UnlaunchedBits::Unknown),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: false,
                                ..
                            } => Some(UnlaunchedBits::Zero),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: true,
                                quad_aligned,
                            } => {
                                if name == "s_wqm_b64" && !quad_aligned {
                                    if src.first().is_some_and(|s| {
                                        is_const_zero_dword(const_u32, inst, s, false)
                                    }) {
                                        Some(UnlaunchedBits::Zero)
                                    } else {
                                        Some(UnlaunchedBits::Unknown)
                                    }
                                } else {
                                    let a_lo = src.first().and_then(|s| {
                                        read_pair_dword(&state, exec_hi_override, inst, s, false)
                                            .flatten()
                                    });
                                    let b_lo = src.get(1).and_then(|s| {
                                        read_pair_dword(&state, exec_hi_override, inst, s, false)
                                            .flatten()
                                    });
                                    eval_mask_unlaunched(name, a_lo, b_lo)
                                }
                            }
                        };
                        let non_scc: Vec<(Reg, Value)> = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|(reg, _)| *reg != Reg::Scc)
                            .collect();
                        // A `NULL` destination leaves no value to carry the
                        // bits, and `SCC` still needs them.
                        if non_scc.is_empty() {
                            let unknown = UnlaunchedBits::Unknown;
                            let bits = (res_lo.unwrap_or(unknown), res_hi.unwrap_or(unknown));
                            null_at_site.insert((block_idx, inst_idx), bits);
                        }
                        match pass {
                            UnlaunchedPass::Wave32Upper => {
                                if let Some((last_reg, last_val)) = non_scc.last().copied() {
                                    if is_exec_reg(last_reg) {
                                        for (_, val) in non_scc {
                                            set_state(&mut state, val, res_hi, &mut changed);
                                        }
                                    } else {
                                        set_state(&mut state, last_val, res_hi, &mut changed);
                                        for (_, val) in non_scc[..non_scc.len().saturating_sub(1)]
                                            .iter()
                                            .copied()
                                        {
                                            set_state(
                                                &mut state,
                                                val,
                                                Some(UnlaunchedBits::Unknown),
                                                &mut changed,
                                            );
                                        }
                                    }
                                }
                            }
                            UnlaunchedPass::PartialActive { .. } => {
                                if non_scc.len() == 2 {
                                    set_state(&mut state, non_scc[0].1, res_lo, &mut changed);
                                    set_state(&mut state, non_scc[1].1, res_hi, &mut changed);
                                } else if non_scc.len() == 1 {
                                    set_state(&mut state, non_scc[0].1, res_lo, &mut changed);
                                } else {
                                    for (_, val) in non_scc {
                                        set_state(
                                            &mut state,
                                            val,
                                            Some(UnlaunchedBits::Unknown),
                                            &mut changed,
                                        );
                                    }
                                }
                            }
                        }
                        if track_exec_hi && inst.writes.iter().any(|(reg, _)| is_exec_reg(*reg)) {
                            cur_exec_hi_opt =
                                cur_exec_hi_opt.map(|_| res_hi.unwrap_or(UnlaunchedBits::Unknown));
                        }
                    }
                    "s_wqm_b32" => {
                        // The wave32 form: preserves unlaunched bits iff the
                        // launched wave boundary is quad-aligned; otherwise
                        // only a provably all-zero source stays `Zero`.
                        if !program.wave64
                            && let UnlaunchedPass::PartialActive {
                                lo_unlaunched,
                                quad_aligned,
                            } = pass
                        {
                            let next = if !lo_unlaunched {
                                Some(UnlaunchedBits::Zero)
                            } else if quad_aligned {
                                src.first().and_then(|s| {
                                    read_dword_unlaunched(&state, exec_hi_override, inst, s)
                                })
                            } else if src
                                .first()
                                .is_some_and(|s| is_const_zero_dword(const_u32, inst, s, false))
                            {
                                Some(UnlaunchedBits::Zero)
                            } else {
                                Some(UnlaunchedBits::Unknown)
                            };
                            for &(reg, val) in &inst.writes {
                                if reg != Reg::Scc {
                                    set_state(&mut state, val, next, &mut changed);
                                }
                            }
                        }
                    }
                    "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" | "s_andn2_wrexec_b32"
                    | "s_andn2_wrexec_b64" => {
                        // `result = kept & ~dropped`: andn1 keeps EXEC and
                        // drops the source, andn2 keeps the source and
                        // drops EXEC. The result goes to the destination
                        // and to EXEC alike; the b32 forms leave the high
                        // dword alone.
                        let is_b32 = name.ends_with("b32");
                        let old_exec_lo = inst
                            .read(Reg::S(crate::ir::EXEC))
                            .and_then(|v| state.get(&v).copied());
                        let old_exec_hi = exec_hi_override.or_else(|| {
                            inst.read(Reg::S(crate::ir::EXEC + 1))
                                .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                                .and_then(|v| state.get(&v).copied())
                        });
                        let src_lo = src.first().and_then(|s| {
                            if is_b32 {
                                read_dword_unlaunched(&state, exec_hi_override, inst, s)
                            } else {
                                read_pair_dword(&state, exec_hi_override, inst, s, false).flatten()
                            }
                        });
                        let src_hi = if is_b32 {
                            None
                        } else {
                            src.first().and_then(|s| {
                                read_pair_dword(&state, exec_hi_override, inst, s, true).flatten()
                            })
                        };
                        let combine = |kept: Option<UnlaunchedBits>,
                                       dropped: Option<UnlaunchedBits>|
                         -> Option<UnlaunchedBits> {
                            kept.zip(dropped)
                                .map(|(k, d)| and_unlaunched(k, not_unlaunched(d)))
                        };
                        let (result_lo, result_hi) = if name.starts_with("s_andn1_") {
                            (
                                combine(old_exec_lo, src_lo),
                                if is_b32 {
                                    old_exec_hi
                                } else {
                                    combine(old_exec_hi, src_hi)
                                },
                            )
                        } else {
                            (
                                combine(src_lo, old_exec_lo),
                                if is_b32 {
                                    old_exec_hi
                                } else {
                                    combine(src_hi, old_exec_hi)
                                },
                            )
                        };
                        let result_lo = match pass {
                            UnlaunchedPass::Wave32Upper => Some(UnlaunchedBits::Unknown),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: false,
                                ..
                            } => Some(UnlaunchedBits::Zero),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: true,
                                ..
                            } => result_lo,
                        };
                        let dest: Vec<Value> = inst
                            .writes
                            .iter()
                            .filter(|(reg, _)| *reg != Reg::Scc && !is_exec_reg(*reg))
                            .map(|&(_, val)| val)
                            .collect();
                        match pass {
                            UnlaunchedPass::Wave32Upper => {
                                for (i, &val) in dest.iter().enumerate() {
                                    let next = if i + 1 == dest.len() {
                                        result_hi
                                    } else {
                                        Some(UnlaunchedBits::Unknown)
                                    };
                                    set_state(&mut state, val, next, &mut changed);
                                }
                                for &(reg, val) in &inst.writes {
                                    if is_exec_reg(reg) {
                                        set_state(&mut state, val, result_hi, &mut changed);
                                    }
                                }
                            }
                            UnlaunchedPass::PartialActive { .. } => {
                                for (i, &val) in dest.iter().enumerate() {
                                    let next = if i == 0 { result_lo } else { result_hi };
                                    set_state(&mut state, val, next, &mut changed);
                                }
                                for &(reg, val) in &inst.writes {
                                    match reg {
                                        Reg::S(c) if c == crate::ir::EXEC => {
                                            set_state(&mut state, val, result_lo, &mut changed);
                                        }
                                        Reg::S(c) if c == crate::ir::EXEC + 1 => {
                                            set_state(&mut state, val, result_hi, &mut changed);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        if track_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt
                                .map(|_| result_hi.unwrap_or(UnlaunchedBits::Unknown));
                        }
                    }
                    name if saveexec_op(name).is_some() => {
                        let (op, is_b32) = saveexec_op(name).expect("checked");
                        let old_exec_lo = inst
                            .read(Reg::S(crate::ir::EXEC))
                            .and_then(|v| state.get(&v).copied());
                        let old_exec_hi = exec_hi_override.or_else(|| {
                            inst.read(Reg::S(crate::ir::EXEC + 1))
                                .or_else(|| inst.read(Reg::S(crate::ir::EXEC)))
                                .and_then(|v| state.get(&v).copied())
                        });
                        let next_exec_lo = match pass {
                            UnlaunchedPass::Wave32Upper => Some(UnlaunchedBits::Unknown),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: false,
                                ..
                            } => Some(UnlaunchedBits::Zero),
                            UnlaunchedPass::PartialActive {
                                lo_unlaunched: true,
                                ..
                            } => src
                                .first()
                                .and_then(|s| {
                                    if is_b32 {
                                        read_dword_unlaunched(&state, exec_hi_override, inst, s)
                                    } else {
                                        read_pair_dword(&state, exec_hi_override, inst, s, false)
                                            .flatten()
                                    }
                                })
                                .zip(old_exec_lo)
                                .map(|(s, old)| eval_saveexec_unlaunched(op, s, old)),
                        };
                        let next_exec_hi = if is_b32 {
                            old_exec_hi
                        } else if let Some(s) = src.first() {
                            read_pair_dword(&state, exec_hi_override, inst, s, true)
                                .flatten()
                                .zip(old_exec_hi)
                                .map(|(s, old)| eval_saveexec_unlaunched(op, s, old))
                        } else {
                            Some(UnlaunchedBits::Unknown)
                        };
                        let non_scc_saved: Vec<(Reg, Value)> = inst
                            .writes
                            .iter()
                            .copied()
                            .filter(|(reg, _)| *reg != Reg::Scc && !is_exec_reg(*reg))
                            .collect();
                        match pass {
                            UnlaunchedPass::Wave32Upper => {
                                if !is_b32 && non_scc_saved.len() == 2 {
                                    set_state(
                                        &mut state,
                                        non_scc_saved[0].1,
                                        Some(UnlaunchedBits::Unknown),
                                        &mut changed,
                                    );
                                    set_state(
                                        &mut state,
                                        non_scc_saved[1].1,
                                        old_exec_hi,
                                        &mut changed,
                                    );
                                } else {
                                    for (_, val) in non_scc_saved {
                                        set_state(
                                            &mut state,
                                            val,
                                            Some(UnlaunchedBits::Unknown),
                                            &mut changed,
                                        );
                                    }
                                }
                                for &(reg, val) in &inst.writes {
                                    if is_exec_reg(reg) {
                                        set_state(&mut state, val, next_exec_hi, &mut changed);
                                    }
                                }
                            }
                            UnlaunchedPass::PartialActive { .. } => {
                                if !is_b32 && non_scc_saved.len() == 2 {
                                    set_state(
                                        &mut state,
                                        non_scc_saved[0].1,
                                        old_exec_lo,
                                        &mut changed,
                                    );
                                    set_state(
                                        &mut state,
                                        non_scc_saved[1].1,
                                        old_exec_hi,
                                        &mut changed,
                                    );
                                } else if is_b32 && non_scc_saved.len() == 1 {
                                    set_state(
                                        &mut state,
                                        non_scc_saved[0].1,
                                        old_exec_lo,
                                        &mut changed,
                                    );
                                } else {
                                    for (_, val) in non_scc_saved {
                                        set_state(
                                            &mut state,
                                            val,
                                            Some(UnlaunchedBits::Unknown),
                                            &mut changed,
                                        );
                                    }
                                }
                                for &(reg, val) in &inst.writes {
                                    match reg {
                                        Reg::S(c) if c == crate::ir::EXEC => {
                                            set_state(&mut state, val, next_exec_lo, &mut changed);
                                        }
                                        Reg::S(c) if c == crate::ir::EXEC + 1 => {
                                            set_state(&mut state, val, next_exec_hi, &mut changed);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        if track_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt
                                .map(|_| next_exec_hi.unwrap_or(UnlaunchedBits::Unknown));
                        }
                    }
                    _ => {
                        if track_exec_hi && writes_exec_hi {
                            cur_exec_hi_opt = cur_exec_hi_opt.map(|_| UnlaunchedBits::Unknown);
                        }
                    }
                }
            }
            if track_exec_hi && exec_hi_out[block_idx] != cur_exec_hi_opt {
                exec_hi_out[block_idx] = cur_exec_hi_opt;
                changed = true;
            }
        }
        if track_vgpr_lanes {
            // Per-VGPR constant-lane spill/reload lattice (`PartialActive`
            // only): run the VGPR lane maps (including VGPR phis) to fixpoint
            // before committing any `v_readlane_b32` result to `state` so
            // loop-carried spills cannot leak speculative optimistic bits.
            let mut vgpr_lanes: HashMap<Value, VgprLaneLat<UnlaunchedBits>> = HashMap::new();
            if has_writelane {
                for block in &program.blocks {
                    for phi in &block.phis {
                        if matches!(phi.reg, Reg::V(_)) {
                            vgpr_lanes.insert(phi.value, VgprLaneLat::top());
                        }
                    }
                    for inst in &block.insts {
                        if inst.name() == "v_writelane_b32"
                            && let Some((_, dst_val)) =
                                inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
                        {
                            vgpr_lanes.insert(*dst_val, VgprLaneLat::top());
                        }
                    }
                }
            }
            let vgpr_state_of = |map: &HashMap<Value, VgprLaneLat<UnlaunchedBits>>, val: Value| {
                map.get(&val)
                    .cloned()
                    .unwrap_or_else(|| VgprLaneLat::bottom(UnlaunchedBits::Unknown))
            };
            if !vgpr_lanes.is_empty() {
                let mut lane_changed = true;
                while lane_changed {
                    lane_changed = false;
                    for (block_idx, block) in program.blocks.iter().enumerate() {
                        let is_entry = entry_preheader && block_idx == 0;
                        for phi in &block.phis {
                            if !matches!(phi.reg, Reg::V(_)) {
                                continue;
                            }
                            let mut next = if is_entry || phi.args.is_empty() {
                                VgprLaneLat::bottom(UnlaunchedBits::Unknown)
                            } else {
                                VgprLaneLat::top()
                            };
                            for &arg in &phi.args {
                                if arg != phi.value {
                                    next = next
                                        .join(&vgpr_state_of(&vgpr_lanes, arg), join_unlaunched);
                                }
                            }
                            if vgpr_lanes.get(&phi.value) != Some(&next) {
                                vgpr_lanes.insert(phi.value, next);
                                lane_changed = true;
                            }
                        }
                        for inst in &block.insts {
                            if inst.name() != "v_writelane_b32" {
                                continue;
                            }
                            let Some(&(Reg::V(dst_vgpr), dst_val)) =
                                inst.writes.iter().find(|(reg, _)| matches!(reg, Reg::V(_)))
                            else {
                                continue;
                            };
                            let sources = super::operands(inst);
                            let next = if super::emit_stage::valu_plain_no_mods(inst)
                                && sources.len() >= 2
                                && let Some(k) =
                                    resolve_const_lane(inst, &sources[1], const_u32, program.wave64)
                            {
                                let mut lat = inst.read(Reg::V(dst_vgpr)).map_or_else(
                                    || VgprLaneLat::bottom(UnlaunchedBits::Unknown),
                                    |old| vgpr_state_of(&vgpr_lanes, old),
                                );
                                let src_bits =
                                    read_spill_dword_unlaunched(&state, inst, &sources[0]);
                                lat.set(k, src_bits);
                                lat
                            } else {
                                // Dynamic lane or modified form demotes all lanes to Unknown.
                                VgprLaneLat::bottom(UnlaunchedBits::Unknown)
                            };
                            if vgpr_lanes.get(&dst_val) != Some(&next) {
                                vgpr_lanes.insert(dst_val, next);
                                lane_changed = true;
                            }
                        }
                    }
                }
            }
            for block in &program.blocks {
                for inst in &block.insts {
                    if inst.name() != "v_readlane_b32" {
                        continue;
                    }
                    let sources = super::operands(inst);
                    let next = if super::emit_stage::valu_plain_no_mods(inst)
                        && sources.len() >= 2
                        && let Some(k) =
                            resolve_const_lane(inst, &sources[1], const_u32, program.wave64)
                        && let Operand::Vector { reg, dwords: 1 } = sources[0]
                        && let Some(src_val) = inst.read(Reg::V(reg))
                    {
                        vgpr_state_of(&vgpr_lanes, src_val).get(k)
                    } else {
                        Some(UnlaunchedBits::Unknown)
                    };
                    for &(reg, dst_val) in &inst.writes {
                        let val_next = if matches!(reg, Reg::S(_)) && !is_exec_reg(reg) {
                            next
                        } else {
                            Some(UnlaunchedBits::Unknown)
                        };
                        set_state(&mut state, dst_val, val_next, &mut changed);
                    }
                }
            }
        }
    }
    (state, exec_hi_at_site, null_at_site)
}

/// Track unlaunched mask bits (`32..64` in wave32, and `t..wave_width` when the
/// workgroup is not a multiple of the wave width or the stage has unknown wave
/// occupancy) across constant moves, mask operations, compares, `saveexec`, and
/// CFG phis.
pub(in crate::spirv) fn unlaunched_mask_state(
    program: &Program,
    const_u32: &HashMap<Value, u32>,
    entry_preheader: bool,
    local_size: Option<[u32; 3]>,
    stage: super::Stage,
) -> UnlaunchedMaskState {
    let mut base =
        unlaunched_mask_state_base(program, const_u32, entry_preheader, local_size, stage);
    base.set_inactive = SetInactiveAnalysis::default();
    base
}

fn unlaunched_mask_state_base(
    program: &Program,
    const_u32: &HashMap<Value, u32>,
    entry_preheader: bool,
    local_size: Option<[u32; 3]>,
    stage: super::Stage,
) -> UnlaunchedMaskState {
    let is_graphics = matches!(stage, super::Stage::Vertex | super::Stage::Fragment);
    let quad_aligned = match (stage, local_size) {
        (super::Stage::Fragment, _) => true,
        (_, Some([x, y, z])) => {
            let threads = u64::from(x) * u64::from(y) * u64::from(z);
            threads != 0 && threads % 4 == 0
        }
        (_, None) => false,
    };
    let mask_high = mask_high_values(program, is_graphics);
    let (wave32_upper, wave32_exec_hi_at, wave32_null_upper) = if program.wave64 {
        (HashMap::new(), HashMap::new(), NullBits::new())
    } else {
        run_unlaunched_pass(
            program,
            const_u32,
            &mask_high,
            entry_preheader,
            UnlaunchedPass::Wave32Upper,
            is_graphics,
        )
    };
    let wave_width = if program.wave64 { 64 } else { 32 };
    let partial = match local_size {
        Some(local_size) => {
            let threads =
                u64::from(local_size[0]) * u64::from(local_size[1]) * u64::from(local_size[2]);
            let rem = threads % wave_width;
            (threads == 0 || rem != 0).then(|| {
                let lo_unlaunched = threads == 0 || rem < 32;
                run_unlaunched_pass(
                    program,
                    const_u32,
                    &mask_high,
                    entry_preheader,
                    UnlaunchedPass::PartialActive {
                        lo_unlaunched,
                        quad_aligned,
                    },
                    is_graphics,
                )
            })
        }
        None => Some(run_unlaunched_pass(
            program,
            const_u32,
            &mask_high,
            entry_preheader,
            UnlaunchedPass::PartialActive {
                lo_unlaunched: true,
                quad_aligned,
            },
            is_graphics,
        )),
    };
    let (partial_active, partial_null) = match partial {
        Some((active, _, null)) => (Some(active), null),
        None => (None, NullBits::new()),
    };
    UnlaunchedMaskState {
        wave32_upper,
        wave32_exec_hi_at,
        partial_active,
        wave32_null_upper,
        partial_null,
        set_inactive: SetInactiveAnalysis::default(),
    }
}

/// Full unlaunched mask + strictly scoped pure `set.inactive` uniform fill
/// analysis for `StageEmit`.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn unlaunched_mask_state_with_fills(
    program: &Program,
    const_u32: &HashMap<Value, u32>,
    entry_preheader: bool,
    local_size: Option<[u32; 3]>,
    stage: super::Stage,
    fragment_exec_classes: Option<&FragmentExecClasses>,
    lane_varying: &HashSet<Value>,
    defined: &HashSet<Value>,
    types: &HashMap<Value, Ty>,
    mask_high: &HashSet<Value>,
) -> UnlaunchedMaskState {
    let mut state =
        unlaunched_mask_state_base(program, const_u32, entry_preheader, local_size, stage);
    state.set_inactive = analyze_set_inactive(
        program,
        &state,
        const_u32,
        entry_preheader,
        stage,
        fragment_exec_classes,
        lane_varying,
        defined,
        types,
        mask_high,
    );
    state
}

/// Whether `op` is EXEC itself; `execz` (252) is a flag about it.
fn is_exec_operand(op: Option<&Operand>, expected_dwords: u8) -> bool {
    match op {
        Some(Operand::Scalar { code, dwords }) => {
            *code == crate::ir::EXEC && *dwords == expected_dwords
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_set_inactive(
    program: &Program,
    masks: &UnlaunchedMaskState,
    const_u32: &HashMap<Value, u32>,
    entry_preheader: bool,
    stage: super::Stage,
    fragment_exec_classes: Option<&FragmentExecClasses>,
    lane_varying: &HashSet<Value>,
    defined: &HashSet<Value>,
    types: &HashMap<Value, Ty>,
    mask_high: &HashSet<Value>,
) -> SetInactiveAnalysis {
    let readlane_tainted = readlane_tainted_values(program, |v| {
        fragment_exec_classes.is_some_and(|c| c.is_helper_off(v))
    });
    let is_uniform_sgpr = |v: Value| -> bool {
        defined.contains(&v)
            && !lane_varying.contains(&v)
            && types.get(&v).copied() != Some(Ty::Bool)
            && !mask_high.contains(&v)
            && !readlane_tainted.contains(&v)
    };
    let read = ReadValues::new(program);
    let canon_map = canonical_scalar_map(program);
    let canon = |v: Value| canon_map.get(&v).copied().unwrap_or(v);
    let exec_unlaunched_zero = |lo: Value, hi: Option<Value>| -> bool {
        let Some(partial) = &masks.partial_active else {
            return true;
        };
        partial.get(&lo) == Some(&UnlaunchedBits::Zero)
            && (!program.wave64
                || hi.is_some_and(|h| partial.get(&h) == Some(&UnlaunchedBits::Zero)))
    };

    let mut pure_fill_exec_values: HashSet<Value> = HashSet::new();
    let mut pure_fill_writes: HashMap<Value, (HelperUniform, bool)> = HashMap::new();

    for (bi, block) in program.blocks.iter().enumerate() {
        let mut ii = 0usize;
        while ii < block.insts.len() {
            let entry = &block.insts[ii];
            let entry_name = entry.name();
            enum FillEntry {
                OrSaveExec {
                    is_b32: bool,
                    saved: Vec<Value>,
                },
                NotExec {
                    is_b32: bool,
                    prior_lo: Value,
                    prior_hi: Option<Value>,
                },
            }

            let candidate = match entry_name {
                "s_or_saveexec_b32" | "s_or_saveexec_b64" => {
                    let is_b32 = entry_name == "s_or_saveexec_b32";
                    let valid_width = !is_b32 || !program.wave64;
                    let scc_unused = !entry
                        .writes
                        .iter()
                        .find(|(r, _)| *r == Reg::Scc)
                        .is_some_and(|&(_, scc)| read.contains(scc));
                    let all_ones_src = matches!(
                        &entry.fields,
                        Fields::Sop { src, .. }
                            if if is_b32 {
                                src.first().and_then(super::inline_bits) == Some(u32::MAX)
                            } else {
                                src.first().and_then(super::wide::inline_int64)
                                    == Some((u32::MAX, u32::MAX))
                            }
                    );
                    let saved: Vec<Value> = entry
                        .writes
                        .iter()
                        .filter(|(r, _)| {
                            matches!(r, Reg::S(_)) && !is_exec_reg(*r) && !is_vcc_reg(*r)
                        })
                        .map(|&(_, v)| v)
                        .collect();
                    let prior_ok = entry.read(Reg::S(crate::ir::EXEC)).is_some_and(|lo| {
                        exec_unlaunched_zero(lo, entry.read(Reg::S(crate::ir::EXEC + 1)))
                    }) && (program.wave64
                        || is_b32
                        || masks.wave32_exec_hi_at.get(&(bi, ii)) == Some(&UnlaunchedBits::Zero));
                    (valid_width
                        && scc_unused
                        && all_ones_src
                        && prior_ok
                        && saved.len() == if is_b32 { 1 } else { 2 })
                    .then_some(FillEntry::OrSaveExec { is_b32, saved })
                }
                "s_not_b32" | "s_not_b64" => {
                    let is_b32 = entry_name == "s_not_b32";
                    let expected_dw = if is_b32 { 1 } else { 2 };
                    let valid_width = !is_b32 || !program.wave64;
                    let scc_unused = !entry
                        .writes
                        .iter()
                        .find(|(r, _)| *r == Reg::Scc)
                        .is_some_and(|&(_, scc)| read.contains(scc));
                    let exec_to_exec = matches!(
                        &entry.fields,
                        Fields::Sop {
                            dst: Some(dst_op),
                            src,
                            ..
                        } if is_exec_operand(Some(dst_op), expected_dw)
                            && is_exec_operand(src.first(), expected_dw)
                    );
                    let prior_lo = entry.read(Reg::S(crate::ir::EXEC));
                    let prior_hi = entry.read(Reg::S(crate::ir::EXEC + 1));
                    let prior_unlaunched_ok = prior_lo
                        .is_some_and(|lo| exec_unlaunched_zero(lo, prior_hi))
                        && (program.wave64
                            || is_b32
                            || masks.wave32_exec_hi_at.get(&(bi, ii))
                                == Some(&UnlaunchedBits::Zero));
                    let fragment_helper_off_ok = stage != super::Stage::Fragment
                        || (prior_lo.is_some_and(|lo| {
                            fragment_exec_classes
                                .is_some_and(|c| c.class_of(lo) == ExecClass::HelperOff)
                        }));
                    if valid_width
                        && scc_unused
                        && exec_to_exec
                        && prior_unlaunched_ok
                        && fragment_helper_off_ok
                    {
                        prior_lo.map(|lo| FillEntry::NotExec {
                            is_b32,
                            prior_lo: lo,
                            prior_hi,
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let Some(fill_entry) = candidate else {
                ii += 1;
                continue;
            };
            let is_b32 = match &fill_entry {
                FillEntry::OrSaveExec { is_b32, .. } | FillEntry::NotExec { is_b32, .. } => *is_b32,
            };
            let is_or_saveexec = matches!(fill_entry, FillEntry::OrSaveExec { .. });
            let expected_dw = if is_b32 { 1 } else { 2 };
            let restore_name = if is_b32 { "s_mov_b32" } else { "s_mov_b64" };

            let mut body_fills: Vec<(Value, HelperUniform)> = Vec::new();
            let mut matched_exit: Option<usize> = None;
            let mut jj = ii + 1;
            while jj < block.insts.len() {
                let cur = &block.insts[jj];
                if cur.name() == restore_name
                    && let Fields::Sop {
                        dst: Some(dst_op),
                        src,
                        ..
                    } = &cur.fields
                    && is_exec_operand(Some(dst_op), expected_dw)
                    && let Some(&Operand::Scalar {
                        code: s_code,
                        dwords,
                    }) = src.first()
                    && dwords == expected_dw
                    && s_code != crate::ir::EXEC
                    && s_code != NULL
                {
                    let restore_ok = match &fill_entry {
                        FillEntry::OrSaveExec { saved, .. } => {
                            cur.read(Reg::S(s_code)) == Some(saved[0])
                                && (is_b32 || cur.read(Reg::S(s_code + 1)) == Some(saved[1]))
                        }
                        FillEntry::NotExec {
                            prior_lo, prior_hi, ..
                        } => {
                            let lo_ok = cur
                                .read(Reg::S(s_code))
                                .is_some_and(|v| canon(v) == canon(*prior_lo));
                            let hi_ok = if is_b32 {
                                true
                            } else if program.wave64 {
                                prior_hi.is_some_and(|ph| {
                                    cur.read(Reg::S(s_code + 1))
                                        .is_some_and(|v| canon(v) == canon(ph))
                                })
                            } else {
                                cur.read(Reg::S(s_code + 1)).is_some_and(|v| {
                                    masks.wave32_upper.get(&v) == Some(&UnlaunchedBits::Zero)
                                })
                            };
                            lo_ok && hi_ok
                        }
                    };
                    if restore_ok {
                        matched_exit = Some(jj);
                    }
                    break;
                }
                if let Some(k) = uniform_mov_k(cur, const_u32, &is_uniform_sgpr)
                    && let Fields::Valu(v) = &cur.fields
                    && let Some(Operand::Vector {
                        reg: dst_reg,
                        dwords: 1,
                    }) = v.dst
                    && cur.writes.len() == 1
                    && let Some(&(Reg::V(r), dst_val)) = cur.writes.first()
                    && r == dst_reg
                {
                    body_fills.push((dst_val, k));
                    jj += 1;
                    continue;
                }
                break;
            }

            if let Some(exit_ii) = matched_exit {
                for &(reg, val) in &entry.writes {
                    if is_exec_reg(reg) {
                        pure_fill_exec_values.insert(val);
                    }
                }
                for (dst_val, k) in body_fills {
                    pure_fill_writes.insert(dst_val, (k, is_or_saveexec));
                }
                ii = exit_ii + 1;
            } else {
                ii += 1;
            }
        }
    }

    let unlaunched_states =
        compute_unlaunched_uniform(program, masks, entry_preheader, &pure_fill_writes);
    let unlaunched_uniform = unlaunched_states
        .iter()
        .filter_map(|(&v, &st)| match st {
            UnlaunchedUniformState::Uniform(k) => Some((v, k)),
            _ => None,
        })
        .collect();

    SetInactiveAnalysis {
        pure_fill_exec_values,
        pure_fill_writes,
        unlaunched_states,
        unlaunched_uniform,
    }
}

fn meet_unlaunched_uniform(
    a: UnlaunchedUniformState,
    b: UnlaunchedUniformState,
) -> UnlaunchedUniformState {
    match (a, b) {
        (UnlaunchedUniformState::Top, x) | (x, UnlaunchedUniformState::Top) => x,
        (UnlaunchedUniformState::Unwritten, UnlaunchedUniformState::Unwritten) => {
            UnlaunchedUniformState::Unwritten
        }
        (UnlaunchedUniformState::Uniform(x), UnlaunchedUniformState::Uniform(y)) if x == y => {
            UnlaunchedUniformState::Uniform(x)
        }
        _ => UnlaunchedUniformState::Conflict,
    }
}

fn compute_unlaunched_uniform(
    program: &Program,
    masks: &UnlaunchedMaskState,
    entry_preheader: bool,
    pure_fill_writes: &HashMap<Value, (HelperUniform, bool)>,
) -> HashMap<Value, UnlaunchedUniformState> {
    let Some(partial) = &masks.partial_active else {
        return HashMap::new();
    };
    let mut states: HashMap<Value, UnlaunchedUniformState> = HashMap::new();
    for &(reg, v) in &program.inputs {
        if matches!(reg, Reg::V(_)) {
            states.insert(v, UnlaunchedUniformState::Unwritten);
        }
    }
    for block in &program.blocks {
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_)) {
                states.insert(phi.value, UnlaunchedUniformState::Top);
            }
        }
        for inst in &block.insts {
            for &(reg, v) in &inst.writes {
                if matches!(reg, Reg::V(_)) {
                    states.insert(v, UnlaunchedUniformState::Top);
                }
            }
        }
    }
    let state_of = |states: &HashMap<Value, UnlaunchedUniformState>, v: Value| {
        states
            .get(&v)
            .copied()
            .unwrap_or(UnlaunchedUniformState::Conflict)
    };
    let exec_unlaunched_off = |inst: &Inst| -> bool {
        let lo_ok = inst
            .read(Reg::S(crate::ir::EXEC))
            .is_some_and(|v| partial.get(&v) == Some(&UnlaunchedBits::Zero));
        let hi_ok = !program.wave64
            || inst
                .read(Reg::S(crate::ir::EXEC + 1))
                .is_some_and(|v| partial.get(&v) == Some(&UnlaunchedBits::Zero));
        lo_ok && hi_ok
    };

    loop {
        let mut changed = false;
        for (bi, block) in program.blocks.iter().enumerate() {
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                let next = if phi.args.is_empty() {
                    UnlaunchedUniformState::Conflict
                } else {
                    let mut acc = if entry_preheader && bi == 0 {
                        program
                            .inputs
                            .iter()
                            .find(|(r, _)| *r == phi.reg)
                            .map_or(UnlaunchedUniformState::Conflict, |&(_, v)| {
                                state_of(&states, v)
                            })
                    } else {
                        UnlaunchedUniformState::Top
                    };
                    for &arg in &phi.args {
                        if arg != phi.value {
                            acc = meet_unlaunched_uniform(acc, state_of(&states, arg));
                        }
                    }
                    acc
                };
                if next != state_of(&states, phi.value) {
                    states.insert(phi.value, next);
                    changed = true;
                }
            }
            for inst in &block.insts {
                if !inst.writes.iter().any(|(r, _)| matches!(r, Reg::V(_))) {
                    continue;
                }
                let unlaunched_off = inst.name() != "v_writelane_b32" && exec_unlaunched_off(inst);
                for &(reg, written) in &inst.writes {
                    if !matches!(reg, Reg::V(_)) {
                        continue;
                    }
                    let next = if let Some(&(k, _)) = pure_fill_writes.get(&written) {
                        UnlaunchedUniformState::Uniform(k)
                    } else if unlaunched_off {
                        inst.read(reg)
                            .map_or(UnlaunchedUniformState::Conflict, |old| {
                                state_of(&states, old)
                            })
                    } else {
                        UnlaunchedUniformState::Conflict
                    };
                    if next != state_of(&states, written) {
                        states.insert(written, next);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return states;
        }
    }
}
