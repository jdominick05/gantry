//! Pre-emission EXEC, wave-mask, liveness, uniformity, and unlaunched-lane
//! analyses, split by concern:
//! - [`queries`]: EXEC/LDS/DPP/SDWA/SCC/wave-decision/demote queries and
//!   [`pruned_greatest_fixpoint`].
//! - [`const_prop`]: [`collect_const_u32`] constant propagation.
//! - [`mask_use`]: [`IntegerMaskUse`] and [`integer_mask_use`].
//! - [`liveness`]: value liveness, [`mask_high_values`], old-destination, and
//!   [`defined_values`].
//! - [`uniformity`]: [`lane_varying_values`], readlane taint, [`uniform_mov_k`],
//!   and [`canonical_scalar_map`].
//! - [`unlaunched`]: [`UnlaunchedMaskState`], [`SetInactiveAnalysis`], and
//!   unlaunched-bit dataflow.
//! - [`nonzero`]: [`ExecKnownNonZero`] and [`exec_known_nonzero`].

mod const_prop;
mod liveness;
mod mask_use;
mod nonzero;
mod queries;
mod uniformity;
mod unlaunched;

use super::{
    MimgOp, Stage, alu_spec, bool_pair, emit_stage, half, half_live, helper_lane, inline_bits,
    is_exec_reg, is_vcc_reg, memory_helpers, operands, parse_mimg, typed_buffer,
    valu_unsupported_modifier, wide, wqm,
};

pub(super) use const_prop::collect_const_u32;
pub(super) use liveness::{
    defined_values, is_accumulator, is_exec_write_b32, is_exec_write_form, is_vcc_compare,
    live_values, live_values_with_dead_old_dst, mask_high_values, memory_guard_needed,
    old_value_flows, program_keeps_old, reads_old_destination, reads_old_destination_reg,
    uses_destination,
};
pub(super) use mask_use::{
    IntegerMaskUse, every_lane, integer_mask_use, known_mask_dword, known_mask_pair,
};
pub(super) use nonzero::{ExecKnownNonZero, exec_known_nonzero};
pub(super) use queries::{
    SaveExecOp, dpp_of, exec_is_all_active, has_split_wave64_exec, inst_checks_mask_scc,
    is_quad_local_dpp, mask_scc_live_in, may_have_demote_at, needs_fragment_helper_invocation,
    program_dpp_ballots_exempt, program_dpp_fetches_inactive_exempt, program_dpp_quad_reads_exempt,
    program_has_fi0_dpp_exempt, program_has_wave_decision,
    program_has_wave_decision_for_stage_exempt, program_uses_barrier, program_uses_dpp,
    program_uses_dpp_exempt, program_uses_exec, program_uses_lds, program_uses_lds_addtid,
    pruned_greatest_fixpoint, saveexec_op, scalar_operand_value, scc_value_is_read,
};
#[allow(unused_imports)]
pub(super) use queries::{
    exec_may_enable_unlaunched, is_fi_quad_local_dpp, program_has_wave_decision_for_stage,
    program_uses_sdwa_preserve,
};
#[allow(unused_imports)]
pub(super) use uniformity::readlane_tainted_values;
pub(super) use uniformity::{
    canonical_scalar_map, lane_varying_values, readlane_only_tainted_values_excluding,
    readlane_tainted_values_excluding, uniform_mov_k,
};
#[allow(unused_imports)]
pub(super) use unlaunched::SetInactiveAnalysis;
pub(super) use unlaunched::{
    UnlaunchedBits, UnlaunchedMaskState, UnlaunchedUniformState, unlaunched_mask_state,
    unlaunched_mask_state_with_fills,
};
