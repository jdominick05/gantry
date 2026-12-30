//! The ALU instruction arms: moves, compares, `v_cndmask_b32`, the
//! `alu_spec` table, the fused and legacy multiply-adds, and the legacy float
//! rules (denormal flush and revolution reduction).

mod compare;
mod conversions;
mod core;
mod dot;
mod f64;
mod f64_ops;
mod float;
mod integer;
mod legacy;
mod legacy_form;
mod media;
mod moves;
mod operands;
mod scalar;
mod select;
mod transcendental;

use super::*;

pub(in crate::spirv) use dot::{
    dot_literals, dot_refusal, is_dot_op, uses_dot4_capability,
};
pub(super) use f64::collect_f64_literals;
pub(in crate::spirv) use f64::{f64_unsupported_modifier, is_f64_op};
pub(super) use legacy_form::{KnownOperands, known_operands};
pub(super) use legacy::{
    flush_denormal_helper, legacy_mul_helper, uses_flush_denormal, uses_legacy_fma,
    uses_legacy_mul,
};
pub(in crate::spirv) use media::{
    SadOp, is_wide_media_op, wide_media_literals, wide_media_unsupported_modifier,
};
pub(in crate::spirv) use scalar::{PackB16, is_null_dst};
pub(super) use transcendental::{
    GuardIds, collect_transcendental_literals, guard_helper, guarded_transcendentals,
};
