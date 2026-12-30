//! The ALU instruction arms: moves, compares, `v_cndmask_b32`, the
//! `alu_spec` table, the fused and legacy multiply-adds, and the legacy float
//! rules (denormal flush and revolution reduction).

mod compare;
mod conversions;
mod core;
mod dot;
mod f64;
mod float;
mod integer;
mod legacy;
mod moves;
mod operands;
mod select;

use super::*;

pub(in crate::spirv) use dot::{DOT_U32S, dot_refusal, is_dot_op};
pub(super) use f64::collect_f64_literals;
pub(in crate::spirv) use f64::{f64_unsupported_modifier, is_f64_op};
pub(super) use legacy::{
    flush_denormal_helper, legacy_mul_helper, uses_flush_denormal, uses_legacy_mul,
};
