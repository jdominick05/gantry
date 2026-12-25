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

mod analysis;
mod lane;
mod match_region;
mod types;

pub(super) use types::{ReduceInput, ReduceOp, ReductionCase, WaveReductionPlan};
#[allow(unused_imports)]
pub(super) use types::{WaveReductionCandidates, WaveReductionRegion};
