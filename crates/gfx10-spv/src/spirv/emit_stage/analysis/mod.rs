//! Stage-neutral pre-emission analyses: root-block pointer and constant-lane
//! provenance, static sampler read checks, EXEC all-active propagation, and
//! private scratch size bounds.

mod all_active;
mod dead_old_lane;
mod ptr_arms;
mod root_ptrs;
mod root_views;
mod scratch;
mod static_sampler;

use super::*;

pub(super) use all_active::augment_all_active;
pub(in crate::spirv) use all_active::valu_plain_no_mods;
pub(super) use dead_old_lane::{DeadOldLanes, analyze_dead_old_lanes};
pub(super) use ptr_arms::{DeadPtrArms, unobservable_ptr_arms};
pub(super) use root_ptrs::{
    LanePtrState, PtrClass, VgprLanePtrs, analyze_root_ptrs, is_ordinary_root_ptr_dst,
    is_root_ptr_arithmetic, resolve_const_lane,
};
pub(super) use root_views::root_view_loads;
pub(super) use scratch::analyze_scratch;
pub(super) use static_sampler::check_static_sampler_reads;
