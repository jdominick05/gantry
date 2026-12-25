//! Fragment helper-lane analyses (`ExecClass`, `helper_faithful` coupled
//! mask/half dataflow, `helper_uniform`, quad-local `v_permlane16_b32` /
//! DPP / `ds_swizzle` classification, and DPP helper-lane refusal checking).

mod exec_classes;
mod faithful;
mod quad;
mod queries;
mod valu_halves;

pub(super) use exec_classes::{ExecClass, FragmentExecClasses, HelperUniform};
#[allow(unused_imports)]
pub(super) use faithful::insert_scoped;
pub(super) use faithful::{HalfFaithful, HelperFaithful, coord_half_need};
pub(super) use quad::{PermlaneQuadLocal, ds_swizzle_quad_perm, permlane_quad_local};
#[cfg(test)]
pub(super) use queries::fragment_dpp_helper_refusal;
#[allow(unused_imports)]
pub(super) use queries::{
    fragment_dpp_helper_refusal_with, fragment_needs_quad_rf_prop, helper_exact_data_values,
};
pub(super) use queries::{
    ReadfirstlaneMode, fragment_dpp_helper_refusal_with_exempt, fragment_readfirstlane_mode,
    program_has_fragment_readfirstlane, program_has_fragment_readfirstlane_quad,
};
