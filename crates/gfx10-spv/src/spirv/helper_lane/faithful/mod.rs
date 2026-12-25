//! Coupled mask/half helper-lane faithfulness analysis (`HalfFaithful`,
//! `HelperFaithful`, `FaithfulMeta`, and `compute_helper_faithful`).

mod compute;
mod loads;
mod meta;
mod operands;
mod scope;
mod types;

pub(super) use compute::compute_helper_faithful;
pub(super) use meta::FaithfulMeta;
pub(in crate::spirv) use operands::coord_half_need;
pub(super) use operands::{
    is_mask_operand, is_wave_reduction_op, reg_pair_in_masks, scalar_data_ok, scalar_op_in_masks,
    valu_write_shape,
};
pub(in crate::spirv) use scope::insert_scoped;
pub(in crate::spirv) use types::{HalfFaithful, HelperFaithful};
