//! The wave instruction arms: EXEC/VCC mask moves and logic, the mask writes
//! of compares, `s_cbranch_execz/execnz/vccz/vccnz`, the S6b reductions
//! (`v_mbcnt`, `v_readfirstlane`, `v_readlane`) and S7c's DPP wrappers
//! (RFC 0006, RFC 0007 section 6).

mod ballot;
mod dpp;
mod exec;
mod lanes;
mod logic;
mod masks;
mod permlane;
mod reduce;

use super::*;

pub(crate) use dpp::{DppBase, dpp_base};
#[cfg(test)]
pub(crate) use dpp::{dpp8_source, dpp16_source};
pub(super) use exec::{combine_exec_classes, mask_scc_exec_class};
pub(super) use lanes::{
    RFL_QUAD_OUTLINE_THRESHOLD, RFL_STANDARD_OUTLINE_THRESHOLD, ReadfirstlaneHelpers,
};
pub(in crate::spirv) use permlane::{is_permlane, permlane_keeps_old};
