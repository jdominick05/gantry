//! Vertex and Fragment stage entry points (`emit_vertex_root`,
//! `emit_fragment_root`), graphics I/O planning, `v_interp_*` lowering, and
//! `exp` export / `OpDemoteToHelperInvocation` emission.

mod export;
mod interp;
mod plan;
mod root;
mod widths;

use super::*;
use crate::io::{Barycentric, Input, Interp};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub use root::{
    emit_fragment_root, emit_fragment_root_with, emit_vertex_root, emit_vertex_root_with,
};
pub use widths::{ParamWidths, VertexOptions, check_param_link};
pub(in crate::spirv) use widths::row_channel_layout;
pub(super) use export::emit_demote_helper;
pub(super) use plan::GraphicsPlan;
#[allow(unused_imports)]
pub(super) use widths::ParamExportPlan;
pub(super) use widths::{plan_param_export, resolve_primary, resolve_split_second};

fn err<T>(offset: usize, what: &'static str) -> Result<T, ShaderError> {
    Err(ShaderError::Unsupported { offset, what })
}
fn need(c: bool, off: usize, what: &'static str) -> Result<(), ShaderError> {
    if c { Ok(()) } else { err(off, what) }
}
fn req<T>(o: Option<T>, off: usize, what: &'static str) -> Result<T, ShaderError> {
    o.ok_or(ShaderError::Unsupported { offset: off, what })
}
