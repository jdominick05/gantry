//! The memory instruction arms: s_load_dwordx*, s_buffer_load_dword*,
//! the MUBUF raw/structured forms and the global_* dword forms, plus the
//! address helpers they share.

mod address;
mod global;
mod guards;
mod mubuf;
mod phys;
mod scratch;
mod smem;

use super::*;
pub(in crate::spirv::emit_stage) use address::base_only;
