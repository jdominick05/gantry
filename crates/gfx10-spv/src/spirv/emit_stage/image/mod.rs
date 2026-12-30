//! The image instruction arms: `image_load*`, `image_store*`, `image_sample*`,
//! `image_gather4*`, `image_get_lod`, `image_get_resinfo`, and `image_atomic_*`
//! through RFC 0005's fixed texture set.

mod atomic_cas;
mod coords;
mod gather4;
mod load;
mod resinfo;
mod sample;
mod sample_helpers;
mod sample_ops;
mod store;

use super::*;
use coords::{check_image_common_flags, flatten_image_addr, image_dim_refusal};

pub(in crate::spirv::emit_stage) use atomic_cas::{CasAtomicConsts, emit_image_cas_atomic_helper};
pub(super) use gather4::{
    decode_const_image_offset, gather4_lod_is_const_zero, gather4_needs_4tap,
};

struct CubeCoords {
    dir: u32,
    slice: u32,
    ddx: Option<u32>,
    ddy: Option<u32>,
}

#[derive(Clone, Copy)]
struct RsrcFormatFlags {
    is_r32ui: u32,
    is_uint_unknown: u32,
    is_stencil: u32,
    is_sint: u32,
    is_any_uint: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StorageReadKind {
    Float,
    R32Uint,
    UintUnknown,
    Sint,
}

const OP_CONVERT_F_TO_U: u32 = 109;
const OP_CONVERT_S_TO_F: u32 = 111;
const OP_CONVERT_U_TO_F: u32 = 112;
const OP_FDIV: u32 = 136;
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_N_MIN: u32 = 79;
const GLSL_N_MAX: u32 = 80;
const GLSL_U_MAX: u32 = 41;
