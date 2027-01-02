//! Memory opcode classification and shared SPIR-V memory helper functions,
//! split by concern:
//! - [`ops`]: LDS/scratch size caps, [`SubwordKind`], [`PhysAtomicSpec`],
//!   MUBUF/GLOBAL/SCRATCH opcode enums, and parsers.
//! - [`lds`]: LDS access descriptors, queries, and `Workgroup` load/store/atomic
//!   helpers.
//! - [`buffer`]: scalar buffer, MUBUF byte-offset/bounds, and descriptor-heap
//!   load helpers.
//! - [`guarded`]: guarded `PhysicalStorageBuffer` dword load/store/atomic and
//!   storage-image store/atomic helpers.
//! - [`subword`]: shared sub-dword load/store helpers across
//!   `PhysicalStorageBuffer`, `Workgroup`, and `Function` storage classes.
//! - [`scratch`]: guarded per-invocation `Function`-storage dword load/store
//!   helpers.

mod buffer;
mod guarded;
mod lds;
mod ops;
mod scratch;
mod subword;

pub(super) use buffer::{
    VSHARP_HALF_LIMIT, buffer_atomic_load_helper, buffer_load_dwords, buffer_load_helper,
    mubuf_bounds_helper, mubuf_byte_off_helper, s_buffer_dword_offset,
    smem_heap_atomic_load_dword_helper, smem_heap_load_dword_helper, smem_load_x4_helper,
};
pub(super) use guarded::{
    global_atomic_load_helper, global_atomic_load_vec_helper, guarded_atomic_load_helper,
    guarded_atomic_load_vec_helper, guarded_load_helper, guarded_load_vec_helper,
    guarded_phys_atomic_helper, guarded_store_helper, guarded_store_vec_helper,
    image_atomic_helper, image_store_helper,
};
#[allow(unused_imports)]
pub(super) use lds::LdsAtomicKind;
pub(super) use lds::{
    LdsAccess, LdsAtomic, LdsKind, is_ds_wave_shuffle, is_lds, lds_access, lds_addtid,
    lds_atomic_helper, lds_d16_read, lds_load_helper, lds_store_helper, program_uses_lds_d16_read,
};
#[allow(unused_imports)]
pub(super) use ops::parse_phys_atomic;
pub(super) use ops::{
    GlobalOp, LDS_MAX_BYTES, MubufOp, PhysAtomicSpec, SCRATCH_MAX_BYTES, ScratchOp, SubwordKind,
    parse_global, parse_mubuf, parse_scratch,
};
pub(super) use scratch::{scratch_load_helper, scratch_store_helper};
pub(super) use subword::{
    SubwordConsts, SubwordTarget, emit_cas_rmw, subword_load_helper, subword_store_helper,
};
