//! GFX10 to SPIR-V emitters (`emit`, `emit_io`, `emit_compute*`,
//! `emit_vertex_root`, `emit_fragment_root`, `emit_address_probe`).
//!
//! The IR in [`crate::ir`] is already SSA: every [`Value`]
//! is one register dword at one point in the program, instructions carry the
//! values they read and write, and loop-carried state is in [`crate::ir::Phi`]s. That
//! maps onto SPIR-V directly — one `OpType`/`OpConstant`/`OpPhi` id per IR
//! value, and no register variables at all for straight-line code.
//!
//! Implemented slices and sweeps:
//!
//! - **S1**: module header, capability, memory model, entry point, function
//!   and block structure (`OpBranch`, `OpReturn`).
//! - **S2**: literal moves, basic float ops and hardware exports (`exp`) via
//!   `emit_io`.
//! - **S3 / Fidelity / Sweeps 1 & 4**: vector and scalar ALU, VOP3/SDWA/DPP
//!   float modifiers, legacy denormal flush & quadrant-reduced `v_sin`/`v_cos`,
//!   all 16 `f32` compares, `v_cmp[x]_class_f32`, 32-bit/16-bit converts,
//!   portable pure-32-bit scalar/packed 16-bit VALU (`half`), and 64-bit
//!   carry/borrow & compares (`wide`), without `Float16`/`Int16`.
//! - **S4 / S4b / S4c**: structured divergence (`crate::cfg::plan`), phis,
//!   compares/select, per-invocation EXEC masks, and EXEC-predicated global
//!   and MUBUF memory.
//! - **S5a / S5b / S5c / #240 / #264**: scalar memory (`s_load_dword*`,
//!   `s_buffer_load_dword*`), raw & structured MUBUF (`idxen`/`offen`/
//!   `OOB_SELECT`), sub-dword buffer/global loads and Device-CAS stores, 32-bit
//!   buffer/global integer atomics, and bounded `Function`-storage `scratch_*`.
//! - **S5e / #212 / #244 / #254 / #262**: RFC 0005 aliased set-0 textures,
//!   samplers, and storage images (`1D`, `1DArray`, `2D`, `2DArray`, `3D`,
//!   `Cube`, `CubeArray`, `R32Uint` storage & atomics, `image_sample*`,
//!   `image_gather4*`, `image_load_mip`, `image_get_resinfo`, `image_get_lod`,
//!   cube ALU, `unorm`/`a16`, NSA).
//! - **TV1 / #278**: RFC 0012 `tbuffer_{load,store}_format_*` with a static
//!   `FORMAT` (`typed_buffer.rs`, `emit_stage/typed.rs`): shared `decode` and
//!   `encode` functions driven by a format row, over the MUBUF address and
//!   bounds path.
//! - **S6**: wave decisions (`s_cbranch_{exec,vcc}{z,nz}`), `v_mbcnt`,
//!   lane broadcasts, and exact subgroup size requests.
//! - **S7 / #264 / #266**: LDS (`Workgroup` `[u32; N]`, wide/pair/subword
//!   loads & stores, dword atomics including `ds_rsub`/`ds_wrxchg`, add-tid),
//!   DPP cross-lane moves, `ds_swizzle_b32`/`ds_bpermute_b32` (Compute and
//!   Graphics without LDS), `s_barrier`, and scalar SCC including 64-bit scalar
//!   shifts/`s_bfm_b64`/bit-scans (`wide`).
//! - **#214 / #246 / #248**: stage-neutral `emit_stage` core with RFC 0008
//!   `RootBlock` / `SgprBinding` root signatures across `emit_compute_root`,
//!   `emit_vertex_root`, and `emit_fragment_root` (`v_interp_*`, `s_wqm_*`,
//!   `OpDemoteToHelperInvocation`, implicit-LOD sampling).
//! - **#310 (RFC 0015 F1)**: `emit_vertex_root_with` and `ParamWidths`: a
//!   compressed or packed export to a caller-declared half row is widened
//!   exactly into the row's `Location`; `check_param_link` checks both stages'
//!   widths.
//! - **#315 (RFC 0015 F2)**: `emit_fragment_root_with`: a
//!   `v_interp_p1ll_f16` / `v_interp_p2_f16` pair on a caller-declared half row
//!   reads the row's `Location`, rounds once to f16 and writes the half
//!   `op_sel[3]` selects.
//! - **#330 (RFC 0014 section 12.7)**: `emit_mesh_root_with`: the mesh stage
//!   takes `ParamWidths`, so a compressed or packed parameter export to a
//!   caller-declared half row is widened exactly as the vertex stage's.
//! - **#363**: `ParamWidths::with_split_half_rows`: a plain 4-dword export
//!   to a split half row `r` writes dwords 0-1 to `Location r` and dwords
//!   2-3 to `Location r + 1` (vertex and mesh alike), and the pixel stage's
//!   `attr r` channels 2 and 3 read `Location r + 1`; a split pair that is
//!   not two half rows is `split half row` and any direct use of `r + 1` is
//!   `split half row conflict`; a split at row 31 would declare
//!   `Location 32` and is refused the same way, as is a split row the
//!   output program never writes dwords 2/3 of.
//! - **#437**: `ParamWidths::{with_param_locations, with_split_half_row_targets,
//!   pack_locations}` decouples console parameter rows from Vulkan `Location`s
//!   so split 16-bit rows work beside occupied adjacent rows, consecutive
//!   split rows, and at `param31`; multi-export partial Vertex `OutLoc`s
//!   preserve earlier components via entry zero-initialization and per-component
//!   `OpAccessChain` stores.
//! - **#471**: `ParamWidths::{with_half_row_masks, half_mask, pack_row_masks}`
//!   generalizes whole-row `half_rows` to per-dword 4-bit `half_mask`s across
//!   Vertex, Mesh, and Fragment via non-straddling `row_channel_layout`,
//!   allowing 1-Location mixed rows (`0b0001`/`0b0010`/`0b0100` with `EN=0x7`)
//!   and independent slot-0/slot-1 interpolation modes.
//! - **#373**: `ParamWidths::with_raw_barycentrics`: opt-in raw reads of
//!   perspective-centre barycentrics `(i, j)` via `BaryCoordKHR.y`/`.z`
//!   (`FragmentBarycentricKHR` + `SPV_KHR_fragment_shader_barycentric`
//!   emitted only when raw-read); other barycentric kinds and evaluation
//!   points keep `"raw barycentric read"`, and existing modules stay
//!   word-identical while the flag is off.
//! - **S8a-S8d (RFC 0014)**: `emit_mesh_root`: one `MeshEXT` entry point for a
//!   mesh program, lane-local or wave-state, the join form for a group of
//!   several waves, and (S8d) LDS and `s_barrier` lowered as in compute.
//!
//! Stage and I/O conventions are the contract with the host: a vertex shader
//! writes `gl_Position` from the position export, a fragment shader returns
//! its colour exports in order, and a compute shader uses the requested
//! workgroup size. Those are fixed by the stage contract, not invented per
//! shader.

mod alu_spec;
pub mod bvh_samples;
mod cse;
mod dominators;
mod emit_options;
mod emit_stage;
mod entry;
mod exec;
mod half;
mod half_live;
mod helper_lane;
mod helpers;
mod literals;
mod memory_helpers;
mod mimg;
mod module;
mod pc_rel;
mod prune;
mod resource_prov;
mod root;
mod setreg;
#[cfg(test)]
mod tests;
mod typed_buffer;
mod wave_reduce;
mod wide;
mod work_count;
mod wqm;
mod writer;

use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, Operand};
use crate::io::Io;
#[cfg(test)]
use crate::io::Target;
use crate::ir::{Exit, Inst, Program, Reg, Value};
use alu_spec::Ty;
use memory_helpers::{VSHARP_HALF_LIMIT, buffer_load_dwords};
use std::collections::HashMap;

pub(in crate::spirv) use emit_options::HelperClass;
pub use emit_options::{
    BvhAddressMode, BvhCallLimit, BvhFloatMode, BvhMode, BvhSpec, BvhTelemetry, ColorOutputKind,
    EmitOptions, F32DenormMode, HelperInlinePolicy, HelperLanePolicy, LoopLimitReport,
    ReadOnlyResource, StaticSamplerSite, emit_compute_root_with, emit_compute_with_options,
    emit_fragment_root_with_options, emit_mesh_root_with_options, emit_vertex_root_with_options,
};
pub use emit_stage::{MeshOptions, MeshShape, MeshTopology, emit_mesh_root, emit_mesh_root_with};
pub use emit_stage::{
    ParamWidths, PosChannel, PosSemantic, PositionOutputs, VertexOptions, check_param_link,
    emit_compute, emit_compute_root, emit_compute_with_initial_round, emit_compute_with_lds,
    emit_fragment_root, emit_fragment_root_with, emit_vertex_root, emit_vertex_root_with,
    root_view_load_counts,
};
pub use entry::{emit, emit_address_probe, emit_io};
pub use module::{BvhLoopBound, LoopBound, SpirvModule, Stage, TextureReflection};
pub use root::{
    ComputeRoot, HeapBinding, HeapKind, RootBlock, RootField, RootMember, RootShape, SgprBinding,
    StageRoot,
};

/// Semantic epoch for emitted SPIR-V under default [`EmitOptions`].
///
/// # Consumer contract
///
/// - Bump this constant for any change that can alter a [`SpirvModule`]'s
///   emitted words or derived reflection fields under default [`EmitOptions`]
///   (including IR, CFG, ALU, memory, or stage lowering, and refusal-to-success
///   changes).
/// - Bump [`SPIRV_BVH_EPOCH`] additionally when
///   [`BvhMode::StubMiss`] or [`BvhMode::Software`] lowering changes.
/// - Host-only, doc-only, test-only, or refusal-message-only changes bump
///   neither constant.
/// - Downstream caches must **never** use this epoch as a standalone key:
///   always combine it with the input shader bytes, [`Io`],
///   [`RootBlock`]/bindings, wave/local-size/LDS parameters, and all
///   [`EmitOptions`] values.
pub const SPIRV_COMPILER_EPOCH: u32 = 30;

/// Semantic epoch for opt-in BVH lowering ([`BvhMode::StubMiss`] and
/// [`BvhMode::Software`]).
///
/// # Consumer contract
///
/// - Bump this constant whenever [`BvhMode::StubMiss`] or
///   [`BvhMode::Software`] lowering changes a [`SpirvModule`]'s emitted words
///   or derived reflection fields (including refusal-to-success changes).
/// - Bump [`SPIRV_COMPILER_EPOCH`] whenever default-mode emission changes;
///   bump both if a shared change alters both default and BVH lowering.
/// - Host-only, doc-only, test-only, or refusal-message-only changes bump
///   neither constant.
/// - Downstream caches must **never** use this epoch as a standalone key:
///   always combine it with [`SPIRV_COMPILER_EPOCH`], the input shader bytes,
///   [`Io`], [`RootBlock`]/bindings, wave/local-size/LDS parameters, and all
///   [`EmitOptions`] values.
pub const SPIRV_BVH_EPOCH: u32 = 19;

pub(super) use entry::inline_int;
pub(super) use writer::SAMPLER_FLOAT_ONLY;

use entry::{inline_bits, operands};
use helpers::{
    CompareKind, HalfCmp, bool_pair, compare_spec, is_exec_reg, is_vcc_reg, mask_flag,
    mask_operand, omod_scale, sdwa_src_count, valu_has_modifiers, valu_unsupported_modifier,
};
use literals::literals;
use mimg::{ImageAtomicOp, ImageAtomicSpec, ImageCasOp, MimgOp, SampleModifiers, parse_mimg};
use module::ImageShape;
use writer::{
    ADDRESSING_GLSL450, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, CAPABILITY_DENORM_FLUSH_TO_ZERO,
    CAPABILITY_DOT_PRODUCT, CAPABILITY_DOT_PRODUCT_4X8_PACKED, CAPABILITY_FLOAT64,
    CAPABILITY_GROUP_NON_UNIFORM, CAPABILITY_GROUP_NON_UNIFORM_ARITHMETIC,
    CAPABILITY_GROUP_NON_UNIFORM_BALLOT, CAPABILITY_GROUP_NON_UNIFORM_SHUFFLE,
    CAPABILITY_GROUP_NON_UNIFORM_VOTE, CAPABILITY_IMAGE_1D, CAPABILITY_IMAGE_QUERY,
    CAPABILITY_INT64_ATOMICS, CAPABILITY_INT64_IMAGE_EXT, CAPABILITY_MIN_LOD,
    CAPABILITY_RUNTIME_DESCRIPTOR_ARRAY, CAPABILITY_SAMPLED_1D, CAPABILITY_SAMPLED_CUBE_ARRAY,
    CAPABILITY_SAMPLED_IMAGE_ARRAY_NON_UNIFORM, CAPABILITY_SHADER, CAPABILITY_SHADER_NON_UNIFORM,
    CAPABILITY_SIGNED_ZERO_INF_NAN_PRESERVE, CAPABILITY_STORAGE_IMAGE_ARRAY_NON_UNIFORM,
    CAPABILITY_STORAGE_IMAGE_READ_WITHOUT_FORMAT, CAPABILITY_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
    DECORATION_BINDING, DECORATION_DESCRIPTOR_SET, DECORATION_LOCATION, DECORATION_NON_UNIFORM,
    EXECUTION_MODE_DENORM_FLUSH_TO_ZERO, EXECUTION_MODE_LOCAL_SIZE,
    EXECUTION_MODE_ORIGIN_UPPER_LEFT, EXECUTION_MODE_SIGNED_ZERO_INF_NAN_PRESERVE,
    FN_CONTROL_DONT_INLINE, FN_CONTROL_NONE, FORMAT_R32_UINT, FORMAT_SINT_UNKNOWN,
    FORMAT_STENCIL_UINT, FORMAT_UINT_UNKNOWN, GLSL_U_MIN, GROUP_OP_REDUCE, IMAGE_DIM_1D,
    IMAGE_DIM_1D_ARRAY, IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY, IMAGE_DIM_3D, IMAGE_DIM_CUBE,
    IMAGE_FORMAT_R32UI, IMAGE_FORMAT_R64UI, IMAGE_OPERAND_BIAS, IMAGE_OPERAND_CONST_OFFSET,
    IMAGE_OPERAND_GRAD, IMAGE_OPERAND_LOD, IMAGE_OPERAND_MIN_LOD, MEMORY_ACCESS_ALIGNED,
    MEMORY_MODEL_LOGICAL, MEMORY_SEMANTICS_DEVICE_ACQUIRE, MEMORY_SEMANTICS_DEVICE_ACQUIRE_RELEASE,
    MEMORY_SEMANTICS_RELAXED, MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE,
    MEMORY_SEMANTICS_WORKGROUP_AND_DEVICE_ACQUIRE_RELEASE, OP_ACCESS_CHAIN, OP_ATOMIC_AND,
    OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_EXCHANGE, OP_ATOMIC_I_ADD, OP_ATOMIC_I_SUB,
    OP_ATOMIC_LOAD, OP_ATOMIC_OR, OP_ATOMIC_S_MAX, OP_ATOMIC_S_MIN, OP_ATOMIC_U_MAX,
    OP_ATOMIC_U_MIN, OP_ATOMIC_XOR, OP_BIT_COUNT, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_BITWISE_XOR, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CAPABILITY, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_CONSTANT_FALSE, OP_CONSTANT_TRUE, OP_CONTROL_BARRIER,
    OP_CONVERT_U_TO_PTR, OP_COPY_OBJECT, OP_DECORATE, OP_ENTRY_POINT, OP_EXECUTION_MODE,
    OP_EXT_INST, OP_EXT_INST_IMPORT, OP_F_ORD_EQUAL, OP_F_ORD_GREATER_THAN,
    OP_F_ORD_GREATER_THAN_EQUAL, OP_F_ORD_LESS_THAN, OP_F_ORD_LESS_THAN_EQUAL, OP_F_ORD_NOT_EQUAL,
    OP_F_UNORD_EQUAL, OP_F_UNORD_GREATER_THAN, OP_F_UNORD_GREATER_THAN_EQUAL, OP_F_UNORD_LESS_THAN,
    OP_F_UNORD_LESS_THAN_EQUAL, OP_F_UNORD_NOT_EQUAL, OP_FADD, OP_FMUL, OP_FSUB, OP_FUNCTION,
    OP_FUNCTION_CALL, OP_FUNCTION_END, OP_FUNCTION_PARAMETER, OP_GROUP_NON_UNIFORM_ANY,
    OP_GROUP_NON_UNIFORM_BALLOT, OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
    OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB, OP_GROUP_NON_UNIFORM_BITWISE_AND,
    OP_GROUP_NON_UNIFORM_BITWISE_OR, OP_GROUP_NON_UNIFORM_BROADCAST,
    OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, OP_GROUP_NON_UNIFORM_QUAD_SWAP,
    OP_GROUP_NON_UNIFORM_S_MAX, OP_GROUP_NON_UNIFORM_S_MIN, OP_GROUP_NON_UNIFORM_SHUFFLE,
    OP_GROUP_NON_UNIFORM_U_MAX, OP_GROUP_NON_UNIFORM_U_MIN, OP_I_EQUAL, OP_I_MUL, OP_I_NOT_EQUAL,
    OP_I_SUB, OP_IADD, OP_IMAGE_DREF_GATHER, OP_IMAGE_FETCH, OP_IMAGE_GATHER,
    OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_LOD, OP_IMAGE_QUERY_SIZE, OP_IMAGE_QUERY_SIZE_LOD,
    OP_IMAGE_READ, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
    OP_IMAGE_SAMPLE_EXPLICIT_LOD, OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_IMAGE_TEXEL_POINTER,
    OP_IMAGE_WRITE, OP_IMUL, OP_IS_NAN, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_EQUAL,
    OP_LOGICAL_NOT, OP_LOGICAL_NOT_EQUAL, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_MEMORY_BARRIER,
    OP_MEMORY_MODEL, OP_NAME, OP_NOT, OP_PHI, OP_RETURN, OP_RETURN_VALUE, OP_S_CONVERT,
    OP_S_GREATER_THAN, OP_S_GREATER_THAN_EQUAL, OP_S_LESS_THAN, OP_S_LESS_THAN_EQUAL,
    OP_SAMPLED_IMAGE, OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_ARITHMETIC, OP_SHIFT_RIGHT_LOGICAL, OP_STORE, OP_SWITCH, OP_TYPE_ARRAY,
    OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_FUNCTION, OP_TYPE_IMAGE, OP_TYPE_POINTER,
    OP_TYPE_RUNTIME_ARRAY, OP_TYPE_SAMPLED_IMAGE, OP_TYPE_SAMPLER, OP_TYPE_VECTOR, OP_TYPE_VOID,
    OP_U_CONVERT, OP_U_GREATER_THAN, OP_U_GREATER_THAN_EQUAL, OP_U_LESS_THAN, OP_U_LESS_THAN_EQUAL,
    OP_UNDEF, OP_UNREACHABLE, OP_VARIABLE, SCOPE_DEVICE, SCOPE_SUBGROUP, SCOPE_WORKGROUP,
    STORAGE_CLASS_IMAGE, STORAGE_FUNCTION, STORAGE_IMAGE_FLAG, STORAGE_OUTPUT, STORAGE_PRIVATE,
    STORAGE_UNIFORM_CONSTANT, STORAGE_WORKGROUP, Writer,
};
#[cfg(test)]
use writer::{MAGIC, VERSION};
