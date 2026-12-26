//! V5 (#159): what `VkHost` checks in a pipeline description before it
//! creates a Vulkan object, with no Vulkan call in it.
//!
//! - [`Module::scan`] reads a SPIR-V module's words, as the emitter writes
//!   them, with no SPIR-V crate (RFC 0008 section 6.3): its entry points, its
//!   `PushConstant` variables and their `Block` members, every
//!   `DescriptorSet`/`Binding` decoration, and whether it uses subgroup
//!   operations.
//! - [`Module::check`] refuses by name a module that has no such entry point,
//!   whose push block is not the root signature's field list, that declares a
//!   binding outside RFC 0005's set 0, or whose subgroup operations or legacy
//!   KHR subgroup capabilities are not supported by the device.
//! - [`check_graphics`] and [`check_compute`] run `MockHost`'s rows in its
//!   order; [`graphics_state`] maps the fixed-function state and refuses what
//!   the device cannot take, by name.

mod checks;
mod export_wrapper;
mod graphics_state;
mod scan;

#[cfg(test)]
use std::collections::{HashMap, HashSet};

use ash::vk;
#[cfg(test)]
use gantry_host_api::pipeline::RenderTargetState;
use gantry_host_api::resource::Format;
#[cfg(test)]
use gantry_host_api::GpuError;

use super::roots::Member;

pub(crate) use checks::{
    check_compute, check_compute_subgroup_size, check_graphics_ex, check_graphics_subgroup_size,
    check_graphics_subgroup_size_arg, check_pass_shape_slots, effective_render_targets, spirv,
    SubgroupCaps,
};
#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use checks::{check_graphics, check_pass_shape};
pub(crate) use export_wrapper::export_wrapper;
#[cfg(test)]
use export_wrapper::{interface_start, split, Inst};
pub(crate) use graphics_state::{
    compare_op, graphics_state_with_ex, GraphicsCaps, GraphicsState, VulkanBlend,
};
#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use graphics_state::{graphics_state, graphics_state_with, vertex_format};
#[allow(unused_imports)]
pub(crate) use graphics_state::{
    stencil_op, stencil_state, Attribute, Stencil, StencilFace, Target,
};

const MAGIC: u32 = 0x0723_0203;
/// Vulkan 1.3 consumes SPIR-V up to 1.6.
const MAX_VERSION: u32 = 0x0001_0600;

const OP_LINE: u32 = 8;
const OP_EXT_INST: u32 = 12;
const OP_CAPABILITY: u32 = 17;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_EXECUTION_MODE_ID: u32 = 331;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_SPEC_CONSTANT_OP: u32 = 52;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_SWITCH: u32 = 251;
const OP_RETURN: u32 = 253;
const OP_DECORATE_ID: u32 = 332;
const OP_DECORATE_STRING: u32 = 5632;

const DECORATION_RELAXED_PRECISION: u32 = 0;
const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUILT_IN: u32 = 11;
const DECORATION_LOCATION: u32 = 30;
const DECORATION_COMPONENT: u32 = 31;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;
/// `PerPrimitiveEXT` (`SPV_EXT_mesh_shader`).
const DECORATION_PER_PRIMITIVE_EXT: u32 = 5271;

const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_INPUT: u32 = 1;
const STORAGE_WORKGROUP: u32 = 4;
const STORAGE_OUTPUT: u32 = 3;
const STORAGE_PRIVATE: u32 = 6;
const STORAGE_PUSH_CONSTANT: u32 = 9;

const CAPABILITY_INT64_IMAGE_EXT: u32 = 5016;
const CAPABILITY_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
const CAPABILITY_CLIP_DISTANCE: u32 = 32;
const CAPABILITY_CULL_DISTANCE: u32 = 33;
const CAPABILITY_MULTI_VIEWPORT: u32 = 57;
const CAPABILITY_SHADER_LAYER: u32 = 69;
const CAPABILITY_SHADER_VIEWPORT_INDEX: u32 = 70;
const CAPABILITY_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;

const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;

const DIM_BUFFER: u32 = 5;
const DIM_SUBPASS_DATA: u32 = 6;

const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;
const EXECUTION_MODE_LOCAL_SIZE_ID: u32 = 38;
const EXECUTION_MODE_OUTPUT_VERTICES: u32 = 26;
const EXECUTION_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXECUTION_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
const EXECUTION_MODE_DENORM_FLUSH_TO_ZERO: u32 = 4460;
const EXECUTION_MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
const BUILTIN_WORKGROUP_SIZE: u32 = 25;

const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u32 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST: u32 = 337;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u32 = 338;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u32 = 348;
const OP_GROUP_NON_UNIFORM_I_ADD: u32 = 349;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u32 = 361;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u32 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u32 = 366;

/// The SPIR-V execution models of the stages this host builds: vertex,
/// fragment, compute and (RFC 0014) `MeshEXT`.
pub(crate) const VERTEX_MODEL: u32 = 0;
pub(crate) const FRAGMENT_MODEL: u32 = 4;
pub(crate) const COMPUTE_MODEL: u32 = 5;
pub(crate) const MESH_MODEL: u32 = 5365;

/// The `BuiltIn`s whose output counts against a mesh stage's output memory by
/// size (RFC 0014 section 5.8), and the three that do not: the primitive
/// index arrays ("with the exception of primitive indices", Vulkan, *Mesh
/// Shader Output*).
const BUILTIN_PRIMITIVE_POINT_INDICES_EXT: u32 = 5294;
const BUILTIN_PRIMITIVE_LINE_INDICES_EXT: u32 = 5295;
const BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;

/// The numeric class of a fragment output, which Vulkan requires to match
/// its attachment's format: float (and unorm), unsigned or signed integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputClass {
    Float,
    Uint,
    Sint,
}

/// One `Output` variable at a `Location`, as far as RFC 0011 section 6.5
/// reads it: a scalar or a vector of one numeric class. A variable of any
/// other type (an array, a block, a matrix), or one placed at a `Component`
/// of its location, is not recorded, so it is never refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Output {
    /// The variable's id, which an entry point's interface lists.
    pub(crate) variable: u32,
    pub(crate) location: u32,
    pub(crate) class: OutputClass,
    /// 1 for a scalar, else the vector's component count.
    pub(crate) components: u32,
}

/// The class of the value a render target of `format` takes, and how many
/// components it needs the fragment output to have, or `None` for the count
/// where this host does not check one (`R8Uint`/`R16Uint` one,
/// `R32G32Float`/`R16G16Unorm` two, `B5G6R5Unorm` three,
/// `A8Unorm`/`B5G5R5A1Unorm` four, whose stored alpha is component 3). The class
/// is checked for every format.
pub(crate) fn target_output(format: Format) -> (OutputClass, Option<u32>) {
    let class = if format.is_signed_integer() {
        OutputClass::Sint
    } else if format.is_unsigned_integer() {
        OutputClass::Uint
    } else {
        OutputClass::Float
    };
    let components = match format {
        Format::R8Uint | Format::R16Uint => Some(1),
        Format::R32G32Float | Format::R16G16Unorm => Some(2),
        Format::B5G6R5Unorm => Some(3),
        Format::A8Unorm | Format::B5G5R5A1Unorm => Some(4),
        _ => None,
    };
    (class, components)
}

/// What one module declares, as far as the host checks it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Module {
    /// The scalar and vector `Output` variables with a `Location`.
    pub(crate) outputs: Vec<Output>,
    /// Every entry point, with the interface it lists.
    entry_points: Vec<EntryPoint>,
    /// The members of each `PushConstant` variable's `Block` struct, as
    /// `(byte offset, type)`, or `None` when a member is not a field type or
    /// has no offset, or the struct is not a `Block`.
    push_blocks: Vec<Option<Vec<(u32, Member)>>>,
    /// Whether every set/binding decoration is RFC 0005's: set 0, binding 0
    /// a runtime array of sampled images, binding 1 a runtime array of
    /// samplers, binding 2 a runtime array of storage images (`Sampled = 2`).
    bindings_fixed: bool,
    /// Whether the module declares RFC 0005's set.
    pub(crate) texture_set: bool,
    /// Exact `VkSubgroupFeatureFlags` required by the module's subgroup
    /// capabilities and built-ins.
    pub(crate) subgroup_ops: vk::SubgroupFeatureFlags,
    /// Whether the module declares legacy KHR subgroup capabilities (4423/4431).
    legacy_subgroup_capability: bool,
    /// Whether the module invokes `OpGroupNonUniformBroadcast` or
    /// `OpGroupNonUniformQuadBroadcast` with a non-constant lane index
    /// (`VUID-RuntimeSpirv-subgroupBroadcastDynamicId-06277`).
    uses_dynamic_subgroup_broadcast: bool,
    /// Whether the module uses an `OpGroupNonUniform*` operation on an
    /// extended scalar/vector type (`width != 32`,
    /// `VUID-RuntimeSpirv-None-06275`).
    uses_subgroup_extended_types: bool,
    /// Whether the module declares `Capability DemoteToHelperInvocation` (5379).
    pub(crate) uses_demote: bool,
    /// Whether the module declares `Capability FragmentBarycentricKHR` (5284).
    pub(crate) uses_fragment_barycentric: bool,
    /// Whether the module declares `ExecutionMode SignedZeroInfNanPreserve` (4461)
    /// for 32-bit floats.
    pub(crate) uses_signed_zero_inf_nan_preserve_f32: bool,
    /// Whether the module declares `ExecutionMode DenormFlushToZero` (4460)
    /// for 32-bit floats.
    pub(crate) uses_denorm_flush_to_zero_f32: bool,
    /// Whether the module declares `Capability SampledCubeArray` (42).
    pub(crate) uses_cube_array: bool,
    /// Whether the module declares `Capability ImageGatherExtended` (25).
    pub(crate) uses_gather_extended: bool,
    /// Whether the module declares `Capability MinLod` (45).
    pub(crate) uses_min_lod: bool,
    /// Whether the module declares `Capability Int64ImageEXT` (5016).
    pub(crate) uses_image_int64_atomics: bool,
    /// Whether the module declares `Capability StorageImageReadWithoutFormat` (55).
    pub(crate) uses_storage_image_read_without_format: bool,
    /// Whether the module declares `Capability ClipDistance` (32).
    pub(crate) uses_clip_distance: bool,
    /// Whether the module declares `Capability CullDistance` (33).
    pub(crate) uses_cull_distance: bool,
    /// Whether the module declares `Capability MultiViewport` (57).
    pub(crate) uses_multi_viewport: bool,
    /// Whether the module declares `Capability ShaderLayer` (69).
    pub(crate) uses_shader_layer: bool,
    /// Whether the module declares `Capability ShaderViewportIndex` (70).
    pub(crate) uses_shader_viewport_index: bool,
    /// Whether the module declares legacy `Capability ShaderViewportIndexLayerEXT` (5254).
    pub(crate) uses_shader_viewport_index_layer_ext: bool,
    /// `(variable, array_len)` for each `BuiltIn ClipDistance` variable/member;
    /// `None` means unsized or non-constant length (fail-closed).
    clip_distances: Vec<(u32, Option<u32>)>,
    /// `(variable, array_len)` for each `BuiltIn CullDistance` variable/member;
    /// `None` means unsized or non-constant length (fail-closed).
    cull_distances: Vec<(u32, Option<u32>)>,
    /// The array-typed `Output` variables of the shapes RFC 0014 section 5.8
    /// counts against a mesh stage's output memory.
    mesh_outputs: Vec<MeshOutput>,
    /// The `Workgroup` variables whose size the scan recognises, as
    /// `(variable, bytes)` (RFC 0014 section 5.9).
    workgroup_variables: Vec<(u32, u64)>,
    /// The `Workgroup` variables whose type the scan cannot size (a bool, a
    /// matrix, a runtime array, a struct member it cannot walk): a mesh
    /// pipeline naming one is refused as `mesh shared memory` rather than
    /// sized by a guess (RFC 0014 section 5.9).
    workgroup_unsized: Vec<u32>,
}

/// The execution modes a `MeshEXT` entry point declares (RFC 0014 section
/// 7.3 row 4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MeshModes {
    /// `OutputVertices`, the maximum vertex count.
    vertices: Option<u32>,
    /// `OutputPrimitivesEXT`, the maximum primitive count.
    primitives: Option<u32>,
    /// `OutputTrianglesEXT`.
    triangles: bool,
}

/// One array-typed `Output` variable's share of a mesh stage's output memory
/// (RFC 0014 section 5.8, Vulkan's *Mesh Shader Output*): the effective scalar
/// attributes per vertex and per primitive that one element of it takes. A
/// custom attribute takes four scalars per effective location, a built-in its
/// own scalar count, and the primitive index arrays none. A variable whose
/// type the scan does not recognise is left out, so the sum is a lower bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MeshOutput {
    variable: u32,
    per_vertex: u32,
    per_primitive: u32,
}

/// What the host reads of one `MeshEXT` entry point (RFC 0014 section 7.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MeshShape {
    /// The effective `LocalSize`, when static.
    pub(crate) local_size: Option<[u32; 3]>,
    /// `OutputVertices`.
    pub(crate) output_vertices: u32,
    /// `OutputPrimitivesEXT`.
    pub(crate) output_primitives: u32,
    /// Effective scalar per-vertex output attributes (`n_v`).
    pub(crate) per_vertex_scalars: u32,
    /// Effective scalar per-primitive output attributes (`n_p`).
    pub(crate) per_primitive_scalars: u32,
    /// The bytes of `Workgroup` storage the entry point lists (RFC 0014
    /// section 5.9): the shared memory `maxMeshSharedMemorySize` bounds.
    pub(crate) shared_bytes: u64,
    /// The entry point lists a `Workgroup` variable whose type the scan
    /// cannot size, so `shared_bytes` does not bound the module's shared
    /// memory and the pipeline is refused as `mesh shared memory`.
    pub(crate) shared_unsized: bool,
}

/// One `OpEntryPoint`: its execution model, its id, its name, the ids of the
/// variables it lists as its interface, and its optional `LocalSize`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct EntryPoint {
    id: u32,
    model: u32,
    name: String,
    interface: Vec<u32>,
    local_size: Option<[u32; 3]>,
    mesh: MeshModes,
}

/// The string operand starting at `words[0]`, and how many words it takes
/// (the text and its null byte, padded to a whole word).
fn string(words: &[u32]) -> Option<(String, usize)> {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let end = bytes.iter().position(|&byte| byte == 0)?;
    let text = String::from_utf8(bytes[..end].to_vec()).ok()?;
    Some((text, (end + 1).div_ceil(4)))
}

/// The export wrapper's tests are in `shaders_tests.rs`: hand-written modules,
/// each run before and after by a small interpreter.
#[cfg(test)]
#[path = "../shaders_tests.rs"]
mod tests;
