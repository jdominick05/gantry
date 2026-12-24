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

use std::collections::{HashMap, HashSet};

use ash::vk;
use gantry_host_api::descriptor::CompareOp;
use gantry_host_api::device::{is_supported_sample_count, A8Path};
use gantry_host_api::pipeline::{
    check_depth_bias, check_depth_bounds_format, check_render_target_slots, check_stencil_format,
    check_vertex_bindings, BlendFactor, BlendOp, BlendState, ColorWriteMask, ComputePipelineDesc,
    ConservativeRaster, CullMode, DepthBias, FillMode, FrontFace, GraphicsPipelineDesc,
    GraphicsPipelineDescEx, PrimitiveTopology, RenderTargetState, ShaderCode, ShaderDesc,
    ShaderStage, StencilFaceState, StencilOp, StencilState, VertexFormat, VertexInputRate,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{GpuError, GpuResult};

use super::a8::A8_BLENDING;
use super::roots::{Member, RootLayout};
use super::textures::{a8_storage_format, vk_format};
use crate::context::{
    plan_subgroup_size, SubgroupSizeCapabilities, SubgroupSizeOps, SubgroupSizePlan,
    SubgroupSizeRefusal,
};
use gfx10_spv::spirv::TextureReflection;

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

/// Map a core SPIR-V `GroupNonUniform*` capability (`61..=68`) to its
/// required `VkSubgroupFeatureFlags`.
fn subgroup_capability_flags(capability: u32) -> Option<vk::SubgroupFeatureFlags> {
    match capability {
        61 => Some(vk::SubgroupFeatureFlags::BASIC),
        62 => Some(vk::SubgroupFeatureFlags::VOTE),
        63 => Some(vk::SubgroupFeatureFlags::ARITHMETIC),
        64 => Some(vk::SubgroupFeatureFlags::BALLOT),
        65 => Some(vk::SubgroupFeatureFlags::SHUFFLE),
        66 => Some(vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE),
        67 => Some(vk::SubgroupFeatureFlags::CLUSTERED),
        68 => Some(vk::SubgroupFeatureFlags::QUAD),
        _ => None,
    }
}

/// Legacy KHR subgroup capabilities (`SubgroupBallotKHR`, `SubgroupVoteKHR`)
/// remain refused on `VkHost`.
fn is_legacy_subgroup_capability(capability: u32) -> bool {
    matches!(capability, 4423 | 4431)
}

/// `SubgroupSize`, `SubgroupLocalInvocationId` and the `Subgroup*Mask`
/// built-ins: return the exact `VkSubgroupFeatureFlags` they require.
fn subgroup_built_in_flags(built_in: u32) -> vk::SubgroupFeatureFlags {
    match built_in {
        36 | 41 => vk::SubgroupFeatureFlags::BASIC,
        4416..=4420 => vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::BALLOT,
        _ => vk::SubgroupFeatureFlags::empty(),
    }
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Type {
    Int {
        width: u32,
        signed: bool,
    },
    Float {
        width: u32,
    },
    Vector {
        component: u32,
        count: u32,
    },
    Image {
        dim: u32,
        sampled: u32,
    },
    Sampler,
    Bool,
    /// `OpTypeArray`: the element type and the id of the length constant.
    Array {
        element: u32,
        length: u32,
    },
    RuntimeArray(u32),
    Pointer {
        storage: u32,
        pointee: u32,
    },
    Other,
}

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

impl Module {
    /// Scan `words`; `InvalidArgument("malformed spir-v")` when they are not
    /// a whole SPIR-V module of a version Vulkan 1.3 consumes.
    pub(crate) fn scan(words: &[u32]) -> GpuResult<Self> {
        const MALFORMED: GpuError = GpuError::InvalidArgument("malformed spir-v");
        if words.len() < 5 || words[0] != MAGIC {
            return Err(MALFORMED);
        }
        if words[1] > MAX_VERSION || words[1] & 0xFF00_00FF != 0 {
            return Err(MALFORMED);
        }
        let mut module = Module::default();
        let mut types: HashMap<u32, Type> = HashMap::new();
        let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut blocks: Vec<u32> = Vec::new();
        let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
        // Target -> (set, binding), each when decorated.
        let mut bound: HashMap<u32, (Option<u32>, Option<u32>)> = HashMap::new();
        let mut variables: Vec<(u32, u32, u32)> = Vec::new();
        // Variable -> `Location`, and the variables placed at a `Component`.
        let mut locations: HashMap<u32, u32> = HashMap::new();
        let mut components: Vec<u32> = Vec::new();
        // `OpGroupDecorate`: a decoration group and the ids it decorates.
        let mut groups: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut local_sizes: HashMap<u32, [u32; 3]> = HashMap::new();
        let mut local_size_ids: HashMap<u32, [u32; 3]> = HashMap::new();
        let mut mesh_modes: HashMap<u32, MeshModes> = HashMap::new();
        // The decorations a mesh output's size reads: `BuiltIn` and
        // `PerPrimitiveEXT` on a variable or on a struct member, and a
        // member's `Location`.
        let mut built_ins: HashMap<u32, u32> = HashMap::new();
        let mut member_built_ins: HashMap<(u32, u32), u32> = HashMap::new();
        let mut per_primitive: HashSet<u32> = HashSet::new();
        let mut member_per_primitive: HashSet<(u32, u32)> = HashSet::new();
        let mut member_locations: HashSet<(u32, u32)> = HashSet::new();
        let mut workgroup_size_ids: Vec<u32> = Vec::new();
        let mut u32_constants: HashMap<u32, u32> = HashMap::new();
        let mut constant_ids: HashSet<u32> = HashSet::new();
        let mut composite_constants: HashMap<u32, [u32; 3]> = HashMap::new();
        let mut result_types: HashMap<u32, u32> = HashMap::new();
        let mut dynamic_broadcast_candidates: Vec<u32> = Vec::new();
        let mut extended_type_candidates: Vec<u32> = Vec::new();
        let mut all_equal_value_candidates: Vec<u32> = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            if count == 0 || at + count > words.len() {
                return Err(MALFORMED);
            }
            let opcode = words[at] & 0xFFFF;
            let operands = &words[at + 1..at + count];
            let operand = |index: usize| operands.get(index).copied().ok_or(MALFORMED);
            match opcode {
                OP_CAPABILITY => {
                    let cap = operand(0)?;
                    match cap {
                        5379 => module.uses_demote = true,
                        5284 => module.uses_fragment_barycentric = true,
                        45 => module.uses_cube_array = true,
                        25 => module.uses_gather_extended = true,
                        42 => module.uses_min_lod = true,
                        CAPABILITY_INT64_IMAGE_EXT => module.uses_image_int64_atomics = true,
                        CAPABILITY_STORAGE_IMAGE_READ_WITHOUT_FORMAT => {
                            module.uses_storage_image_read_without_format = true;
                        }
                        CAPABILITY_CLIP_DISTANCE => module.uses_clip_distance = true,
                        CAPABILITY_CULL_DISTANCE => module.uses_cull_distance = true,
                        CAPABILITY_MULTI_VIEWPORT => module.uses_multi_viewport = true,
                        CAPABILITY_SHADER_LAYER => module.uses_shader_layer = true,
                        CAPABILITY_SHADER_VIEWPORT_INDEX => {
                            module.uses_shader_viewport_index = true
                        }
                        CAPABILITY_SHADER_VIEWPORT_INDEX_LAYER_EXT => {
                            module.uses_shader_viewport_index_layer_ext = true;
                        }
                        _ if is_legacy_subgroup_capability(cap) => {
                            module.legacy_subgroup_capability = true;
                        }
                        _ => {
                            if let Some(flags) = subgroup_capability_flags(cap) {
                                module.subgroup_ops |= flags;
                            }
                        }
                    }
                }
                OP_ENTRY_POINT => {
                    let rest = operands.get(2..).unwrap_or(&[]);
                    let (name, used) = string(rest).ok_or(MALFORMED)?;
                    module.entry_points.push(EntryPoint {
                        id: operand(1)?,
                        model: operand(0)?,
                        name,
                        interface: rest[used..].to_vec(),
                        local_size: None,
                        mesh: MeshModes::default(),
                    });
                }
                OP_EXECUTION_MODE => {
                    let entry = operand(0)?;
                    match operand(1)? {
                        EXECUTION_MODE_LOCAL_SIZE => {
                            let size = [operand(2)?, operand(3)?, operand(4)?];
                            local_sizes.insert(entry, size);
                        }
                        EXECUTION_MODE_OUTPUT_VERTICES => {
                            mesh_modes.entry(entry).or_default().vertices = Some(operand(2)?);
                        }
                        EXECUTION_MODE_OUTPUT_PRIMITIVES_EXT => {
                            mesh_modes.entry(entry).or_default().primitives = Some(operand(2)?);
                        }
                        EXECUTION_MODE_OUTPUT_TRIANGLES_EXT => {
                            mesh_modes.entry(entry).or_default().triangles = true;
                        }
                        _ => {}
                    }
                }
                OP_EXECUTION_MODE_ID => {
                    let entry = operand(0)?;
                    if operand(1)? == EXECUTION_MODE_LOCAL_SIZE_ID {
                        let ids = [operand(2)?, operand(3)?, operand(4)?];
                        local_size_ids.insert(entry, ids);
                    }
                }
                OP_TYPE_BOOL => {
                    types.insert(operand(0)?, Type::Bool);
                }
                OP_TYPE_ARRAY => {
                    let ty = Type::Array {
                        element: operand(1)?,
                        length: operand(2)?,
                    };
                    types.insert(operand(0)?, ty);
                }
                OP_TYPE_INT => {
                    let ty = Type::Int {
                        width: operand(1)?,
                        signed: operand(2)? != 0,
                    };
                    types.insert(operand(0)?, ty);
                }
                OP_TYPE_FLOAT => {
                    types.insert(operand(0)?, Type::Float { width: operand(1)? });
                }
                OP_TYPE_VECTOR => {
                    let ty = Type::Vector {
                        component: operand(1)?,
                        count: operand(2)?,
                    };
                    types.insert(operand(0)?, ty);
                }
                OP_TYPE_IMAGE => {
                    let ty = Type::Image {
                        dim: operand(2)?,
                        sampled: operand(6)?,
                    };
                    types.insert(operand(0)?, ty);
                }
                OP_TYPE_SAMPLER => {
                    types.insert(operand(0)?, Type::Sampler);
                }
                OP_TYPE_RUNTIME_ARRAY => {
                    types.insert(operand(0)?, Type::RuntimeArray(operand(1)?));
                }
                OP_TYPE_STRUCT => {
                    types.insert(operand(0)?, Type::Other);
                    structs.insert(operand(0)?, operands[1..].to_vec());
                }
                OP_TYPE_POINTER => {
                    let ty = Type::Pointer {
                        storage: operand(1)?,
                        pointee: operand(2)?,
                    };
                    types.insert(operand(0)?, ty);
                }
                OP_CONSTANT => {
                    let ty = operand(0)?;
                    let id = operand(1)?;
                    constant_ids.insert(id);
                    result_types.insert(id, ty);
                    if let Some(&Type::Int { width: 32, .. }) = types.get(&ty) {
                        u32_constants.insert(id, operand(2)?);
                    }
                }
                OP_CONSTANT_COMPOSITE => {
                    let ty = operand(0)?;
                    let id = operand(1)?;
                    constant_ids.insert(id);
                    result_types.insert(id, ty);
                    if operands.len() == 5 {
                        composite_constants.insert(id, [operands[2], operands[3], operands[4]]);
                    }
                }
                OP_VARIABLE => {
                    let ty = operand(0)?;
                    let id = operand(1)?;
                    variables.push((id, ty, operand(2)?));
                    result_types.insert(id, ty);
                }
                OP_FUNCTION | OP_FUNCTION_PARAMETER => {
                    if operands.len() >= 2 {
                        result_types.insert(operands[1], operands[0]);
                    }
                }
                OP_LOAD
                | OP_ACCESS_CHAIN
                | OP_IN_BOUNDS_ACCESS_CHAIN
                | OP_VECTOR_SHUFFLE
                | OP_COMPOSITE_CONSTRUCT
                | OP_COMPOSITE_EXTRACT
                | OP_COMPOSITE_INSERT
                | OP_SPEC_CONSTANT_OP => {
                    if operands.len() >= 2 {
                        result_types.insert(operands[1], operands[0]);
                    }
                }
                OP_GROUP_NON_UNIFORM_ALL_EQUAL => {
                    let ty = operand(0)?;
                    let id = operand(1)?;
                    result_types.insert(id, ty);
                    all_equal_value_candidates.push(operand(3)?);
                }
                OP_GROUP_NON_UNIFORM_BROADCAST => {
                    let ty = operand(0)?;
                    let id = operand(1)?;
                    result_types.insert(id, ty);
                    extended_type_candidates.push(ty);
                    dynamic_broadcast_candidates.push(operand(4)?);
                }
                OP_GROUP_NON_UNIFORM_QUAD_BROADCAST => {
                    let ty = operand(0)?;
                    let id = operand(1)?;
                    result_types.insert(id, ty);
                    extended_type_candidates.push(ty);
                    dynamic_broadcast_candidates.push(operand(4)?);
                    module.subgroup_ops |= vk::SubgroupFeatureFlags::QUAD;
                }
                OP_GROUP_NON_UNIFORM_QUAD_SWAP => {
                    let ty = operand(0)?;
                    let id = operand(1)?;
                    result_types.insert(id, ty);
                    extended_type_candidates.push(ty);
                    module.subgroup_ops |= vk::SubgroupFeatureFlags::QUAD;
                }
                OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                | OP_GROUP_NON_UNIFORM_SHUFFLE..=OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                | OP_GROUP_NON_UNIFORM_I_ADD..=OP_GROUP_NON_UNIFORM_BITWISE_XOR => {
                    let ty = operand(0)?;
                    let id = operand(1)?;
                    result_types.insert(id, ty);
                    extended_type_candidates.push(ty);
                }
                OP_DECORATE => {
                    let target = operand(0)?;
                    match operand(1)? {
                        DECORATION_BLOCK => blocks.push(target),
                        DECORATION_BUILT_IN => {
                            let built_in = operand(2)?;
                            built_ins.insert(target, built_in);
                            if built_in == BUILTIN_WORKGROUP_SIZE {
                                workgroup_size_ids.push(target);
                            }
                            module.subgroup_ops |= subgroup_built_in_flags(built_in);
                        }
                        DECORATION_LOCATION => {
                            locations.insert(target, operand(2)?);
                        }
                        DECORATION_COMPONENT => components.push(target),
                        DECORATION_PER_PRIMITIVE_EXT => {
                            per_primitive.insert(target);
                        }
                        DECORATION_DESCRIPTOR_SET => {
                            bound.entry(target).or_default().0 = Some(operand(2)?);
                        }
                        DECORATION_BINDING => {
                            bound.entry(target).or_default().1 = Some(operand(2)?)
                        }
                        _ => {}
                    }
                }
                OP_GROUP_DECORATE => groups.push((operand(0)?, operands[1..].to_vec())),
                OP_MEMBER_DECORATE => match operand(2)? {
                    DECORATION_OFFSET => {
                        offsets.insert((operand(0)?, operand(1)?), operand(3)?);
                    }
                    DECORATION_BUILT_IN => {
                        member_built_ins.insert((operand(0)?, operand(1)?), operand(3)?);
                        module.subgroup_ops |= subgroup_built_in_flags(operand(3)?);
                    }
                    DECORATION_LOCATION => {
                        member_locations.insert((operand(0)?, operand(1)?));
                    }
                    DECORATION_PER_PRIMITIVE_EXT => {
                        member_per_primitive.insert((operand(0)?, operand(1)?));
                    }
                    _ => {}
                },
                _ => {
                    // Other instructions with `<result type> <result id>` can still feed
                    // `OpGroupNonUniformAllEqual`.
                    if operands.len() >= 2 && types.contains_key(&operands[0]) {
                        result_types.insert(operands[1], operands[0]);
                    }
                }
            }
            at += count;
        }

        // A `Location` or `Component` that arrives through a decoration group
        // is the target's own (the group id carries it until applied), so a
        // grouped output is read like any other and `check_outputs` sees it.
        for (group, targets) in &groups {
            let place = locations.get(group).copied();
            let placed = components.contains(group);
            for &target in targets {
                if let Some(place) = place {
                    locations.entry(target).or_insert(place);
                }
                if placed {
                    components.push(target);
                }
            }
        }

        let member = |ty: u32| match types.get(&ty) {
            Some(Type::Int {
                width: 32,
                signed: false,
            }) => Some(Member::U32),
            Some(&Type::Vector { component, count }) if member_is_u32(&types, component) => {
                match count {
                    2 => Some(Member::UVec2),
                    4 => Some(Member::UVec4),
                    _ => None,
                }
            }
            _ => None,
        };
        let pointee = |pointer: u32| match types.get(&pointer) {
            Some(&Type::Pointer { storage, pointee }) => Some((storage, pointee)),
            _ => None,
        };
        // Element type behind a `UniformConstant` runtime-array pointer.
        let element = |pointer: u32| match pointee(pointer) {
            Some((STORAGE_UNIFORM_CONSTANT, array)) => match types.get(&array) {
                Some(&Type::RuntimeArray(element)) => types.get(&element).copied(),
                _ => None,
            },
            _ => None,
        };

        // The fragment outputs RFC 0011 section 6.5 checks: a scalar or
        // vector of one numeric class at a plain `Location`.
        for &(variable, pointer, storage) in &variables {
            if storage != STORAGE_OUTPUT || components.contains(&variable) {
                continue;
            }
            let (Some(&location), Some((_, ty))) = (locations.get(&variable), pointee(pointer))
            else {
                continue;
            };
            let class_of = |ty: u32| match types.get(&ty) {
                Some(Type::Float { .. }) => Some(OutputClass::Float),
                Some(Type::Int { signed: false, .. }) => Some(OutputClass::Uint),
                Some(Type::Int { signed: true, .. }) => Some(OutputClass::Sint),
                _ => None,
            };
            let (class, count) = match types.get(&ty) {
                Some(&Type::Vector { component, count }) => (class_of(component), count),
                _ => (class_of(ty), 1),
            };
            if let Some(class) = class {
                module.outputs.push(Output {
                    variable,
                    location,
                    class,
                    components: count,
                });
            }
        }

        for &(_, pointer, storage) in &variables {
            if storage != STORAGE_PUSH_CONSTANT {
                continue;
            }
            let block = pointee(pointer).and_then(|(_, block)| {
                let members = structs.get(&block).filter(|_| blocks.contains(&block))?;
                members
                    .iter()
                    .enumerate()
                    .map(|(index, &ty)| Some((*offsets.get(&(block, index as u32))?, member(ty)?)))
                    .collect::<Option<Vec<_>>>()
            });
            module.push_blocks.push(block);
        }

        module.bindings_fixed = bound.iter().all(|(target, &decorations)| {
            let Some(&(_, pointer, _)) = variables.iter().find(|variable| variable.0 == *target)
            else {
                return false;
            };
            match decorations {
                (Some(TextureReflection::SET), Some(TextureReflection::IMAGE_BINDING)) => matches!(
                    element(pointer),
                    Some(Type::Image { dim, sampled: 1 }) if dim != DIM_BUFFER && dim != DIM_SUBPASS_DATA
                ),
                (Some(TextureReflection::SET), Some(TextureReflection::SAMPLER_BINDING)) => {
                    element(pointer) == Some(Type::Sampler)
                }
                (Some(TextureReflection::SET), Some(TextureReflection::STORAGE_IMAGE_BINDING)) => {
                    matches!(
                        element(pointer),
                        Some(Type::Image { dim, sampled: 2 })
                            if dim != DIM_BUFFER && dim != DIM_SUBPASS_DATA
                    )
                }
                _ => false,
            }
        });
        module.texture_set = !bound.is_empty();
        module.uses_dynamic_subgroup_broadcast = dynamic_broadcast_candidates
            .iter()
            .any(|id| !constant_ids.contains(id));
        let is_extended_type = |ty_id: u32| {
            let scalar = match types.get(&ty_id) {
                Some(&Type::Vector { component, .. }) => component,
                _ => ty_id,
            };
            match types.get(&scalar) {
                Some(&Type::Int { width, .. }) => width != 32,
                Some(&Type::Float { width }) => width != 32,
                _ => false,
            }
        };
        module.uses_subgroup_extended_types = extended_type_candidates
            .iter()
            .copied()
            .chain(
                all_equal_value_candidates
                    .iter()
                    .filter_map(|val| result_types.get(val).copied()),
            )
            .any(is_extended_type);

        let resolve_const_triple = |ids: [u32; 3]| -> Option<[u32; 3]> {
            Some([
                *u32_constants.get(&ids[0])?,
                *u32_constants.get(&ids[1])?,
                *u32_constants.get(&ids[2])?,
            ])
        };
        let workgroup_size = if let Some(&ws_id) = workgroup_size_ids.first() {
            Some(
                composite_constants
                    .get(&ws_id)
                    .copied()
                    .and_then(resolve_const_triple),
            )
        } else {
            None
        };
        // RFC 0014 section 5.8: each array-typed `Output` variable's effective
        // scalar attributes per vertex and per primitive.
        let length_of = |id: u32| u32_constants.get(&id).copied();
        // Scalars of a built-in's value: 32-bit scalars and vectors, a bool
        // as one, and arrays of those.
        fn built_in_scalars(
            types: &HashMap<u32, Type>,
            length_of: &dyn Fn(u32) -> Option<u32>,
            ty: u32,
        ) -> Option<u32> {
            match types.get(&ty)? {
                Type::Bool => Some(1),
                Type::Int { width: 32, .. } | Type::Float { width: 32 } => Some(1),
                &Type::Vector { component, count } => match types.get(&component)? {
                    Type::Int { width: 32, .. } | Type::Float { width: 32 } => Some(count),
                    _ => None,
                },
                &Type::Array { element, length } => {
                    built_in_scalars(types, length_of, element)?.checked_mul(length_of(length)?)
                }
                _ => None,
            }
        }
        // Effective locations of a custom attribute's value: a 32-bit scalar
        // or vector of at most four components takes one, an array of them
        // one per element.
        fn effective_locations(
            types: &HashMap<u32, Type>,
            length_of: &dyn Fn(u32) -> Option<u32>,
            ty: u32,
        ) -> Option<u32> {
            match types.get(&ty)? {
                Type::Int { width: 32, .. } | Type::Float { width: 32 } => Some(1),
                &Type::Vector { component, count } if count <= 4 => match types.get(&component)? {
                    Type::Int { width: 32, .. } | Type::Float { width: 32 } => Some(1),
                    _ => None,
                },
                &Type::Array { element, length } => {
                    effective_locations(types, length_of, element)?.checked_mul(length_of(length)?)
                }
                _ => None,
            }
        }
        for &(variable, pointer, storage) in &variables {
            if storage != STORAGE_OUTPUT {
                continue;
            }
            let Some((_, array)) = pointee(pointer) else {
                continue;
            };
            let Some(&Type::Array { element, .. }) = types.get(&array) else {
                continue;
            };
            let var_primitive = per_primitive.contains(&variable);
            let (mut per_vertex, mut per_prim) = (0u32, 0u32);
            let mut add = |primitive: bool, scalars: u32| {
                if primitive {
                    per_prim = per_prim.saturating_add(scalars);
                } else {
                    per_vertex = per_vertex.saturating_add(scalars);
                }
            };
            let recognised = if let Some(&built_in) = built_ins.get(&variable) {
                match built_in {
                    BUILTIN_PRIMITIVE_POINT_INDICES_EXT
                    | BUILTIN_PRIMITIVE_LINE_INDICES_EXT
                    | BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT => Some(()),
                    _ => built_in_scalars(&types, &length_of, element)
                        .map(|scalars| add(var_primitive, scalars)),
                }
            } else if locations.contains_key(&variable) {
                effective_locations(&types, &length_of, element)
                    .map(|count| add(var_primitive, count.saturating_mul(4)))
            } else if let Some(members) = structs.get(&element) {
                // A block: each member is a built-in or a located attribute,
                // placed per vertex or per primitive by its own decoration or
                // the variable's.
                members.iter().enumerate().try_for_each(|(index, &ty)| {
                    let key = (element, index as u32);
                    let primitive = var_primitive || member_per_primitive.contains(&key);
                    let scalars = if let Some(&built_in) = member_built_ins.get(&key) {
                        match built_in {
                            BUILTIN_PRIMITIVE_POINT_INDICES_EXT
                            | BUILTIN_PRIMITIVE_LINE_INDICES_EXT
                            | BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT => Some(0),
                            _ => built_in_scalars(&types, &length_of, ty),
                        }
                    } else if member_locations.contains(&key) {
                        effective_locations(&types, &length_of, ty)
                            .map(|count| count.saturating_mul(4))
                    } else {
                        None
                    }?;
                    add(primitive, scalars);
                    Some(())
                })
            } else {
                None
            };
            if recognised.is_some() {
                module.mesh_outputs.push(MeshOutput {
                    variable,
                    per_vertex,
                    per_primitive: per_prim,
                });
            }
        }
        // `BuiltIn ClipDistance` (3) and `CullDistance` (4) array lengths
        // across standalone `Input`/`Output` variables, `Block` structs, and
        // `MeshEXT` per-vertex arrays; non-constant or unsized shapes record
        // `None` so limit checking fails closed.
        let scalar_f32_array_len = |ty: u32| -> Option<u32> {
            let Some(&Type::Array { element, length }) = types.get(&ty) else {
                return None;
            };
            if types.get(&element) == Some(&Type::Float { width: 32 }) {
                length_of(length).filter(|&n| n > 0)
            } else {
                None
            }
        };
        let standalone_distance_len = |ty: u32| -> Option<u32> {
            let Some(&Type::Array { element, length }) = types.get(&ty) else {
                return None;
            };
            match types.get(&element) {
                Some(&Type::Float { width: 32 }) => length_of(length).filter(|&n| n > 0),
                Some(&Type::Array {
                    element: inner,
                    length: inner_len,
                }) if types.get(&inner) == Some(&Type::Float { width: 32 }) => {
                    length_of(inner_len).filter(|&n| n > 0)
                }
                _ => None,
            }
        };
        for &(variable, pointer, storage) in &variables {
            if storage != STORAGE_OUTPUT && storage != STORAGE_INPUT {
                continue;
            }
            let Some((_, ty)) = pointee(pointer) else {
                continue;
            };
            if let Some(&built_in) = built_ins.get(&variable) {
                match built_in {
                    BUILTIN_CLIP_DISTANCE => module
                        .clip_distances
                        .push((variable, standalone_distance_len(ty))),
                    BUILTIN_CULL_DISTANCE => module
                        .cull_distances
                        .push((variable, standalone_distance_len(ty))),
                    _ => {}
                }
            }
            let block_id = if structs.contains_key(&ty) {
                Some(ty)
            } else if let Some(&Type::Array { element, .. }) = types.get(&ty) {
                structs.contains_key(&element).then_some(element)
            } else {
                None
            };
            if let Some(block_id) = block_id {
                if let Some(members) = structs.get(&block_id) {
                    for (index, &member_ty) in members.iter().enumerate() {
                        match member_built_ins.get(&(block_id, index as u32)).copied() {
                            Some(BUILTIN_CLIP_DISTANCE) => module
                                .clip_distances
                                .push((variable, scalar_f32_array_len(member_ty))),
                            Some(BUILTIN_CULL_DISTANCE) => module
                                .cull_distances
                                .push((variable, scalar_f32_array_len(member_ty))),
                            _ => {}
                        }
                    }
                }
            }
        }
        // Shared memory (RFC 0014 section 5.9): every `Workgroup` variable
        // of a type the scan can size, in bytes.
        fn type_bytes(
            types: &HashMap<u32, Type>,
            structs: &HashMap<u32, Vec<u32>>,
            length_of: &dyn Fn(u32) -> Option<u32>,
            ty: u32,
        ) -> Option<u64> {
            match types.get(&ty) {
                Some(&Type::Int { width, .. } | &Type::Float { width }) => {
                    Some(u64::from(width.div_ceil(8)))
                }
                Some(&Type::Vector { component, count }) => Some(
                    type_bytes(types, structs, length_of, component)?
                        .saturating_mul(u64::from(count)),
                ),
                Some(&Type::Array { element, length }) => Some(
                    type_bytes(types, structs, length_of, element)?
                        .saturating_mul(u64::from(length_of(length)?)),
                ),
                _ => structs.get(&ty).and_then(|members| {
                    members.iter().try_fold(0u64, |sum, &member| {
                        Some(sum.saturating_add(type_bytes(types, structs, length_of, member)?))
                    })
                }),
            }
        }
        for &(variable, pointer, storage) in &variables {
            if storage != STORAGE_WORKGROUP {
                continue;
            }
            let bytes =
                pointee(pointer).and_then(|(_, ty)| type_bytes(&types, &structs, &length_of, ty));
            match bytes {
                Some(bytes) => module.workgroup_variables.push((variable, bytes)),
                // Never silently skipped: `mesh_shape` reports it and the
                // pipeline check refuses it by name.
                None => module.workgroup_unsized.push(variable),
            }
        }
        for entry in &mut module.entry_points {
            entry.mesh = mesh_modes.get(&entry.id).copied().unwrap_or_default();
            entry.local_size = if let Some(ws) = workgroup_size {
                ws
            } else if let Some(&ids) = local_size_ids.get(&entry.id) {
                resolve_const_triple(ids)
            } else {
                local_sizes.get(&entry.id).copied()
            };
        }
        Ok(module)
    }

    /// Effective compute workgroup size `[lx, ly, lz]` declared via
    /// `BuiltIn WorkgroupSize`, `OpExecutionModeId LocalSizeId`, or
    /// `OpExecutionMode LocalSize`, when statically determinable.
    pub(crate) fn local_size(&self, model: u32, entry_point: &str) -> Option<[u32; 3]> {
        self.entry_points
            .iter()
            .find(|entry| entry.model == model && entry.name == entry_point)
            .and_then(|entry| entry.local_size)
    }

    /// (RFC 0014 section 7.3 rows 4 to 7) What `entry_point` declares as a
    /// `MeshEXT` stage. An entry point the module does not have is
    /// `InvalidArgument("shader entry point")`, as [`Module::check`] answers;
    /// one that is not a `MeshEXT` entry point, or lacks `OutputVertices`,
    /// `OutputPrimitivesEXT` or `OutputTrianglesEXT`, is
    /// `Unsupported("mesh shader module")`.
    ///
    /// The output attributes are summed over the `Output` variables the entry
    /// point's interface lists whose type the scan recognises (a custom
    /// attribute at a `Location`, a built-in, or a block of them, each an
    /// array over the vertices or primitives); a variable of another shape is
    /// left out, so the sums are lower bounds.
    pub(crate) fn mesh_shape(&self, entry_point: &str) -> GpuResult<MeshShape> {
        let mut named = self
            .entry_points
            .iter()
            .filter(|entry| entry.name == entry_point)
            .peekable();
        if named.peek().is_none() {
            return Err(GpuError::InvalidArgument("shader entry point"));
        }
        let entry = named
            .find(|entry| entry.model == MESH_MODEL)
            .ok_or(GpuError::Unsupported("mesh shader module"))?;
        let (Some(output_vertices), Some(output_primitives), true) = (
            entry.mesh.vertices,
            entry.mesh.primitives,
            entry.mesh.triangles,
        ) else {
            return Err(GpuError::Unsupported("mesh shader module"));
        };
        let (mut per_vertex_scalars, mut per_primitive_scalars) = (0u32, 0u32);
        for output in self
            .mesh_outputs
            .iter()
            .filter(|output| entry.interface.contains(&output.variable))
        {
            per_vertex_scalars = per_vertex_scalars.saturating_add(output.per_vertex);
            per_primitive_scalars = per_primitive_scalars.saturating_add(output.per_primitive);
        }
        let shared_bytes = self
            .workgroup_variables
            .iter()
            .filter(|(variable, _)| entry.interface.contains(variable))
            .fold(0u64, |sum, &(_, bytes)| sum.saturating_add(bytes));
        let shared_unsized = self
            .workgroup_unsized
            .iter()
            .any(|variable| entry.interface.contains(variable));
        Ok(MeshShape {
            local_size: entry.local_size,
            output_vertices,
            output_primitives,
            per_vertex_scalars,
            per_primitive_scalars,
            shared_bytes,
            shared_unsized,
        })
    }

    /// The subgroup operations this module requires, for the shared exact
    /// subgroup-width decision (RFC 0024).
    pub(crate) fn subgroup_size_ops(&self) -> SubgroupSizeOps {
        SubgroupSizeOps {
            operations: self.subgroup_ops,
            broadcast_dynamic_id: self.uses_dynamic_subgroup_broadcast,
        }
    }

    /// RFC 0008 section 6.3 for one stage: the entry point, the push block
    /// against `layout`, the bindings, then subgroup capability and stage support.
    pub(crate) fn check(
        &self,
        model: u32,
        entry_point: &str,
        layout: &RootLayout,
        subgroup_caps: &SubgroupCaps,
    ) -> GpuResult<()> {
        let entry = self
            .entry_points
            .iter()
            .any(|entry| entry.model == model && entry.name == entry_point);
        if !entry {
            return Err(GpuError::InvalidArgument("shader entry point"));
        }
        let expected = layout.members();
        if !matches!(self.push_blocks.as_slice(), [Some(members)] if *members == expected) {
            return Err(GpuError::InvalidArgument(
                "shader root fields do not match the root signature",
            ));
        }
        if !self.bindings_fixed {
            return Err(GpuError::Unsupported(
                "shader declares a descriptor binding",
            ));
        }
        if self.legacy_subgroup_capability {
            return Err(GpuError::Unsupported("subgroup operations"));
        }
        if self.uses_dynamic_subgroup_broadcast && !subgroup_caps.subgroup_broadcast_dynamic_id {
            return Err(GpuError::Unsupported("subgroup operations"));
        }
        if self.uses_subgroup_extended_types && !subgroup_caps.shader_subgroup_extended_types {
            return Err(GpuError::Unsupported("subgroup operations"));
        }
        if !self.subgroup_ops.is_empty() {
            let stage = match model {
                VERTEX_MODEL => vk::ShaderStageFlags::VERTEX,
                FRAGMENT_MODEL => vk::ShaderStageFlags::FRAGMENT,
                COMPUTE_MODEL => vk::ShaderStageFlags::COMPUTE,
                MESH_MODEL => vk::ShaderStageFlags::MESH_EXT,
                _ => vk::ShaderStageFlags::empty(),
            };
            if stage.is_empty()
                || !subgroup_caps.supported_stages.contains(stage)
                || !subgroup_caps
                    .supported_operations
                    .contains(self.subgroup_ops)
            {
                return Err(GpuError::Unsupported("subgroup operations"));
            }
            if self.subgroup_ops.contains(vk::SubgroupFeatureFlags::QUAD)
                && !subgroup_caps.quad_operations_in_all_stages
                && !matches!(
                    stage,
                    vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE
                )
            {
                return Err(GpuError::Unsupported("subgroup operations"));
            }
        }
        if self.uses_demote
            && (model != FRAGMENT_MODEL || !subgroup_caps.shader_demote_to_helper_invocation)
        {
            return Err(GpuError::Unsupported("demote to helper invocation"));
        }
        if self.uses_fragment_barycentric && model != FRAGMENT_MODEL {
            return Err(GpuError::Unsupported("fragment shader barycentric"));
        }
        Ok(())
    }

    /// Check `FragmentBarycentricKHR` against the device's extension and
    /// triangle-strip vertex-order rules (issue #373): `BaryCoordKHR` matches
    /// GFX10 hardware `(P0, P1, P2)` order on `TriangleList`, `PointList`,
    /// `LineList`, `LineStrip`, and mesh `OutputTrianglesEXT` under Vulkan's
    /// default first-vertex provoking mode, and on `TriangleStrip` only when
    /// `triStripVertexOrderIndependentOfProvokingVertex` is `false`.
    pub(crate) fn check_fragment_barycentric(
        &self,
        topology: PrimitiveTopology,
        caps: &GraphicsCaps,
    ) -> GpuResult<()> {
        if !self.uses_fragment_barycentric {
            return Ok(());
        }
        if !caps.fragment_shader_barycentric {
            return Err(GpuError::Unsupported("fragment shader barycentric"));
        }
        if topology == PrimitiveTopology::TriangleStrip && caps.barycentric_tri_strip_independent {
            return Err(GpuError::Unsupported(
                "barycentric triangle strip vertex order",
            ));
        }
        Ok(())
    }

    pub(crate) fn check_image_caps(
        &self,
        cube_array: bool,
        gather_extended: bool,
        min_lod: bool,
        image_int64_atomics: bool,
        storage_image_read_without_format: bool,
    ) -> GpuResult<()> {
        if self.uses_cube_array && !cube_array {
            return Err(GpuError::Unsupported("cube array"));
        }
        if self.uses_gather_extended && !gather_extended {
            return Err(GpuError::Unsupported("image gather extended"));
        }
        if self.uses_min_lod && !min_lod {
            return Err(GpuError::Unsupported("shader min lod"));
        }
        if self.uses_image_int64_atomics && !image_int64_atomics {
            return Err(GpuError::Unsupported("image int64 atomics"));
        }
        if self.uses_storage_image_read_without_format && !storage_image_read_without_format {
            return Err(GpuError::Unsupported("storage image read without format"));
        }
        Ok(())
    }

    /// Validate Vulkan 1.3 position-output capabilities (`ClipDistance`,
    /// `CullDistance`, `ShaderLayer`, `ShaderViewportIndex`, `MultiViewport`),
    /// reject legacy `ShaderViewportIndexLayerEXT` (`5254`), reject all of them
    /// on `Compute`, and enforce `maxClipDistances`, `maxCullDistances`, and
    /// `maxCombinedClipAndCullDistances` (`VUID-RuntimeSpirv-*-00708/00709/00710`).
    pub(crate) fn check_position_output_caps(
        &self,
        model: u32,
        entry_point: &str,
        caps: &GraphicsCaps,
    ) -> GpuResult<()> {
        if self.uses_shader_viewport_index_layer_ext {
            return Err(GpuError::Unsupported("shader viewport index layer ext"));
        }
        let entry = self
            .entry_points
            .iter()
            .find(|entry| entry.model == model && entry.name == entry_point)
            .ok_or(GpuError::InvalidArgument("shader entry point"))?;
        let is_compute = model == COMPUTE_MODEL;
        let clip_lengths: Vec<Option<u32>> = self
            .clip_distances
            .iter()
            .filter(|(var, _)| entry.interface.contains(var))
            .map(|&(_, len)| len)
            .collect();
        let cull_lengths: Vec<Option<u32>> = self
            .cull_distances
            .iter()
            .filter(|(var, _)| entry.interface.contains(var))
            .map(|&(_, len)| len)
            .collect();

        if (self.uses_clip_distance || !clip_lengths.is_empty())
            && (is_compute || !caps.shader_clip_distance)
        {
            return Err(GpuError::Unsupported("shader clip distance"));
        }
        if (self.uses_cull_distance || !cull_lengths.is_empty())
            && (is_compute || !caps.shader_cull_distance)
        {
            return Err(GpuError::Unsupported("shader cull distance"));
        }
        if self.uses_shader_layer && (is_compute || !caps.shader_output_layer) {
            return Err(GpuError::Unsupported("shader output layer"));
        }
        if self.uses_shader_viewport_index
            && (is_compute || !(caps.shader_output_viewport_index && caps.multi_viewport))
        {
            return Err(GpuError::Unsupported("shader output viewport index"));
        }
        if self.uses_multi_viewport && (is_compute || !caps.multi_viewport) {
            return Err(GpuError::Unsupported("multi viewport"));
        }

        let clip_len =
            max_distance_len(&clip_lengths).ok_or(GpuError::Unsupported("clip distance limit"))?;
        if clip_len > caps.max_clip_distances {
            return Err(GpuError::Unsupported("clip distance limit"));
        }
        let cull_len =
            max_distance_len(&cull_lengths).ok_or(GpuError::Unsupported("cull distance limit"))?;
        if cull_len > caps.max_cull_distances {
            return Err(GpuError::Unsupported("cull distance limit"));
        }
        if u64::from(clip_len) + u64::from(cull_len)
            > u64::from(caps.max_combined_clip_and_cull_distances)
        {
            return Err(GpuError::Unsupported(
                "combined clip and cull distance limit",
            ));
        }
        Ok(())
    }

    /// (RFC 0011 section 6.5) The fragment stage's outputs against the
    /// pipeline's render targets. Vulkan writes an attachment from the output
    /// at its location: the output's numeric class must match the format's,
    /// and a component the output does not have is undefined. So a target
    /// whose output has another class (a float output at `R8Uint`, an integer
    /// output at a float format), or fewer components than the format writes
    /// (one for `R8Uint`/`R16Uint`, two for `R32G32Float` and `R16G16Unorm`,
    /// three for `B5G6R5Unorm`, four for `A8Unorm`/`B5G5R5A1Unorm`), is
    /// `Unsupported("render target output")`. A target with no
    /// output at its location keeps today's behaviour, and so does an output
    /// the scan could not classify.
    ///
    /// Only the outputs the fragment entry point `entry_point` lists in its
    /// interface are checked: another entry point of the same module may
    /// write another class at the same location. An entry point the module
    /// does not have is `"shader entry point"`, as [`Module::check`] answers.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn check_outputs(
        &self,
        entry_point: &str,
        targets: &[RenderTargetState],
    ) -> GpuResult<()> {
        let slots: Vec<Option<RenderTargetState>> = targets.iter().copied().map(Some).collect();
        self.check_outputs_slots(entry_point, &slots)
    }

    /// [`check_outputs`] over sparse render-target slots (`None` leaves the slot unused).
    pub(crate) fn check_outputs_slots(
        &self,
        entry_point: &str,
        targets: &[Option<RenderTargetState>],
    ) -> GpuResult<()> {
        let entry = self
            .entry_points
            .iter()
            .find(|entry| entry.model == FRAGMENT_MODEL && entry.name == entry_point)
            .ok_or(GpuError::InvalidArgument("shader entry point"))?;
        for (index, slot) in targets.iter().enumerate() {
            let Some(target) = slot else {
                continue;
            };
            let (class, written) = target_output(target.format);
            for output in self.outputs.iter().filter(|output| {
                output.location == index as u32 && entry.interface.contains(&output.variable)
            }) {
                if output.class != class || written.is_some_and(|need| output.components < need) {
                    return Err(GpuError::Unsupported("render target output"));
                }
            }
        }
        Ok(())
    }
}

fn max_distance_len(lengths: &[Option<u32>]) -> Option<u32> {
    let mut max = 0u32;
    for &len in lengths {
        max = max.max(len?);
    }
    Some(max)
}

fn member_is_u32(types: &HashMap<u32, Type>, component: u32) -> bool {
    types.get(&component)
        == Some(&Type::Int {
            width: 32,
            signed: false,
        })
}

/// The SPIR-V words of a stage, after `MockHost`'s checks: VkHost consumes
/// only SPIR-V (RFC 0008 section 6.3).
pub(crate) fn spirv<'a>(shader: &ShaderDesc<'a>) -> GpuResult<&'a [u32]> {
    match shader.code {
        ShaderCode::Spirv(words) => Ok(words),
        ShaderCode::Dxil(_) => Err(GpuError::Unsupported("dxil shader on VkHost")),
    }
}

/// Resolve effective sparse render-target slots from a pipeline description.
pub(crate) fn effective_render_targets(
    base: &[RenderTargetState],
    slots: Option<&[Option<RenderTargetState>]>,
) -> Vec<Option<RenderTargetState>> {
    match slots {
        Some(slots) => slots.to_vec(),
        None => base.iter().copied().map(Some).collect(),
    }
}

/// `MockHost`'s rows for a graphics pipeline, in its order. The signature
/// lookup follows them.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_graphics(desc: &GraphicsPipelineDesc<'_>) -> GpuResult<()> {
    if desc.vertex.stage != ShaderStage::Vertex || desc.fragment.stage != ShaderStage::Fragment {
        return Err(GpuError::InvalidArgument("graphics pipeline stages"));
    }
    if desc.vertex.code.is_empty() || desc.fragment.code.is_empty() {
        return Err(GpuError::InvalidArgument("empty shader"));
    }
    check_pass_shape(desc.sample_count, desc.render_targets, desc.depth_format)?;
    // `MockHost`'s rows for a stencil state and a depth bounds test, which
    // follow the depth format's.
    check_stencil_format(desc.depth_format, &desc.depth)?;
    check_depth_bounds_format(desc.depth_format, &desc.depth)
}

/// [`check_graphics`] for an extended graphics pipeline description.
pub(crate) fn check_graphics_ex(
    desc: &GraphicsPipelineDescEx<'_>,
    caps: &GraphicsCaps,
) -> GpuResult<()> {
    if desc.base.vertex.stage != ShaderStage::Vertex
        || desc.base.fragment.stage != ShaderStage::Fragment
    {
        return Err(GpuError::InvalidArgument("graphics pipeline stages"));
    }
    if desc.base.vertex.code.is_empty() || desc.base.fragment.code.is_empty() {
        return Err(GpuError::InvalidArgument("empty shader"));
    }
    check_render_target_slots(desc.base.render_targets, desc.render_target_slots, true)?;
    let slots = effective_render_targets(desc.base.render_targets, desc.render_target_slots);
    check_pass_shape_slots(desc.base.sample_count, &slots, desc.base.depth_format)?;
    check_stencil_format(desc.base.depth_format, &desc.base.depth)?;
    check_depth_bounds_format(desc.base.depth_format, &desc.base.depth)?;
    check_depth_bias(desc.depth_bias, caps.depth_bias_clamp)?;
    check_vertex_bindings(desc.vertex_bindings, caps.max_vertex_bindings)
}

/// `MockHost`'s rows for the attachments and samples of a graphics or mesh
/// pipeline, in its order.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_pass_shape(
    sample_count: u32,
    render_targets: &[RenderTargetState],
    depth_format: Option<Format>,
) -> GpuResult<()> {
    let slots: Vec<Option<RenderTargetState>> = render_targets.iter().copied().map(Some).collect();
    check_pass_shape_slots(sample_count, &slots, depth_format)
}

/// [`check_pass_shape`] over sparse render-target slots (`None` entries are unbound holes).
pub(crate) fn check_pass_shape_slots(
    sample_count: u32,
    render_targets: &[Option<RenderTargetState>],
    depth_format: Option<Format>,
) -> GpuResult<()> {
    if !is_supported_sample_count(sample_count) {
        return Err(GpuError::InvalidArgument("unsupported sample count"));
    }
    if !render_targets.iter().any(Option::is_some) && depth_format.is_none() {
        return Err(GpuError::InvalidArgument("pipeline has no attachments"));
    }
    if depth_format.is_some_and(|format| !format.is_depth()) {
        return Err(GpuError::InvalidArgument("depth format is not depth"));
    }
    Ok(())
}

/// `MockHost`'s rows for a compute pipeline, in its order.
pub(crate) fn check_compute(desc: &ComputePipelineDesc<'_>) -> GpuResult<()> {
    if desc.shader.stage != ShaderStage::Compute {
        return Err(GpuError::InvalidArgument("compute pipeline stage"));
    }
    if desc.shader.code.is_empty() {
        return Err(GpuError::InvalidArgument("empty shader"));
    }
    if let Some(size) = desc.subgroup_size {
        if size == 0 || !size.is_power_of_two() {
            return Err(GpuError::InvalidArgument("subgroup size"));
        }
    }
    Ok(())
}

/// What the device offers for subgroup operations and subgroup-size control,
/// read once by the host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SubgroupCaps {
    pub(crate) supported_stages: vk::ShaderStageFlags,
    pub(crate) supported_operations: vk::SubgroupFeatureFlags,
    pub(crate) quad_operations_in_all_stages: bool,
    pub(crate) subgroup_broadcast_dynamic_id: bool,
    pub(crate) shader_subgroup_extended_types: bool,
    pub(crate) shader_demote_to_helper_invocation: bool,
    pub(crate) subgroup_size_control: bool,
    pub(crate) compute_full_subgroups: bool,
    /// The device's reported default subgroup width
    /// (`VkPhysicalDeviceSubgroupProperties::subgroupSize`), read through
    /// `Context::features.subgroup_size`.
    pub(crate) subgroup_size: u32,
    pub(crate) min_subgroup_size: u32,
    pub(crate) max_subgroup_size: u32,
    pub(crate) max_compute_workgroup_subgroups: u32,
    pub(crate) required_subgroup_size_stages: vk::ShaderStageFlags,
}

impl SubgroupCaps {
    /// Copy the subgroup capability snapshot from `Context::features`.
    pub(crate) fn from_features(features: &crate::context::Features) -> Self {
        Self {
            supported_stages: features.subgroup_supported_stages,
            supported_operations: features.subgroup_supported_operations,
            quad_operations_in_all_stages: features.quad_operations_in_all_stages,
            subgroup_broadcast_dynamic_id: features.subgroup_broadcast_dynamic_id,
            shader_subgroup_extended_types: features.shader_subgroup_extended_types,
            shader_demote_to_helper_invocation: features.shader_demote_to_helper_invocation,
            subgroup_size_control: features.subgroup_size_control,
            compute_full_subgroups: features.compute_full_subgroups,
            subgroup_size: features.subgroup_size,
            min_subgroup_size: features.min_subgroup_size,
            max_subgroup_size: features.max_subgroup_size,
            max_compute_workgroup_subgroups: features.max_compute_workgroup_subgroups,
            required_subgroup_size_stages: features.required_subgroup_size_stages,
        }
    }

    pub(crate) fn size_capabilities(&self) -> SubgroupSizeCapabilities {
        SubgroupSizeCapabilities {
            subgroup_size_control: self.subgroup_size_control,
            compute_full_subgroups: self.compute_full_subgroups,
            min_subgroup_size: self.min_subgroup_size,
            max_subgroup_size: self.max_subgroup_size,
            max_compute_workgroup_subgroups: self.max_compute_workgroup_subgroups,
            required_subgroup_size_stages: self.required_subgroup_size_stages,
            default_subgroup_size: self.subgroup_size,
            supported_stages: self.supported_stages,
            supported_operations: self.supported_operations,
            subgroup_broadcast_dynamic_id: self.subgroup_broadcast_dynamic_id,
        }
    }
}

/// Validate a graphics-stage subgroup size argument (device-free).
pub(crate) fn check_graphics_subgroup_size_arg(width: Option<u32>) -> GpuResult<()> {
    if let Some(w) = width {
        if w == 0 || !w.is_power_of_two() {
            return Err(GpuError::InvalidArgument("subgroup size"));
        }
    }
    Ok(())
}

/// Validate a graphics-stage (`VERTEX` or `FRAGMENT`) required subgroup size
/// through the shared predicate (RFC 0024) and return the selected plan.
///
/// In explicit mode this enforces:
/// - `VUID-VkPipelineShaderStageRequiredSubgroupSizeCreateInfo-requiredSubgroupSize-02760`
/// - `VUID-VkPipelineShaderStageCreateInfo-pNext-02755`
/// - `VUID-VkPipelineShaderStageRequiredSubgroupSizeCreateInfo-requiredSubgroupSize-02761`
/// - `VUID-VkPipelineShaderStageRequiredSubgroupSizeCreateInfo-requiredSubgroupSize-02762`
///
/// When explicit stage size control is unavailable, `ops` and the reported
/// default subgroup width must still match exactly; the returned plan then
/// omits the required-size structure. Deliberately does NOT check
/// `computeFullSubgroups` or workgroup dimensions: `REQUIRE_FULL_SUBGROUPS_BIT`
/// is forbidden for `VERTEX`/`FRAGMENT`
/// (`VUID-VkPipelineShaderStageCreateInfo-flags-08988`).
pub(crate) fn check_graphics_subgroup_size(
    stage: vk::ShaderStageFlags,
    width: u32,
    ops: SubgroupSizeOps,
    caps: &SubgroupCaps,
) -> GpuResult<SubgroupSizePlan> {
    plan_subgroup_size(
        &caps.size_capabilities(),
        width,
        stage,
        ops,
        false,
        None,
        false,
    )
    .map_err(|refusal| match refusal {
        SubgroupSizeRefusal::InvalidWidth => GpuError::InvalidArgument("subgroup size"),
        _ => GpuError::Unsupported("subgroup size"),
    })
}

/// Validate an explicit `ComputePipelineDesc::subgroup_size` against the
/// device's Vulkan 1.3 subgroup-size control caps, the module's subgroup
/// operations and the module's workgroup size
/// (`VUID-VkPipelineShaderStageCreateInfo-pNext-02756`), through the shared
/// predicate (RFC 0024). Returns the selected plan: explicit chains the
/// required-size structure, default-width fallback omits it.
pub(crate) fn check_compute_subgroup_size(
    width: u32,
    local_size: Option<[u32; 3]>,
    ops: SubgroupSizeOps,
    caps: &SubgroupCaps,
) -> GpuResult<SubgroupSizePlan> {
    plan_subgroup_size(
        &caps.size_capabilities(),
        width,
        vk::ShaderStageFlags::COMPUTE,
        ops,
        false,
        local_size,
        true,
    )
    .map_err(|refusal| match refusal {
        SubgroupSizeRefusal::InvalidWidth => GpuError::InvalidArgument("subgroup size"),
        _ => GpuError::Unsupported("subgroup size"),
    })
}

/// What the device offers a graphics pipeline, read once by the host.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GraphicsCaps {
    pub(crate) max_color_attachments: u32,
    pub(crate) max_vertex_attributes: u32,
    pub(crate) max_vertex_bindings: u32,
    pub(crate) max_vertex_offset: u32,
    pub(crate) color_samples: vk::SampleCountFlags,
    pub(crate) depth_samples: vk::SampleCountFlags,
    pub(crate) stencil_samples: vk::SampleCountFlags,
    pub(crate) depth_clamp: bool,
    pub(crate) fill_mode_non_solid: bool,
    pub(crate) independent_blend: bool,
    /// The core `depthBounds` feature, enabled: a bounds-test pipeline
    /// needs it.
    pub(crate) depth_bounds: bool,
    /// `VK_EXT_conservative_rasterization`, enabled: a conservative
    /// pipeline needs it.
    pub(crate) conservative_rasterization: bool,
    /// `conservativePointAndLineRasterization`: conservative rasterization
    /// may name point and line primitives, not only triangles.
    pub(crate) conservative_point_and_line_rasterization: bool,
    /// `VK_KHR_fragment_shader_barycentric`, enabled: fragment shaders may
    /// declare `Capability FragmentBarycentricKHR`.
    pub(crate) fragment_shader_barycentric: bool,
    /// `triStripVertexOrderIndependentOfProvokingVertex`: when `true`,
    /// triangle strips do not follow provoking-vertex order in `BaryCoordKHR`.
    pub(crate) barycentric_tri_strip_independent: bool,
    /// `VkPhysicalDeviceFeatures::shaderClipDistance`, enabled.
    pub(crate) shader_clip_distance: bool,
    /// `VkPhysicalDeviceFeatures::shaderCullDistance`, enabled.
    pub(crate) shader_cull_distance: bool,
    /// `VkPhysicalDeviceLimits::maxClipDistances`.
    pub(crate) max_clip_distances: u32,
    /// `VkPhysicalDeviceLimits::maxCullDistances`.
    pub(crate) max_cull_distances: u32,
    /// `VkPhysicalDeviceLimits::maxCombinedClipAndCullDistances`.
    pub(crate) max_combined_clip_and_cull_distances: u32,
    /// `VkPhysicalDeviceVulkan12Features::shaderOutputLayer`, enabled.
    pub(crate) shader_output_layer: bool,
    /// `VkPhysicalDeviceVulkan12Features::shaderOutputViewportIndex`, enabled.
    pub(crate) shader_output_viewport_index: bool,
    /// `VkPhysicalDeviceFeatures::multiViewport`, enabled.
    pub(crate) multi_viewport: bool,
    /// `VkPhysicalDeviceFeatures::largePoints`, enabled.
    #[allow(dead_code)]
    pub(crate) large_points: bool,
    /// `VkPhysicalDeviceLimits::pointSizeRange`.
    #[allow(dead_code)]
    pub(crate) point_size_range: [f32; 2],
    /// `VkPhysicalDeviceFeatures::depthBiasClamp`, enabled.
    pub(crate) depth_bias_clamp: bool,
    /// `VkPhysicalDeviceFeatures::dualSrcBlend`, enabled.
    pub(crate) dual_src_blend: bool,
    /// `VkPhysicalDeviceLimits::maxFragmentDualSrcAttachments`.
    pub(crate) max_fragment_dual_src_attachments: u32,
    /// Constant blend factors are supported when
    /// `VK_KHR_portability_subset` advertises them, or always when the
    /// extension is not present.
    pub(crate) constant_alpha_color_blend_factors: bool,
}

/// One vertex attribute and the binding it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Attribute {
    pub(crate) location: u32,
    pub(crate) binding: u32,
    pub(crate) format: vk::Format,
    pub(crate) offset: u32,
}

/// Vulkan colour and alpha blend equations for an enabled attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VulkanBlend {
    pub(crate) src_color: vk::BlendFactor,
    pub(crate) dst_color: vk::BlendFactor,
    pub(crate) color_op: vk::BlendOp,
    pub(crate) src_alpha: vk::BlendFactor,
    pub(crate) dst_alpha: vk::BlendFactor,
    pub(crate) alpha_op: vk::BlendOp,
}

/// One colour attachment's format, blend and write mask.
///
/// `GraphicsState` equality, which is all the pipeline variants and the
/// independent-blend row compare, therefore includes the mask. `VkHost` creates
/// graphics pipelines using its host-owned `VkPipelineCache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Target {
    pub(crate) format: vk::Format,
    pub(crate) blend: Option<VulkanBlend>,
    /// The channels the attachment's `colorWriteMask` writes, in the
    /// attachment's own storage (see [`write_mask`]).
    pub(crate) write_mask: vk::ColorComponentFlags,
}

/// One face of a pipeline's stencil test, in Vulkan's terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StencilFace {
    pub(crate) compare: vk::CompareOp,
    pub(crate) fail: vk::StencilOp,
    pub(crate) pass: vk::StencilOp,
    pub(crate) depth_fail: vk::StencilOp,
}

/// A pipeline's stencil test, in Vulkan's terms: both faces and the one
/// `compareMask` and `writeMask` D3D12's description gives them. The
/// reference is dynamic state (`VK_DYNAMIC_STATE_STENCIL_REFERENCE`), so it
/// is not here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stencil {
    pub(crate) front: StencilFace,
    pub(crate) back: StencilFace,
    pub(crate) compare_mask: u32,
    pub(crate) write_mask: u32,
}

impl Stencil {
    /// The `VkStencilOpState` of `face`, whose reference is set per draw.
    pub(crate) fn op_state(&self, face: StencilFace) -> vk::StencilOpState {
        vk::StencilOpState {
            fail_op: face.fail,
            pass_op: face.pass,
            depth_fail_op: face.depth_fail,
            compare_op: face.compare,
            compare_mask: self.compare_mask,
            write_mask: self.write_mask,
            reference: 0,
        }
    }
}

/// The fixed-function state of a graphics pipeline, in Vulkan's terms.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GraphicsState {
    pub(crate) attributes: Vec<Attribute>,
    /// The vertex-buffer slots the attributes read, each once, ascending.
    pub(crate) bindings: Vec<u32>,
    /// Per-binding step rates parallel to `bindings`.
    pub(crate) binding_rates: Vec<vk::VertexInputRate>,
    pub(crate) topology: vk::PrimitiveTopology,
    pub(crate) targets: Vec<Target>,
    pub(crate) depth_format: vk::Format,
    pub(crate) stencil_format: vk::Format,
    pub(crate) depth_test: bool,
    pub(crate) depth_write: bool,
    pub(crate) depth_compare: vk::CompareOp,
    /// The stencil test, or `None` for `stencilTestEnable = false`.
    pub(crate) stencil: Option<Stencil>,
    /// The depth bounds test (`depthBoundsTestEnable`); its range is
    /// dynamic state (`VK_DYNAMIC_STATE_DEPTH_BOUNDS`), so it is not here.
    pub(crate) depth_bounds_test: bool,
    pub(crate) polygon_mode: vk::PolygonMode,
    pub(crate) cull_mode: vk::CullModeFlags,
    pub(crate) front_face: vk::FrontFace,
    pub(crate) depth_clamp: bool,
    /// Conservative rasterization in overestimate mode
    /// (`VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT` with no extra
    /// size), or `false` for the exact rules.
    pub(crate) conservative_overestimate: bool,
    pub(crate) depth_bias: DepthBias,
    pub(crate) uses_blend_constants: bool,
    pub(crate) samples: vk::SampleCountFlags,
}

pub(crate) fn vertex_format(format: VertexFormat) -> GpuResult<vk::Format> {
    Ok(match format {
        VertexFormat::Unorm8x2 => vk::Format::R8G8_UNORM,
        VertexFormat::Snorm8x2 => vk::Format::R8G8_SNORM,
        VertexFormat::Uint8x2 => vk::Format::R8G8_UINT,
        VertexFormat::Sint8x2 => vk::Format::R8G8_SINT,
        VertexFormat::Unorm8x4 => vk::Format::R8G8B8A8_UNORM,
        VertexFormat::Snorm8x4 => vk::Format::R8G8B8A8_SNORM,
        VertexFormat::Uint8x4 => vk::Format::R8G8B8A8_UINT,
        VertexFormat::Sint8x4 => vk::Format::R8G8B8A8_SINT,
        VertexFormat::Float16 => vk::Format::R16_SFLOAT,
        VertexFormat::Unorm16 => vk::Format::R16_UNORM,
        VertexFormat::Snorm16 => vk::Format::R16_SNORM,
        VertexFormat::Uint16 => vk::Format::R16_UINT,
        VertexFormat::Sint16 => vk::Format::R16_SINT,
        VertexFormat::Float16x2 => vk::Format::R16G16_SFLOAT,
        VertexFormat::Unorm16x2 => vk::Format::R16G16_UNORM,
        VertexFormat::Snorm16x2 => vk::Format::R16G16_SNORM,
        VertexFormat::Uint16x2 => vk::Format::R16G16_UINT,
        VertexFormat::Sint16x2 => vk::Format::R16G16_SINT,
        VertexFormat::Float16x4 => vk::Format::R16G16B16A16_SFLOAT,
        VertexFormat::Unorm16x4 => vk::Format::R16G16B16A16_UNORM,
        VertexFormat::Snorm16x4 => vk::Format::R16G16B16A16_SNORM,
        VertexFormat::Uint16x4 => vk::Format::R16G16B16A16_UINT,
        VertexFormat::Sint16x4 => vk::Format::R16G16B16A16_SINT,
        VertexFormat::Float32 => vk::Format::R32_SFLOAT,
        VertexFormat::Float32x2 => vk::Format::R32G32_SFLOAT,
        VertexFormat::Float32x3 => vk::Format::R32G32B32_SFLOAT,
        VertexFormat::Float32x4 => vk::Format::R32G32B32A32_SFLOAT,
        VertexFormat::Uint32 => vk::Format::R32_UINT,
        VertexFormat::Uint32x2 => vk::Format::R32G32_UINT,
        VertexFormat::Uint32x3 => vk::Format::R32G32B32_UINT,
        VertexFormat::Uint32x4 => vk::Format::R32G32B32A32_UINT,
        VertexFormat::Sint32 => vk::Format::R32_SINT,
        VertexFormat::Sint32x2 => vk::Format::R32G32_SINT,
        VertexFormat::Sint32x3 => vk::Format::R32G32B32_SINT,
        VertexFormat::Sint32x4 => vk::Format::R32G32B32A32_SINT,
        VertexFormat::Unorm10_10_10_2 => vk::Format::A2B10G10R10_UNORM_PACK32,
        _ => return Err(GpuError::Unsupported("vertex format")),
    })
}

fn blend_factor(factor: BlendFactor) -> GpuResult<vk::BlendFactor> {
    Ok(match factor {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        BlendFactor::DstColor => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        BlendFactor::SrcAlphaSaturate => vk::BlendFactor::SRC_ALPHA_SATURATE,
        BlendFactor::ConstantColor => vk::BlendFactor::CONSTANT_COLOR,
        BlendFactor::OneMinusConstantColor => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        BlendFactor::ConstantAlpha => vk::BlendFactor::CONSTANT_ALPHA,
        BlendFactor::OneMinusConstantAlpha => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        BlendFactor::Src1Color => vk::BlendFactor::SRC1_COLOR,
        BlendFactor::OneMinusSrc1Color => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        BlendFactor::Src1Alpha => vk::BlendFactor::SRC1_ALPHA,
        BlendFactor::OneMinusSrc1Alpha => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        _ => return Err(GpuError::Unsupported("blend state")),
    })
}

fn blend_op(op: BlendOp) -> GpuResult<vk::BlendOp> {
    Ok(match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
        _ => return Err(GpuError::Unsupported("blend state")),
    })
}

fn blend(
    state: BlendState,
    caps: &GraphicsCaps,
    slot_index: usize,
    active_target_count: usize,
) -> GpuResult<Option<VulkanBlend>> {
    if !state.enabled {
        return Ok(None);
    }
    // VUID-VkPipelineColorBlendAttachmentState-constantAlphaColorBlendFactors-04454/04455:
    // only `srcColorBlendFactor`/`dstColorBlendFactor` being `CONSTANT_ALPHA`
    // or `ONE_MINUS_CONSTANT_ALPHA` is restricted by the portability subset
    // feature. `CONSTANT_COLOR`/`ONE_MINUS_CONSTANT_COLOR` and the alpha-slot
    // factors are allowed even when the feature is false.
    let color_factor_uses_constant_alpha = |factor: BlendFactor| {
        matches!(
            factor,
            BlendFactor::ConstantAlpha | BlendFactor::OneMinusConstantAlpha
        )
    };
    if (color_factor_uses_constant_alpha(state.src) || color_factor_uses_constant_alpha(state.dst))
        && !caps.constant_alpha_color_blend_factors
    {
        return Err(GpuError::Unsupported("constant alpha color blend factors"));
    }
    let factors = [state.src, state.dst, state.src_alpha, state.dst_alpha];
    if factors.iter().any(|factor| factor.is_dual_source())
        && (!caps.dual_src_blend
            || caps.max_fragment_dual_src_attachments == 0
            || slot_index >= caps.max_fragment_dual_src_attachments as usize
            || active_target_count > caps.max_fragment_dual_src_attachments as usize)
    {
        return Err(GpuError::Unsupported("dual source blend"));
    }
    Ok(Some(VulkanBlend {
        src_color: blend_factor(state.src)?,
        dst_color: blend_factor(state.dst)?,
        color_op: blend_op(state.op)?,
        src_alpha: blend_factor(state.src_alpha)?,
        dst_alpha: blend_factor(state.dst_alpha)?,
        alpha_op: blend_op(state.alpha_op)?,
    }))
}

fn blend_uses_constants(state: BlendState) -> bool {
    state.enabled
        && [state.src, state.dst, state.src_alpha, state.dst_alpha]
            .iter()
            .any(|factor| factor.uses_constant())
}

/// The Vulkan `colorWriteMask` of a neutral [`ColorWriteMask`] on an
/// attachment of `format`: red, green, blue and alpha map to their own
/// component bits, a zero mask to the empty set (the attachment is written by
/// nothing, which Vulkan allows).
///
/// An `A8Unorm` attachment, native `A8_UNORM` or the `R8_UNORM` fallback,
/// stores its alpha alone (RFC 0011 section 7), so on either path the mask is
/// the alpha bit alone, spelled the way an unmasked attachment always was: all
/// four components when the mask has alpha (the other three name no channel
/// the format has, and a target next to an RGBA one must not differ from it
/// without `independentBlend`), none otherwise. Both paths therefore build the
/// same state, so whether `independentBlend` is needed does not depend on
/// which path the host chose.
fn write_mask(mask: ColorWriteMask, format: Format) -> vk::ColorComponentFlags {
    let has = |channel| mask.contains(channel);
    if format == Format::A8Unorm {
        return if has(ColorWriteMask::ALPHA) {
            vk::ColorComponentFlags::RGBA
        } else {
            vk::ColorComponentFlags::empty()
        };
    }
    let mut flags = vk::ColorComponentFlags::empty();
    for (channel, component) in [
        (ColorWriteMask::RED, vk::ColorComponentFlags::R),
        (ColorWriteMask::GREEN, vk::ColorComponentFlags::G),
        (ColorWriteMask::BLUE, vk::ColorComponentFlags::B),
        (ColorWriteMask::ALPHA, vk::ColorComponentFlags::A),
    ] {
        if has(channel) {
            flags |= component;
        }
    }
    flags
}

pub(crate) fn compare_op(op: CompareOp) -> vk::CompareOp {
    match op {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

pub(crate) fn stencil_op(op: StencilOp) -> vk::StencilOp {
    match op {
        StencilOp::Keep => vk::StencilOp::KEEP,
        StencilOp::Zero => vk::StencilOp::ZERO,
        StencilOp::Replace => vk::StencilOp::REPLACE,
        StencilOp::IncrementClamp => vk::StencilOp::INCREMENT_AND_CLAMP,
        StencilOp::DecrementClamp => vk::StencilOp::DECREMENT_AND_CLAMP,
        StencilOp::Invert => vk::StencilOp::INVERT,
        StencilOp::IncrementWrap => vk::StencilOp::INCREMENT_AND_WRAP,
        StencilOp::DecrementWrap => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

/// A pipeline's stencil test in Vulkan's terms, or `None` for none.
pub(crate) fn stencil_state(state: Option<StencilState>) -> Option<Stencil> {
    let face = |face: StencilFaceState| StencilFace {
        compare: compare_op(face.compare),
        fail: stencil_op(face.fail),
        pass: stencil_op(face.pass),
        depth_fail: stencil_op(face.depth_fail),
    };
    state.map(|state| Stencil {
        front: face(state.front),
        back: face(state.back),
        compare_mask: u32::from(state.read_mask),
        write_mask: u32::from(state.write_mask),
    })
}

/// The fixed-function state of `desc`, after [`check_graphics`], or the
/// first thing the device cannot take, by name. `features` answers a
/// format's optimal-tiling features.
///
/// The host builds each pipeline variant through [`graphics_state_with`]; this
/// is the no-path form (every `A8Unorm` target native) the format and blend
/// tests drive.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn graphics_state(
    desc: &GraphicsPipelineDesc<'_>,
    caps: &GraphicsCaps,
    features: impl Fn(vk::Format) -> vk::FormatFeatureFlags,
) -> GpuResult<GraphicsState> {
    graphics_state_with(desc, caps, features, None)
}

/// [`graphics_state`] for one pipeline variant (RFC 0011 section 6.5):
/// `paths` gives the path of each colour target, and an `A8Unorm` target on
/// the fallback path is an `R8_UNORM` attachment that never blends
/// (`"a8 blending"`). Without `paths` every `A8Unorm` target is native.
pub(crate) fn graphics_state_with(
    desc: &GraphicsPipelineDesc<'_>,
    caps: &GraphicsCaps,
    features: impl Fn(vk::Format) -> vk::FormatFeatureFlags,
    paths: Option<&[Option<A8Path>]>,
) -> GpuResult<GraphicsState> {
    let ex = GraphicsPipelineDescEx::new(*desc);
    graphics_state_with_ex(&ex, caps, features, paths)
}

/// [`graphics_state_with`] for an extended graphics pipeline description
/// carrying depth bias, per-binding vertex step rates, and sparse colour slots.
pub(crate) fn graphics_state_with_ex(
    desc: &GraphicsPipelineDescEx<'_>,
    caps: &GraphicsCaps,
    features: impl Fn(vk::Format) -> vk::FormatFeatureFlags,
    paths: Option<&[Option<A8Path>]>,
) -> GpuResult<GraphicsState> {
    check_depth_bias(desc.depth_bias, caps.depth_bias_clamp)?;
    check_vertex_bindings(desc.vertex_bindings, caps.max_vertex_bindings)?;
    check_render_target_slots(desc.base.render_targets, desc.render_target_slots, true)?;
    let base = &desc.base;
    // Vertex input: one binding per slot read, its stride dynamic (Vulkan
    // 1.3 core), so the draw slice's vertex-buffer views supply it.
    let mut attributes = Vec::with_capacity(base.vertices.len());
    for (index, element) in base.vertices.iter().enumerate() {
        if base.vertices[..index]
            .iter()
            .any(|earlier| earlier.location == element.location)
        {
            return Err(GpuError::InvalidArgument("duplicate vertex location"));
        }
        if element.location >= caps.max_vertex_attributes
            || element.buffer_slot >= caps.max_vertex_bindings
            || element.offset > caps.max_vertex_offset
        {
            return Err(GpuError::Unsupported("vertex element limits"));
        }
        attributes.push(Attribute {
            location: element.location,
            binding: element.buffer_slot,
            format: vertex_format(element.format)?,
            offset: element.offset,
        });
    }
    let mut bindings: Vec<u32> = attributes
        .iter()
        .map(|attribute| attribute.binding)
        .collect();
    bindings.sort_unstable();
    bindings.dedup();
    let binding_rates: Vec<vk::VertexInputRate> = bindings
        .iter()
        .map(|&slot| {
            let rate = desc
                .vertex_bindings
                .iter()
                .find(|entry| entry.slot == slot)
                .map_or(VertexInputRate::Vertex, |entry| entry.input_rate);
            match rate {
                VertexInputRate::Instance => vk::VertexInputRate::INSTANCE,
                VertexInputRate::Vertex | _ => vk::VertexInputRate::VERTEX,
            }
        })
        .collect();
    let topology = match base.topology {
        PrimitiveTopology::PointList => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopology::LineList => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        PrimitiveTopology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
        PrimitiveTopology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
    };

    // Attachments.
    let slots = effective_render_targets(base.render_targets, desc.render_target_slots);
    if slots.len() > caps.max_color_attachments as usize {
        return Err(GpuError::Unsupported("render target count"));
    }
    let active_target_count = slots.iter().filter(|slot| slot.is_some()).count();
    let samples = vk::SampleCountFlags::from_raw(base.sample_count);
    let mut targets = Vec::with_capacity(slots.len());
    let mut uses_blend_constants = false;
    for (index, slot) in slots.iter().enumerate() {
        let Some(target) = slot else {
            targets.push(Target {
                format: vk::Format::UNDEFINED,
                blend: None,
                write_mask: vk::ColorComponentFlags::empty(),
            });
            continue;
        };
        let path = paths
            .and_then(|paths| paths.get(index))
            .copied()
            .flatten()
            .filter(|_| target.format == Format::A8Unorm);
        let format = match path {
            Some(path) => Some(a8_storage_format(path)?),
            None => vk_format(target.format),
        }
        .filter(|_| !target.format.is_depth())
        .ok_or(GpuError::Unsupported("render target format"))?;
        let offered = features(format);
        if !offered.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
            return Err(GpuError::Unsupported("render target format"));
        }
        let blend = blend(target.blend, caps, index, active_target_count)?;
        uses_blend_constants |= blend_uses_constants(target.blend);
        // The fallback's `R8_UNORM` attachment would blend its red channel
        // with the colour factors, which is not D3D12's alpha blend.
        if path == Some(A8Path::Fallback) && blend.is_some() {
            return Err(A8_BLENDING);
        }
        // D3D12 never blends an integer target, whatever the device reports
        // (RFC 0011 section 3.1).
        if blend.is_some()
            && (target.format.is_integer()
                || !offered.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND))
        {
            return Err(GpuError::Unsupported("render target blend"));
        }
        if !caps.color_samples.contains(samples) {
            return Err(GpuError::Unsupported("sample count"));
        }
        targets.push(Target {
            format,
            blend,
            write_mask: write_mask(target.write_mask, target.format),
        });
    }
    // Without `independentBlend` Vulkan requires every attachment's blend
    // state to be identical, `colorWriteMask` included
    // (`VUID-VkPipelineColorBlendStateCreateInfo-pAttachments-00605`), so
    // targets that differ only in their mask are the same refusal.
    let independent = targets
        .windows(2)
        .any(|pair| pair[0].blend != pair[1].blend || pair[0].write_mask != pair[1].write_mask);
    if independent && !caps.independent_blend {
        return Err(GpuError::Unsupported("independent blend"));
    }
    let (depth_format, stencil_format) = match base.depth_format {
        Some(format) => {
            let depth = vk_format(format).ok_or(GpuError::Unsupported("depth format"))?;
            if !features(depth).contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
                return Err(GpuError::Unsupported("depth format"));
            }
            let stencil = format.has_stencil();
            if !caps.depth_samples.contains(samples)
                || (stencil && !caps.stencil_samples.contains(samples))
            {
                return Err(GpuError::Unsupported("sample count"));
            }
            let stencil = if stencil {
                depth
            } else {
                vk::Format::UNDEFINED
            };
            (depth, stencil)
        }
        None => (vk::Format::UNDEFINED, vk::Format::UNDEFINED),
    };

    // Rasteriser. D3D12 clamps depth when it does not clip it.
    let polygon_mode = match base.raster.fill {
        FillMode::Solid => vk::PolygonMode::FILL,
        FillMode::Wireframe if caps.fill_mode_non_solid => vk::PolygonMode::LINE,
        FillMode::Wireframe => return Err(GpuError::Unsupported("wireframe fill")),
    };
    let depth_clamp = !base.raster.depth_clip;
    if depth_clamp && !caps.depth_clamp {
        return Err(GpuError::Unsupported("depth clamp"));
    }
    // The depth bounds test needs the core `depthBounds` feature. The
    // attachment row (`check_depth_bounds_format`) has already refused a
    // bounds test with no depth format; this is the device's own refusal.
    if base.depth.depth_bounds_test && !caps.depth_bounds {
        return Err(GpuError::Unsupported("depth bounds"));
    }
    // Conservative rasterization in overestimate mode needs the extension,
    // and for point and line primitives the property that allows them
    // (triangles always may). Any other mode is refused by name rather
    // than approximated.
    let conservative_overestimate = match base.raster.conservative_raster {
        ConservativeRaster::Off => false,
        ConservativeRaster::Overestimate => {
            let triangles = matches!(
                base.topology,
                PrimitiveTopology::TriangleList | PrimitiveTopology::TriangleStrip
            );
            if !caps.conservative_rasterization
                || (!triangles && !caps.conservative_point_and_line_rasterization)
            {
                return Err(GpuError::Unsupported("conservative rasterization"));
            }
            true
        }
        _ => return Err(GpuError::Unsupported("conservative rasterization mode")),
    };
    Ok(GraphicsState {
        attributes,
        bindings,
        binding_rates,
        topology,
        targets,
        depth_format,
        stencil_format,
        depth_test: base.depth.test,
        depth_write: base.depth.write,
        depth_compare: compare_op(base.depth.compare),
        stencil: stencil_state(base.depth.stencil),
        depth_bounds_test: base.depth.depth_bounds_test,
        polygon_mode,
        cull_mode: match base.raster.cull {
            CullMode::None => vk::CullModeFlags::NONE,
            CullMode::Front => vk::CullModeFlags::FRONT,
            CullMode::Back => vk::CullModeFlags::BACK,
        },
        front_face: match base.raster.front_face {
            FrontFace::Clockwise => vk::FrontFace::CLOCKWISE,
            FrontFace::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
        },
        depth_clamp,
        conservative_overestimate,
        depth_bias: desc.depth_bias,
        uses_blend_constants,
        samples,
    })
}

const MALFORMED_MODULE: GpuError = GpuError::InvalidArgument("malformed spir-v");
const REFUSED_OUTPUT: GpuError = GpuError::Unsupported("render target output");

/// One instruction of a module being rewritten: its opcode and the operand
/// words that follow its first word.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Inst {
    op: u32,
    args: Vec<u32>,
}

impl Inst {
    fn new(op: u32, args: &[u32]) -> Self {
        Inst {
            op,
            args: args.to_vec(),
        }
    }

    fn encode(&self, out: &mut Vec<u32>) -> GpuResult<()> {
        let count = self.args.len() + 1;
        if count > 0xFFFF {
            return Err(MALFORMED_MODULE);
        }
        out.push(((count as u32) << 16) | self.op);
        out.extend_from_slice(&self.args);
        Ok(())
    }
}

/// The instructions after the five header words.
fn split(words: &[u32]) -> GpuResult<Vec<Inst>> {
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return Err(MALFORMED_MODULE);
        }
        insts.push(Inst::new(words[at] & 0xFFFF, &words[at + 1..at + count]));
        at += count;
    }
    Ok(insts)
}

/// Where the interface starts in an `OpEntryPoint`'s operands.
fn interface_start(entry: &Inst) -> Option<usize> {
    let (_, used) = string(entry.args.get(2..)?)?;
    Some(2 + used)
}

/// The operand words of a function-body instruction that can be ids, so a
/// literal that happens to equal a variable's id is not taken for a use. The
/// literal-carrying instructions a fragment shader has are listed; every
/// other instruction's operands count whole, which can only over-refuse.
fn id_operands(inst: &Inst) -> Vec<u32> {
    let args = &inst.args;
    let head = |count: usize| args[..args.len().min(count)].to_vec();
    match inst.op {
        OP_LINE | OP_SWITCH => Vec::new(),
        OP_EXT_INST => args
            .iter()
            .enumerate()
            .filter(|&(at, _)| at != 3)
            .map(|(_, &word)| word)
            .collect(),
        OP_COMPOSITE_EXTRACT => head(3),
        OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE => head(4),
        OP_LOOP_MERGE => head(2),
        OP_SELECTION_MERGE => head(1),
        // The function control and the storage class are literals.
        OP_FUNCTION => [args.get(..2), args.get(3..)]
            .into_iter()
            .flatten()
            .flatten()
            .copied()
            .collect(),
        OP_VARIABLE => args.get(3..).unwrap_or(&[]).to_vec(),
        OP_SPEC_CONSTANT_OP => args.get(3..).unwrap_or(&[]).to_vec(),
        _ => args.clone(),
    }
}

/// A fragment output the wrapper rewrites.
struct Fallback {
    location: u32,
    /// The original `Output` variable, its index and its `Output` pointer
    /// type.
    variable: u32,
    at: usize,
    pointer: u32,
    vector: u32,
    float: u32,
    /// The new `Output` variable that takes `Location`.
    output: u32,
}

/// A module being rewritten: its instructions as the module declared them,
/// and the insertions and removals that apply by their index.
struct Rewrite {
    insts: Vec<Inst>,
    /// Type id to the index of its declaration.
    types: HashMap<u32, usize>,
    next_id: u32,
    /// `Output` pointer type to the `Private` pointer type to the same type.
    private_of: HashMap<u32, u32>,
    dropped: HashSet<usize>,
    before: HashMap<usize, Vec<Inst>>,
    after: HashMap<usize, Vec<Inst>>,
}

impl Rewrite {
    fn id(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id - 1
    }

    /// The operands of the type `id` when it is declared by `op`.
    fn type_args(&self, id: u32, op: u32) -> Option<&[u32]> {
        let inst = &self.insts[*self.types.get(&id)?];
        (inst.op == op).then_some(inst.args.as_slice())
    }

    /// The `Private` pointer type to the type `output_pointer` points to. A
    /// module may declare it already (types are not duplicated), and then
    /// it is reused: it moves up to just after `output_pointer` when it was
    /// declared later, so the variable the pointer types still follows it.
    /// Otherwise a new one is declared there. `output_pointer` itself, which
    /// other outputs share, is never edited.
    fn private_pointer(&mut self, output_pointer: u32) -> GpuResult<u32> {
        if let Some(&id) = self.private_of.get(&output_pointer) {
            return Ok(id);
        }
        let at = *self.types.get(&output_pointer).ok_or(MALFORMED_MODULE)?;
        let pointee = match self.type_args(output_pointer, OP_TYPE_POINTER) {
            Some(&[_, STORAGE_OUTPUT, pointee]) => pointee,
            _ => return Err(MALFORMED_MODULE),
        };
        let existing = self.insts.iter().position(|inst| {
            inst.op == OP_TYPE_POINTER
                && inst.args.get(1) == Some(&STORAGE_PRIVATE)
                && inst.args.get(2) == Some(&pointee)
        });
        let id = match existing {
            Some(found) => {
                let inst = self.insts[found].clone();
                if found > at {
                    self.dropped.insert(found);
                    self.after.entry(at).or_default().push(inst.clone());
                }
                inst.args[0]
            }
            None => {
                let id = self.id();
                self.after
                    .entry(at)
                    .or_default()
                    .push(Inst::new(OP_TYPE_POINTER, &[id, STORAGE_PRIVATE, pointee]));
                id
            }
        };
        self.private_of.insert(output_pointer, id);
        Ok(id)
    }
}

/// (RFC 0011 section 7.3) Rewrite the fragment entry point `entry_point` of
/// the module `words` so that each location in `fallback_locations`, which
/// holds an `A8Unorm` render target on the `R8_UNORM` fallback, writes the
/// alpha its shader produced into the red channel.
///
/// At each location `N` that has an `Output` variable:
///
/// 1. The variable must be a `vec4` of `f32`, not in a block or an array. It
///    becomes a `Private` variable: the `OpVariable`, every
///    `OpAccessChain`/`OpInBoundsAccessChain` rooted at it (directly or
///    through another chain) and their pointer types are retyped, a
///    `Private` pointer type is added when the module lacks one, and its
///    `Location` decoration is removed. A pointer type other outputs share
///    is never edited.
/// 2. A new `Output` `vec4` variable takes `Location N`. From SPIR-V 1.4 the
///    entry point's interface keeps the `Private` variable and lists the new
///    output too; before 1.4 the new output replaces it.
/// 3. Before every `OpReturn` of the entry function the private value `v` is
///    loaded and `(v.w, 0, 0, v.w)` is stored into the new output. A path
///    that discards writes nothing.
///
/// Every other location is untouched. The module comes back unchanged when
/// the list is empty or when no output sits at any listed location (a target
/// with no fragment output keeps its behaviour, RFC 0011 section 6.5).
///
/// Refused as `Unsupported("render target output")`: a variable that is not
/// a plain `vec4` of `f32`; one with a decoration other than `Location` and
/// `RelaxedPrecision` (a `Component`, an `Index`, a group decoration);
/// several variables at one location; a non-scalar, non-vector output at a
/// lower location, which may cover this one; an output another entry point
/// lists; and any use of a pointer into the variable other than `OpLoad`,
/// `OpStore` and `OpCopyMemory` through it and the chains above (an
/// `OpFunctionCall` argument, an `OpCopyObject`, a stored pointer, ...).
/// An entry point the module lacks is `InvalidArgument("shader entry
/// point")`; words that are not a module are `InvalidArgument("malformed
/// spir-v")`.
pub(crate) fn export_wrapper(
    words: &[u32],
    entry_point: &str,
    fallback_locations: &[u32],
) -> GpuResult<Vec<u32>> {
    if fallback_locations.is_empty() {
        return Ok(words.to_vec());
    }
    if words.len() < 5 || words[0] != MAGIC || words[1] > MAX_VERSION || words[1] & 0xFF00_00FF != 0
    {
        return Err(MALFORMED_MODULE);
    }
    let keeps_private = words[1] >= 0x0001_0400;
    let insts = split(words)?;
    let first_function = insts
        .iter()
        .position(|inst| inst.op == OP_FUNCTION)
        .ok_or(MALFORMED_MODULE)?;
    let mut types = HashMap::new();
    for (at, inst) in insts[..first_function].iter().enumerate() {
        if (19..=38).contains(&inst.op) {
            types.insert(*inst.args.first().ok_or(MALFORMED_MODULE)?, at);
        }
    }
    let mut rw = Rewrite {
        insts,
        types,
        next_id: words[3],
        private_of: HashMap::new(),
        dropped: HashSet::new(),
        before: HashMap::new(),
        after: HashMap::new(),
    };

    let (entry_at, function, interface_from) = rw
        .insts
        .iter()
        .enumerate()
        .find_map(|(at, inst)| {
            if inst.op != OP_ENTRY_POINT || inst.args.first() != Some(&FRAGMENT_MODEL) {
                return None;
            }
            let (name, used) = string(inst.args.get(2..)?)?;
            (name == entry_point).then(|| (at, inst.args[1], 2 + used))
        })
        .ok_or(GpuError::InvalidArgument("shader entry point"))?;
    let interface = rw.insts[entry_at].args[interface_from..].to_vec();

    // Locations and decorations.
    let mut location: HashMap<u32, u32> = HashMap::new();
    let mut decorations: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut indirect: HashSet<u32> = HashSet::new();
    // `(struct, member, Location)` of every member decorated with a location:
    // an `Output` block places its members by these, not by a `Location` on
    // its variable.
    let mut member_locations: Vec<(u32, u32, u32)> = Vec::new();
    // `OpGroupDecorate` and `OpGroupMemberDecorate`, resolved below.
    let mut group_decorate: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut group_members: Vec<(u32, Vec<u32>)> = Vec::new();
    for inst in &rw.insts[..first_function] {
        match inst.op {
            OP_MEMBER_DECORATE => {
                if let &[structure, member, DECORATION_LOCATION, place, ..] = inst.args.as_slice() {
                    member_locations.push((structure, member, place));
                }
            }
            OP_DECORATE => {
                let &[target, kind, ref rest @ ..] = inst.args.as_slice() else {
                    return Err(MALFORMED_MODULE);
                };
                decorations.entry(target).or_default().push(kind);
                if kind == DECORATION_LOCATION {
                    location.insert(target, *rest.first().ok_or(MALFORMED_MODULE)?);
                }
            }
            OP_GROUP_DECORATE => {
                let &[group, ref targets @ ..] = inst.args.as_slice() else {
                    return Err(MALFORMED_MODULE);
                };
                group_decorate.push((group, targets.to_vec()));
            }
            OP_GROUP_MEMBER_DECORATE => {
                let &[group, ref pairs @ ..] = inst.args.as_slice() else {
                    return Err(MALFORMED_MODULE);
                };
                group_members.push((group, pairs.to_vec()));
            }
            OP_DECORATE_ID | OP_DECORATE_STRING => indirect.extend(inst.args.first()),
            _ => {}
        }
    }
    // A decoration group is an id decorated like any other (`OpDecorate
    // %group ...`) and applied to its targets by `OpGroupDecorate`. Resolve
    // what the group says onto each target, so a `Location` that arrives
    // through a group is a location of that variable (or block member), not
    // a location of an id nothing else names. The kinds join the target's, so
    // the decorations the wrapper cannot keep are refused as for a direct
    // one; a `Location` that came through a group is `grouped_location`,
    // which the wrapper refuses at a fallback location because it would have
    // to edit the group's decoration, shared with every other target.
    let mut grouped_location: HashSet<u32> = HashSet::new();
    for (group, targets) in &group_decorate {
        let kinds = decorations.get(group).cloned().unwrap_or_default();
        let place = location.get(group).copied();
        for &target in targets {
            decorations
                .entry(target)
                .or_default()
                .extend(kinds.iter().copied());
            if let Some(place) = place {
                location.entry(target).or_insert(place);
                grouped_location.insert(target);
            }
        }
    }
    for (group, pairs) in &group_members {
        if let Some(&place) = location.get(group) {
            for pair in pairs.chunks_exact(2) {
                member_locations.push((pair[0], pair[1], place));
            }
        }
    }

    // The entry point's `Output` variables: (index, id, pointer type).
    let outputs: Vec<(usize, u32, u32)> = rw.insts[..first_function]
        .iter()
        .enumerate()
        .filter(|(_, inst)| {
            inst.op == OP_VARIABLE
                && inst.args.get(2) == Some(&STORAGE_OUTPUT)
                && interface.contains(&inst.args[1])
        })
        .map(|(at, inst)| (at, inst.args[1], inst.args[0]))
        .collect();

    let mut fallbacks: Vec<Fallback> = Vec::new();
    let mut seen = HashSet::new();
    for &n in fallback_locations {
        if !seen.insert(n) {
            continue;
        }
        // An array, matrix or struct output at a lower location can cover
        // this one, and the scan does not follow it, so it is refused.
        for &(_, variable, pointer) in &outputs {
            if location.get(&variable).is_some_and(|&lower| lower < n) {
                let pointee = rw
                    .type_args(pointer, OP_TYPE_POINTER)
                    .and_then(|args| args.get(2).copied());
                let plain = pointee.is_some_and(|ty| {
                    rw.types.get(&ty).is_some_and(|&at| {
                        matches!(
                            rw.insts[at].op,
                            OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR
                        )
                    })
                });
                if !plain {
                    return Err(REFUSED_OUTPUT);
                }
            }
        }
        // An `Output` block (or an array of them) places its members with
        // member `Location`s. The wrapper retypes whole variables only, so a
        // member at this location, or a non-scalar member or an array of
        // blocks that can reach it from below, cannot be rewritten, and
        // skipping it as "no output here" would store the shader's red where
        // the fallback needs its alpha. A block that does not reach `n` is
        // left alone.
        for &(_, _, pointer) in &outputs {
            let mut ty = rw
                .type_args(pointer, OP_TYPE_POINTER)
                .and_then(|args| args.get(2).copied());
            let mut arrayed = false;
            while let Some(element) = ty.and_then(|ty| rw.type_args(ty, OP_TYPE_ARRAY)) {
                arrayed = true;
                ty = element.get(1).copied();
            }
            let Some(members) = ty.and_then(|ty| rw.type_args(ty, OP_TYPE_STRUCT)) else {
                continue;
            };
            let structure = ty.unwrap_or_default();
            for &(owner, member, place) in &member_locations {
                if owner != structure {
                    continue;
                }
                let plain = members.get(1 + member as usize).is_some_and(|&member_ty| {
                    rw.types.get(&member_ty).is_some_and(|&at| {
                        matches!(
                            rw.insts[at].op,
                            OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR
                        )
                    })
                });
                if place == n || (place < n && (arrayed || !plain)) {
                    return Err(REFUSED_OUTPUT);
                }
            }
        }
        let mut here = outputs
            .iter()
            .filter(|&&(_, variable, _)| location.get(&variable) == Some(&n));
        let Some(&(at, variable, pointer)) = here.next() else {
            continue;
        };
        if here.next().is_some() {
            return Err(REFUSED_OUTPUT);
        }
        // The variable is a plain `vec4` of `f32`.
        let pointee = rw
            .type_args(pointer, OP_TYPE_POINTER)
            .and_then(|args| args.get(2).copied())
            .ok_or(MALFORMED_MODULE)?;
        let component = match rw.type_args(pointee, OP_TYPE_VECTOR) {
            Some(&[_, component, 4]) => component,
            _ => return Err(REFUSED_OUTPUT),
        };
        if !matches!(rw.type_args(component, OP_TYPE_FLOAT), Some(&[_, 32])) {
            return Err(REFUSED_OUTPUT);
        }
        // Only `Location`, which moves, and `RelaxedPrecision` may stay.
        if indirect.contains(&variable)
            || grouped_location.contains(&variable)
            || decorations.get(&variable).is_some_and(|kinds| {
                kinds.iter().any(|&kind| {
                    !matches!(kind, DECORATION_LOCATION | DECORATION_RELAXED_PRECISION)
                })
            })
        {
            return Err(REFUSED_OUTPUT);
        }
        // Another entry point that lists it would need the same rewrite.
        for (other, inst) in rw.insts.iter().enumerate() {
            if inst.op == OP_ENTRY_POINT
                && other != entry_at
                && interface_start(inst).is_some_and(|from| inst.args[from..].contains(&variable))
            {
                return Err(REFUSED_OUTPUT);
            }
        }
        let output = rw.id();
        fallbacks.push(Fallback {
            location: n,
            variable,
            at,
            pointer,
            vector: pointee,
            float: component,
            output,
        });
    }
    if fallbacks.is_empty() {
        return Ok(words.to_vec());
    }

    // Every pointer into a variable: the variable and the access chains
    // rooted at it, found until no new one appears.
    let mut tracked: HashSet<u32> = fallbacks.iter().map(|fb| fb.variable).collect();
    let mut chains: Vec<usize> = Vec::new();
    loop {
        let known = chains.len();
        for (at, inst) in rw.insts.iter().enumerate().skip(first_function) {
            if matches!(inst.op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                && inst.args.len() >= 3
                && tracked.contains(&inst.args[2])
                && tracked.insert(inst.args[1])
            {
                chains.push(at);
            }
        }
        if chains.len() == known {
            break;
        }
    }
    // A pointer into a variable is loaded from, stored through, copied from
    // or into, or the base of a chain; any other use is refused.
    for (at, inst) in rw.insts.iter().enumerate() {
        if at < first_function && inst.op != OP_SPEC_CONSTANT_OP {
            continue;
        }
        let others = match inst.op {
            OP_LOAD | OP_COPY_MEMORY => Vec::new(),
            OP_STORE => inst.args.get(1..2).unwrap_or(&[]).to_vec(),
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                inst.args.get(3..).unwrap_or(&[]).to_vec()
            }
            _ => id_operands(inst),
        };
        if others.iter().any(|id| tracked.contains(id)) {
            return Err(REFUSED_OUTPUT);
        }
    }

    // Retype the variables and the chains.
    for fb in &fallbacks {
        let private = rw.private_pointer(fb.pointer)?;
        let variable = &mut rw.insts[fb.at].args;
        variable[0] = private;
        variable[2] = STORAGE_PRIVATE;
    }
    for &at in &chains {
        let result = rw.insts[at].args[0];
        let private = rw.private_pointer(result)?;
        rw.insts[at].args[0] = private;
    }

    // The new outputs, their locations, and the zero each export needs.
    let mut zero: HashMap<u32, u32> = HashMap::new();
    let mut globals: Vec<Inst> = Vec::new();
    for fb in &fallbacks {
        if !zero.contains_key(&fb.float) {
            let existing = rw.insts[..first_function]
                .iter()
                .find(|inst| {
                    inst.op == OP_CONSTANT
                        && inst.args.len() == 3
                        && inst.args[0] == fb.float
                        && inst.args[2] == 0
                })
                .map(|inst| inst.args[1]);
            let id = match existing {
                Some(id) => id,
                None => {
                    let id = rw.id();
                    globals.push(Inst::new(OP_CONSTANT, &[fb.float, id, 0]));
                    id
                }
            };
            zero.insert(fb.float, id);
        }
        globals.push(Inst::new(
            OP_VARIABLE,
            &[fb.pointer, fb.output, STORAGE_OUTPUT],
        ));
        let old = rw
            .insts
            .iter()
            .position(|inst| {
                inst.op == OP_DECORATE
                    && inst.args.first() == Some(&fb.variable)
                    && inst.args.get(1) == Some(&DECORATION_LOCATION)
            })
            .ok_or(MALFORMED_MODULE)?;
        rw.dropped.insert(old);
        rw.after.entry(old).or_default().push(Inst::new(
            OP_DECORATE,
            &[fb.output, DECORATION_LOCATION, fb.location],
        ));

        let interface = &mut rw.insts[entry_at].args;
        if keeps_private {
            interface.push(fb.output);
        } else {
            let slot = interface[interface_from..]
                .iter()
                .position(|&id| id == fb.variable)
                .ok_or(MALFORMED_MODULE)?;
            interface[interface_from + slot] = fb.output;
        }
    }
    rw.before.entry(first_function).or_default().extend(globals);

    // The exports, before every return of the entry function.
    let start = rw
        .insts
        .iter()
        .position(|inst| inst.op == OP_FUNCTION && inst.args.get(1) == Some(&function))
        .ok_or(MALFORMED_MODULE)?;
    let end = rw.insts[start..]
        .iter()
        .position(|inst| inst.op == OP_FUNCTION_END)
        .map(|offset| start + offset)
        .ok_or(MALFORMED_MODULE)?;
    let returns: Vec<usize> = (start..end)
        .filter(|&at| rw.insts[at].op == OP_RETURN)
        .collect();
    for at in returns {
        for fb in &fallbacks {
            let (value, alpha, packed) = (rw.id(), rw.id(), rw.id());
            let zero = zero[&fb.float];
            rw.before.entry(at).or_default().extend([
                Inst::new(OP_LOAD, &[fb.vector, value, fb.variable]),
                Inst::new(OP_COMPOSITE_EXTRACT, &[fb.float, alpha, value, 3]),
                Inst::new(
                    OP_COMPOSITE_CONSTRUCT,
                    &[fb.vector, packed, alpha, zero, zero, alpha],
                ),
                Inst::new(OP_STORE, &[fb.output, packed]),
            ]);
        }
    }

    let Rewrite {
        insts,
        next_id,
        dropped,
        mut before,
        mut after,
        ..
    } = rw;
    let mut out = words[..5].to_vec();
    out[3] = next_id;
    for (at, inst) in insts.iter().enumerate() {
        for added in before.remove(&at).iter().flatten() {
            added.encode(&mut out)?;
        }
        if !dropped.contains(&at) {
            inst.encode(&mut out)?;
        }
        for added in after.remove(&at).iter().flatten() {
            added.encode(&mut out)?;
        }
    }
    Ok(out)
}

/// The export wrapper's tests are in `shaders_tests.rs`: hand-written modules,
/// each run before and after by a small interpreter.
#[cfg(test)]
#[path = "shaders_tests.rs"]
mod tests;
