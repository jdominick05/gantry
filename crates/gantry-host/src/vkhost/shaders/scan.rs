use std::collections::{HashMap, HashSet};

use ash::vk;
use gantry_host_api::{GpuError, GpuResult};
use gfx10_spv::spirv::TextureReflection;

use super::super::roots::Member;
use super::{
    string, EntryPoint, MeshModes, MeshOutput, MeshShape, Module, Output, OutputClass,
    BUILTIN_CLIP_DISTANCE, BUILTIN_CULL_DISTANCE, BUILTIN_PRIMITIVE_LINE_INDICES_EXT,
    BUILTIN_PRIMITIVE_POINT_INDICES_EXT, BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT,
    BUILTIN_WORKGROUP_SIZE, CAPABILITY_CLIP_DISTANCE, CAPABILITY_CULL_DISTANCE,
    CAPABILITY_INT64_IMAGE_EXT, CAPABILITY_MULTI_VIEWPORT, CAPABILITY_SHADER_LAYER,
    CAPABILITY_SHADER_VIEWPORT_INDEX, CAPABILITY_SHADER_VIEWPORT_INDEX_LAYER_EXT,
    CAPABILITY_STORAGE_IMAGE_READ_WITHOUT_FORMAT, DECORATION_BINDING, DECORATION_BLOCK,
    DECORATION_BUILT_IN, DECORATION_COMPONENT, DECORATION_DESCRIPTOR_SET, DECORATION_LOCATION,
    DECORATION_OFFSET, DECORATION_PER_PRIMITIVE_EXT, DIM_BUFFER, DIM_SUBPASS_DATA,
    EXECUTION_MODE_DENORM_FLUSH_TO_ZERO, EXECUTION_MODE_LOCAL_SIZE, EXECUTION_MODE_LOCAL_SIZE_ID,
    EXECUTION_MODE_OUTPUT_PRIMITIVES_EXT, EXECUTION_MODE_OUTPUT_TRIANGLES_EXT,
    EXECUTION_MODE_OUTPUT_VERTICES, EXECUTION_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, MAGIC,
    MAX_VERSION, MESH_MODEL, OP_ACCESS_CHAIN, OP_CAPABILITY, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_COMPOSITE_INSERT, OP_CONSTANT, OP_CONSTANT_COMPOSITE, OP_DECORATE,
    OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_EXECUTION_MODE_ID, OP_FUNCTION, OP_FUNCTION_PARAMETER,
    OP_GROUP_DECORATE, OP_GROUP_NON_UNIFORM_ALL_EQUAL, OP_GROUP_NON_UNIFORM_BITWISE_XOR,
    OP_GROUP_NON_UNIFORM_BROADCAST, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
    OP_GROUP_NON_UNIFORM_I_ADD, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
    OP_GROUP_NON_UNIFORM_QUAD_SWAP, OP_GROUP_NON_UNIFORM_SHUFFLE,
    OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_LOAD, OP_MEMBER_DECORATE,
    OP_SPEC_CONSTANT_OP, OP_TYPE_ARRAY, OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_IMAGE, OP_TYPE_INT,
    OP_TYPE_POINTER, OP_TYPE_RUNTIME_ARRAY, OP_TYPE_SAMPLER, OP_TYPE_STRUCT, OP_TYPE_VECTOR,
    OP_VARIABLE, OP_VECTOR_SHUFFLE, STORAGE_INPUT, STORAGE_OUTPUT, STORAGE_PUSH_CONSTANT,
    STORAGE_UNIFORM_CONSTANT, STORAGE_WORKGROUP,
};
use crate::context::SubgroupSizeOps;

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
                        EXECUTION_MODE_DENORM_FLUSH_TO_ZERO => {
                            if operand(2)? == 32 {
                                module.uses_denorm_flush_to_zero_f32 = true;
                            }
                        }
                        EXECUTION_MODE_SIGNED_ZERO_INF_NAN_PRESERVE => {
                            if operand(2)? == 32 {
                                module.uses_signed_zero_inf_nan_preserve_f32 = true;
                            }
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
}

fn member_is_u32(types: &HashMap<u32, Type>, component: u32) -> bool {
    types.get(&component)
        == Some(&Type::Int {
            width: 32,
            signed: false,
        })
}
