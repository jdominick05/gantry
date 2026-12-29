//! Synthetic geometry shader expansion for [`PrimitiveTopology::RectList`](gantry_host_api::pipeline::PrimitiveTopology::RectList).
//!
//! Each input 3-vertex triangle `(v0, v1, v2)` defines a rectangle whose fourth
//! corner `v3` is extrapolated in clip space. The right-angle corner `c` opposite
//! the longest projected 2D edge is emitted first so both triangles of the
//! 4-vertex strip `(c, a, b, v3)` preserve the exact winding of `(v0, v1, v2)`.
//! Flat attributes, integer outputs, `Layer`, and `ViewportIndex` broadcast
//! `v[0]` to all four emitted vertices so both triangles observe the same
//! provoking vertex.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use ash::vk;
use gantry_host_api::{GpuError, GpuResult};

use super::vk_error;

const MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
const MAX_VERSION: u32 = 0x0001_0600;

const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_GROUP_DECORATE: u32 = 74;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_F_ADD: u32 = 129;
const OP_F_SUB: u32 = 131;
const OP_F_DIV: u32 = 136;
const OP_DOT: u32 = 148;
const OP_LOGICAL_AND: u32 = 167;
const OP_SELECT: u32 = 169;
const OP_F_ORD_GREATER_THAN: u32 = 186;
const OP_F_ORD_GREATER_THAN_EQUAL: u32 = 190;
const OP_EMIT_VERTEX: u32 = 218;
const OP_END_PRIMITIVE: u32 = 219;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;

const GLSL_STD_450_FABS: u32 = 4;

const CAP_SHADER: u32 = 1;
const CAP_GEOMETRY: u32 = 2;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_MULTI_VIEWPORT: u32 = 57;

const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_MODEL_GLSL450: u32 = 1;

const MODEL_VERTEX: u32 = 0;
const MODEL_GEOMETRY: u32 = 3;
const MODEL_FRAGMENT: u32 = 4;

const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;

const STORAGE_INPUT: u32 = 1;
const STORAGE_OUTPUT: u32 = 3;

const DEC_BLOCK: u32 = 2;
const DEC_BUILT_IN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const DEC_LOCATION: u32 = 30;
const DEC_COMPONENT: u32 = 31;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;

/// Leaf cache (Lock Level 9) of synthesized `RectList` geometry shader modules
/// paired with the SPIR-V byte length each module was created from.
/// Destroyed on `VkHost::drop` after every pipeline referencing them is freed.
pub(crate) type RectListGsCache = Mutex<HashMap<RectListGsKey, (vk::ShaderModule, u64)>>;

pub(crate) fn drain_rect_list_gs_cache(cache: &mut RectListGsCache, device: &ash::Device) {
    let modules = cache.get_mut().unwrap_or_else(|poison| poison.into_inner());
    for (_, (module, _)) in modules.drain() {
        unsafe { device.destroy_shader_module(module, None) };
    }
}

/// Snapshot `(cached_module_count, total_spirv_bytes)` for `cache`.
pub(crate) fn rect_list_gs_cache_stats(cache: &RectListGsCache) -> (u64, u64) {
    let map = cache.lock().unwrap_or_else(|poison| poison.into_inner());
    let count = map.len() as u64;
    let bytes = map.values().fold(0u64, |acc, &(_, spirv_bytes)| {
        acc.saturating_add(spirv_bytes)
    });
    (count, bytes)
}

/// Fetch or lazily synthesize + cache the `vk::ShaderModule` for `key`.
///
/// The cache mutex is only held for map lookup/insertion, never across
/// `vkCreateShaderModule` or `vkCreateGraphicsPipelines`.
pub(crate) fn get_or_create_gs_module(
    device: &ash::Device,
    cache: &RectListGsCache,
    key: &RectListGsKey,
) -> GpuResult<vk::ShaderModule> {
    if let Some(&(module, _)) = cache
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .get(key)
    {
        return Ok(module);
    }
    let words = synthesize_rect_list_gs(key);
    let spirv_bytes = (words.len() as u64).saturating_mul(4);
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    let module = unsafe { device.create_shader_module(&info, None) }.map_err(vk_error)?;
    let mut map = cache.lock().unwrap_or_else(|poison| poison.into_inner());
    if let Some(&(existing, _)) = map.get(key) {
        drop(map);
        unsafe { device.destroy_shader_module(module, None) };
        return Ok(existing);
    }
    map.insert(key.clone(), (module, spirv_bytes));
    Ok(module)
}

/// The geometry stage of a rect list: a module of the cache, or the code where
/// stages carry their own.
pub(crate) enum RectListStage {
    Module(vk::ShaderModule),
    Code(Vec<u32>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum RectListScalar {
    F32,
    U32,
    I32,
}

impl RectListScalar {
    fn is_int(self) -> bool {
        matches!(self, Self::U32 | Self::I32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct RectListValueType {
    pub(crate) scalar: RectListScalar,
    /// `1` for scalar, `2..=4` for vector.
    pub(crate) components: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct RectListInterp {
    pub(crate) flat: bool,
    pub(crate) no_perspective: bool,
    pub(crate) centroid: bool,
    pub(crate) sample: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct RectListLocationOutput {
    pub(crate) location: u32,
    pub(crate) component: Option<u32>,
    pub(crate) ty: RectListValueType,
    pub(crate) interp: RectListInterp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum RectListBuiltin {
    Position,
    /// `input_loc` is the remapped `Location` used between the patched VS and
    /// the GS because Vulkan forbids `Input BuiltIn Layer` in Geometry stages
    /// (`VUID-Layer-Layer-04274`).
    Layer {
        signed: bool,
        input_loc: u32,
    },
    /// `input_loc` is the remapped `Location` used between the patched VS and
    /// the GS because Vulkan forbids `Input BuiltIn ViewportIndex` in Geometry
    /// stages (`VUID-Layer-Layer-04274`).
    ViewportIndex {
        signed: bool,
        input_loc: u32,
    },
    ClipDistance {
        len: u32,
    },
    CullDistance {
        len: u32,
    },
}

impl RectListBuiltin {
    fn discriminant(self) -> u8 {
        match self {
            Self::Position => 0,
            Self::Layer { .. } => 1,
            Self::ViewportIndex { .. } => 2,
            Self::ClipDistance { .. } => 3,
            Self::CullDistance { .. } => 4,
        }
    }
}

/// Canonical interface key for a synthesized `RectList` geometry shader.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RectListGsKey {
    /// Built-in fields inside the VS `gl_PerVertex` `Block` struct (exact VS member order).
    pub(crate) block_builtins: Vec<RectListBuiltin>,
    /// Standalone `Output` built-in variables outside any `Block` (canonical order).
    pub(crate) bare_builtins: Vec<RectListBuiltin>,
    /// All `Location`-decorated VS `Output` variables sorted by `(location, component)`.
    pub(crate) locations: Vec<RectListLocationOutput>,
    /// `Some(signed)` when the FS entry point reads `BuiltIn PrimitiveId`.
    pub(crate) fs_primitive_id: Option<bool>,
}

// ── SPIR-V interface extraction ─────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParsedType {
    Int { width: u32, signed: bool },
    Float { width: u32 },
    Vector { component: u32, count: u32 },
    Matrix,
    Array { element: u32, length: u32 },
    RuntimeArray,
    Struct,
    Pointer { storage: u32, pointee: u32 },
    Other,
}

#[derive(Clone, Debug, Default)]
struct VarDecorations {
    built_in: Option<u32>,
    location: Option<u32>,
    component: Option<u32>,
    interp: RectListInterp,
}

#[derive(Clone, Debug)]
struct ParsedEntryPoint {
    model: u32,
    name: String,
    interface: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
struct ParsedModule {
    types: HashMap<u32, ParsedType>,
    structs: HashMap<u32, Vec<u32>>,
    blocks: HashSet<u32>,
    u32_constants: HashMap<u32, u32>,
    variables: Vec<(u32, u32, u32)>,
    decorations: HashMap<u32, VarDecorations>,
    member_built_ins: HashMap<(u32, u32), u32>,
    member_locations: HashSet<(u32, u32)>,
    member_flat: HashSet<(u32, u32)>,
    entry_points: Vec<ParsedEntryPoint>,
}

fn read_string(words: &[u32]) -> Option<(String, usize)> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let end = bytes.iter().position(|&b| b == 0)?;
    let text = String::from_utf8(bytes[..end].to_vec()).ok()?;
    Some((text, (end + 1).div_ceil(4)))
}

fn parse_module(words: &[u32]) -> GpuResult<ParsedModule> {
    const MALFORMED: GpuError = GpuError::InvalidArgument("malformed spir-v");
    if words.len() < 5 || words[0] != MAGIC || words[1] > MAX_VERSION || words[1] & 0xFF00_00FF != 0
    {
        return Err(MALFORMED);
    }
    let mut m = ParsedModule::default();
    let mut groups: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut at = 5usize;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return Err(MALFORMED);
        }
        let op = words[at] & 0xFFFF;
        let args = &words[at + 1..at + count];
        let arg = |i: usize| args.get(i).copied().ok_or(MALFORMED);
        match op {
            OP_ENTRY_POINT => {
                let rest = args.get(2..).unwrap_or(&[]);
                let (name, used) = read_string(rest).ok_or(MALFORMED)?;
                m.entry_points.push(ParsedEntryPoint {
                    model: arg(0)?,
                    name,
                    interface: rest[used..].to_vec(),
                });
            }
            OP_TYPE_INT => {
                m.types.insert(
                    arg(0)?,
                    ParsedType::Int {
                        width: arg(1)?,
                        signed: arg(2)? != 0,
                    },
                );
            }
            OP_TYPE_FLOAT => {
                m.types
                    .insert(arg(0)?, ParsedType::Float { width: arg(1)? });
            }
            OP_TYPE_VECTOR => {
                m.types.insert(
                    arg(0)?,
                    ParsedType::Vector {
                        component: arg(1)?,
                        count: arg(2)?,
                    },
                );
            }
            OP_TYPE_MATRIX => {
                m.types.insert(arg(0)?, ParsedType::Matrix);
            }
            OP_TYPE_ARRAY => {
                m.types.insert(
                    arg(0)?,
                    ParsedType::Array {
                        element: arg(1)?,
                        length: arg(2)?,
                    },
                );
            }
            OP_TYPE_RUNTIME_ARRAY => {
                m.types.insert(arg(0)?, ParsedType::RuntimeArray);
            }
            OP_TYPE_STRUCT => {
                let id = arg(0)?;
                m.types.insert(id, ParsedType::Struct);
                m.structs.insert(id, args[1..].to_vec());
            }
            OP_TYPE_POINTER => {
                m.types.insert(
                    arg(0)?,
                    ParsedType::Pointer {
                        storage: arg(1)?,
                        pointee: arg(2)?,
                    },
                );
            }
            OP_TYPE_VOID | OP_TYPE_BOOL => {
                m.types.insert(arg(0)?, ParsedType::Other);
            }
            OP_CONSTANT => {
                let ty = arg(0)?;
                let id = arg(1)?;
                if let Some(&ParsedType::Int { width: 32, .. }) = m.types.get(&ty) {
                    m.u32_constants.insert(id, arg(2)?);
                }
            }
            OP_VARIABLE => {
                m.variables.push((arg(1)?, arg(0)?, arg(2)?));
            }
            OP_DECORATE => {
                let target = arg(0)?;
                match arg(1)? {
                    DEC_BLOCK => {
                        m.blocks.insert(target);
                    }
                    DEC_BUILT_IN => {
                        m.decorations.entry(target).or_default().built_in = Some(arg(2)?);
                    }
                    DEC_LOCATION => {
                        m.decorations.entry(target).or_default().location = Some(arg(2)?);
                    }
                    DEC_COMPONENT => {
                        m.decorations.entry(target).or_default().component = Some(arg(2)?);
                    }
                    DEC_FLAT => {
                        m.decorations.entry(target).or_default().interp.flat = true;
                    }
                    DEC_NO_PERSPECTIVE => {
                        m.decorations
                            .entry(target)
                            .or_default()
                            .interp
                            .no_perspective = true;
                    }
                    DEC_CENTROID => {
                        m.decorations.entry(target).or_default().interp.centroid = true;
                    }
                    DEC_SAMPLE => {
                        m.decorations.entry(target).or_default().interp.sample = true;
                    }
                    _ => {}
                }
            }
            OP_MEMBER_DECORATE => {
                let st = arg(0)?;
                let member = arg(1)?;
                match arg(2)? {
                    DEC_BUILT_IN => {
                        m.member_built_ins.insert((st, member), arg(3)?);
                    }
                    DEC_LOCATION => {
                        m.member_locations.insert((st, member));
                    }
                    DEC_FLAT => {
                        m.member_flat.insert((st, member));
                    }
                    _ => {}
                }
            }
            OP_GROUP_DECORATE => {
                groups.push((arg(0)?, args[1..].to_vec()));
            }
            _ => {}
        }
        at += count;
    }

    for (group, targets) in groups {
        let Some(g) = m.decorations.get(&group).cloned() else {
            continue;
        };
        for target in targets {
            let d = m.decorations.entry(target).or_default();
            if d.built_in.is_none() {
                d.built_in = g.built_in;
            }
            if d.location.is_none() {
                d.location = g.location;
            }
            if d.component.is_none() {
                d.component = g.component;
            }
            d.interp.flat |= g.interp.flat;
            d.interp.no_perspective |= g.interp.no_perspective;
            d.interp.centroid |= g.interp.centroid;
            d.interp.sample |= g.interp.sample;
        }
    }

    Ok(m)
}

fn classify_value_type(m: &ParsedModule, ty_id: u32) -> Option<RectListValueType> {
    let classify_scalar = |id: u32| match m.types.get(&id)? {
        ParsedType::Float { width: 32 } => Some(RectListScalar::F32),
        ParsedType::Int {
            width: 32,
            signed: false,
        } => Some(RectListScalar::U32),
        ParsedType::Int {
            width: 32,
            signed: true,
        } => Some(RectListScalar::I32),
        _ => None,
    };
    match m.types.get(&ty_id)? {
        &ParsedType::Vector { component, count } if (2..=4).contains(&count) => {
            Some(RectListValueType {
                scalar: classify_scalar(component)?,
                components: count,
            })
        }
        _ => Some(RectListValueType {
            scalar: classify_scalar(ty_id)?,
            components: 1,
        }),
    }
}

fn is_f16_value_type(m: &ParsedModule, ty_id: u32) -> bool {
    let scalar = match m.types.get(&ty_id) {
        Some(&ParsedType::Vector { component, .. }) => component,
        _ => ty_id,
    };
    matches!(m.types.get(&scalar), Some(&ParsedType::Float { width: 16 }))
}

fn classify_builtin(m: &ParsedModule, built_in: u32, ty_id: u32) -> GpuResult<RectListBuiltin> {
    match built_in {
        BUILTIN_POSITION => match m.types.get(&ty_id) {
            Some(&ParsedType::Vector {
                component,
                count: 4,
            }) if matches!(
                m.types.get(&component),
                Some(&ParsedType::Float { width: 32 })
            ) =>
            {
                Ok(RectListBuiltin::Position)
            }
            _ => Err(GpuError::Unsupported("rect list unsupported builtin")),
        },
        BUILTIN_LAYER => match m.types.get(&ty_id) {
            Some(&ParsedType::Int { width: 32, signed }) => Ok(RectListBuiltin::Layer {
                signed,
                input_loc: 0,
            }),
            _ => Err(GpuError::Unsupported("rect list unsupported builtin")),
        },
        BUILTIN_VIEWPORT_INDEX => match m.types.get(&ty_id) {
            Some(&ParsedType::Int { width: 32, signed }) => Ok(RectListBuiltin::ViewportIndex {
                signed,
                input_loc: 0,
            }),
            _ => Err(GpuError::Unsupported("rect list unsupported builtin")),
        },
        BUILTIN_CLIP_DISTANCE | BUILTIN_CULL_DISTANCE => {
            let Some(&ParsedType::Array { element, length }) = m.types.get(&ty_id) else {
                return Err(GpuError::Unsupported("rect list unsupported builtin"));
            };
            if !matches!(
                m.types.get(&element),
                Some(&ParsedType::Float { width: 32 })
            ) {
                return Err(GpuError::Unsupported("rect list unsupported builtin"));
            }
            let Some(&len) = m.u32_constants.get(&length).filter(|&&n| n > 0) else {
                return Err(GpuError::Unsupported("rect list unsupported builtin"));
            };
            if built_in == BUILTIN_CLIP_DISTANCE {
                Ok(RectListBuiltin::ClipDistance { len })
            } else {
                Ok(RectListBuiltin::CullDistance { len })
            }
        }
        _ => Err(GpuError::Unsupported("rect list unsupported builtin")),
    }
}

/// Extract the canonical `RectListGsKey` from raw VS and FS SPIR-V words,
/// optionally returning a patched VS module when bare `BuiltIn Layer` or
/// `BuiltIn ViewportIndex` outputs are remapped to unused `Location` slots
/// (Vulkan forbids `Input BuiltIn Layer`/`ViewportIndex` in Geometry shaders,
/// `VUID-Layer-Layer-04274`).
///
/// Fails closed (`GpuError::Unsupported`) on any unhandled output type,
/// array/matrix location output, unsupported built-in (e.g. `PointSize`),
/// block `Layer`/`ViewportIndex`, duplicate built-in, or missing `BuiltIn Position`.
pub(crate) fn extract_rect_list_gs_key_and_vs(
    vertex: &[u32],
    vs_entry: &str,
    fragment: &[u32],
    fs_entry: &str,
) -> GpuResult<(RectListGsKey, Option<Vec<u32>>)> {
    let vs = parse_module(vertex)?;
    let fs = parse_module(fragment)?;

    let vs_ep = vs
        .entry_points
        .iter()
        .find(|e| e.model == MODEL_VERTEX && e.name == vs_entry)
        .ok_or(GpuError::InvalidArgument("shader entry point"))?;
    let fs_ep = fs
        .entry_points
        .iter()
        .find(|e| e.model == MODEL_FRAGMENT && e.name == fs_entry)
        .ok_or(GpuError::InvalidArgument("shader entry point"))?;

    // Inspect FS inputs for `BuiltIn PrimitiveId` and `Flat` locations.
    let fs_iface: HashSet<u32> = fs_ep.interface.iter().copied().collect();
    let mut fs_primitive_id: Option<bool> = None;
    let mut fs_flat: Vec<(u32, Option<u32>)> = Vec::new();
    for &(var_id, ptr_ty, storage) in &fs.variables {
        if storage != STORAGE_INPUT || !fs_iface.contains(&var_id) {
            continue;
        }
        let Some(&ParsedType::Pointer { pointee, .. }) = fs.types.get(&ptr_ty) else {
            continue;
        };
        let dec = fs.decorations.get(&var_id);
        if let Some(members) = fs.structs.get(&pointee) {
            let var_flat = dec.is_some_and(|d| d.interp.flat && d.built_in.is_none());
            let any_member_flat = (0..members.len()).any(|idx| {
                fs.member_flat.contains(&(pointee, idx as u32))
                    && !fs.member_built_ins.contains_key(&(pointee, idx as u32))
            });
            if var_flat || any_member_flat {
                return Err(GpuError::Unsupported("rect list"));
            }
        }
        if let Some(d) = dec {
            if d.built_in == Some(BUILTIN_PRIMITIVE_ID) {
                let signed = match fs.types.get(&pointee) {
                    Some(&ParsedType::Int { width: 32, signed }) => signed,
                    _ => return Err(GpuError::Unsupported("rect list unsupported builtin")),
                };
                fs_primitive_id = Some(signed);
            } else if d.interp.flat && d.built_in.is_none() {
                if let Some(loc) = d.location {
                    fs_flat.push((loc, d.component));
                } else {
                    return Err(GpuError::Unsupported("rect list"));
                }
            }
        }
    }

    let vs_iface: HashSet<u32> = vs_ep.interface.iter().copied().collect();
    let mut block_builtins: Vec<RectListBuiltin> = Vec::new();
    let mut bare_builtins: Vec<RectListBuiltin> = Vec::new();
    let mut locations: Vec<RectListLocationOutput> = Vec::new();
    let mut remap_vars: Vec<(u32, u32, usize)> = Vec::new(); // (var_id, builtin_code, bare_builtins idx)
    let mut seen_builtins = HashSet::new();
    let mut record_builtin = |kind: RectListBuiltin| -> GpuResult<()> {
        if !seen_builtins.insert(kind.discriminant()) {
            return Err(GpuError::Unsupported("rect list duplicate builtin"));
        }
        Ok(())
    };

    for &(var_id, ptr_ty, storage) in &vs.variables {
        if storage != STORAGE_OUTPUT || !vs_iface.contains(&var_id) {
            continue;
        }
        let Some(&ParsedType::Pointer { pointee, .. }) = vs.types.get(&ptr_ty) else {
            return Err(GpuError::Unsupported("rect list unsupported output"));
        };
        let dec = vs.decorations.get(&var_id);
        if let Some(built_in) = dec.and_then(|d| d.built_in) {
            let kind = classify_builtin(&vs, built_in, pointee)?;
            record_builtin(kind)?;
            let idx = bare_builtins.len();
            bare_builtins.push(kind);
            if matches!(
                kind,
                RectListBuiltin::Layer { .. } | RectListBuiltin::ViewportIndex { .. }
            ) {
                remap_vars.push((var_id, built_in, idx));
            }
            continue;
        }
        if let Some(loc) = dec.and_then(|d| d.location) {
            if is_f16_value_type(&vs, pointee) {
                return Err(GpuError::Unsupported("rect list"));
            }
            let ty = classify_value_type(&vs, pointee)
                .ok_or(GpuError::Unsupported("rect list unsupported output"))?;
            let component = dec.and_then(|d| d.component);
            if component.is_some_and(|c| c >= 4 || c + ty.components > 4) {
                return Err(GpuError::Unsupported("rect list unsupported output"));
            }
            let vs_interp = dec.map(|d| d.interp).unwrap_or_default();
            let fs_is_flat = fs_flat.iter().any(|&(fs_loc, fs_comp)| {
                fs_loc == loc && (fs_comp.is_none() || component.is_none() || fs_comp == component)
            });
            // Key Flat broadcasting to the FS input decoration (plus integer
            // outputs, which Vulkan requires to be Flat).
            let interp = if ty.scalar.is_int() || fs_is_flat {
                RectListInterp {
                    flat: true,
                    no_perspective: false,
                    centroid: false,
                    sample: false,
                }
            } else {
                RectListInterp {
                    flat: false,
                    ..vs_interp
                }
            };
            locations.push(RectListLocationOutput {
                location: loc,
                component,
                ty,
                interp,
            });
            continue;
        }
        if vs.blocks.contains(&pointee) {
            if !block_builtins.is_empty() {
                return Err(GpuError::Unsupported("rect list unsupported output"));
            }
            let members = vs
                .structs
                .get(&pointee)
                .ok_or(GpuError::Unsupported("rect list unsupported output"))?;
            for (idx, &member_ty) in members.iter().enumerate() {
                let mkey = (pointee, idx as u32);
                if vs.member_locations.contains(&mkey) {
                    return Err(GpuError::Unsupported("rect list unsupported output"));
                }
                let Some(&bi) = vs.member_built_ins.get(&mkey) else {
                    return Err(GpuError::Unsupported("rect list unsupported builtin"));
                };
                let kind = classify_builtin(&vs, bi, member_ty)?;
                if matches!(
                    kind,
                    RectListBuiltin::Layer { .. } | RectListBuiltin::ViewportIndex { .. }
                ) {
                    return Err(GpuError::Unsupported("rect list block layer/viewport"));
                }
                record_builtin(kind)?;
                block_builtins.push(kind);
            }
            continue;
        }
        return Err(GpuError::Unsupported("rect list unsupported output"));
    }

    if !seen_builtins.contains(&RectListBuiltin::Position.discriminant()) {
        return Err(GpuError::Unsupported("rect list missing position"));
    }

    // Remap bare Layer/ViewportIndex VS outputs to unused Location slots.
    let patched_vs = if remap_vars.is_empty() {
        None
    } else {
        let mut used_locs: HashSet<u32> = locations.iter().map(|o| o.location).collect();
        let mut patched = vertex.to_vec();
        let mut next_loc = 0u32;
        for (var_id, bi_code, bare_idx) in remap_vars {
            while used_locs.contains(&next_loc) {
                next_loc += 1;
            }
            if next_loc >= 32 {
                return Err(GpuError::Unsupported("rect list unsupported output"));
            }
            used_locs.insert(next_loc);
            let loc = next_loc;
            next_loc += 1;
            match &mut bare_builtins[bare_idx] {
                RectListBuiltin::Layer { input_loc, .. }
                | RectListBuiltin::ViewportIndex { input_loc, .. } => {
                    *input_loc = loc;
                }
                _ => {}
            }
            // Patch `OpDecorate <var_id> BuiltIn <bi_code>` in place to
            // `OpDecorate <var_id> Location <loc>`.
            let mut found = false;
            let mut at = 5usize;
            while at < patched.len() {
                let count = (patched[at] >> 16) as usize;
                let op = patched[at] & 0xFFFF;
                if op == OP_DECORATE
                    && count == 4
                    && patched[at + 1] == var_id
                    && patched[at + 2] == DEC_BUILT_IN
                    && patched[at + 3] == bi_code
                {
                    patched[at + 2] = DEC_LOCATION;
                    patched[at + 3] = loc;
                    found = true;
                    break;
                }
                at += count;
            }
            if !found {
                return Err(GpuError::Unsupported("rect list unsupported builtin"));
            }
        }
        Some(patched)
    };

    bare_builtins.sort();
    locations.sort_by_key(|o| (o.location, o.component));

    Ok((
        RectListGsKey {
            block_builtins,
            bare_builtins,
            locations,
            fs_primitive_id,
        },
        patched_vs,
    ))
}

#[cfg(test)]
pub(crate) fn extract_rect_list_gs_key(
    vertex: &[u32],
    vs_entry: &str,
    fragment: &[u32],
    fs_entry: &str,
) -> GpuResult<RectListGsKey> {
    extract_rect_list_gs_key_and_vs(vertex, vs_entry, fragment, fs_entry).map(|(key, _)| key)
}

// ── SPIR-V Geometry Shader synthesizer ──────────────────────────────────────

struct SpvBuilder {
    next_id: u32,
    capabilities: Vec<u32>,
    ext_imports: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decorations: Vec<u32>,
    types_consts: Vec<u32>,
    globals: Vec<u32>,
    body: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            capabilities: Vec::new(),
            ext_imports: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types_consts: Vec::new(),
            globals: Vec::new(),
            body: Vec::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(dst: &mut Vec<u32>, op: u32, args: &[u32]) {
        dst.push((((args.len() + 1) as u32) << 16) | op);
        dst.extend_from_slice(args);
    }

    fn pack_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn finish(self) -> Vec<u32> {
        let total = 5
            + self.capabilities.len()
            + self.ext_imports.len()
            + 3 // OpMemoryModel Logical GLSL450
            + self.entry_points.len()
            + self.exec_modes.len()
            + self.decorations.len()
            + self.types_consts.len()
            + self.globals.len()
            + self.body.len();
        let mut words = Vec::with_capacity(total);
        words.extend_from_slice(&[MAGIC, SPIRV_VERSION_1_5, 0, self.next_id, 0]);
        words.extend_from_slice(&self.capabilities);
        words.extend_from_slice(&self.ext_imports);
        Self::emit(
            &mut words,
            OP_MEMORY_MODEL,
            &[ADDRESSING_LOGICAL, MEMORY_MODEL_GLSL450],
        );
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.decorations);
        words.extend_from_slice(&self.types_consts);
        words.extend_from_slice(&self.globals);
        words.extend_from_slice(&self.body);
        words
    }
}

#[derive(Clone, Copy)]
struct CoreTypes {
    void_ty: u32,
    fn_ty: u32,
    bool_ty: u32,
    u32_ty: u32,
    i32_ty: u32,
    f32_ty: u32,
    vec2f_ty: u32,
    vec3f_ty: u32,
    vec4f_ty: u32,
    c_u32: [u32; 4],
    c_f32_0: u32,
    c_f32_1: u32,
    glsl_ext: u32,
}

#[derive(Default)]
struct TypeCache {
    vectors: HashMap<(u32, u32), u32>,
    arrays: HashMap<(u32, u32), u32>,
    pointers: HashMap<(u32, u32), u32>,
    u32_consts: HashMap<u32, u32>,
}

impl TypeCache {
    fn u32_const(&mut self, b: &mut SpvBuilder, u32_ty: u32, value: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&value) {
            return id;
        }
        let id = b.id();
        SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[u32_ty, id, value]);
        self.u32_consts.insert(value, id);
        id
    }

    fn vector(&mut self, b: &mut SpvBuilder, scalar_ty: u32, count: u32) -> u32 {
        if let Some(&id) = self.vectors.get(&(scalar_ty, count)) {
            return id;
        }
        let id = b.id();
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[id, scalar_ty, count]);
        self.vectors.insert((scalar_ty, count), id);
        id
    }

    fn array(&mut self, b: &mut SpvBuilder, elem_ty: u32, len: u32, u32_ty: u32) -> u32 {
        if let Some(&id) = self.arrays.get(&(elem_ty, len)) {
            return id;
        }
        let len_id = self.u32_const(b, u32_ty, len);
        let id = b.id();
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_ARRAY, &[id, elem_ty, len_id]);
        self.arrays.insert((elem_ty, len), id);
        id
    }

    fn pointer(&mut self, b: &mut SpvBuilder, storage: u32, pointee_ty: u32) -> u32 {
        if let Some(&id) = self.pointers.get(&(storage, pointee_ty)) {
            return id;
        }
        let id = b.id();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[id, storage, pointee_ty],
        );
        self.pointers.insert((storage, pointee_ty), id);
        id
    }

    fn value_ty(&mut self, b: &mut SpvBuilder, core: CoreTypes, vt: RectListValueType) -> u32 {
        let scalar = match vt.scalar {
            RectListScalar::F32 => core.f32_ty,
            RectListScalar::U32 => core.u32_ty,
            RectListScalar::I32 => core.i32_ty,
        };
        if vt.components == 1 {
            scalar
        } else {
            self.vector(b, scalar, vt.components)
        }
    }
}

fn builtin_code_and_ty(
    b: &mut SpvBuilder,
    tc: &mut TypeCache,
    core: CoreTypes,
    kind: RectListBuiltin,
) -> (u32, u32) {
    match kind {
        RectListBuiltin::Position => (BUILTIN_POSITION, core.vec4f_ty),
        RectListBuiltin::Layer { signed, .. } => (
            BUILTIN_LAYER,
            if signed { core.i32_ty } else { core.u32_ty },
        ),
        RectListBuiltin::ViewportIndex { signed, .. } => (
            BUILTIN_VIEWPORT_INDEX,
            if signed { core.i32_ty } else { core.u32_ty },
        ),
        RectListBuiltin::ClipDistance { len } => (
            BUILTIN_CLIP_DISTANCE,
            tc.array(b, core.f32_ty, len, core.u32_ty),
        ),
        RectListBuiltin::CullDistance { len } => (
            BUILTIN_CULL_DISTANCE,
            tc.array(b, core.f32_ty, len, core.u32_ty),
        ),
    }
}

/// Emit `c = select(cond0, v0, select(cond1, v1, v2))`,
/// `a = select(cond0, v1, select(cond1, v2, v0))`,
/// `b = select(cond0, v2, select(cond1, v0, v1))`,
/// and return `[c, a, b, (a + b) - c]`.
fn emit_extrapolate_float(
    b: &mut SpvBuilder,
    ty: u32,
    cond0: u32,
    cond1: u32,
    v: [u32; 3],
) -> [u32; 4] {
    let pick = |b: &mut SpvBuilder, x: u32, y: u32, z: u32| {
        let yz = b.id();
        SpvBuilder::emit(&mut b.body, OP_SELECT, &[ty, yz, cond1, y, z]);
        let xyz = b.id();
        SpvBuilder::emit(&mut b.body, OP_SELECT, &[ty, xyz, cond0, x, yz]);
        xyz
    };
    let vc = pick(b, v[0], v[1], v[2]);
    let va = pick(b, v[1], v[2], v[0]);
    let vb = pick(b, v[2], v[0], v[1]);
    let ab = b.id();
    SpvBuilder::emit(&mut b.body, OP_F_ADD, &[ty, ab, va, vb]);
    let v3 = b.id();
    SpvBuilder::emit(&mut b.body, OP_F_SUB, &[ty, v3, ab, vc]);
    [vc, va, vb, v3]
}

fn emit_select_corners(
    b: &mut SpvBuilder,
    ty: u32,
    cond0: u32,
    cond1: u32,
    v: [u32; 3],
) -> [u32; 3] {
    let pick = |b: &mut SpvBuilder, x: u32, y: u32, z: u32| {
        let yz = b.id();
        SpvBuilder::emit(&mut b.body, OP_SELECT, &[ty, yz, cond1, y, z]);
        let xyz = b.id();
        SpvBuilder::emit(&mut b.body, OP_SELECT, &[ty, xyz, cond0, x, yz]);
        xyz
    };
    [
        pick(b, v[0], v[1], v[2]),
        pick(b, v[1], v[2], v[0]),
        pick(b, v[2], v[0], v[1]),
    ]
}

/// Values prepared for the 4 emitted vertices of one output variable or member.
#[derive(Clone)]
enum OutEmit {
    ScalarOrVec {
        /// Variable id (or struct variable + member index constant).
        target: u32,
        member: Option<u32>,
        ptr_ty: u32,
        values: [u32; 4],
    },
    DistanceArray {
        target: u32,
        member: Option<u32>,
        elem_ptr_ty: u32,
        /// Per element `k`, the 4 emitted `f32` values `[c, a, b, v3]`.
        elems: Vec<[u32; 4]>,
    },
}

/// Synthesize a Vulkan 1.3 SPIR-V Geometry Shader module for `key`.
pub(crate) fn synthesize_rect_list_gs(key: &RectListGsKey) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let mut tc = TypeCache::default();

    let all_builtins = key.block_builtins.iter().chain(&key.bare_builtins);
    let uses_clip = all_builtins
        .clone()
        .any(|k| matches!(k, RectListBuiltin::ClipDistance { .. }));
    let uses_cull = all_builtins
        .clone()
        .any(|k| matches!(k, RectListBuiltin::CullDistance { .. }));
    let uses_viewport = all_builtins
        .clone()
        .any(|k| matches!(k, RectListBuiltin::ViewportIndex { .. }));
    let uses_sample = key.locations.iter().any(|o| o.interp.sample);

    // Capabilities
    SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
    SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_GEOMETRY]);
    if uses_clip {
        SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_CLIP_DISTANCE]);
    }
    if uses_cull {
        SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_CULL_DISTANCE]);
    }
    if uses_sample {
        SpvBuilder::emit(
            &mut b.capabilities,
            OP_CAPABILITY,
            &[CAP_SAMPLE_RATE_SHADING],
        );
    }
    if uses_viewport {
        SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_MULTI_VIEWPORT]);
    }

    // GLSL.std.450 import
    let glsl_ext = b.id();
    let mut ext_args = vec![glsl_ext];
    ext_args.extend(SpvBuilder::pack_str("GLSL.std.450"));
    SpvBuilder::emit(&mut b.ext_imports, OP_EXT_INST_IMPORT, &ext_args);

    // Core types & constants
    let void_ty = b.id();
    let fn_ty = b.id();
    let bool_ty = b.id();
    let u32_ty = b.id();
    let i32_ty = b.id();
    let f32_ty = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[void_ty]);
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_BOOL, &[bool_ty]);
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[u32_ty, 32, 0]);
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[i32_ty, 32, 1]);
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
    let vec2f_ty = tc.vector(&mut b, f32_ty, 2);
    let vec3f_ty = tc.vector(&mut b, f32_ty, 3);
    let vec4f_ty = tc.vector(&mut b, f32_ty, 4);
    let c_u32 = [
        tc.u32_const(&mut b, u32_ty, 0),
        tc.u32_const(&mut b, u32_ty, 1),
        tc.u32_const(&mut b, u32_ty, 2),
        tc.u32_const(&mut b, u32_ty, 3),
    ];
    let c_f32_0 = b.id();
    let c_f32_1 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[f32_ty, c_f32_0, 0]);
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_CONSTANT,
        &[f32_ty, c_f32_1, 1.0f32.to_bits()],
    );

    let core = CoreTypes {
        void_ty,
        fn_ty,
        bool_ty,
        u32_ty,
        i32_ty,
        f32_ty,
        vec2f_ty,
        vec3f_ty,
        vec4f_ty,
        c_u32,
        c_f32_0,
        c_f32_1,
        glsl_ext,
    };

    let main_id = b.id();
    let mut interface_ids: Vec<u32> = Vec::new();

    // Input/Output variables for block built-ins (gl_PerVertex).
    let mut block_vars: Option<(u32, u32, Vec<(u32, RectListBuiltin, u32)>)> = None;
    if !key.block_builtins.is_empty() {
        let mut member_tys = Vec::with_capacity(key.block_builtins.len());
        let mut member_meta = Vec::with_capacity(key.block_builtins.len());
        for (idx, &kind) in key.block_builtins.iter().enumerate() {
            let (bi_code, mty) = builtin_code_and_ty(&mut b, &mut tc, core, kind);
            member_tys.push(mty);
            let idx_c = tc.u32_const(&mut b, core.u32_ty, idx as u32);
            member_meta.push((idx_c, kind, mty));
            let _ = bi_code;
        }
        let st_ty = b.id();
        let mut st_args = vec![st_ty];
        st_args.extend_from_slice(&member_tys);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &st_args);
        SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[st_ty, DEC_BLOCK]);
        for (idx, &kind) in key.block_builtins.iter().enumerate() {
            let (bi_code, _) = builtin_code_and_ty(&mut b, &mut tc, core, kind);
            SpvBuilder::emit(
                &mut b.decorations,
                OP_MEMBER_DECORATE,
                &[st_ty, idx as u32, DEC_BUILT_IN, bi_code],
            );
        }
        let in_arr_ty = tc.array(&mut b, st_ty, 3, core.u32_ty);
        let in_ptr_ty = tc.pointer(&mut b, STORAGE_INPUT, in_arr_ty);
        let out_ptr_ty = tc.pointer(&mut b, STORAGE_OUTPUT, st_ty);
        let in_var = b.id();
        let out_var = b.id();
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[in_ptr_ty, in_var, STORAGE_INPUT],
        );
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[out_ptr_ty, out_var, STORAGE_OUTPUT],
        );
        interface_ids.push(in_var);
        interface_ids.push(out_var);
        block_vars = Some((in_var, out_var, member_meta));
    }

    // Input/Output variables for standalone built-ins.
    let mut bare_vars: Vec<(RectListBuiltin, u32, u32, u32)> = Vec::new();
    for &kind in &key.bare_builtins {
        let (bi_code, val_ty) = builtin_code_and_ty(&mut b, &mut tc, core, kind);
        let in_arr_ty = tc.array(&mut b, val_ty, 3, core.u32_ty);
        let in_ptr_ty = tc.pointer(&mut b, STORAGE_INPUT, in_arr_ty);
        let out_ptr_ty = tc.pointer(&mut b, STORAGE_OUTPUT, val_ty);
        let in_var = b.id();
        let out_var = b.id();
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[in_ptr_ty, in_var, STORAGE_INPUT],
        );
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[out_ptr_ty, out_var, STORAGE_OUTPUT],
        );
        match kind {
            RectListBuiltin::Layer { input_loc, .. }
            | RectListBuiltin::ViewportIndex { input_loc, .. } => {
                // Remapped Location on Input (Vulkan forbids Input BuiltIn Layer/ViewportIndex in GS).
                SpvBuilder::emit(
                    &mut b.decorations,
                    OP_DECORATE,
                    &[in_var, DEC_LOCATION, input_loc],
                );
            }
            _ => {
                SpvBuilder::emit(
                    &mut b.decorations,
                    OP_DECORATE,
                    &[in_var, DEC_BUILT_IN, bi_code],
                );
            }
        }
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[out_var, DEC_BUILT_IN, bi_code],
        );
        interface_ids.push(in_var);
        interface_ids.push(out_var);
        bare_vars.push((kind, in_var, out_var, val_ty));
    }

    // Optional PrimitiveId pass-through (gl_PrimitiveID = gl_PrimitiveIDIn).
    let prim_id_vars = key.fs_primitive_id.map(|signed| {
        let ty = if signed { core.i32_ty } else { core.u32_ty };
        let in_ptr = tc.pointer(&mut b, STORAGE_INPUT, ty);
        let out_ptr = tc.pointer(&mut b, STORAGE_OUTPUT, ty);
        let in_var = b.id();
        let out_var = b.id();
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[in_ptr, in_var, STORAGE_INPUT],
        );
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[out_ptr, out_var, STORAGE_OUTPUT],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[in_var, DEC_BUILT_IN, BUILTIN_PRIMITIVE_ID],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[out_var, DEC_BUILT_IN, BUILTIN_PRIMITIVE_ID],
        );
        interface_ids.push(in_var);
        interface_ids.push(out_var);
        (in_var, out_var, ty, out_ptr)
    });

    // Location Input/Output variables.
    let mut loc_vars: Vec<(RectListLocationOutput, u32, u32, u32, u32)> = Vec::new();
    for &loc in &key.locations {
        let val_ty = tc.value_ty(&mut b, core, loc.ty);
        let in_arr_ty = tc.array(&mut b, val_ty, 3, core.u32_ty);
        let in_ptr_ty = tc.pointer(&mut b, STORAGE_INPUT, in_arr_ty);
        let out_ptr_ty = tc.pointer(&mut b, STORAGE_OUTPUT, val_ty);
        let in_var = b.id();
        let out_var = b.id();
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[in_ptr_ty, in_var, STORAGE_INPUT],
        );
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[out_ptr_ty, out_var, STORAGE_OUTPUT],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[in_var, DEC_LOCATION, loc.location],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[out_var, DEC_LOCATION, loc.location],
        );
        if let Some(comp) = loc.component {
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[in_var, DEC_COMPONENT, comp],
            );
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[out_var, DEC_COMPONENT, comp],
            );
        }
        if loc.interp.flat {
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[out_var, DEC_FLAT]);
        } else {
            if loc.interp.no_perspective {
                SpvBuilder::emit(
                    &mut b.decorations,
                    OP_DECORATE,
                    &[out_var, DEC_NO_PERSPECTIVE],
                );
            }
            if loc.interp.centroid {
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[out_var, DEC_CENTROID]);
            }
            if loc.interp.sample {
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[out_var, DEC_SAMPLE]);
            }
        }
        interface_ids.push(in_var);
        interface_ids.push(out_var);
        loc_vars.push((loc, in_var, out_var, val_ty, out_ptr_ty));
    }

    // Entry point and execution modes
    let mut ep_args = vec![MODEL_GEOMETRY, main_id];
    ep_args.extend(SpvBuilder::pack_str("main"));
    ep_args.extend_from_slice(&interface_ids);
    SpvBuilder::emit(&mut b.entry_points, OP_ENTRY_POINT, &ep_args);

    SpvBuilder::emit(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_TRIANGLES],
    );
    SpvBuilder::emit(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_INVOCATIONS, 1],
    );
    SpvBuilder::emit(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_OUTPUT_TRIANGLE_STRIP],
    );
    SpvBuilder::emit(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_OUTPUT_VERTICES, 4],
    );

    // Pre-allocate pointer types needed inside the body before emitting body ops.
    let in_vec4_ptr = tc.pointer(&mut b, STORAGE_INPUT, core.vec4f_ty);
    let in_f32_ptr = tc.pointer(&mut b, STORAGE_INPUT, core.f32_ty);
    let out_f32_ptr = tc.pointer(&mut b, STORAGE_OUTPUT, core.f32_ty);
    let out_vec4_ptr = tc.pointer(&mut b, STORAGE_OUTPUT, core.vec4f_ty);

    // Function header
    SpvBuilder::emit(
        &mut b.body,
        OP_FUNCTION,
        &[core.void_ty, main_id, 0, core.fn_ty],
    );
    let entry_lbl = b.id();
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[entry_lbl]);

    // Locate and load input Position[0..3].
    let mut pos_in = [0u32; 3];
    if let Some((in_var, _, ref members)) = block_vars {
        if let Some(&(pos_idx_c, _, _)) = members
            .iter()
            .find(|&&(_, kind, _)| kind == RectListBuiltin::Position)
        {
            for i in 0..3 {
                let ptr = b.id();
                let val = b.id();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[in_vec4_ptr, ptr, in_var, core.c_u32[i], pos_idx_c],
                );
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[core.vec4f_ty, val, ptr]);
                pos_in[i] = val;
            }
        }
    }
    if pos_in[0] == 0 {
        let &(_, in_var, _, _) = bare_vars
            .iter()
            .find(|&&(kind, _, _, _)| kind == RectListBuiltin::Position)
            .expect("position validated");
        for i in 0..3 {
            let ptr = b.id();
            let val = b.id();
            SpvBuilder::emit(
                &mut b.body,
                OP_ACCESS_CHAIN,
                &[in_vec4_ptr, ptr, in_var, core.c_u32[i]],
            );
            SpvBuilder::emit(&mut b.body, OP_LOAD, &[core.vec4f_ty, val, ptr]);
            pos_in[i] = val;
        }
    }

    // Project ndc_i = pos_i.xyz / (abs(pos_i.w) > 0.0 ? pos_i.w : 1.0), and
    // use proj_i = ndc_i.xy for corner selection so both corner choice and the
    // fourth-corner Position are consistent when w varies across vertices.
    let mut ndc = [0u32; 3];
    let mut proj = [0u32; 3];
    for i in 0..3 {
        let w = b.id();
        let abs_w = b.id();
        let w_ok = b.id();
        let safe_w = b.id();
        let w_vec3 = b.id();
        let xyz = b.id();
        let ndc_i = b.id();
        let p = b.id();
        SpvBuilder::emit(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[core.f32_ty, w, pos_in[i], 3],
        );
        SpvBuilder::emit(
            &mut b.body,
            OP_EXT_INST,
            &[core.f32_ty, abs_w, core.glsl_ext, GLSL_STD_450_FABS, w],
        );
        SpvBuilder::emit(
            &mut b.body,
            OP_F_ORD_GREATER_THAN,
            &[core.bool_ty, w_ok, abs_w, core.c_f32_0],
        );
        SpvBuilder::emit(
            &mut b.body,
            OP_SELECT,
            &[core.f32_ty, safe_w, w_ok, w, core.c_f32_1],
        );
        SpvBuilder::emit(
            &mut b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[core.vec3f_ty, w_vec3, safe_w, safe_w, safe_w],
        );
        SpvBuilder::emit(
            &mut b.body,
            OP_VECTOR_SHUFFLE,
            &[core.vec3f_ty, xyz, pos_in[i], pos_in[i], 0, 1, 2],
        );
        SpvBuilder::emit(&mut b.body, OP_F_DIV, &[core.vec3f_ty, ndc_i, xyz, w_vec3]);
        SpvBuilder::emit(
            &mut b.body,
            OP_VECTOR_SHUFFLE,
            &[core.vec2f_ty, p, ndc_i, ndc_i, 0, 1],
        );
        ndc[i] = ndc_i;
        proj[i] = p;
    }

    // Squared 2D edge lengths opposite vertices 0, 1, 2.
    let sq_dist = |b: &mut SpvBuilder, p0: u32, p1: u32| {
        let diff = b.id();
        let d = b.id();
        SpvBuilder::emit(&mut b.body, OP_F_SUB, &[core.vec2f_ty, diff, p0, p1]);
        SpvBuilder::emit(&mut b.body, OP_DOT, &[core.f32_ty, d, diff, diff]);
        d
    };
    let d12 = sq_dist(&mut b, proj[1], proj[2]);
    let d02 = sq_dist(&mut b, proj[0], proj[2]);
    let d01 = sq_dist(&mut b, proj[0], proj[1]);

    // cond0 = (d12 >= d02) && (d12 >= d01) -> (c=0, a=1, b=2)
    // cond1 = (d02 >= d01)                  -> (c=1, a=2, b=0)
    // else                                  -> (c=2, a=0, b=1)
    let ge_12_02 = b.id();
    let ge_12_01 = b.id();
    let cond0 = b.id();
    let cond1 = b.id();
    SpvBuilder::emit(
        &mut b.body,
        OP_F_ORD_GREATER_THAN_EQUAL,
        &[core.bool_ty, ge_12_02, d12, d02],
    );
    SpvBuilder::emit(
        &mut b.body,
        OP_F_ORD_GREATER_THAN_EQUAL,
        &[core.bool_ty, ge_12_01, d12, d01],
    );
    SpvBuilder::emit(
        &mut b.body,
        OP_LOGICAL_AND,
        &[core.bool_ty, cond0, ge_12_02, ge_12_01],
    );
    SpvBuilder::emit(
        &mut b.body,
        OP_F_ORD_GREATER_THAN_EQUAL,
        &[core.bool_ty, cond1, d02, d01],
    );

    // Keep original clip-space positions for (c, a, b) and place the fourth
    // corner at NDC (ndc_a + ndc_b - ndc_c, 1.0) so varying w stays exact.
    let [pos_c, pos_a, pos_b] = emit_select_corners(&mut b, core.vec4f_ty, cond0, cond1, pos_in);
    let [_, _, _, ndc_3] = emit_extrapolate_float(&mut b, core.vec3f_ty, cond0, cond1, ndc);
    let pos_3_x = b.id();
    let pos_3_y = b.id();
    let pos_3_z = b.id();
    let pos_3 = b.id();
    SpvBuilder::emit(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[core.f32_ty, pos_3_x, ndc_3, 0],
    );
    SpvBuilder::emit(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[core.f32_ty, pos_3_y, ndc_3, 1],
    );
    SpvBuilder::emit(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[core.f32_ty, pos_3_z, ndc_3, 2],
    );
    SpvBuilder::emit(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[
            core.vec4f_ty,
            pos_3,
            pos_3_x,
            pos_3_y,
            pos_3_z,
            core.c_f32_1,
        ],
    );
    let pos_values = [pos_c, pos_a, pos_b, pos_3];

    let mut emits: Vec<OutEmit> = Vec::new();

    // Prepare block built-ins.
    if let Some((in_var, out_var, members)) = block_vars {
        for (idx_c, kind, mty) in members {
            match kind {
                RectListBuiltin::Position => {
                    emits.push(OutEmit::ScalarOrVec {
                        target: out_var,
                        member: Some(idx_c),
                        ptr_ty: out_vec4_ptr,
                        values: pos_values,
                    });
                }
                RectListBuiltin::Layer { .. } | RectListBuiltin::ViewportIndex { .. } => {
                    let in_m_ptr = tc.pointer(&mut b, STORAGE_INPUT, mty);
                    let out_m_ptr = tc.pointer(&mut b, STORAGE_OUTPUT, mty);
                    let ptr = b.id();
                    let v0 = b.id();
                    SpvBuilder::emit(
                        &mut b.body,
                        OP_ACCESS_CHAIN,
                        &[in_m_ptr, ptr, in_var, core.c_u32[0], idx_c],
                    );
                    SpvBuilder::emit(&mut b.body, OP_LOAD, &[mty, v0, ptr]);
                    emits.push(OutEmit::ScalarOrVec {
                        target: out_var,
                        member: Some(idx_c),
                        ptr_ty: out_m_ptr,
                        values: [v0, v0, v0, v0],
                    });
                }
                RectListBuiltin::ClipDistance { len } | RectListBuiltin::CullDistance { len } => {
                    let mut elems = Vec::with_capacity(len as usize);
                    for k in 0..len {
                        let k_c = tc.u32_const(&mut b, core.u32_ty, k);
                        let mut v = [0u32; 3];
                        for i in 0..3 {
                            let ptr = b.id();
                            let val = b.id();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[in_f32_ptr, ptr, in_var, core.c_u32[i], idx_c, k_c],
                            );
                            SpvBuilder::emit(&mut b.body, OP_LOAD, &[core.f32_ty, val, ptr]);
                            v[i] = val;
                        }
                        elems.push(emit_extrapolate_float(&mut b, core.f32_ty, cond0, cond1, v));
                    }
                    emits.push(OutEmit::DistanceArray {
                        target: out_var,
                        member: Some(idx_c),
                        elem_ptr_ty: out_f32_ptr,
                        elems,
                    });
                }
            }
        }
    }

    // Prepare standalone built-ins.
    for (kind, in_var, out_var, val_ty) in bare_vars {
        match kind {
            RectListBuiltin::Position => {
                emits.push(OutEmit::ScalarOrVec {
                    target: out_var,
                    member: None,
                    ptr_ty: out_vec4_ptr,
                    values: pos_values,
                });
            }
            RectListBuiltin::Layer { .. } | RectListBuiltin::ViewportIndex { .. } => {
                let ptr = b.id();
                let v0 = b.id();
                let in_elem_ptr = tc.pointer(&mut b, STORAGE_INPUT, val_ty);
                let out_elem_ptr = tc.pointer(&mut b, STORAGE_OUTPUT, val_ty);
                SpvBuilder::emit(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[in_elem_ptr, ptr, in_var, core.c_u32[0]],
                );
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[val_ty, v0, ptr]);
                emits.push(OutEmit::ScalarOrVec {
                    target: out_var,
                    member: None,
                    ptr_ty: out_elem_ptr,
                    values: [v0, v0, v0, v0],
                });
            }
            RectListBuiltin::ClipDistance { len } | RectListBuiltin::CullDistance { len } => {
                let mut elems = Vec::with_capacity(len as usize);
                for k in 0..len {
                    let k_c = tc.u32_const(&mut b, core.u32_ty, k);
                    let mut v = [0u32; 3];
                    for i in 0..3 {
                        let ptr = b.id();
                        let val = b.id();
                        SpvBuilder::emit(
                            &mut b.body,
                            OP_ACCESS_CHAIN,
                            &[in_f32_ptr, ptr, in_var, core.c_u32[i], k_c],
                        );
                        SpvBuilder::emit(&mut b.body, OP_LOAD, &[core.f32_ty, val, ptr]);
                        v[i] = val;
                    }
                    elems.push(emit_extrapolate_float(&mut b, core.f32_ty, cond0, cond1, v));
                }
                emits.push(OutEmit::DistanceArray {
                    target: out_var,
                    member: None,
                    elem_ptr_ty: out_f32_ptr,
                    elems,
                });
            }
        }
    }

    // Prepare PrimitiveId pass-through.
    if let Some((in_var, out_var, ty, out_ptr)) = prim_id_vars {
        let val = b.id();
        SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty, val, in_var]);
        emits.push(OutEmit::ScalarOrVec {
            target: out_var,
            member: None,
            ptr_ty: out_ptr,
            values: [val, val, val, val],
        });
    }

    // Prepare Location outputs.
    for (loc, in_var, out_var, val_ty, out_ptr_ty) in loc_vars {
        let in_elem_ptr = tc.pointer(&mut b, STORAGE_INPUT, val_ty);
        if loc.interp.flat || loc.ty.scalar.is_int() {
            let ptr = b.id();
            let v0 = b.id();
            SpvBuilder::emit(
                &mut b.body,
                OP_ACCESS_CHAIN,
                &[in_elem_ptr, ptr, in_var, core.c_u32[0]],
            );
            SpvBuilder::emit(&mut b.body, OP_LOAD, &[val_ty, v0, ptr]);
            emits.push(OutEmit::ScalarOrVec {
                target: out_var,
                member: None,
                ptr_ty: out_ptr_ty,
                values: [v0, v0, v0, v0],
            });
        } else {
            let mut v = [0u32; 3];
            for i in 0..3 {
                let ptr = b.id();
                let val = b.id();
                SpvBuilder::emit(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[in_elem_ptr, ptr, in_var, core.c_u32[i]],
                );
                SpvBuilder::emit(&mut b.body, OP_LOAD, &[val_ty, val, ptr]);
                v[i] = val;
            }
            let values = emit_extrapolate_float(&mut b, val_ty, cond0, cond1, v);
            emits.push(OutEmit::ScalarOrVec {
                target: out_var,
                member: None,
                ptr_ty: out_ptr_ty,
                values,
            });
        }
    }

    // Emit the 4-vertex strip (c, a, b, v3).
    for vert in 0..4 {
        for out in &emits {
            match out {
                &OutEmit::ScalarOrVec {
                    target,
                    member,
                    ptr_ty,
                    values,
                } => {
                    let dst_ptr = match member {
                        Some(m_c) => {
                            let ptr = b.id();
                            SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[ptr_ty, ptr, target, m_c],
                            );
                            ptr
                        }
                        None => target,
                    };
                    SpvBuilder::emit(&mut b.body, OP_STORE, &[dst_ptr, values[vert]]);
                }
                OutEmit::DistanceArray {
                    target,
                    member,
                    elem_ptr_ty,
                    elems,
                } => {
                    for (k, elem_vals) in elems.iter().enumerate() {
                        let k_c = tc.u32_const(&mut b, core.u32_ty, k as u32);
                        let ptr = b.id();
                        match *member {
                            Some(m_c) => SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[*elem_ptr_ty, ptr, *target, m_c, k_c],
                            ),
                            None => SpvBuilder::emit(
                                &mut b.body,
                                OP_ACCESS_CHAIN,
                                &[*elem_ptr_ty, ptr, *target, k_c],
                            ),
                        }
                        SpvBuilder::emit(&mut b.body, OP_STORE, &[ptr, elem_vals[vert]]);
                    }
                }
            }
        }
        SpvBuilder::emit(&mut b.body, OP_EMIT_VERTEX, &[]);
    }
    SpvBuilder::emit(&mut b.body, OP_END_PRIMITIVE, &[]);
    SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
    SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);

    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_spirv_val() -> Option<std::path::PathBuf> {
        let exe = if cfg!(windows) {
            "spirv-val.exe"
        } else {
            "spirv-val"
        };
        std::env::var_os("VULKAN_SDK")
            .map(|sdk| std::path::PathBuf::from(sdk).join("Bin").join(exe))
            .filter(|p| p.exists())
            .or_else(|| {
                std::env::var_os("PATH").and_then(|paths| {
                    std::env::split_paths(&paths)
                        .map(|dir| dir.join(exe))
                        .find(|p| p.exists())
                })
            })
    }

    fn validate_with_spirv_val(label: &str, words: &[u32]) {
        assert_eq!(words[0], MAGIC, "{label}: bad magic");
        let Some(validator) = find_spirv_val() else {
            eprintln!("SKIPPED spirv-val for {label}: spirv-val not found");
            return;
        };
        let path = std::env::temp_dir().join(format!(
            "gantry_rect_list_{}_{}.spv",
            std::process::id(),
            label
        ));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&path, &bytes).unwrap();
        let output = std::process::Command::new(validator)
            .arg("--target-env")
            .arg("vulkan1.3")
            .arg(&path)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(
            output.status.success(),
            "spirv-val failed for {label}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn minimal_fs_words(read_primitive_id: Option<bool>, flat_loc: Option<u32>) -> Vec<u32> {
        let mut b = SpvBuilder::new();
        SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
        let main_id = b.id();
        let void_ty = b.id();
        let fn_ty = b.id();
        let i32_ty = b.id();
        let u32_ty = b.id();
        let f32_ty = b.id();
        let vec4_ty = b.id();
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[void_ty]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[i32_ty, 32, 1]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[u32_ty, 32, 0]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
        let mut iface = Vec::new();
        if let Some(signed) = read_primitive_id {
            let ty = if signed { i32_ty } else { u32_ty };
            let ptr = b.id();
            let var = b.id();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[ptr, STORAGE_INPUT, ty],
            );
            SpvBuilder::emit(&mut b.globals, OP_VARIABLE, &[ptr, var, STORAGE_INPUT]);
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[var, DEC_BUILT_IN, BUILTIN_PRIMITIVE_ID],
            );
            iface.push(var);
        }
        if let Some(loc) = flat_loc {
            let ptr = b.id();
            let var = b.id();
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[ptr, STORAGE_INPUT, vec4_ty],
            );
            SpvBuilder::emit(&mut b.globals, OP_VARIABLE, &[ptr, var, STORAGE_INPUT]);
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var, DEC_LOCATION, loc]);
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var, DEC_FLAT]);
            iface.push(var);
        }
        let mut ep = vec![MODEL_FRAGMENT, main_id];
        ep.extend(SpvBuilder::pack_str("main"));
        ep.extend_from_slice(&iface);
        SpvBuilder::emit(&mut b.entry_points, OP_ENTRY_POINT, &ep);
        SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
        let lbl = b.id();
        SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl]);
        SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
        SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
        b.finish()
    }

    fn minimal_vs_words(
        use_block: bool,
        extra_builtin: Option<u32>,
        loc_outputs: &[(u32, RectListValueType, RectListInterp)],
    ) -> Vec<u32> {
        let mut b = SpvBuilder::new();
        let mut tc = TypeCache::default();
        SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
        let main_id = b.id();
        let void_ty = b.id();
        let fn_ty = b.id();
        let u32_ty = b.id();
        let i32_ty = b.id();
        let f32_ty = b.id();
        let vec4_ty = b.id();
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[void_ty]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[u32_ty, 32, 0]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[i32_ty, 32, 1]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
        let core = CoreTypes {
            void_ty,
            fn_ty,
            bool_ty: 0,
            u32_ty,
            i32_ty,
            f32_ty,
            vec2f_ty: 0,
            vec3f_ty: 0,
            vec4f_ty: vec4_ty,
            c_u32: [0; 4],
            c_f32_0: 0,
            c_f32_1: 0,
            glsl_ext: 0,
        };
        let mut iface = Vec::new();
        if use_block {
            let st_ty = b.id();
            let mut st_args = vec![st_ty, vec4_ty];
            if extra_builtin.is_some() {
                st_args.push(f32_ty);
            }
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &st_args);
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[st_ty, DEC_BLOCK]);
            SpvBuilder::emit(
                &mut b.decorations,
                OP_MEMBER_DECORATE,
                &[st_ty, 0, DEC_BUILT_IN, BUILTIN_POSITION],
            );
            if let Some(bi) = extra_builtin {
                SpvBuilder::emit(
                    &mut b.decorations,
                    OP_MEMBER_DECORATE,
                    &[st_ty, 1, DEC_BUILT_IN, bi],
                );
            }
            let ptr = tc.pointer(&mut b, STORAGE_OUTPUT, st_ty);
            let var = b.id();
            SpvBuilder::emit(&mut b.globals, OP_VARIABLE, &[ptr, var, STORAGE_OUTPUT]);
            iface.push(var);
        } else {
            let ptr = tc.pointer(&mut b, STORAGE_OUTPUT, vec4_ty);
            let var = b.id();
            SpvBuilder::emit(&mut b.globals, OP_VARIABLE, &[ptr, var, STORAGE_OUTPUT]);
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[var, DEC_BUILT_IN, BUILTIN_POSITION],
            );
            iface.push(var);
            if let Some(bi) = extra_builtin {
                let extra_ptr = tc.pointer(&mut b, STORAGE_OUTPUT, f32_ty);
                let extra_var = b.id();
                SpvBuilder::emit(
                    &mut b.globals,
                    OP_VARIABLE,
                    &[extra_ptr, extra_var, STORAGE_OUTPUT],
                );
                SpvBuilder::emit(
                    &mut b.decorations,
                    OP_DECORATE,
                    &[extra_var, DEC_BUILT_IN, bi],
                );
                iface.push(extra_var);
            }
        }
        for &(loc, vt, interp) in loc_outputs {
            let ty = tc.value_ty(&mut b, core, vt);
            let ptr = tc.pointer(&mut b, STORAGE_OUTPUT, ty);
            let var = b.id();
            SpvBuilder::emit(&mut b.globals, OP_VARIABLE, &[ptr, var, STORAGE_OUTPUT]);
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var, DEC_LOCATION, loc]);
            if interp.flat {
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var, DEC_FLAT]);
            }
            if interp.no_perspective {
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var, DEC_NO_PERSPECTIVE]);
            }
            if interp.centroid {
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var, DEC_CENTROID]);
            }
            if interp.sample {
                SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var, DEC_SAMPLE]);
            }
            iface.push(var);
        }
        let mut ep = vec![MODEL_VERTEX, main_id];
        ep.extend(SpvBuilder::pack_str("main"));
        ep.extend_from_slice(&iface);
        SpvBuilder::emit(&mut b.entry_points, OP_ENTRY_POINT, &ep);
        SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
        let lbl = b.id();
        SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl]);
        SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
        SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
        b.finish()
    }

    #[test]
    fn synthesizes_valid_gs_across_interface_variants() {
        let cases: Vec<(&str, RectListGsKey)> = vec![
            (
                "bare_pos_only",
                RectListGsKey {
                    block_builtins: vec![],
                    bare_builtins: vec![RectListBuiltin::Position],
                    locations: vec![],
                    fs_primitive_id: None,
                },
            ),
            (
                "block_pos_only",
                RectListGsKey {
                    block_builtins: vec![RectListBuiltin::Position],
                    bare_builtins: vec![],
                    locations: vec![],
                    fs_primitive_id: None,
                },
            ),
            (
                "float_vec2_vec4_uvs",
                RectListGsKey {
                    block_builtins: vec![],
                    bare_builtins: vec![RectListBuiltin::Position],
                    locations: vec![
                        RectListLocationOutput {
                            location: 0,
                            component: None,
                            ty: RectListValueType {
                                scalar: RectListScalar::F32,
                                components: 2,
                            },
                            interp: RectListInterp::default(),
                        },
                        RectListLocationOutput {
                            location: 1,
                            component: None,
                            ty: RectListValueType {
                                scalar: RectListScalar::F32,
                                components: 4,
                            },
                            interp: RectListInterp {
                                no_perspective: true,
                                centroid: true,
                                ..Default::default()
                            },
                        },
                    ],
                    fs_primitive_id: None,
                },
            ),
            (
                "flat_u32_and_i32",
                RectListGsKey {
                    block_builtins: vec![RectListBuiltin::Position],
                    bare_builtins: vec![],
                    locations: vec![
                        RectListLocationOutput {
                            location: 0,
                            component: None,
                            ty: RectListValueType {
                                scalar: RectListScalar::U32,
                                components: 1,
                            },
                            interp: RectListInterp {
                                flat: true,
                                ..Default::default()
                            },
                        },
                        RectListLocationOutput {
                            location: 1,
                            component: None,
                            ty: RectListValueType {
                                scalar: RectListScalar::I32,
                                components: 2,
                            },
                            interp: RectListInterp {
                                flat: true,
                                ..Default::default()
                            },
                        },
                    ],
                    fs_primitive_id: None,
                },
            ),
            (
                "layer_viewport_clip_cull_prim_id_block",
                RectListGsKey {
                    block_builtins: vec![
                        RectListBuiltin::Position,
                        RectListBuiltin::ClipDistance { len: 4 },
                        RectListBuiltin::CullDistance { len: 2 },
                    ],
                    bare_builtins: vec![
                        RectListBuiltin::Layer {
                            signed: true,
                            input_loc: 1,
                        },
                        RectListBuiltin::ViewportIndex {
                            signed: true,
                            input_loc: 2,
                        },
                    ],
                    locations: vec![RectListLocationOutput {
                        location: 0,
                        component: None,
                        ty: RectListValueType {
                            scalar: RectListScalar::F32,
                            components: 4,
                        },
                        interp: RectListInterp {
                            sample: true,
                            ..Default::default()
                        },
                    }],
                    fs_primitive_id: Some(true),
                },
            ),
            (
                "layer_viewport_clip_cull_prim_id_bare",
                RectListGsKey {
                    block_builtins: vec![],
                    bare_builtins: vec![
                        RectListBuiltin::Position,
                        RectListBuiltin::Layer {
                            signed: false,
                            input_loc: 0,
                        },
                        RectListBuiltin::ViewportIndex {
                            signed: false,
                            input_loc: 1,
                        },
                        RectListBuiltin::ClipDistance { len: 2 },
                        RectListBuiltin::CullDistance { len: 1 },
                    ],
                    locations: vec![],
                    fs_primitive_id: Some(false),
                },
            ),
        ];

        for (label, key) in &cases {
            let words = synthesize_rect_list_gs(key);
            validate_with_spirv_val(label, &words);
        }
        // Assert exact SPIR-V execution modes: Triangles(22), OutputTriangleStrip(29),
        // OutputVertices(26)=4, Invocations(0)=1.
        let pos_gs = synthesize_rect_list_gs(&cases[0].1);
        let mut found = [false; 4];
        let mut at = 5usize;
        while at < pos_gs.len() {
            let count = (pos_gs[at] >> 16) as usize;
            let op = pos_gs[at] & 0xFFFF;
            if op == OP_EXECUTION_MODE && count >= 3 {
                match pos_gs[at + 2] {
                    22 => found[0] = true,
                    29 => found[1] = true,
                    26 => found[2] = count == 4 && pos_gs[at + 3] == 4,
                    0 => found[3] = count == 4 && pos_gs[at + 3] == 1,
                    _ => {}
                }
            }
            at += count;
        }
        assert_eq!(found, [true; 4], "missing or wrong GS execution modes");
    }

    #[test]
    fn extractor_handles_bare_block_fs_flat_and_primitive_id() {
        let fs = minimal_fs_words(Some(true), Some(0));
        let vs_bare = minimal_vs_words(
            false,
            None,
            &[(
                0,
                RectListValueType {
                    scalar: RectListScalar::F32,
                    components: 4,
                },
                RectListInterp::default(),
            )],
        );
        let key = extract_rect_list_gs_key(&vs_bare, "main", &fs, "main").unwrap();
        assert_eq!(key.bare_builtins, vec![RectListBuiltin::Position]);
        assert!(key.block_builtins.is_empty());
        assert_eq!(key.fs_primitive_id, Some(true));
        assert_eq!(key.locations.len(), 1);
        assert!(
            key.locations[0].interp.flat,
            "FS Flat must promote GS output to flat"
        );

        let vs_block = minimal_vs_words(true, None, &[]);
        let key_block = extract_rect_list_gs_key(&vs_block, "main", &fs, "main").unwrap();
        assert_eq!(key_block.block_builtins, vec![RectListBuiltin::Position]);
        assert!(key_block.bare_builtins.is_empty());

        // VS-only Flat on float with non-Flat FS must NOT force flat broadcast.
        let fs_smooth = minimal_fs_words(None, None);
        let vs_flat_float = minimal_vs_words(
            false,
            None,
            &[(
                0,
                RectListValueType {
                    scalar: RectListScalar::F32,
                    components: 4,
                },
                RectListInterp {
                    flat: true,
                    ..Default::default()
                },
            )],
        );
        let key_smooth =
            extract_rect_list_gs_key(&vs_flat_float, "main", &fs_smooth, "main").unwrap();
        assert!(
            !key_smooth.locations[0].interp.flat,
            "Flat broadcast must be keyed to FS input decoration for floats"
        );
    }

    #[test]
    fn extractor_fails_closed_on_f16_outputs_and_fs_flat_struct() {
        let fs = minimal_fs_words(None, None);
        // F16 scalar and vector location outputs must fail closed with Unsupported("rect list").
        for components in [1u32, 2] {
            let mut b = SpvBuilder::new();
            SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
            let main_id = b.id();
            let void_ty = b.id();
            let fn_ty = b.id();
            let f32_ty = b.id();
            let f16_ty = b.id();
            let vec4_ty = b.id();
            let out_ty = if components == 1 {
                f16_ty
            } else {
                let id = b.id();
                SpvBuilder::emit(
                    &mut b.types_consts,
                    OP_TYPE_VECTOR,
                    &[id, f16_ty, components],
                );
                id
            };
            let pos_ptr = b.id();
            let out_ptr = b.id();
            let pos_var = b.id();
            let out_var = b.id();
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[void_ty]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[f16_ty, 16]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[pos_ptr, STORAGE_OUTPUT, vec4_ty],
            );
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[out_ptr, STORAGE_OUTPUT, out_ty],
            );
            SpvBuilder::emit(
                &mut b.globals,
                OP_VARIABLE,
                &[pos_ptr, pos_var, STORAGE_OUTPUT],
            );
            SpvBuilder::emit(
                &mut b.globals,
                OP_VARIABLE,
                &[out_ptr, out_var, STORAGE_OUTPUT],
            );
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[pos_var, DEC_BUILT_IN, BUILTIN_POSITION],
            );
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[out_var, DEC_LOCATION, 0]);
            let mut ep = vec![MODEL_VERTEX, main_id];
            ep.extend(SpvBuilder::pack_str("main"));
            ep.extend_from_slice(&[pos_var, out_var]);
            SpvBuilder::emit(&mut b.entry_points, OP_ENTRY_POINT, &ep);
            SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
            let lbl = b.id();
            SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl]);
            SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
            SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
            assert_eq!(
                extract_rect_list_gs_key(&b.finish(), "main", &fs, "main"),
                Err(GpuError::Unsupported("rect list")),
                "F16 components={components} must fail closed"
            );
        }

        // FS input struct member with Flat decoration must fail closed.
        let vs = minimal_vs_words(false, None, &[]);
        let mut fb = SpvBuilder::new();
        SpvBuilder::emit(&mut fb.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
        let main_id = fb.id();
        let void_ty = fb.id();
        let fn_ty = fb.id();
        let f32_ty = fb.id();
        let vec4_ty = fb.id();
        let st_ty = fb.id();
        let ptr_ty = fb.id();
        let var_id = fb.id();
        SpvBuilder::emit(&mut fb.types_consts, OP_TYPE_VOID, &[void_ty]);
        SpvBuilder::emit(&mut fb.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
        SpvBuilder::emit(&mut fb.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
        SpvBuilder::emit(&mut fb.types_consts, OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
        SpvBuilder::emit(&mut fb.types_consts, OP_TYPE_STRUCT, &[st_ty, vec4_ty]);
        SpvBuilder::emit(
            &mut fb.types_consts,
            OP_TYPE_POINTER,
            &[ptr_ty, STORAGE_INPUT, st_ty],
        );
        SpvBuilder::emit(
            &mut fb.globals,
            OP_VARIABLE,
            &[ptr_ty, var_id, STORAGE_INPUT],
        );
        SpvBuilder::emit(&mut fb.decorations, OP_DECORATE, &[var_id, DEC_LOCATION, 0]);
        SpvBuilder::emit(
            &mut fb.decorations,
            OP_MEMBER_DECORATE,
            &[st_ty, 0, DEC_FLAT],
        );
        let mut ep = vec![MODEL_FRAGMENT, main_id];
        ep.extend(SpvBuilder::pack_str("main"));
        ep.push(var_id);
        SpvBuilder::emit(&mut fb.entry_points, OP_ENTRY_POINT, &ep);
        SpvBuilder::emit(&mut fb.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
        let lbl = fb.id();
        SpvBuilder::emit(&mut fb.body, OP_LABEL, &[lbl]);
        SpvBuilder::emit(&mut fb.body, OP_RETURN, &[]);
        SpvBuilder::emit(&mut fb.body, OP_FUNCTION_END, &[]);
        assert_eq!(
            extract_rect_list_gs_key(&vs, "main", &fb.finish(), "main"),
            Err(GpuError::Unsupported("rect list"))
        );
    }

    #[test]
    fn extractor_fails_closed_on_point_size_and_unsupported_types() {
        let fs = minimal_fs_words(None, None);
        // PointSize (BuiltIn 1) bare and inside block.
        let vs_bare_ps = minimal_vs_words(false, Some(1), &[]);
        assert_eq!(
            extract_rect_list_gs_key(&vs_bare_ps, "main", &fs, "main"),
            Err(GpuError::Unsupported("rect list unsupported builtin"))
        );
        let vs_block_ps = minimal_vs_words(true, Some(1), &[]);
        assert_eq!(
            extract_rect_list_gs_key(&vs_block_ps, "main", &fs, "main"),
            Err(GpuError::Unsupported("rect list unsupported builtin"))
        );

        // Array location output must fail closed.
        let mut b = SpvBuilder::new();
        SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
        let main_id = b.id();
        let void_ty = b.id();
        let fn_ty = b.id();
        let u32_ty = b.id();
        let f32_ty = b.id();
        let vec4_ty = b.id();
        let c2 = b.id();
        let arr_ty = b.id();
        let pos_ptr = b.id();
        let arr_ptr = b.id();
        let pos_var = b.id();
        let arr_var = b.id();
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[void_ty]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[u32_ty, 32, 0]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
        SpvBuilder::emit(&mut b.types_consts, OP_CONSTANT, &[u32_ty, c2, 2]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_ARRAY, &[arr_ty, vec4_ty, c2]);
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[pos_ptr, STORAGE_OUTPUT, vec4_ty],
        );
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[arr_ptr, STORAGE_OUTPUT, arr_ty],
        );
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[pos_ptr, pos_var, STORAGE_OUTPUT],
        );
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[arr_ptr, arr_var, STORAGE_OUTPUT],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[pos_var, DEC_BUILT_IN, BUILTIN_POSITION],
        );
        SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[arr_var, DEC_LOCATION, 0]);
        let mut ep = vec![MODEL_VERTEX, main_id];
        ep.extend(SpvBuilder::pack_str("main"));
        ep.extend_from_slice(&[pos_var, arr_var]);
        SpvBuilder::emit(&mut b.entry_points, OP_ENTRY_POINT, &ep);
        SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
        let lbl = b.id();
        SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl]);
        SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
        SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
        let vs_arr = b.finish();
        assert_eq!(
            extract_rect_list_gs_key(&vs_arr, "main", &fs, "main"),
            Err(GpuError::Unsupported("rect list unsupported output"))
        );
    }

    #[test]
    fn extractor_remaps_bare_layer_and_refuses_block_layer() {
        let fs = minimal_fs_words(None, None);
        // Bare Position + bare Layer (BuiltIn 9) + Location 0 vec2.
        let mut b = SpvBuilder::new();
        SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
        SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[69]); // ShaderLayer
        let main_id = b.id();
        let void_ty = b.id();
        let fn_ty = b.id();
        let i32_ty = b.id();
        let f32_ty = b.id();
        let vec2_ty = b.id();
        let vec4_ty = b.id();
        let pos_ptr = b.id();
        let layer_ptr = b.id();
        let uv_ptr = b.id();
        let pos_var = b.id();
        let layer_var = b.id();
        let uv_var = b.id();
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[void_ty]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[i32_ty, 32, 1]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[vec2_ty, f32_ty, 2]);
        SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[pos_ptr, STORAGE_OUTPUT, vec4_ty],
        );
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[layer_ptr, STORAGE_OUTPUT, i32_ty],
        );
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[uv_ptr, STORAGE_OUTPUT, vec2_ty],
        );
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[pos_ptr, pos_var, STORAGE_OUTPUT],
        );
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[layer_ptr, layer_var, STORAGE_OUTPUT],
        );
        SpvBuilder::emit(
            &mut b.globals,
            OP_VARIABLE,
            &[uv_ptr, uv_var, STORAGE_OUTPUT],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[pos_var, DEC_BUILT_IN, BUILTIN_POSITION],
        );
        SpvBuilder::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[layer_var, DEC_BUILT_IN, BUILTIN_LAYER],
        );
        SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[uv_var, DEC_LOCATION, 0]);
        let mut ep = vec![MODEL_VERTEX, main_id];
        ep.extend(SpvBuilder::pack_str("main"));
        ep.extend_from_slice(&[pos_var, layer_var, uv_var]);
        SpvBuilder::emit(&mut b.entry_points, OP_ENTRY_POINT, &ep);
        SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
        let lbl = b.id();
        SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl]);
        SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
        SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
        let vs_layer = b.finish();

        let (key, patched) =
            extract_rect_list_gs_key_and_vs(&vs_layer, "main", &fs, "main").unwrap();
        let patched = patched.expect("bare Layer must produce a patched VS");
        assert!(key.bare_builtins.contains(&RectListBuiltin::Layer {
            signed: true,
            input_loc: 1,
        }));
        validate_with_spirv_val("patched_vs_layer", &patched);
        validate_with_spirv_val("gs_for_patched_layer", &synthesize_rect_list_gs(&key));

        // Block Layer (gl_PerVertex member decorated BuiltIn Layer) must fail closed.
        let mut b2 = SpvBuilder::new();
        SpvBuilder::emit(&mut b2.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
        SpvBuilder::emit(&mut b2.capabilities, OP_CAPABILITY, &[69]);
        let main_id = b2.id();
        let void_ty = b2.id();
        let fn_ty = b2.id();
        let i32_ty = b2.id();
        let f32_ty = b2.id();
        let vec4_ty = b2.id();
        let st_ty = b2.id();
        let ptr_ty = b2.id();
        let var_id = b2.id();
        SpvBuilder::emit(&mut b2.types_consts, OP_TYPE_VOID, &[void_ty]);
        SpvBuilder::emit(&mut b2.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
        SpvBuilder::emit(&mut b2.types_consts, OP_TYPE_INT, &[i32_ty, 32, 1]);
        SpvBuilder::emit(&mut b2.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
        SpvBuilder::emit(&mut b2.types_consts, OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
        SpvBuilder::emit(
            &mut b2.types_consts,
            OP_TYPE_STRUCT,
            &[st_ty, vec4_ty, i32_ty],
        );
        SpvBuilder::emit(
            &mut b2.types_consts,
            OP_TYPE_POINTER,
            &[ptr_ty, STORAGE_OUTPUT, st_ty],
        );
        SpvBuilder::emit(
            &mut b2.globals,
            OP_VARIABLE,
            &[ptr_ty, var_id, STORAGE_OUTPUT],
        );
        SpvBuilder::emit(&mut b2.decorations, OP_DECORATE, &[st_ty, DEC_BLOCK]);
        SpvBuilder::emit(
            &mut b2.decorations,
            OP_MEMBER_DECORATE,
            &[st_ty, 0, DEC_BUILT_IN, BUILTIN_POSITION],
        );
        SpvBuilder::emit(
            &mut b2.decorations,
            OP_MEMBER_DECORATE,
            &[st_ty, 1, DEC_BUILT_IN, BUILTIN_LAYER],
        );
        let mut ep2 = vec![MODEL_VERTEX, main_id];
        ep2.extend(SpvBuilder::pack_str("main"));
        ep2.push(var_id);
        SpvBuilder::emit(&mut b2.entry_points, OP_ENTRY_POINT, &ep2);
        SpvBuilder::emit(&mut b2.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
        let lbl = b2.id();
        SpvBuilder::emit(&mut b2.body, OP_LABEL, &[lbl]);
        SpvBuilder::emit(&mut b2.body, OP_RETURN, &[]);
        SpvBuilder::emit(&mut b2.body, OP_FUNCTION_END, &[]);
        assert_eq!(
            extract_rect_list_gs_key_and_vs(&b2.finish(), "main", &fs, "main"),
            Err(GpuError::Unsupported("rect list block layer/viewport"))
        );
    }

    #[test]
    fn extractor_allows_flat_fs_builtins_and_rejects_flat_non_builtins() {
        const CAP_GROUP_NON_UNIFORM: u32 = 61;
        const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

        let smooth_loc0_vs = minimal_vs_words(
            false,
            None,
            &[(
                0,
                RectListValueType {
                    scalar: RectListScalar::F32,
                    components: 4,
                },
                RectListInterp::default(),
            )],
        );

        // 1. FS with BuiltIn SubgroupLocalInvocationId (41) + Flat (14) and no Location.
        let fs_subgroup_lane = {
            let mut b = SpvBuilder::new();
            SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
            SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
            let main_id = b.id();
            let void_ty = b.id();
            let fn_ty = b.id();
            let u32_ty = b.id();
            let ptr_ty = b.id();
            let var_id = b.id();
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[void_ty]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[u32_ty, 32, 0]);
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[ptr_ty, STORAGE_INPUT, u32_ty],
            );
            SpvBuilder::emit(
                &mut b.globals,
                OP_VARIABLE,
                &[ptr_ty, var_id, STORAGE_INPUT],
            );
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[var_id, DEC_BUILT_IN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID],
            );
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var_id, DEC_FLAT]);
            let mut ep = vec![MODEL_FRAGMENT, main_id];
            ep.extend(SpvBuilder::pack_str("main"));
            ep.push(var_id);
            SpvBuilder::emit(&mut b.entry_points, OP_ENTRY_POINT, &ep);
            SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
            let lbl = b.id();
            SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl]);
            SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
            SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
            b.finish()
        };
        let key_lane =
            extract_rect_list_gs_key(&smooth_loc0_vs, "main", &fs_subgroup_lane, "main").unwrap();
        assert!(key_lane.fs_primitive_id.is_none());
        assert!(!key_lane.locations[0].interp.flat);
        validate_with_spirv_val(
            "gs_for_fs_flat_subgroup_lane",
            &synthesize_rect_list_gs(&key_lane),
        );

        // 2. FS with BuiltIn Layer (9) + Flat alongside a smooth Location 0 float input.
        let fs_layer_and_smooth = {
            let mut b = SpvBuilder::new();
            SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
            SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_GEOMETRY]);
            let main_id = b.id();
            let void_ty = b.id();
            let fn_ty = b.id();
            let i32_ty = b.id();
            let f32_ty = b.id();
            let vec4_ty = b.id();
            let layer_ptr = b.id();
            let col_ptr = b.id();
            let layer_var = b.id();
            let col_var = b.id();
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[void_ty]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[i32_ty, 32, 1]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[layer_ptr, STORAGE_INPUT, i32_ty],
            );
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[col_ptr, STORAGE_INPUT, vec4_ty],
            );
            SpvBuilder::emit(
                &mut b.globals,
                OP_VARIABLE,
                &[layer_ptr, layer_var, STORAGE_INPUT],
            );
            SpvBuilder::emit(
                &mut b.globals,
                OP_VARIABLE,
                &[col_ptr, col_var, STORAGE_INPUT],
            );
            SpvBuilder::emit(
                &mut b.decorations,
                OP_DECORATE,
                &[layer_var, DEC_BUILT_IN, BUILTIN_LAYER],
            );
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[layer_var, DEC_FLAT]);
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[col_var, DEC_LOCATION, 0]);
            let mut ep = vec![MODEL_FRAGMENT, main_id];
            ep.extend(SpvBuilder::pack_str("main"));
            ep.extend_from_slice(&[layer_var, col_var]);
            SpvBuilder::emit(&mut b.entry_points, OP_ENTRY_POINT, &ep);
            SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
            let lbl = b.id();
            SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl]);
            SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
            SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
            b.finish()
        };
        let key_layer =
            extract_rect_list_gs_key(&smooth_loc0_vs, "main", &fs_layer_and_smooth, "main")
                .unwrap();
        assert_eq!(key_layer.locations.len(), 1);
        assert!(
            !key_layer.locations[0].interp.flat,
            "Flat BuiltIn Layer must not mark Location 0 as Flat"
        );
        validate_with_spirv_val(
            "gs_for_fs_flat_layer_and_smooth",
            &synthesize_rect_list_gs(&key_layer),
        );

        // 3. FS BuiltIn struct with a Flat BuiltIn member succeeds; mixing in a Flat
        // non-BuiltIn member still fails closed.
        let make_fs_struct = |mixed_flat_loc: bool| {
            let mut b = SpvBuilder::new();
            SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
            SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_GEOMETRY]);
            let main_id = b.id();
            let void_ty = b.id();
            let fn_ty = b.id();
            let i32_ty = b.id();
            let f32_ty = b.id();
            let vec4_ty = b.id();
            let st_ty = b.id();
            let ptr_ty = b.id();
            let var_id = b.id();
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[void_ty]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[i32_ty, 32, 1]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_STRUCT,
                &[st_ty, i32_ty, vec4_ty],
            );
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[ptr_ty, STORAGE_INPUT, st_ty],
            );
            SpvBuilder::emit(
                &mut b.globals,
                OP_VARIABLE,
                &[ptr_ty, var_id, STORAGE_INPUT],
            );
            SpvBuilder::emit(
                &mut b.decorations,
                OP_MEMBER_DECORATE,
                &[st_ty, 0, DEC_BUILT_IN, BUILTIN_LAYER],
            );
            SpvBuilder::emit(
                &mut b.decorations,
                OP_MEMBER_DECORATE,
                &[st_ty, 0, DEC_FLAT],
            );
            SpvBuilder::emit(
                &mut b.decorations,
                OP_MEMBER_DECORATE,
                &[st_ty, 1, DEC_LOCATION, 0],
            );
            if mixed_flat_loc {
                SpvBuilder::emit(
                    &mut b.decorations,
                    OP_MEMBER_DECORATE,
                    &[st_ty, 1, DEC_FLAT],
                );
            }
            let mut ep = vec![MODEL_FRAGMENT, main_id];
            ep.extend(SpvBuilder::pack_str("main"));
            ep.push(var_id);
            SpvBuilder::emit(&mut b.entry_points, OP_ENTRY_POINT, &ep);
            SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
            let lbl = b.id();
            SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl]);
            SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
            SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
            b.finish()
        };
        let key_struct_ok =
            extract_rect_list_gs_key(&smooth_loc0_vs, "main", &make_fs_struct(false), "main")
                .unwrap();
        assert!(!key_struct_ok.locations[0].interp.flat);
        assert_eq!(
            extract_rect_list_gs_key(&smooth_loc0_vs, "main", &make_fs_struct(true), "main"),
            Err(GpuError::Unsupported("rect list"))
        );

        // 4. Bare non-BuiltIn FS Input with Flat and no Location still fails closed.
        let fs_bare_flat_no_loc = {
            let mut b = SpvBuilder::new();
            SpvBuilder::emit(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
            let main_id = b.id();
            let void_ty = b.id();
            let fn_ty = b.id();
            let f32_ty = b.id();
            let vec4_ty = b.id();
            let ptr_ty = b.id();
            let var_id = b.id();
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[void_ty]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[f32_ty, 32]);
            SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
            SpvBuilder::emit(
                &mut b.types_consts,
                OP_TYPE_POINTER,
                &[ptr_ty, STORAGE_INPUT, vec4_ty],
            );
            SpvBuilder::emit(
                &mut b.globals,
                OP_VARIABLE,
                &[ptr_ty, var_id, STORAGE_INPUT],
            );
            SpvBuilder::emit(&mut b.decorations, OP_DECORATE, &[var_id, DEC_FLAT]);
            let mut ep = vec![MODEL_FRAGMENT, main_id];
            ep.extend(SpvBuilder::pack_str("main"));
            ep.push(var_id);
            SpvBuilder::emit(&mut b.entry_points, OP_ENTRY_POINT, &ep);
            SpvBuilder::emit(&mut b.body, OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
            let lbl = b.id();
            SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl]);
            SpvBuilder::emit(&mut b.body, OP_RETURN, &[]);
            SpvBuilder::emit(&mut b.body, OP_FUNCTION_END, &[]);
            b.finish()
        };
        assert_eq!(
            extract_rect_list_gs_key(&smooth_loc0_vs, "main", &fs_bare_flat_no_loc, "main"),
            Err(GpuError::Unsupported("rect list"))
        );
    }
}
