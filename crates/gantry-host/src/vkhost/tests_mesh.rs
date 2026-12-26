//! RFC 0014 H2 (sections 7.2 and 7.3): the device-free mesh checks, one test
//! per stable refusal name, on hand-written `MeshEXT` modules and limits
//! modelled on the two devices of the RFC's section 7.2 table. Every
//! assertion is on a value (a returned count, a byte total, a refusal name):
//! the modules are assembled word by word, and with `GANTRY_SPV_DIR` set
//! each accepted shape is also dumped and run through `spirv-val
//! --target-env vulkan1.3`. The device proof is `probe` and `resources
//! --vkhost`.

use ash::vk;
use gantry_host_api::handle::RootSignatureId;
use gantry_host_api::pipeline::{
    CullMode, DepthState, FillMode, MeshPipelineDesc, MeshPipelineDescEx, PrimitiveTopology,
    RasterState, RenderTargetState, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{GpuError, GpuResult};

use super::mesh::{as_graphics, check_mesh_pipeline, check_mesh_stage, output_memory_bytes};
use super::pipelines::graphics_dynamic_states;
use super::shaders::{
    check_pass_shape, graphics_state, GraphicsCaps, MeshShape, Module, SubgroupCaps, MESH_MODEL,
};
use crate::context::{Features, MeshLimits, SubgroupSizeMode, SubgroupSizePlan};

const OP_CAPABILITY: u32 = 17;
const OP_EXTENSION: u32 = 10;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;

const MODEL_COMPUTE: u32 = 5;
const MODE_LOCAL_SIZE: u32 = 17;
const MODE_OUTPUT_VERTICES: u32 = 26;
const MODE_OUTPUT_LINES_EXT: u32 = 5269;
const MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUILT_IN: u32 = 11;
const DECORATION_LOCATION: u32 = 30;
const DECORATION_OFFSET: u32 = 35;
const DECORATION_PER_PRIMITIVE_EXT: u32 = 5271;
const BUILT_IN_POSITION: u32 = 0;
const BUILT_IN_POINT_SIZE: u32 = 1;
const BUILT_IN_CLIP_DISTANCE: u32 = 3;
const BUILT_IN_CULL_DISTANCE: u32 = 4;
const BUILT_IN_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;
const BUILT_IN_CULL_PRIMITIVE_EXT: u32 = 5299;
const STORAGE_OUTPUT: u32 = 3;
const STORAGE_WORKGROUP: u32 = 4;
const STORAGE_PUSH_CONSTANT: u32 = 9;

fn ins(op: u32, args: &[u32]) -> Vec<u32> {
    let mut words = vec![((args.len() as u32 + 1) << 16) | op];
    words.extend_from_slice(args);
    words
}

fn name_words(name: &str) -> Vec<u32> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().div_ceil(4) * 4, 0);
    bytes
        .chunks(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// One output variable of a mesh module.
#[derive(Clone, Copy, Debug)]
enum Out {
    /// A per-vertex `vec4[V]` at `Location(n)`.
    Param(u32),
    /// A per-primitive `vec4[P]` at `Location(n)`, `PerPrimitiveEXT`.
    PrimitiveParam(u32),
    /// A per-vertex array of a `Block` of `vec4 Position`.
    Position,
    /// A per-vertex array of a `Block` of `vec4 Position`, `float PointSize`
    /// and `float ClipDistance[2]`.
    PositionPointClip,
    /// A per-vertex array of a `Block` of `vec4 Position`, `float PointSize`,
    /// `float ClipDistance[2]`, and `float CullDistance[2]`.
    PositionPointClipCull,
    /// The `bool[P]` `CullPrimitiveEXT` built-in, `PerPrimitiveEXT`.
    Cull,
    /// The `uvec3[P]` `PrimitiveTriangleIndicesEXT` built-in.
    Indices,
    /// A per-vertex `dvec2`-like `f64` vector at `Location(n)`, a shape the
    /// scan does not recognise.
    Wide(u32),
}

/// The declared topology mode.
#[derive(Clone, Copy, PartialEq)]
enum Topology {
    Triangles,
    Lines,
    None,
}

/// A mesh module to assemble.
#[derive(Clone)]
struct Spec {
    model: u32,
    entry: &'static str,
    local: Option<[u32; 3]>,
    vertices: Option<u32>,
    primitives: Option<u32>,
    topology: Topology,
    outputs: Vec<Out>,
    /// The empty root signature's push block: a `Block` struct of one `u32`
    /// at offset 0, in `PushConstant`.
    push_block: bool,
    /// `Workgroup` arrays of `u32`, each of this many dwords, listed in the
    /// entry point's interface (RFC 0014 section 5.9).
    shared: Vec<u32>,
    /// One `Workgroup` bool variable, listed in the interface: a type the
    /// scan cannot size, so the module must be refused, not undercounted.
    shared_bool: bool,
}

impl Spec {
    /// The shape the translator will emit (RFC 0014 sections 4 and 5): a
    /// 128-lane group, 128 vertices and primitives, the position block, the
    /// cull flag and the index array, and `params` attributes.
    fn translator(params: u32) -> Self {
        let mut outputs = vec![Out::Position, Out::Cull, Out::Indices];
        outputs.extend((0..params).map(Out::Param));
        Spec {
            model: MESH_MODEL,
            entry: "main",
            local: Some([128, 1, 1]),
            vertices: Some(128),
            primitives: Some(128),
            topology: Topology::Triangles,
            outputs,
            push_block: false,
            shared: Vec::new(),
            shared_bool: false,
        }
    }

    fn words(&self) -> Vec<u32> {
        let mut next = 1u32;
        let mut id = || {
            let value = next;
            next += 1;
            value
        };
        let (void, function, float, vec4, uint, boolean, uvec3, main, label) =
            (id(), id(), id(), id(), id(), id(), id(), id(), id());
        let (v_count, p_count, two) = (id(), id(), id());
        let vertex_vec4 = id();
        let primitive_vec4 = id();
        let primitive_bool = id();
        let primitive_uvec3 = id();
        let block = id();
        let block_array = id();
        let block3 = id();
        let clip = id();
        let block3_array = id();
        let block4 = id();
        let block4_array = id();
        let double = id();
        let dvec2 = id();
        let wide_array = id();
        let (push_struct, push_pointer, push_variable) = (id(), id(), id());
        let mut variables: Vec<(u32, u32, Out)> = Vec::new();
        let mut pointers: Vec<(u32, u32)> = Vec::new();
        for out in &self.outputs {
            let pointee = match out {
                Out::Param(_) => vertex_vec4,
                Out::PrimitiveParam(_) => primitive_vec4,
                Out::Position => block_array,
                Out::PositionPointClip => block3_array,
                Out::PositionPointClipCull => block4_array,
                Out::Cull => primitive_bool,
                Out::Indices => primitive_uvec3,
                Out::Wide(_) => wide_array,
            };
            let pointer = id();
            pointers.push((pointer, pointee));
            variables.push((pointer, id(), *out));
        }
        // Per `Workgroup` array: its length constant, the array type, the
        // pointer type and the variable.
        let shared: Vec<[u32; 4]> = self
            .shared
            .iter()
            .map(|_| [id(), id(), id(), id()])
            .collect();
        let shared_bool = if self.shared_bool {
            Some((id(), id()))
        } else {
            None
        };
        let mut words: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, next + 1, 0];
        words.extend(ins(OP_CAPABILITY, &[1]));
        words.extend(ins(OP_CAPABILITY, &[5283]));
        if self
            .outputs
            .iter()
            .any(|out| matches!(out, Out::PositionPointClip | Out::PositionPointClipCull))
        {
            words.extend(ins(OP_CAPABILITY, &[32]));
        }
        if self
            .outputs
            .iter()
            .any(|out| matches!(out, Out::PositionPointClipCull))
        {
            words.extend(ins(OP_CAPABILITY, &[33]));
        }
        if self.outputs.iter().any(|out| matches!(out, Out::Wide(_))) {
            words.extend(ins(OP_CAPABILITY, &[10]));
        }
        let mut extension = Vec::new();
        extension.extend(name_words("SPV_EXT_mesh_shader"));
        words.extend(ins(OP_EXTENSION, &extension));
        words.extend(ins(OP_MEMORY_MODEL, &[0, 1]));
        let mut entry = vec![self.model, main];
        entry.extend(name_words(self.entry));
        entry.extend(variables.iter().map(|variable| variable.1));
        entry.extend(shared.iter().map(|ids| ids[3]));
        if let Some((_, variable)) = shared_bool {
            entry.push(variable);
        }
        if self.push_block {
            entry.push(push_variable);
        }
        words.extend(ins(OP_ENTRY_POINT, &entry));
        if let Some([x, y, z]) = self.local {
            words.extend(ins(OP_EXECUTION_MODE, &[main, MODE_LOCAL_SIZE, x, y, z]));
        }
        if let Some(vertices) = self.vertices {
            words.extend(ins(
                OP_EXECUTION_MODE,
                &[main, MODE_OUTPUT_VERTICES, vertices],
            ));
        }
        if let Some(primitives) = self.primitives {
            words.extend(ins(
                OP_EXECUTION_MODE,
                &[main, MODE_OUTPUT_PRIMITIVES_EXT, primitives],
            ));
        }
        match self.topology {
            Topology::Triangles => {
                words.extend(ins(OP_EXECUTION_MODE, &[main, MODE_OUTPUT_TRIANGLES_EXT]))
            }
            Topology::Lines => words.extend(ins(OP_EXECUTION_MODE, &[main, MODE_OUTPUT_LINES_EXT])),
            Topology::None => {}
        }
        // Decorations.
        words.extend(ins(OP_DECORATE, &[block, DECORATION_BLOCK]));
        words.extend(ins(
            OP_MEMBER_DECORATE,
            &[block, 0, DECORATION_BUILT_IN, BUILT_IN_POSITION],
        ));
        words.extend(ins(OP_DECORATE, &[block3, DECORATION_BLOCK]));
        words.extend(ins(
            OP_MEMBER_DECORATE,
            &[block3, 0, DECORATION_BUILT_IN, BUILT_IN_POSITION],
        ));
        words.extend(ins(
            OP_MEMBER_DECORATE,
            &[block3, 1, DECORATION_BUILT_IN, BUILT_IN_POINT_SIZE],
        ));
        words.extend(ins(
            OP_MEMBER_DECORATE,
            &[block3, 2, DECORATION_BUILT_IN, BUILT_IN_CLIP_DISTANCE],
        ));
        words.extend(ins(OP_DECORATE, &[block4, DECORATION_BLOCK]));
        words.extend(ins(
            OP_MEMBER_DECORATE,
            &[block4, 0, DECORATION_BUILT_IN, BUILT_IN_POSITION],
        ));
        words.extend(ins(
            OP_MEMBER_DECORATE,
            &[block4, 1, DECORATION_BUILT_IN, BUILT_IN_POINT_SIZE],
        ));
        words.extend(ins(
            OP_MEMBER_DECORATE,
            &[block4, 2, DECORATION_BUILT_IN, BUILT_IN_CLIP_DISTANCE],
        ));
        words.extend(ins(
            OP_MEMBER_DECORATE,
            &[block4, 3, DECORATION_BUILT_IN, BUILT_IN_CULL_DISTANCE],
        ));
        for &(_, variable, out) in &variables {
            match out {
                Out::Param(location) | Out::Wide(location) => {
                    words.extend(ins(OP_DECORATE, &[variable, DECORATION_LOCATION, location]));
                }
                Out::PrimitiveParam(location) => {
                    words.extend(ins(OP_DECORATE, &[variable, DECORATION_LOCATION, location]));
                    words.extend(ins(OP_DECORATE, &[variable, DECORATION_PER_PRIMITIVE_EXT]));
                }
                Out::Cull => {
                    words.extend(ins(
                        OP_DECORATE,
                        &[variable, DECORATION_BUILT_IN, BUILT_IN_CULL_PRIMITIVE_EXT],
                    ));
                    words.extend(ins(OP_DECORATE, &[variable, DECORATION_PER_PRIMITIVE_EXT]));
                }
                Out::Indices => {
                    words.extend(ins(
                        OP_DECORATE,
                        &[
                            variable,
                            DECORATION_BUILT_IN,
                            BUILT_IN_PRIMITIVE_TRIANGLE_INDICES_EXT,
                        ],
                    ));
                }
                Out::Position | Out::PositionPointClip | Out::PositionPointClipCull => {}
            }
        }
        if self.push_block {
            words.extend(ins(OP_DECORATE, &[push_struct, DECORATION_BLOCK]));
            words.extend(ins(
                OP_MEMBER_DECORATE,
                &[push_struct, 0, DECORATION_OFFSET, 0],
            ));
        }
        // Types and constants.
        words.extend(ins(OP_TYPE_VOID, &[void]));
        words.extend(ins(OP_TYPE_FUNCTION, &[function, void]));
        words.extend(ins(OP_TYPE_FLOAT, &[float, 32]));
        words.extend(ins(OP_TYPE_VECTOR, &[vec4, float, 4]));
        words.extend(ins(OP_TYPE_INT, &[uint, 32, 0]));
        words.extend(ins(OP_TYPE_BOOL, &[boolean]));
        words.extend(ins(OP_TYPE_VECTOR, &[uvec3, uint, 3]));
        words.extend(ins(
            OP_CONSTANT,
            &[uint, v_count, self.vertices.unwrap_or(1)],
        ));
        words.extend(ins(
            OP_CONSTANT,
            &[uint, p_count, self.primitives.unwrap_or(1)],
        ));
        words.extend(ins(OP_CONSTANT, &[uint, two, 2]));
        words.extend(ins(OP_TYPE_ARRAY, &[vertex_vec4, vec4, v_count]));
        words.extend(ins(OP_TYPE_ARRAY, &[primitive_vec4, vec4, p_count]));
        words.extend(ins(OP_TYPE_ARRAY, &[primitive_bool, boolean, p_count]));
        words.extend(ins(OP_TYPE_ARRAY, &[primitive_uvec3, uvec3, p_count]));
        words.extend(ins(OP_TYPE_STRUCT, &[block, vec4]));
        words.extend(ins(OP_TYPE_ARRAY, &[block_array, block, v_count]));
        words.extend(ins(OP_TYPE_ARRAY, &[clip, float, two]));
        words.extend(ins(OP_TYPE_STRUCT, &[block3, vec4, float, clip]));
        words.extend(ins(OP_TYPE_ARRAY, &[block3_array, block3, v_count]));
        words.extend(ins(OP_TYPE_STRUCT, &[block4, vec4, float, clip, clip]));
        words.extend(ins(OP_TYPE_ARRAY, &[block4_array, block4, v_count]));
        let wide = self.outputs.iter().any(|out| matches!(out, Out::Wide(_)));
        if wide {
            words.extend(ins(OP_TYPE_FLOAT, &[double, 64]));
            words.extend(ins(OP_TYPE_VECTOR, &[dvec2, double, 2]));
            words.extend(ins(OP_TYPE_ARRAY, &[wide_array, dvec2, v_count]));
        }
        for &(pointer, pointee) in &pointers {
            words.extend(ins(OP_TYPE_POINTER, &[pointer, STORAGE_OUTPUT, pointee]));
        }
        for &(pointer, variable, _) in &variables {
            words.extend(ins(OP_VARIABLE, &[pointer, variable, STORAGE_OUTPUT]));
        }
        for (&dwords, &[length, array, pointer, variable]) in self.shared.iter().zip(&shared) {
            words.extend(ins(OP_CONSTANT, &[uint, length, dwords]));
            words.extend(ins(OP_TYPE_ARRAY, &[array, uint, length]));
            words.extend(ins(OP_TYPE_POINTER, &[pointer, STORAGE_WORKGROUP, array]));
            words.extend(ins(OP_VARIABLE, &[pointer, variable, STORAGE_WORKGROUP]));
        }
        if let Some((pointer, variable)) = shared_bool {
            words.extend(ins(OP_TYPE_POINTER, &[pointer, STORAGE_WORKGROUP, boolean]));
            words.extend(ins(OP_VARIABLE, &[pointer, variable, STORAGE_WORKGROUP]));
        }
        if self.push_block {
            words.extend(ins(OP_TYPE_STRUCT, &[push_struct, uint]));
            words.extend(ins(
                OP_TYPE_POINTER,
                &[push_pointer, STORAGE_PUSH_CONSTANT, push_struct],
            ));
            words.extend(ins(
                OP_VARIABLE,
                &[push_pointer, push_variable, STORAGE_PUSH_CONSTANT],
            ));
        }
        // The function body.
        words.extend(ins(OP_FUNCTION, &[void, main, 0, function]));
        words.extend(ins(OP_LABEL, &[label]));
        words.extend(ins(OP_RETURN, &[]));
        words.extend(ins(OP_FUNCTION_END, &[]));
        words
    }
}

/// Dump `words` and run the local validator, when `GANTRY_SPV_DIR` is set
/// and the SDK is installed. CI sets neither.
fn dump(name: &str, words: &[u32]) {
    // One dump name per emitted module in this process: writing the same
    // name with different words races the parallel test runner, so fail at
    // once and name the collision. Rewriting the same words under the same
    // name is the same module, already dumped and validated, and is skipped.
    enum Seen {
        Fresh,
        Same,
        Different,
    }
    let seen = {
        static SEEN: std::sync::Mutex<std::collections::BTreeMap<String, Vec<u32>>> =
            std::sync::Mutex::new(std::collections::BTreeMap::new());
        let mut seen = SEEN.lock().expect("dump seen");
        match seen.get(name) {
            Some(previous) if previous.as_slice() == words => Seen::Same,
            Some(_) => Seen::Different,
            None => {
                seen.insert(name.to_string(), words.to_vec());
                Seen::Fresh
            }
        }
    };
    match seen {
        Seen::Same => return,
        Seen::Different => panic!(
            "SPIR-V dump name `mesh_{name}.spv` written twice with different modules in one process; \
             make the dump name unique per emitted module"
        ),
        Seen::Fresh => {}
    }
    let Ok(dir) = std::env::var("GANTRY_SPV_DIR") else {
        return;
    };
    std::fs::create_dir_all(&dir).expect("dump directory");
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let path = std::path::Path::new(&dir).join(format!("mesh_{name}.spv"));
    std::fs::write(&path, bytes).expect("dump module");
    let output = match std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&path)
        .output()
    {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => panic!("{name}: cannot run spirv-val: {error}"),
    };
    assert!(
        output.status.success(),
        "{name}: spirv-val rejected the module: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The RX 7900 XT's report (RFC 0014 section 7.2), as a usable device.
fn device_two() -> MeshLimits {
    MeshLimits {
        extension: true,
        mesh_shader: true,
        max_work_group_invocations: 256,
        max_work_group_size: [256, 256, 256],
        max_work_group_count: [65535; 3],
        max_work_group_total_count: 67_107_840,
        max_output_vertices: 256,
        max_output_primitives: 256,
        max_output_memory_size: 32768,
        max_shared_memory_size: 32768,
        max_payload_and_shared_memory_size: 32768,
        output_per_vertex_granularity: 1,
        output_per_primitive_granularity: 1,
        max_preferred_work_group_invocations: 256,
    }
}

/// Lavapipe's report on the CI image: a larger group and a smaller preferred
/// size, the same output limits.
fn lavapipe() -> MeshLimits {
    MeshLimits {
        max_work_group_invocations: 1024,
        max_work_group_size: [1024; 3],
        max_work_group_count: [65536; 3],
        max_work_group_total_count: 65536,
        max_preferred_work_group_invocations: 128,
        ..device_two()
    }
}

/// Subgroup caps of a device whose mesh stage takes a required size between 16
/// and 64 lanes and at most 8 subgroups per group.
fn subgroup() -> SubgroupCaps {
    SubgroupCaps {
        supported_stages: vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::COMPUTE,
        supported_operations: vk::SubgroupFeatureFlags::BASIC,
        subgroup_size_control: true,
        compute_full_subgroups: true,
        subgroup_size: 0,
        min_subgroup_size: 16,
        max_subgroup_size: 64,
        max_compute_workgroup_subgroups: 8,
        required_subgroup_size_stages: vk::ShaderStageFlags::MESH_EXT
            | vk::ShaderStageFlags::COMPUTE,
        ..SubgroupCaps::default()
    }
}

/// The fragment stage's words: row 3 reads only its stage, row 9 is H3's.
const FRAGMENT: &[u32] = &[0x0723_0203, 0x0001_0000, 0, 1, 0];

fn mesh_desc<'a>(
    words: &'a [u32],
    entry: &'a str,
    task: Option<ShaderDesc<'a>>,
) -> MeshPipelineDescEx<'a> {
    MeshPipelineDescEx::new(MeshPipelineDesc {
        root_signature: RootSignatureId::new(0, 0),
        task,
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(words), entry),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(FRAGMENT), "main"),
        render_targets: &[],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })
}

fn check(spec: &Spec, limits: &MeshLimits) -> GpuResult<MeshShape> {
    let words = spec.words();
    check_mesh_pipeline(&mesh_desc(&words, spec.entry, None), limits, &subgroup())
}

fn refused(what: &'static str) -> GpuResult<MeshShape> {
    Err(GpuError::Unsupported(what))
}

#[test]
fn the_translator_shape_scans_to_its_declared_counts() {
    // A position (4 scalars) and 14 parameters (4 each) per vertex, the cull
    // flag (1 scalar) per primitive; the index array counts for nothing.
    let spec = Spec::translator(14);
    dump("translator_14", &spec.words());
    let shape = check(&spec, &device_two()).unwrap();
    assert_eq!(
        shape,
        MeshShape {
            local_size: Some([128, 1, 1]),
            output_vertices: 128,
            output_primitives: 128,
            per_vertex_scalars: 4 + 4 * 14,
            per_primitive_scalars: 1,
            shared_bytes: 0,
            shared_unsized: false,
        }
    );
    // RFC 0014 section 5.8's own figure: 60 * 4 * 128 + 1 * 4 * 128.
    assert_eq!(output_memory_bytes(&shape, &device_two()), 31_232);
    // Lavapipe's limits admit the same module.
    assert_eq!(check(&spec, &lavapipe()), Ok(shape));
}

#[test]
fn the_output_memory_bound_admits_14_parameters_and_refuses_15() {
    let fits = Spec::translator(14);
    let over = Spec::translator(15);
    dump("translator_15", &over.words());
    assert!(check(&fits, &device_two()).is_ok());
    let shape = Module::scan(&over.words())
        .unwrap()
        .mesh_shape("main")
        .unwrap();
    // 64 * 4 * 128 + 4 * 128.
    assert_eq!(output_memory_bytes(&shape, &device_two()), 33_280);
    assert_eq!(check(&over, &device_two()), refused("mesh output memory"));
    // The bound is the device's own number: a device reporting more room
    // admits what 32,768 bytes refuse.
    let roomy = MeshLimits {
        max_output_memory_size: 33_280,
        ..device_two()
    };
    assert!(check(&over, &roomy).is_ok());
    let tight = MeshLimits {
        max_output_memory_size: 33_279,
        ..device_two()
    };
    assert_eq!(check(&over, &tight), refused("mesh output memory"));
}

#[test]
fn the_shared_memory_bound_is_the_devices_own() {
    // RFC 0014 section 5.9: the `Workgroup` storage of the module, on the
    // entry point's interface, against `maxMeshSharedMemorySize` and
    // `maxMeshPayloadAndSharedMemorySize` (a pipeline has no payload).
    let mut spec = Spec::translator(1);
    let bytes = |spec: &Spec| {
        Module::scan(&spec.words())
            .unwrap()
            .mesh_shape("main")
            .unwrap()
            .shared_bytes
    };
    assert_eq!(bytes(&spec), 0);
    // The join form's word, and a 28 KiB array beside it.
    spec.shared = vec![1, 7168];
    dump("shared_28k", &spec.words());
    assert_eq!(bytes(&spec), 4 + 28_672);
    assert!(check(&spec, &device_two()).is_ok());
    // Exactly the device's 32,768 bytes fit, one dword more does not.
    spec.shared = vec![8192];
    assert!(check(&spec, &device_two()).is_ok());
    spec.shared = vec![8193];
    dump("shared_over", &spec.words());
    assert_eq!(check(&spec, &device_two()), refused("mesh shared memory"));
    // Each limit refuses on its own: the floor's 28 KiB shared memory, and a
    // payload-and-shared bound below the shared bound.
    spec.shared = vec![7169];
    let floor = MeshLimits {
        max_shared_memory_size: 28_672,
        ..device_two()
    };
    assert_eq!(check(&spec, &floor), refused("mesh shared memory"));
    spec.shared = vec![7168];
    assert!(check(&spec, &floor).is_ok());
    let tight = MeshLimits {
        max_payload_and_shared_memory_size: 28_671,
        ..device_two()
    };
    assert_eq!(check(&spec, &tight), refused("mesh shared memory"));
    // The refusal comes after the output memory rows, before the subgroup row.
    let mut both = Spec::translator(15);
    both.shared = vec![8193];
    assert_eq!(check(&both, &device_two()), refused("mesh output memory"));
}

#[test]
fn a_workgroup_variable_the_scan_cannot_size_is_refused_by_name() {
    // A `Workgroup` bool has no size the scan recognises: the module is
    // refused as `mesh shared memory` (row 7b), never silently undercounted
    // as zero shared bytes.
    let mut spec = Spec::translator(1);
    spec.shared_bool = true;
    dump("shared_bool", &spec.words());
    let shape = Module::scan(&spec.words())
        .unwrap()
        .mesh_shape("main")
        .unwrap();
    assert!(shape.shared_unsized);
    assert_eq!(shape.shared_bytes, 0);
    assert_eq!(check(&spec, &device_two()), refused("mesh shared memory"));
    // The refusal keeps row 7b's place: after the output memory row.
    let mut both = Spec::translator(15);
    both.shared_bool = true;
    assert_eq!(check(&both, &device_two()), refused("mesh output memory"));
}

#[test]
fn the_granularities_round_the_counts_up() {
    let mut spec = Spec::translator(1);
    spec.vertices = Some(130);
    spec.primitives = Some(130);
    let shape = check(&spec, &device_two()).unwrap();
    assert_eq!(
        (shape.per_vertex_scalars, shape.per_primitive_scalars),
        (8, 1)
    );
    let limits = MeshLimits {
        output_per_vertex_granularity: 32,
        output_per_primitive_granularity: 8,
        ..device_two()
    };
    // align(130, 32) = 160, align(130, 8) = 136.
    assert_eq!(output_memory_bytes(&shape, &limits), 8 * 4 * 160 + 4 * 136);
    // A granularity of 0 (a non-conformant report) is read as 1.
    let zero = MeshLimits {
        output_per_vertex_granularity: 0,
        output_per_primitive_granularity: 0,
        ..device_two()
    };
    assert_eq!(output_memory_bytes(&shape, &zero), 8 * 4 * 130 + 4 * 130);
}

#[test]
fn a_block_counts_each_member_and_a_per_primitive_attribute_counts_per_primitive() {
    let mut spec = Spec::translator(0);
    spec.outputs = vec![
        Out::PositionPointClip,
        Out::PrimitiveParam(0),
        Out::Cull,
        Out::Indices,
    ];
    dump("block_members", &spec.words());
    let shape = check(&spec, &device_two()).unwrap();
    // Position 4, PointSize 1, ClipDistance[2] 2 per vertex; a located
    // `vec4` (4) and the cull flag (1) per primitive.
    assert_eq!(shape.per_vertex_scalars, 4 + 1 + 2);
    assert_eq!(shape.per_primitive_scalars, 4 + 1);
}

#[test]
fn an_unrecognised_output_shape_is_left_out_of_the_sum() {
    // A 64-bit vector attribute is not a shape the scan counts: the sum is a
    // lower bound, and the module is not refused for it.
    let mut spec = Spec::translator(1);
    spec.outputs.push(Out::Wide(1));
    let shape = check(&spec, &device_two()).unwrap();
    assert_eq!(shape.per_vertex_scalars, 4 + 4);
}

#[test]
fn a_device_that_does_not_meet_the_floor_answers_mesh_shaders() {
    let spec = Spec::translator(1);
    for limits in [
        MeshLimits::default(),
        MeshLimits {
            extension: false,
            ..device_two()
        },
        MeshLimits {
            mesh_shader: false,
            ..device_two()
        },
        MeshLimits {
            max_work_group_invocations: 127,
            ..device_two()
        },
        MeshLimits {
            max_work_group_size: [127, 256, 256],
            ..device_two()
        },
        MeshLimits {
            max_output_vertices: 127,
            ..device_two()
        },
        MeshLimits {
            max_output_primitives: 127,
            ..device_two()
        },
    ] {
        assert!(!limits.meets_floor(), "{limits:?}");
        assert_eq!(check(&spec, &limits), refused("mesh shaders"), "{limits:?}");
    }
    // The floor itself is enough.
    let floor = MeshLimits {
        max_work_group_invocations: 128,
        max_work_group_size: [128, 1, 1],
        max_output_vertices: 128,
        max_output_primitives: 128,
        ..device_two()
    };
    assert!(floor.meets_floor());
    assert!(check(&spec, &floor).is_ok());
}

#[test]
fn a_task_stage_is_refused_before_anything_else_is_read() {
    // The mesh module is garbage and the fragment slot holds a mesh stage: the
    // task row comes first.
    let garbage = [1u32, 2, 3];
    let task_words = Spec::translator(0).words();
    let task = ShaderDesc::new(ShaderStage::Task, ShaderCode::Spirv(&task_words), "main");
    let mut desc = mesh_desc(&garbage, "main", Some(task));
    desc.base.fragment.stage = ShaderStage::Mesh;
    assert_eq!(
        check_mesh_pipeline(&desc, &device_two(), &subgroup()),
        refused("task shaders")
    );
    // Row 1 comes before it.
    assert_eq!(
        check_mesh_pipeline(&desc, &MeshLimits::default(), &subgroup()),
        refused("mesh shaders")
    );
}

#[test]
fn a_stage_in_the_wrong_slot_is_a_pipeline_stages_error() {
    let words = Spec::translator(0).words();
    for (mesh, fragment) in [
        (ShaderStage::Vertex, ShaderStage::Fragment),
        (ShaderStage::Task, ShaderStage::Fragment),
        (ShaderStage::Mesh, ShaderStage::Vertex),
        (ShaderStage::Mesh, ShaderStage::Mesh),
    ] {
        let mut desc = mesh_desc(&words, "main", None);
        desc.base.mesh.stage = mesh;
        desc.base.fragment.stage = fragment;
        assert_eq!(
            check_mesh_pipeline(&desc, &device_two(), &subgroup()),
            Err(GpuError::InvalidArgument("mesh pipeline stages")),
            "{mesh:?} {fragment:?}"
        );
    }
}

#[test]
fn a_module_that_is_not_a_mesh_module_is_refused_by_name() {
    let module = refused("mesh shader module");
    // DXIL.
    let desc = {
        let mut desc = mesh_desc(&[], "main", None);
        desc.base.mesh.code = ShaderCode::Dxil(&[1, 2, 3, 4]);
        desc
    };
    assert_eq!(
        check_mesh_pipeline(&desc, &device_two(), &subgroup()),
        module
    );
    // Words that are not a module, an empty module and a truncated one.
    for words in [vec![], vec![0, 1, 2, 3, 4], {
        let mut cut = Spec::translator(0).words();
        // Cut inside the last label (an instruction of two words).
        cut.truncate(cut.len() - 3);
        cut
    }] {
        assert_eq!(
            check_mesh_pipeline(&mesh_desc(&words, "main", None), &device_two(), &subgroup()),
            module
        );
    }
    // An entry point of another execution model.
    let mut compute = Spec::translator(0);
    compute.model = MODEL_COMPUTE;
    assert_eq!(check(&compute, &device_two()), module);
    // Each of the three modes is required, and the topology is triangles.
    for edit in [
        |spec: &mut Spec| spec.vertices = None,
        |spec: &mut Spec| spec.primitives = None,
        |spec: &mut Spec| spec.topology = Topology::None,
        |spec: &mut Spec| spec.topology = Topology::Lines,
    ] {
        let mut spec = Spec::translator(0);
        edit(&mut spec);
        assert_eq!(check(&spec, &device_two()), module);
    }
}

#[test]
fn an_entry_point_the_module_lacks_is_the_shader_entry_point_error() {
    let words = Spec::translator(0).words();
    assert_eq!(
        check_mesh_pipeline(
            &mesh_desc(&words, "other", None),
            &device_two(),
            &subgroup()
        ),
        Err(GpuError::InvalidArgument("shader entry point"))
    );
    // A module with the name but another model is a module refusal, not a
    // missing entry point.
    let mut compute = Spec::translator(0);
    compute.model = MODEL_COMPUTE;
    assert_eq!(
        check(&compute, &device_two()),
        refused("mesh shader module")
    );
}

#[test]
fn the_workgroup_size_is_checked_against_both_limits() {
    let size = |local: Option<[u32; 3]>| {
        let mut spec = Spec::translator(0);
        spec.local = local;
        check(&spec, &device_two())
    };
    let named = refused("mesh workgroup size");
    assert!(size(Some([256, 1, 1])).is_ok());
    assert!(size(Some([16, 16, 1])).is_ok());
    // Product above `maxMeshWorkGroupInvocations` (256).
    assert_eq!(size(Some([257, 1, 1])), named);
    assert_eq!(size(Some([16, 17, 1])), named);
    assert_eq!(size(Some([8, 8, 8])), named);
    // A component above `maxMeshWorkGroupSize` with a small product.
    let narrow = MeshLimits {
        max_work_group_size: [128, 256, 256],
        ..device_two()
    };
    let mut spec = Spec::translator(0);
    spec.local = Some([256, 1, 1]);
    assert_eq!(check(&spec, &narrow), named);
    spec.local = Some([1, 256, 1]);
    assert!(check(&spec, &narrow).is_ok());
    // No static size, and a zero component, cannot be proven within a limit.
    assert_eq!(size(None), named);
    assert_eq!(size(Some([0, 1, 1])), named);
    assert_eq!(size(Some([128, 0, 1])), named);
    // A product that overflows 32 bits is above the limit, not wrapped below.
    assert_eq!(size(Some([65536, 65536, 2])), named);
    // Lavapipe's 1024 lanes admit a 1024-lane group.
    let mut big = Spec::translator(0);
    big.local = Some([1024, 1, 1]);
    assert!(check(&big, &lavapipe()).is_ok());
    assert_eq!(check(&big, &device_two()), named);
}

#[test]
fn the_output_counts_are_checked_against_both_limits() {
    let counts = |vertices: u32, primitives: u32| {
        let mut spec = Spec::translator(0);
        spec.vertices = Some(vertices);
        spec.primitives = Some(primitives);
        check(&spec, &device_two())
    };
    let named = refused("mesh output counts");
    assert!(counts(256, 256).is_ok());
    assert_eq!(counts(257, 1), named);
    assert_eq!(counts(1, 257), named);
    assert_eq!(counts(u32::MAX, 1), named);
    // A device reporting fewer than the evidence needs is the floor's row,
    // above; one reporting 192 refuses 193.
    let small = MeshLimits {
        max_output_vertices: 192,
        max_output_primitives: 192,
        ..device_two()
    };
    let mut spec = Spec::translator(0);
    spec.vertices = Some(192);
    spec.primitives = Some(192);
    assert!(check(&spec, &small).is_ok());
    spec.vertices = Some(193);
    assert_eq!(check(&spec, &small), named);
}

#[test]
fn rows_are_checked_in_the_tables_order() {
    // Everything wrong at once: a size over the limit, counts over the limit
    // and output memory over the limit. The first row the module breaks wins.
    let mut spec = Spec::translator(40);
    spec.local = Some([512, 1, 1]);
    spec.vertices = Some(1000);
    spec.primitives = Some(1000);
    assert_eq!(check(&spec, &device_two()), refused("mesh workgroup size"));
    spec.local = Some([128, 1, 1]);
    assert_eq!(check(&spec, &device_two()), refused("mesh output counts"));
    spec.vertices = Some(128);
    spec.primitives = Some(128);
    assert_eq!(check(&spec, &device_two()), refused("mesh output memory"));
}

#[test]
fn a_pinned_subgroup_size_is_checked_in_every_part() {
    let spec = Spec::translator(0);
    let words = spec.words();
    let pin = |width: u32, caps: &SubgroupCaps, local: [u32; 3]| {
        let mut spec = spec.clone();
        spec.local = Some(local);
        let words = spec.words();
        let desc = mesh_desc(&words, "main", None).with_subgroup_size(width);
        check_mesh_pipeline(&desc, &device_two(), caps)
    };
    let named = refused("mesh subgroup size");
    let caps = subgroup();
    // 128 lanes at 32 (4 subgroups) and at 64 (2) and at 16 (8: the cap).
    for width in [16, 32, 64] {
        assert!(pin(width, &caps, [128, 1, 1]).is_ok(), "{width}");
    }
    // The pin does not change what the other rows read.
    let unpinned = mesh_desc(&words, "main", None);
    assert_eq!(
        check_mesh_pipeline(&unpinned, &device_two(), &caps),
        check_mesh_pipeline(
            &mesh_desc(&words, "main", None).with_subgroup_size(32),
            &device_two(),
            &caps
        )
    );
    // Not a power of two, zero, below and above the device's range.
    for width in [0, 3, 48, 8, 128] {
        assert_eq!(pin(width, &caps, [128, 1, 1]), named, "{width}");
    }
    // The device cannot pin the mesh stage (lavapipe: fragment and compute
    // only), cannot size-control at all, or cannot run full subgroups.
    let without_stage = SubgroupCaps {
        required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::FRAGMENT,
        ..caps
    };
    assert_eq!(pin(32, &without_stage, [128, 1, 1]), named);
    let without_control = SubgroupCaps {
        subgroup_size_control: false,
        ..caps
    };
    assert_eq!(pin(32, &without_control, [128, 1, 1]), named);
    let without_full = SubgroupCaps {
        compute_full_subgroups: false,
        ..caps
    };
    assert_eq!(pin(32, &without_full, [128, 1, 1]), named);
    // The X size must be a multiple of the width, the whole group at most
    // `width * maxComputeWorkgroupSubgroups`.
    assert_eq!(pin(32, &caps, [48, 1, 1]), named);
    assert!(pin(16, &caps, [16, 8, 1]).is_ok());
    assert_eq!(pin(32, &caps, [16, 8, 1]), named);
    assert!(pin(32, &caps, [32, 8, 1]).is_ok());
    assert_eq!(pin(16, &caps, [256, 1, 1]), named);
    assert!(pin(32, &caps, [256, 1, 1]).is_ok());
    // A refused pin is a refusal even where the unpinned pipeline passes.
    assert!(check_mesh_pipeline(&unpinned, &device_two(), &without_stage).is_ok());
}

#[test]
fn mesh_default_width_fallback_keeps_full_subgroups_and_checks_x_multiple() {
    let spec = Spec::translator(0);
    let pin = |width: u32, caps: &SubgroupCaps, local: [u32; 3]| {
        let mut spec = spec.clone();
        spec.local = Some(local);
        let words = spec.words();
        let desc = mesh_desc(&words, "main", None).with_subgroup_size(width);
        check_mesh_stage(&desc, &device_two(), caps)
    };
    let fallback = SubgroupCaps {
        supported_stages: vk::ShaderStageFlags::MESH_EXT,
        supported_operations: vk::SubgroupFeatureFlags::BASIC,
        subgroup_size_control: true,
        compute_full_subgroups: true,
        subgroup_size: 32,
        min_subgroup_size: 4,
        max_subgroup_size: 32,
        max_compute_workgroup_subgroups: 256,
        required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
        ..SubgroupCaps::default()
    };
    let (_, _, plan) = pin(32, &fallback, [64, 1, 1]).unwrap();
    assert_eq!(
        plan,
        Some(SubgroupSizePlan {
            width: 32,
            mode: SubgroupSizeMode::DefaultWidthFallback
        })
    );
    // Exact default width only: 16 and 64 do not match the default 32.
    let named = Err(GpuError::Unsupported("mesh subgroup size"));
    for width in [0, 3, 16, 64] {
        assert_eq!(
            pin(width, &fallback, [64, 1, 1]).map(|_| ()),
            named,
            "{width}"
        );
    }
    // X must be a multiple of the default width (02759), and the local size
    // must resolve.
    assert_eq!(pin(32, &fallback, [48, 1, 1]).map(|_| ()), named);
    // computeFullSubgroups is still required and the mesh stage must be
    // supported.
    let no_full = SubgroupCaps {
        compute_full_subgroups: false,
        ..fallback
    };
    assert_eq!(pin(32, &no_full, [64, 1, 1]).map(|_| ()), named);
    let no_stage = SubgroupCaps {
        supported_stages: vk::ShaderStageFlags::COMPUTE,
        ..fallback
    };
    assert_eq!(pin(32, &no_stage, [64, 1, 1]).map(|_| ()), named);
    let no_control = SubgroupCaps {
        subgroup_size_control: false,
        ..fallback
    };
    let (_, _, plan) = pin(32, &no_control, [64, 1, 1]).unwrap();
    assert_eq!(plan.unwrap().mode, SubgroupSizeMode::DefaultWidthFallback);
    // Fallback ignores the explicit-only 02756 product bound: a large group
    // whose X is a multiple of 32 is accepted.
    let one_subgroup = SubgroupCaps {
        max_compute_workgroup_subgroups: 1,
        ..fallback
    };
    assert!(pin(32, &one_subgroup, [64, 1, 1]).is_ok());
}

#[test]
fn the_scan_names_the_mesh_stage_for_subgroup_operations() {
    // The subgroup stage of a `MeshEXT` entry point is the mesh bit: a
    // device whose supported stages lack it refuses a module that needs a
    // subgroup operation (here, BALLOT through its capability).
    let mut spec = Spec::translator(0);
    spec.push_block = true;
    let mut words = spec.words();
    // Insert `OpCapability GroupNonUniformBallot` after the first capability.
    words.splice(5 + 2..5 + 2, ins(OP_CAPABILITY, &[64]));
    let module = Module::scan(&words).unwrap();
    let layout = super::roots::RootLayout {
        fields: Vec::new(),
        sampler_table: None,
        dwords: 0,
    };
    let mut caps = SubgroupCaps {
        supported_stages: vk::ShaderStageFlags::COMPUTE,
        supported_operations: vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::BALLOT,
        ..SubgroupCaps::default()
    };
    assert_eq!(
        module.check(MESH_MODEL, "main", &layout, &caps),
        refused("subgroup operations").map(|_| ())
    );
    caps.supported_stages |= vk::ShaderStageFlags::MESH_EXT;
    assert_eq!(module.check(MESH_MODEL, "main", &layout, &caps), Ok(()));
}

#[test]
fn the_stage_sets_gain_the_mesh_bit_only_with_the_enabled_feature() {
    let base = vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::COMPUTE;
    let reported_only = Features {
        mesh: device_two(),
        ..Features::default()
    };
    assert_eq!(reported_only.pipeline_stages(), base);
    let enabled = Features {
        mesh: device_two(),
        mesh_shader: true,
        ..Features::default()
    };
    assert_eq!(
        enabled.pipeline_stages(),
        base | vk::ShaderStageFlags::MESH_EXT
    );
}

#[test]
fn mesh_limits_read_what_the_driver_reports() {
    let mut features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    features.mesh_shader = vk::TRUE;
    features.task_shader = vk::TRUE;
    let mut properties = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
    properties.max_mesh_work_group_invocations = 256;
    properties.max_mesh_work_group_size = [256, 256, 256];
    properties.max_mesh_work_group_count = [65535; 3];
    properties.max_mesh_work_group_total_count = 67_107_840;
    properties.max_mesh_output_vertices = 256;
    properties.max_mesh_output_primitives = 256;
    properties.max_mesh_output_memory_size = 32768;
    properties.max_mesh_shared_memory_size = 32768;
    properties.max_mesh_payload_and_shared_memory_size = 32768;
    properties.mesh_output_per_vertex_granularity = 1;
    properties.mesh_output_per_primitive_granularity = 1;
    properties.max_preferred_mesh_work_group_invocations = 256;
    // Section 7.2's table, AMD RX 7900 XT/XTX (RDNA3).
    let limits = MeshLimits::from_vulkan(true, &features, &properties);
    assert_eq!(limits, device_two());
    assert!(limits.meets_floor());
    assert_eq!(
        limits.summary(),
        "mesh_extension=true maxMeshWorkGroupInvocations=256 maxMeshOutputVertices=256 maxMeshOutputPrimitives=256 maxPreferredMeshWorkGroupInvocations=256"
    );
    // Without the extension the structures are not read: a driver may leave
    // them filled with anything.
    let absent = MeshLimits::from_vulkan(false, &features, &properties);
    assert_eq!(absent, MeshLimits::default());
    assert!(!absent.meets_floor());
    assert_eq!(
        absent.summary(),
        "mesh_extension=false maxMeshWorkGroupInvocations=0 maxMeshOutputVertices=0 maxMeshOutputPrimitives=0 maxPreferredMeshWorkGroupInvocations=0"
    );
    // The extension without the feature is not usable.
    features.mesh_shader = vk::FALSE;
    let off = MeshLimits::from_vulkan(true, &features, &properties);
    assert!(off.extension && !off.mesh_shader && !off.meets_floor());
}

// ── RFC 0014 H3: the mesh pipeline over the graphics pipeline's state ────────

fn graphics_caps() -> GraphicsCaps {
    GraphicsCaps {
        max_color_attachments: 8,
        max_vertex_attributes: 16,
        max_vertex_bindings: 16,
        max_vertex_offset: 2047,
        color_samples: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        depth_samples: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        stencil_samples: vk::SampleCountFlags::TYPE_1,
        no_attachments_samples: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        depth_clamp: true,
        fill_mode_non_solid: true,
        independent_blend: true,
        depth_bounds: true,
        conservative_rasterization: true,
        conservative_point_and_line_rasterization: true,
        fragment_shader_barycentric: true,
        barycentric_tri_strip_independent: false,
        shader_clip_distance: true,
        shader_cull_distance: true,
        max_clip_distances: 8,
        max_cull_distances: 8,
        max_combined_clip_and_cull_distances: 8,
        shader_output_layer: true,
        shader_output_viewport_index: true,
        multi_viewport: true,
        large_points: true,
        point_size_range: [1.0, 64.0],
        depth_bias_clamp: true,
        dual_src_blend: true,
        max_fragment_dual_src_attachments: 1,
        geometry_shader: true,
        constant_alpha_color_blend_factors: true,
    }
}

fn every_format_renders(_: vk::Format) -> vk::FormatFeatureFlags {
    vk::FormatFeatureFlags::COLOR_ATTACHMENT
        | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
        | vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
}

#[test]
fn a_mesh_pipeline_is_a_graphics_pipeline_with_no_vertex_state() {
    let words = Spec::translator(2).words();
    let targets = [
        RenderTargetState::new(Format::R8G8B8A8Unorm),
        RenderTargetState::new(Format::R32Float),
    ];
    let mut desc = mesh_desc(&words, "main", None);
    desc.base.render_targets = &targets;
    desc.base.depth_format = Some(Format::D32Float);
    desc.base.depth = DepthState {
        test: true,
        write: true,
        ..DepthState::disabled()
    };
    desc.base.raster = RasterState {
        cull: CullMode::None,
        fill: FillMode::Solid,
        ..RasterState::default()
    };
    desc.base.sample_count = 4;

    let graphics = as_graphics(&desc.base);
    // The mesh stage takes the vertex stage's place, and the rest carries over.
    assert_eq!(graphics.vertex, desc.base.mesh);
    assert_eq!(graphics.fragment, desc.base.fragment);
    assert_eq!(graphics.root_signature, desc.base.root_signature);
    assert_eq!(graphics.render_targets, &targets);
    assert_eq!(graphics.depth_format, Some(Format::D32Float));
    assert_eq!(graphics.sample_count, 4);
    assert!(graphics.vertices.is_empty());
    assert_eq!(graphics.topology, PrimitiveTopology::TriangleList);

    // The fixed-function state is what a vertex pipeline of the same
    // description has, with no vertex input.
    let state = graphics_state(&graphics, &graphics_caps(), every_format_renders).unwrap();
    assert!(state.attributes.is_empty() && state.bindings.is_empty());
    assert_eq!(
        state
            .targets
            .iter()
            .map(|target| target.format)
            .collect::<Vec<_>>(),
        [vk::Format::R8G8B8A8_UNORM, vk::Format::R32_SFLOAT]
    );
    assert_eq!(state.depth_format, vk::Format::D32_SFLOAT);
    assert!(state.depth_test && state.depth_write);
    assert_eq!(state.cull_mode, vk::CullModeFlags::NONE);
    assert_eq!(state.samples, vk::SampleCountFlags::TYPE_4);
    // No pipeline with a mesh stage reads a vertex binding, so none has the
    // dynamic stride a vertex draw's binding would be invalid against
    // (`VUID-vkCmdDraw-pStrides-04913`).
    assert_eq!(
        graphics_dynamic_states(&state),
        [
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT
        ]
    );
    // The device's format rows still apply, by their names.
    let none = |_: vk::Format| vk::FormatFeatureFlags::empty();
    assert_eq!(
        graphics_state(&graphics, &graphics_caps(), none).map(|_| ()),
        Err(GpuError::Unsupported("render target format"))
    );
    let too_many = GraphicsCaps {
        max_color_attachments: 1,
        ..graphics_caps()
    };
    assert_eq!(
        graphics_state(&graphics, &too_many, every_format_renders).map(|_| ()),
        Err(GpuError::Unsupported("render target count"))
    );
}

/// A mesh description's `DepthState::stencil` reaches the graphics form and
/// from it the Vulkan state and the dynamic reference, like a vertex
/// pipeline's, and needs a stencil plane by the same named row.
#[test]
fn a_mesh_pipelines_stencil_state_is_a_graphics_pipelines() {
    use gantry_host_api::pipeline::{
        check_stencil_format, StencilFaceState, StencilOp, StencilState,
    };
    let words = Spec::translator(2).words();
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let state = StencilState::new(StencilFaceState::keep().with_pass(StencilOp::Replace))
        .with_masks(0x81, 0x7e);
    let mut desc = mesh_desc(&words, "main", None);
    desc.base.render_targets = &targets;
    desc.base.depth_format = Some(Format::D32FloatS8Uint);
    desc.base.depth = DepthState::disabled().with_stencil(state);

    let graphics = as_graphics(&desc.base);
    assert_eq!(graphics.depth.stencil, Some(state));
    let mapped = graphics_state(&graphics, &graphics_caps(), every_format_renders).unwrap();
    let stencil = mapped.stencil.expect("the stencil test reaches Vulkan");
    assert_eq!(stencil.front.pass, vk::StencilOp::REPLACE);
    assert_eq!(stencil.back.pass, vk::StencilOp::REPLACE);
    assert_eq!((stencil.compare_mask, stencil.write_mask), (0x81, 0x7e));
    assert_eq!(
        graphics_dynamic_states(&mapped),
        [
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::STENCIL_REFERENCE
        ]
    );
    assert_eq!(
        check_stencil_format(desc.base.depth_format, &desc.base.depth),
        Ok(())
    );
    // Without a stencil plane the mesh description is refused by the shared
    // row, after the pass shape's.
    for depth_format in [None, Some(Format::D32Float)] {
        assert_eq!(
            check_stencil_format(depth_format, &desc.base.depth),
            Err(GpuError::InvalidArgument(
                "stencil state without a stencil format"
            ))
        );
    }
}

/// (#360) A mesh description's depth bounds test and conservative raster
/// mode reach the graphics form and from it the Vulkan state and the
/// dynamic range, like a vertex pipeline's, and the bounds test needs a
/// depth attachment by the same named row.
#[test]
fn a_mesh_pipelines_depth_bounds_and_conservative_raster_are_graphics_pipelines() {
    use gantry_host_api::pipeline::{check_depth_bounds_format, ConservativeRaster};
    let words = Spec::translator(2).words();
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let mut desc = mesh_desc(&words, "main", None);
    desc.base.render_targets = &targets;
    desc.base.depth_format = Some(Format::D32Float);
    desc.base.depth = DepthState::disabled().with_depth_bounds_test(true);
    desc.base.raster =
        RasterState::default().with_conservative_raster(ConservativeRaster::Overestimate);

    let graphics = as_graphics(&desc.base);
    assert!(graphics.depth.depth_bounds_test);
    assert_eq!(
        graphics.raster.conservative_raster,
        ConservativeRaster::Overestimate
    );
    let mapped = graphics_state(&graphics, &graphics_caps(), every_format_renders).unwrap();
    assert!(mapped.depth_bounds_test);
    assert!(mapped.conservative_overestimate);
    assert_eq!(
        graphics_dynamic_states(&mapped),
        [
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::DEPTH_BOUNDS
        ]
    );
    assert_eq!(
        check_depth_bounds_format(desc.base.depth_format, &desc.base.depth),
        Ok(())
    );
    // Without a depth attachment the mesh description is refused by the
    // shared row.
    assert_eq!(
        check_depth_bounds_format(None, &desc.base.depth),
        Err(GpuError::InvalidArgument(
            "depth bounds without a depth format"
        ))
    );
    // A device without the extension refuses the mesh pipeline by the same
    // name the graphics rows use.
    let no_conservative = GraphicsCaps {
        conservative_rasterization: false,
        ..graphics_caps()
    };
    assert_eq!(
        graphics_state(&graphics, &no_conservative, every_format_renders),
        Err(GpuError::Unsupported("conservative rasterization"))
    );
    let no_bounds = GraphicsCaps {
        depth_bounds: false,
        ..graphics_caps()
    };
    assert_eq!(
        graphics_state(&graphics, &no_bounds, every_format_renders),
        Err(GpuError::Unsupported("depth bounds"))
    );
}

#[test]
fn the_pass_shape_rows_are_the_graphics_pipelines_in_its_order() {
    let target = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    assert_eq!(check_pass_shape(1, &target, None), Ok(()));
    assert_eq!(check_pass_shape(1, &[], Some(Format::D32Float)), Ok(()));
    assert_eq!(
        check_pass_shape(3, &target, None),
        Err(GpuError::InvalidArgument("unsupported sample count"))
    );
    assert_eq!(check_pass_shape(1, &[], None), Ok(()));
    assert_eq!(
        check_pass_shape(1, &target, Some(Format::R8G8B8A8Unorm)),
        Err(GpuError::InvalidArgument("depth format is not depth"))
    );
    // The sample count is the first row, before depth format validation.
    assert_eq!(
        check_pass_shape(3, &[], None),
        Err(GpuError::InvalidArgument("unsupported sample count"))
    );
    assert_eq!(
        check_pass_shape(3, &[], Some(Format::R8G8B8A8Unorm)),
        Err(GpuError::InvalidArgument("unsupported sample count"))
    );
}

#[test]
fn the_mesh_stage_check_hands_back_the_module_the_later_rows_read() {
    let mut spec = Spec::translator(1);
    spec.push_block = true;
    let words = spec.words();
    let (module, shape, plan) =
        check_mesh_stage(&mesh_desc(&words, "main", None), &device_two(), &subgroup()).unwrap();
    assert_eq!(shape.output_vertices, 128);
    assert_eq!(plan, None);
    // The returned module is the one `Module::check` reads the push block and
    // the entry point of: the empty signature's one-dword block, as
    // `a_task_stage...` and the scan test above build it.
    let layout = super::roots::RootLayout {
        fields: Vec::new(),
        sampler_table: None,
        dwords: 0,
    };
    let caps = SubgroupCaps::default();
    assert_eq!(module.check(MESH_MODEL, "main", &layout, &caps), Ok(()));
    assert_eq!(
        module.check(MESH_MODEL, "other", &layout, &caps),
        Err(GpuError::InvalidArgument("shader entry point"))
    );
    assert!(!module.texture_set);
    // The same description refused by the check is refused by the stage.
    let mut over = Spec::translator(0);
    over.vertices = Some(device_two().max_output_vertices + 1);
    let words = over.words();
    assert_eq!(
        check_mesh_stage(&mesh_desc(&words, "main", None), &device_two(), &subgroup()).map(|_| ()),
        Err(GpuError::Unsupported("mesh output counts"))
    );
}

#[test]
fn mesh_block_clip_and_cull_enforce_position_output_caps() {
    let mut spec = Spec::translator(0);
    spec.outputs = vec![Out::PositionPointClipCull, Out::Cull, Out::Indices];
    let words = spec.words();
    dump("block_clip_cull", &words);

    let shape = check(&spec, &device_two()).unwrap();
    // Position 4, PointSize 1, ClipDistance[2] 2, CullDistance[2] 2.
    assert_eq!(shape.per_vertex_scalars, 4 + 1 + 2 + 2);

    let module = Module::scan(&words).unwrap();
    let exact = GraphicsCaps {
        max_clip_distances: 2,
        max_cull_distances: 2,
        max_combined_clip_and_cull_distances: 4,
        ..graphics_caps()
    };
    assert_eq!(
        module.check_position_output_caps(MESH_MODEL, "main", &exact),
        Ok(())
    );
    assert_eq!(
        module.check_position_output_caps(
            MESH_MODEL,
            "main",
            &GraphicsCaps {
                shader_clip_distance: false,
                ..exact
            }
        ),
        Err(GpuError::Unsupported("shader clip distance"))
    );
    assert_eq!(
        module.check_position_output_caps(
            MESH_MODEL,
            "main",
            &GraphicsCaps {
                shader_cull_distance: false,
                ..exact
            }
        ),
        Err(GpuError::Unsupported("shader cull distance"))
    );
    assert_eq!(
        module.check_position_output_caps(
            MESH_MODEL,
            "main",
            &GraphicsCaps {
                max_clip_distances: 1,
                ..exact
            }
        ),
        Err(GpuError::Unsupported("clip distance limit"))
    );
    assert_eq!(
        module.check_position_output_caps(
            MESH_MODEL,
            "main",
            &GraphicsCaps {
                max_cull_distances: 1,
                ..exact
            }
        ),
        Err(GpuError::Unsupported("cull distance limit"))
    );
    assert_eq!(
        module.check_position_output_caps(
            MESH_MODEL,
            "main",
            &GraphicsCaps {
                max_combined_clip_and_cull_distances: 3,
                ..exact
            }
        ),
        Err(GpuError::Unsupported(
            "combined clip and cull distance limit"
        ))
    );
}

#[test]
fn attachmentless_graphics_state_checks_no_attachments_sample_counts() {
    use gantry_host_api::pipeline::GraphicsPipelineDesc;
    let words = [0x0723_0203u32, 0x0001_0000];
    let base = GraphicsPipelineDesc {
        root_signature: RootSignatureId::new(0, 0),
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&words), "main"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let state = graphics_state(&base, &graphics_caps(), every_format_renders).unwrap();
    assert!(state.targets.is_empty());
    assert_eq!(state.depth_format, vk::Format::UNDEFINED);
    assert_eq!(state.stencil_format, vk::Format::UNDEFINED);
    assert_eq!(state.samples, vk::SampleCountFlags::TYPE_1);

    let four = GraphicsPipelineDesc {
        sample_count: 4,
        ..base
    };
    assert!(graphics_state(&four, &graphics_caps(), every_format_renders).is_ok());
    let single_only = GraphicsCaps {
        no_attachments_samples: vk::SampleCountFlags::TYPE_1,
        ..graphics_caps()
    };
    assert_eq!(
        graphics_state(&four, &single_only, every_format_renders),
        Err(GpuError::Unsupported("sample count"))
    );
    let eight = GraphicsPipelineDesc {
        sample_count: 8,
        ..base
    };
    assert_eq!(
        graphics_state(&eight, &graphics_caps(), every_format_renders),
        Err(GpuError::Unsupported("sample count"))
    );
}
