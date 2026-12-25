//! RFC 0014 H2 and H3, `resources --vkhost`: the mesh-shader bring-up, the
//! device-free pipeline checks and the mesh draws, on a real device.
//!
//! H2 (`check`), read on the device:
//!
//! - `VkHost::mesh_limits()` equals a fresh query of the physical device
//!   (`context::MeshLimits::query`, the value `probe` prints), the device was
//!   created with the extension exactly when [`MeshLimits::meets_floor`]
//!   holds, and the device's stage sets carry the mesh bit exactly then;
//! - `VkHost::check_mesh_pipeline` over the conformance suite's minimal mesh
//!   module and edits of it, each refusal named and taken from the device's
//!   own limits: a task stage (`"task shaders"`), a module that is not SPIR-V
//!   (`"mesh shader module"`), `OutputVertices` one above the device's limit
//!   (`"mesh output counts"`), a `LocalSize` one above its group width
//!   (`"mesh workgroup size"`), and a pinned subgroup size of 3 and of the
//!   device's largest (`"mesh subgroup size"` unless the device can pin the
//!   mesh stage, checked against a second reading of the device's subgroup
//!   properties). On a device that does not meet the floor every one of them
//!   is `"mesh shaders"`.
//!
//! H3 (`check` and `draws`): `Features::mesh_shaders` equals what the floor
//! says (what `probe` reports), and where it holds a hand-assembled `MeshEXT`
//! module is drawn through `create_mesh_pipeline` into a 32x16 target and
//! compared pixel for pixel with a CPU edge-function reference:
//!
//! - a 64-invocation group declares 64 vertices and 64 primitives and calls
//!   `SetMeshOutputsEXT(12, P)`; invocation *n* below 12 writes vertex *n*,
//!   invocation *n* below *P* writes primitive *n*, so *P* = 4 draws four solid
//!   triangles in a row and *P* = 2 draws two (the count, not the declared
//!   maximum or the group size, bounds the draw; the writes past the count are
//!   not made, because the specification leaves them undefined). Workgroup
//!   *g* draws its row *g* of the target;
//! - direct draws of one and of three groups, and the named refusals around
//!   them: a task stage, `OutputVertices` one above the device's limit, a
//!   group count of `u32::MAX` and a vertex draw on the mesh pipeline;
//! - indirect draws from a buffer a compute list filled in the same
//!   submission (a graphics list cannot dispatch), a global barrier ordering
//!   the writes before the draws: two records and a
//!   count buffer holding 2 of a maximum of 4 draw only the first two, a count
//!   above the maximum draws four, a count of 0 draws nothing, and a plain
//!   multi-draw reads records 16 bytes apart; a stride of 8, a misaligned
//!   address and a count above `maxDrawIndirectCount` are refused by name.
//!
//! On a device below the floor the flag is false and every mesh entry point
//! answers `Unsupported("mesh shaders")`.

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::context::{MeshLimits, SubgroupOps};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, ColorAttachment, CommandListKind, DepthAttachment, DispatchArgs, DrawArgs, Extent3,
    IndirectArgs, LoadOp, RenderPassDesc, RootConstants, RootDescriptor, ScissorRect, StoreOp,
    SubmitDesc, Viewport,
};
use gantry_host_api::conformance::fixture::{
    SPIRV_COMPUTE, SPIRV_ENTRY_POINT, SPIRV_FRAGMENT, SPIRV_MESH,
};
use gantry_host_api::descriptor::CompareOp;
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::pipeline::{
    ColorWriteMask, ComputePipelineDesc, ConservativeRaster, DepthState, MeshPipelineDesc,
    MeshPipelineDescEx, RasterState, RenderTargetState, RootParameter, RootSignatureDesc,
    ShaderCode, ShaderDesc, ShaderStage, StencilFaceState, StencilOp, StencilState,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{
    CommandListId, GpuError, GpuResult, GraphicsPipelineId, HostGpu, RootSignatureId,
};

use super::vkhost::{at, fill, read, rows, spirv, DEADLINE_NS};

/// `OpExecutionMode %1 OutputVertices 3`, as `SPIRV_MESH` spells it.
const OUTPUT_VERTICES: [u32; 4] = [0x0004_0010, 1, 26, 3];
/// `OpExecutionMode %1 LocalSize 1 1 1`.
const LOCAL_SIZE: [u32; 6] = [0x0006_0010, 1, 17, 1, 1, 1];

/// `SPIRV_MESH` with the word after `marker`'s operands replaced.
fn patched(marker: &[u32], at: usize, value: u32) -> Result<Vec<u32>> {
    let mut words = SPIRV_MESH.to_vec();
    let start = words
        .windows(marker.len())
        .position(|window| window == marker)
        .ok_or_else(|| anyhow!("the minimal mesh module has no {marker:x?}"))?;
    words[start + at] = value;
    Ok(words)
}

fn desc<'a>(words: &'a [u32], task: Option<ShaderDesc<'a>>) -> MeshPipelineDescEx<'a> {
    MeshPipelineDescEx::new(MeshPipelineDesc {
        root_signature: RootSignatureId::new(0, 0),
        task,
        mesh: ShaderDesc::new(
            ShaderStage::Mesh,
            ShaderCode::Spirv(words),
            SPIRV_ENTRY_POINT,
        ),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(SPIRV_FRAGMENT),
            SPIRV_ENTRY_POINT,
        ),
        render_targets: &[],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })
}

/// `result` must be `Ok` or exactly `expected`.
fn expect(what: &str, result: GpuResult<()>, expected: Option<GpuError>) -> Result<()> {
    match (result, expected) {
        (Ok(()), None) => Ok(()),
        (Err(got), Some(want)) if got == want => Ok(()),
        (got, want) => Err(anyhow!("{what}: got {got:?}, want {want:?}")),
    }
}

pub fn check(host: &VkHost) -> Result<String> {
    let context = host.context();
    let extensions: Vec<String> = unsafe {
        context
            .instance
            .enumerate_device_extension_properties(context.pd)?
    }
    .iter()
    .map(|extension| {
        extension
            .extension_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default()
    })
    .collect();
    let fresh = MeshLimits::query(&context.instance, context.pd, &extensions);
    let limits = host.mesh_limits();
    ensure!(
        limits == fresh,
        "VkHost::mesh_limits() {limits:?} differs from the device's own report {fresh:?}"
    );
    let usable = fresh.meets_floor();
    ensure!(
        context.features.mesh_shader == usable,
        "the device was created {} mesh shaders, but its floor is {}",
        if context.features.mesh_shader {
            "with"
        } else {
            "without"
        },
        if usable { "met" } else { "not met" }
    );
    ensure!(
        context
            .features
            .pipeline_stages()
            .contains(vk::ShaderStageFlags::MESH_EXT)
            == usable,
        "the mesh stage bit and the enabled feature disagree"
    );
    // (H3) The flag is the floor: what `probe` reports, the device's own
    // conditions, and nothing the host adds.
    ensure!(
        host.features().mesh_shaders == usable,
        "Features::mesh_shaders is {} where the probe reports the floor {}",
        host.features().mesh_shaders,
        if usable { "met" } else { "not met" }
    );

    // The refusal every check answers on a device below the floor.
    let named = |what: &'static str| {
        Some(GpuError::Unsupported(if usable {
            what
        } else {
            "mesh shaders"
        }))
    };
    let base = desc(SPIRV_MESH, None);
    expect(
        "the minimal mesh module",
        host.check_mesh_pipeline(&base),
        if usable { None } else { named("") },
    )?;
    let task = ShaderDesc::new(
        ShaderStage::Task,
        ShaderCode::Spirv(SPIRV_COMPUTE),
        SPIRV_ENTRY_POINT,
    );
    expect(
        "a task stage",
        host.check_mesh_pipeline(&desc(SPIRV_MESH, Some(task))),
        named("task shaders"),
    )?;
    let mut dxil = desc(SPIRV_MESH, None);
    dxil.base.mesh.code = ShaderCode::Dxil(&[1, 2, 3, 4]);
    expect(
        "a module that is not SPIR-V",
        host.check_mesh_pipeline(&dxil),
        named("mesh shader module"),
    )?;
    let too_many = patched(
        &OUTPUT_VERTICES,
        3,
        fresh.max_output_vertices.saturating_add(1),
    )?;
    expect(
        "OutputVertices above the limit",
        host.check_mesh_pipeline(&desc(&too_many, None)),
        named("mesh output counts"),
    )?;
    let too_wide = patched(
        &LOCAL_SIZE,
        3,
        fresh.max_work_group_size[0].saturating_add(1),
    )?;
    expect(
        "LocalSize above the group width",
        host.check_mesh_pipeline(&desc(&too_wide, None)),
        named("mesh workgroup size"),
    )?;
    expect(
        "a pinned subgroup size of 3",
        host.check_mesh_pipeline(&desc(SPIRV_MESH, None).with_subgroup_size(3)),
        named("mesh subgroup size"),
    )?;

    // The device's largest subgroup, with a group that is one subgroup wide: the
    // check accepts it exactly where the device can pin the mesh stage and run
    // full subgroups (a second reading of the Vulkan properties).
    let features = &context.features;
    let width = features.max_subgroup_size;
    // RFC 0024's shared predicate: explicit mesh size control, or exact
    // default-width fallback keeping REQUIRE_FULL_SUBGROUPS. The minimal
    // SPIR-V_MESH module declares no subgroup operations.
    let can_pin = features
        .subgroup_size_plan(
            width,
            vk::ShaderStageFlags::MESH_EXT,
            SubgroupOps::default(),
            true,
            Some([width, 1, 1]),
        )
        .is_ok()
        && width <= fresh.max_work_group_size[0]
        && width <= fresh.max_work_group_invocations;
    let pinned = patched(&LOCAL_SIZE, 3, width)?;
    expect(
        "the device's largest subgroup size",
        host.check_mesh_pipeline(&desc(&pinned, None).with_subgroup_size(width)),
        if can_pin {
            if usable {
                None
            } else {
                named("")
            }
        } else {
            named("mesh subgroup size")
        },
    )?;

    // Attachment-less mesh pipelines are permitted on hosts meeting the mesh
    // floor, while a host below the floor refuses by row 1.
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let sig = HostGpu::create_root_signature(host, &RootSignatureDesc::new(&params))?;
    let words = module(64);
    let fragment = spirv::passthrough_colour(&[(0, 1)]);
    let attachmentless = MeshPipelineDescEx::new(pipeline_desc(sig, &words, &fragment, &[], None));
    let created = HostGpu::create_mesh_pipeline_ex(host, &attachmentless);
    match (&created, usable) {
        (Ok(pipeline), true) => {
            HostGpu::destroy_graphics_pipeline(host, *pipeline);
        }
        (Err(GpuError::Unsupported("mesh shaders")), false) => {}
        _ => {
            HostGpu::destroy_root_signature(host, sig);
            anyhow::bail!("create_mesh_pipeline_ex without an attachment: {created:?}");
        }
    }
    HostGpu::destroy_root_signature(host, sig);
    Ok(format!(
        "mesh {} floor {} | check_mesh_pipeline refusals by name (task, module, counts, size, pin {}) | flag {}",
        fresh.summary(),
        if usable { "met" } else { "not met" },
        if can_pin { "accepted" } else { "refused" },
        host.features().mesh_shaders,
    ))
}

// ── H3: the draws ────────────────────────────────────────────────────────────

const WIDTH: u32 = 32;
const HEIGHT: u32 = 16;
/// The target's clear colour, which every pixel outside a triangle keeps.
const CLEAR: [u8; 4] = [10, 20, 30, 40];
/// One group draws four triangles, 8 pixels wide, in a row 4 pixels tall.
const TRIANGLES: u32 = 4;
const CELL: [f64; 2] = [8.0, 4.0];

/// The colour of triangle `t`: `(30 + 60t, 240 - 60t, 90 + 100 (t & 1), 255)`,
/// the arithmetic the mesh module does on its invocation's triangle.
fn colour(t: u32) -> [u8; 4] {
    [
        (30 + 60 * t) as u8,
        (240 - 60 * t) as u8,
        (90 + 100 * (t & 1)) as u8,
        255,
    ]
}

/// The pixels a draw of `groups` -- `(group, primitive count)` -- leaves: each
/// triangle `t` of group `g` has the corners `(8t, 4g)`, `(8t + 8, 4g)` and
/// `(8t, 4g + 4)`, and a pixel is inside when its centre is strictly on one
/// side of all three edges (no centre is on an edge: `x + 2y = 6.5` has no
/// integer solution).
fn reference(groups: &[(u32, u32)]) -> Vec<u8> {
    let mut pixels = vec![CLEAR; (WIDTH * HEIGHT) as usize];
    for &(g, primitives) in groups {
        for t in 0..primitives.min(TRIANGLES) {
            let a = [f64::from(t) * CELL[0], f64::from(g) * CELL[1]];
            let b = [a[0] + CELL[0], a[1]];
            let c = [a[0], a[1] + CELL[1]];
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let p = [f64::from(x) + 0.5, f64::from(y) + 0.5];
                    let edge = |u: [f64; 2], v: [f64; 2]| {
                        (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0])
                    };
                    let e = [edge(a, b), edge(b, c), edge(c, a)];
                    if e.iter().all(|&v| v > 0.0) || e.iter().all(|&v| v < 0.0) {
                        pixels[(y * WIDTH + x) as usize] = colour(t);
                    }
                }
            }
        }
    }
    pixels.concat()
}

struct Asm {
    words: Vec<u32>,
    next: u32,
}

impl Asm {
    fn new() -> Self {
        Self {
            words: vec![0x0723_0203, 0x0001_0600, 0, 0, 0],
            next: 1,
        }
    }

    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn op(&mut self, opcode: u32, operands: &[u32]) {
        self.words
            .push(((operands.len() as u32 + 1) << 16) | opcode);
        self.words.extend_from_slice(operands);
    }

    /// `OpX %ty %result operands..`, returning the result.
    fn value(&mut self, opcode: u32, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut all = vec![ty, id];
        all.extend_from_slice(operands);
        self.op(opcode, &all);
        id
    }
}

fn string(name: &str) -> Vec<u32> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.resize(bytes.len() / 4 * 4 + 4, 0);
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

/// The demo's `MeshEXT` module, written by hand from the SPIR-V grammar
/// (`MeshEXT` 5365, `MeshShadingEXT` 5283, `OutputPrimitivesEXT` 5270,
/// `OutputTrianglesEXT` 5298, `PrimitiveTriangleIndicesEXT` 5296,
/// `OpSetMeshOutputsEXT` 5295). `output_vertices` is the declared
/// `OutputVertices`; the arrays hold 64 either way.
///
/// One push constant, `P`. `LocalSize 64 1 1`, declared 64 vertices and 64
/// primitives, `SetMeshOutputsEXT(12, P)`. Invocation `n` (`LocalInvocationId.x`)
/// below 12 writes vertex `n` of triangle `t = n / 3`, corner `k = n % 3`: the
/// position `(x0 + (k == 1) / 2, y0 + (k == 2) / 2)` of `x0 = t / 2 - 1` and
/// `y0 = g / 2 - 1` (`g` is `WorkgroupId.x`) and the colour of [`colour`]`(t)`;
/// invocation `n` below `P` writes primitive `n`, the indices `3n, 3n + 1,
/// 3n + 2`.
pub fn module(output_vertices: u32) -> Vec<u32> {
    let mut a = Asm::new();
    a.op(17, &[1]);
    a.op(17, &[5283]);
    a.op(10, &string("SPV_EXT_mesh_shader"));
    a.op(14, &[0, 1]);
    let (main, push, lid, wgid, verts, indices, colours) =
        (a.id(), a.id(), a.id(), a.id(), a.id(), a.id(), a.id());
    let mut entry = vec![5365, main];
    entry.extend(string("main"));
    entry.extend([push, lid, wgid, verts, indices, colours]);
    a.op(15, &entry);
    a.op(16, &[main, 17, 64, 1, 1]);
    a.op(16, &[main, 26, output_vertices]);
    a.op(16, &[main, 5270, 64]);
    a.op(16, &[main, 5298]);
    let (push_struct, block) = (a.id(), a.id());
    a.op(71, &[push_struct, 2]);
    a.op(72, &[push_struct, 0, 35, 0]);
    a.op(71, &[lid, 11, 27]);
    a.op(71, &[wgid, 11, 26]);
    a.op(71, &[block, 2]);
    a.op(72, &[block, 0, 11, 0]);
    a.op(71, &[indices, 11, 5296]);
    a.op(71, &[colours, 30, 0]);

    let (void, function, uint, float, boolean, uvec3, vec4) =
        (a.id(), a.id(), a.id(), a.id(), a.id(), a.id(), a.id());
    a.op(19, &[void]);
    a.op(33, &[function, void]);
    a.op(21, &[uint, 32, 0]);
    a.op(22, &[float, 32]);
    a.op(20, &[boolean]);
    a.op(23, &[uvec3, uint, 3]);
    a.op(23, &[vec4, float, 4]);
    let constant = |a: &mut Asm, ty: u32, value: u32| {
        let id = a.id();
        a.op(43, &[ty, id, value]);
        id
    };
    let [c0, c1, c2, c3, c12, c64, c30, c60, c240, c90, c100] =
        [0, 1, 2, 3, 12, 64, 30, 60, 240, 90, 100].map(|value| constant(&mut a, uint, value));
    let [half, minus_one, zero, one, scale] =
        [0.5f32, -1.0, 0.0, 1.0, 255.0].map(|value| constant(&mut a, float, value.to_bits()));
    let (block_array, index_array, colour_array) = (a.id(), a.id(), a.id());
    a.op(30, &[block, vec4]);
    a.op(28, &[block_array, block, c64]);
    a.op(28, &[index_array, uvec3, c64]);
    a.op(28, &[colour_array, vec4, c64]);
    a.op(30, &[push_struct, uint]);
    let pointer = |a: &mut Asm, storage: u32, pointee: u32| {
        let id = a.id();
        a.op(32, &[id, storage, pointee]);
        id
    };
    // Storage classes: Input 1, Output 3, PushConstant 9.
    let push_ptr = pointer(&mut a, 9, push_struct);
    let push_uint = pointer(&mut a, 9, uint);
    let input_uvec3 = pointer(&mut a, 1, uvec3);
    let verts_ptr = pointer(&mut a, 3, block_array);
    let indices_ptr = pointer(&mut a, 3, index_array);
    let colours_ptr = pointer(&mut a, 3, colour_array);
    let out_vec4 = pointer(&mut a, 3, vec4);
    let out_uvec3 = pointer(&mut a, 3, uvec3);
    a.op(59, &[push_ptr, push, 9]);
    a.op(59, &[input_uvec3, lid, 1]);
    a.op(59, &[input_uvec3, wgid, 1]);
    a.op(59, &[verts_ptr, verts, 3]);
    a.op(59, &[indices_ptr, indices, 3]);
    a.op(59, &[colours_ptr, colours, 3]);

    a.op(54, &[void, main, 0, function]);
    let label = a.id();
    a.op(248, &[label]);
    let local = a.value(61, uvec3, &[lid]);
    let n = a.value(81, uint, &[local, 0]);
    let workgroup = a.value(61, uvec3, &[wgid]);
    let g = a.value(81, uint, &[workgroup, 0]);
    let p_ptr = a.value(65, push_uint, &[push, c0]);
    let primitives = a.value(61, uint, &[p_ptr]);
    a.op(5295, &[c12, primitives]);

    // if (n < 12) { vertex n }
    let (vertex_block, vertex_end) = (a.id(), a.id());
    let in_vertices = a.value(176, boolean, &[n, c12]);
    a.op(247, &[vertex_end, 0]);
    a.op(250, &[in_vertices, vertex_block, vertex_end]);
    a.op(248, &[vertex_block]);
    let t = a.value(134, uint, &[n, c3]);
    let t3 = a.value(132, uint, &[t, c3]);
    let k = a.value(130, uint, &[n, t3]);
    let t_float = a.value(112, float, &[t]);
    let g_float = a.value(112, float, &[g]);
    let x_scaled = a.value(133, float, &[t_float, half]);
    let x0 = a.value(129, float, &[x_scaled, minus_one]);
    let y_scaled = a.value(133, float, &[g_float, half]);
    let y0 = a.value(129, float, &[y_scaled, minus_one]);
    let k_is_1 = a.value(170, boolean, &[k, c1]);
    let k_is_2 = a.value(170, boolean, &[k, c2]);
    let dx = a.value(169, float, &[k_is_1, half, zero]);
    let dy = a.value(169, float, &[k_is_2, half, zero]);
    let x = a.value(129, float, &[x0, dx]);
    let y = a.value(129, float, &[y0, dy]);
    let position = a.value(80, vec4, &[x, y, zero, one]);
    let position_ptr = a.value(65, out_vec4, &[verts, n, c0]);
    a.op(62, &[position_ptr, position]);
    let t60 = a.value(132, uint, &[t, c60]);
    let odd = a.value(199, uint, &[t, c1]);
    let odd100 = a.value(132, uint, &[odd, c100]);
    let r = a.value(128, uint, &[c30, t60]);
    let gr = a.value(130, uint, &[c240, t60]);
    let b = a.value(128, uint, &[c90, odd100]);
    let channel = |a: &mut Asm, value: u32| {
        let converted = a.value(112, float, &[value]);
        a.value(136, float, &[converted, scale])
    };
    let (rf, gf, bf) = (channel(&mut a, r), channel(&mut a, gr), channel(&mut a, b));
    let colour_value = a.value(80, vec4, &[rf, gf, bf, one]);
    let colour_ptr = a.value(65, out_vec4, &[colours, n]);
    a.op(62, &[colour_ptr, colour_value]);
    a.op(249, &[vertex_end]);
    a.op(248, &[vertex_end]);

    // if (n < P) { primitive n }
    let (primitive_block, primitive_end) = (a.id(), a.id());
    let in_primitives = a.value(176, boolean, &[n, primitives]);
    a.op(247, &[primitive_end, 0]);
    a.op(250, &[in_primitives, primitive_block, primitive_end]);
    a.op(248, &[primitive_block]);
    let i0 = a.value(132, uint, &[n, c3]);
    let i1 = a.value(128, uint, &[i0, c1]);
    let i2 = a.value(128, uint, &[i0, c2]);
    let triple = a.value(80, uvec3, &[i0, i1, i2]);
    let index_ptr = a.value(65, out_uvec3, &[indices, n]);
    a.op(62, &[index_ptr, triple]);
    a.op(249, &[primitive_end]);
    a.op(248, &[primitive_end]);
    a.op(253, &[]);
    a.op(56, &[]);
    a.words[3] = a.next;
    a.words
}

/// The compute pass's source: 64 words, copied verbatim to the records
/// buffer. Words 0 to 3 are padding, records of 12 bytes start at word 4 and
/// sit 16 bytes apart (record `i` is `(i + 1, 1, 1)` and a poison word),
/// and the counts the count buffer forms read are words 32 (2), 33 (5)
/// and 34 (0).
const BYTES: u64 = 256;
const RECORDS_AT: u64 = 16;
const COUNTS_AT: u64 = 128;

fn source_words() -> Vec<u8> {
    let mut words = [0xDEAD_BEEFu32; 64];
    for i in 0..4u32 {
        let at = 4 + 4 * i as usize;
        words[at..at + 4].copy_from_slice(&[i + 1, 1, 1, 0xFFFF_FFFF]);
    }
    words[32] = 2;
    words[33] = 5;
    words[34] = 0;
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn mismatch(what: &str, got: &[u8], want: &[u8]) -> anyhow::Error {
    let at = got.iter().zip(want).position(|(g, w)| g != w).unwrap_or(0) / 4;
    anyhow!(
        "{what}: pixel ({}, {}) is {:?}, expected {:?}",
        at as u32 % WIDTH,
        at as u32 / WIDTH,
        &got[at * 4..at * 4 + 4],
        &want[at * 4..at * 4 + 4]
    )
}

/// One frame: clear a 32x16 target, open the pass with `pipeline` bound, run
/// `inside`, and read the target back. `prior` is a recorded list (a compute
/// list: a graphics list cannot dispatch) submitted ahead of the frame's own
/// in the same submission and destroyed with it.
fn frame(
    host: &dyn HostGpu,
    pipeline: GraphicsPipelineId,
    prior: Option<CommandListId>,
    inside: impl FnOnce(CommandListId) -> Result<()>,
) -> Result<Vec<u8>> {
    use ResourceState::{Common, CopyDest, CopySource, RenderTarget};
    let target = host.create_texture(
        &TextureDesc::texture_2d(
            WIDTH,
            HEIGHT,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        )
        .starting_in(RenderTarget),
    )?;
    let view =
        host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;
    let bytes = u64::from(WIDTH * HEIGHT * 4);
    let readback = host.create_buffer(
        &BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    fill(host, readback, &vec![0xee; bytes as usize])?;
    let list = host.create_command_list(CommandListKind::Graphics)?;
    host.begin_command_list(list)?;
    let clear = [ColorAttachment::clear(
        view,
        CLEAR.map(|c| f32::from(c) / 255.0),
    )];
    host.begin_render_pass(list, &RenderPassDesc::color(&clear))?;
    host.set_viewports(
        list,
        &[Viewport::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32)],
    )?;
    host.set_scissors(list, &[ScissorRect::new(0, 0, WIDTH, HEIGHT)])?;
    host.bind_graphics_pipeline(list, pipeline)?;
    inside(list)?;
    host.end_render_pass(list)?;
    host.barriers(
        list,
        &[
            Barrier::texture(
                target,
                SubresourceRange::single(TextureAspect::Color),
                RenderTarget,
                CopySource,
            ),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    host.copy_texture_to_buffer(
        list,
        &rows(
            readback,
            0,
            WIDTH * 4,
            at(target, TextureAspect::Color, 0, 0, 0, 0),
            Extent3::texture_2d(WIDTH, HEIGHT),
        ),
    )?;
    host.end_command_list(list)?;
    let fence = host.create_fence(0)?;
    let lists: Vec<CommandListId> = prior.into_iter().chain([list]).collect();
    host.submit(&SubmitDesc::new(&lists).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    let pixels = read(host, readback, bytes)?;
    host.destroy_fence(fence);
    for list in lists {
        host.destroy_command_list(list);
    }
    host.destroy_buffer(readback);
    host.destroy_texture_view(view);
    host.destroy_texture(target);
    Ok(pixels)
}

fn pipeline_desc<'a>(
    root_signature: RootSignatureId,
    mesh: &'a [u32],
    fragment: &'a [u32],
    targets: &'a [RenderTargetState],
    task: Option<ShaderDesc<'a>>,
) -> MeshPipelineDesc<'a> {
    MeshPipelineDesc {
        root_signature,
        task,
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(mesh), "main"),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(fragment),
            SPIRV_ENTRY_POINT,
        ),
        render_targets: targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    }
}

pub fn draws(host: &VkHost) -> Result<String> {
    let usable = host.mesh_limits().meets_floor();
    let limits = host.mesh_limits();
    let context = host.context();
    let features = &context.features;
    let host: &dyn HostGpu = host;
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let signature = host.create_root_signature(&RootSignatureDesc::new(&params))?;
    let members: [spirv::Member; 1] = [(0, 1)];
    let fragment = spirv::passthrough_colour(&members);
    let words = module(64);
    // `GANTRY_SPV_DIR` dumps the demo's modules for a local `spirv-val`.
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [
            ("resources_mesh", &words),
            ("resources_mesh_fragment", &fragment),
        ] {
            let bytes: Vec<u8> = module.iter().flat_map(|word| word.to_le_bytes()).collect();
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                bytes,
            )?;
        }
    }
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let described = |mesh, task| pipeline_desc(signature, mesh, &fragment, &targets, task);
    if !usable {
        // Below the floor: every mesh entry point is `Unsupported`.
        let created = host.create_mesh_pipeline(&described(&words, None));
        ensure!(
            matches!(created, Err(GpuError::Unsupported("mesh shaders"))),
            "create_mesh_pipeline below the floor: {created:?}"
        );
        let list = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(list)?;
        expect(
            "draw_mesh_tasks below the floor",
            host.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1)),
            Some(GpuError::Unsupported("mesh shaders")),
        )?;
        expect(
            "draw_mesh_tasks_indirect below the floor",
            host.draw_mesh_tasks_indirect(list, IndirectArgs::mesh_draws(0x1000, 1)),
            Some(GpuError::Unsupported("mesh shaders")),
        )?;
        host.end_command_list(list)?;
        host.destroy_command_list(list);
        host.destroy_root_signature(signature);
        return Ok(
            "mesh draws: floor not met, every entry point Unsupported(\"mesh shaders\")".into(),
        );
    }

    // The pipeline, through both entry points; a task stage and an
    // `OutputVertices` above the device's limit are refused by name before
    // anything is built.
    let pipeline = host.create_mesh_pipeline(&described(&words, None))?;
    let through_ex =
        host.create_mesh_pipeline_ex(&MeshPipelineDescEx::new(described(&words, None)))?;
    host.destroy_graphics_pipeline(through_ex);
    let task = ShaderDesc::new(
        ShaderStage::Task,
        ShaderCode::Spirv(SPIRV_COMPUTE),
        SPIRV_ENTRY_POINT,
    );
    let refused = host.create_mesh_pipeline(&described(&words, Some(task)));
    ensure!(
        matches!(refused, Err(GpuError::Unsupported("task shaders"))),
        "a task stage: {refused:?}"
    );
    let over = module(limits.max_output_vertices.saturating_add(1));
    let refused = host.create_mesh_pipeline(&described(&over, None));
    ensure!(
        matches!(refused, Err(GpuError::Unsupported("mesh output counts"))),
        "OutputVertices above the limit: {refused:?}"
    );

    // Direct draws. P = 4: four triangles in row 0; three groups with P = 2:
    // two triangles in each of rows 0 to 2.
    let direct = |groups: u32, primitives: u32| -> Result<()> {
        let got = frame(host, pipeline, None, |list| {
            host.set_root_constants(list, RootConstants::new(0, &[primitives]))?;
            host.draw_mesh_tasks(list, DispatchArgs::new(groups, 1, 1))?;
            Ok(())
        })?;
        let want = reference(&(0..groups).map(|g| (g, primitives)).collect::<Vec<_>>());
        ensure!(
            got == want,
            "{}",
            mismatch(
                &format!("direct draw of {groups} group(s), {primitives} primitives"),
                &got,
                &want
            )
        );
        Ok(())
    };
    direct(1, 4)?;
    direct(3, 2)?;
    direct(2, 0)?;

    // The refusals around a draw, recorded in a pass with the pipeline bound
    // and a draw after them that proves none of them was recorded.
    let got = frame(host, pipeline, None, |list| {
        host.set_root_constants(list, RootConstants::new(0, &[4]))?;
        expect(
            "a group count of u32::MAX",
            host.draw_mesh_tasks(list, DispatchArgs::new(u32::MAX, 1, 1)),
            Some(GpuError::Unsupported("mesh group count")),
        )?;
        expect(
            "a zero group count",
            host.draw_mesh_tasks(list, DispatchArgs::new(1, 0, 1)),
            Some(GpuError::InvalidArgument("zero mesh dispatch")),
        )?;
        expect(
            "a vertex draw on the mesh pipeline",
            host.draw(list, DrawArgs::new(3)),
            Some(GpuError::InvalidArgument("vertex draw on a mesh pipeline")),
        )?;
        host.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))?;
        Ok(())
    })?;
    let want = reference(&[(0, 4)]);
    ensure!(
        got == want,
        "{}",
        mismatch("a draw after the refusals", &got, &want)
    );

    // Indirect draws from a buffer a compute pass fills in the same list, a
    // global barrier ordering its writes before the draws.
    ensure!(
        host.features().indirect_draws,
        "indirect_draws is false where mesh_shaders is true"
    );
    let compute_params = [
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let compute_signature = host.create_root_signature(&RootSignatureDesc::new(&compute_params))?;
    let compute_words = spirv::root_views();
    let compute = host.create_compute_pipeline(&ComputePipelineDesc::new(
        compute_signature,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&compute_words),
            "main",
        ),
    ))?;
    let source = host.create_buffer(
        &BufferDesc::new(
            BYTES,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    fill(host, source, &source_words())?;
    let records = host.create_buffer(&BufferDesc::new(
        BYTES,
        BufferUsage {
            indirect: true,
            unordered_access: true,
            ..BufferUsage::NONE
        },
    ))?;
    let (source_address, records_address) =
        (host.buffer_address(source)?, host.buffer_address(records)?);
    let args_at = records_address + RECORDS_AT;
    let counts_at = records_address + COUNTS_AT;
    let generate = || -> Result<CommandListId> {
        let list = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(list)?;
        host.barriers(
            list,
            &[
                Barrier::buffer(source, ResourceState::Common, ResourceState::ShaderResource),
                Barrier::buffer(
                    records,
                    ResourceState::Common,
                    ResourceState::UnorderedAccess,
                ),
            ],
        )?;
        host.bind_compute_pipeline(list, compute)?;
        let bias = 0u32.wrapping_sub(BYTES as u32);
        host.set_root_constants(list, RootConstants::new(0, &[1, bias]))?;
        host.set_root_descriptor(
            list,
            RootDescriptor {
                parameter: 1,
                address: source_address,
                size: BYTES,
            },
        )?;
        host.set_root_descriptor(
            list,
            RootDescriptor {
                parameter: 2,
                address: records_address,
                size: BYTES,
            },
        )?;
        host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        host.global_barriers(
            list,
            &[GlobalBarrier::new(
                SyncStages::COMPUTE_SHADING,
                MemoryAccess::SHADER_WRITE,
                SyncStages::INDIRECT,
                MemoryAccess::INDIRECT_READ,
            )],
        )?;
        host.end_command_list(list)?;
        Ok(list)
    };
    let indirect = |name: &str,
                    args: IndirectArgs,
                    drawn: &[(u32, u32)],
                    refusals: &dyn Fn(CommandListId) -> Result<()>|
     -> Result<()> {
        let got = frame(host, pipeline, Some(generate()?), |list| {
            host.set_root_constants(list, RootConstants::new(0, &[4]))?;
            refusals(list)?;
            host.draw_mesh_tasks_indirect(list, args)?;
            Ok(())
        })?;
        let want = reference(drawn);
        ensure!(got == want, "{}", mismatch(name, &got, &want));
        Ok(())
    };
    // Record `i` is `(i + 1, 1, 1)`: groups `0..=i`, so the first `n` records
    // together draw rows `0..n`.
    let rows_of = |n: u32| (0..n).map(|g| (g, TRIANGLES)).collect::<Vec<_>>();
    let no_checks = |_: CommandListId| Ok(());
    let max_count = u64::from(unsafe {
        context
            .instance
            .get_physical_device_properties(context.pd)
            .limits
            .max_draw_indirect_count
    });
    let mut forms = vec!["plain"];
    // One record needs no feature.
    indirect(
        "one indirect record",
        IndirectArgs::mesh_draws(args_at, 1),
        &rows_of(1),
        &no_checks,
    )?;
    let refusals = |list: CommandListId| -> Result<()> {
        expect(
            "a stride of 8",
            host.draw_mesh_tasks_indirect(
                list,
                IndirectArgs::mesh_draws(args_at, 1).with_stride(8),
            ),
            Some(GpuError::InvalidArgument(
                "indirect draw stride smaller than record",
            )),
        )?;
        expect(
            "a misaligned address",
            host.draw_mesh_tasks_indirect(list, IndirectArgs::mesh_draws(args_at + 2, 1)),
            Some(GpuError::InvalidArgument("indirect draw address alignment")),
        )?;
        if features.draw_indirect_count && max_count < u64::from(u32::MAX) {
            expect(
                "a count above maxDrawIndirectCount",
                host.draw_mesh_tasks_indirect(
                    list,
                    IndirectArgs::mesh_draws(args_at, max_count as u32 + 1).counted_by(counts_at),
                ),
                Some(GpuError::Unsupported("indirect draw count")),
            )?;
        }
        Ok(())
    };
    if features.draw_indirect_count {
        forms.push("count");
        // 2 of a maximum of 4: records 0 and 1 draw, records 2 and 3 do not.
        indirect(
            "a count buffer holding 2 of a maximum of 4",
            IndirectArgs::mesh_draws(args_at, 4)
                .with_stride(16)
                .counted_by(counts_at),
            &rows_of(2),
            &refusals,
        )?;
        // 5 of a maximum of 4: the maximum wins.
        indirect(
            "a count buffer holding 5 of a maximum of 4",
            IndirectArgs::mesh_draws(args_at, 4)
                .with_stride(16)
                .counted_by(counts_at + 4),
            &rows_of(4),
            &no_checks,
        )?;
        // 0: nothing.
        indirect(
            "a count buffer holding 0",
            IndirectArgs::mesh_draws(args_at, 4)
                .with_stride(16)
                .counted_by(counts_at + 8),
            &[],
            &no_checks,
        )?;
    } else {
        // The count form is refused by its name.
        let got = frame(host, pipeline, Some(generate()?), |list| {
            expect(
                "a count buffer without drawIndirectCount",
                host.draw_mesh_tasks_indirect(
                    list,
                    IndirectArgs::mesh_draws(args_at, 1).counted_by(counts_at),
                ),
                Some(GpuError::Unsupported("draw indirect count")),
            )
        });
        got?;
    }
    if features.multi_draw_indirect {
        forms.push("multi");
        indirect(
            "three plain records 16 bytes apart",
            IndirectArgs::mesh_draws(args_at, 3).with_stride(16),
            &rows_of(3),
            &no_checks,
        )?;
    }
    host.destroy_buffer(records);
    host.destroy_buffer(source);
    host.destroy_compute_pipeline(compute);
    host.destroy_root_signature(compute_signature);
    host.destroy_graphics_pipeline(pipeline);
    host.destroy_root_signature(signature);
    Ok(format!(
        "mesh draws: 4 triangles x P in {{4, 2, 0}} direct and indirect ({}) exact against the CPU reference, refusals by name",
        forms.join(", ")
    ))
}

// ── the stencil test on a mesh pipeline ──────────────────────────────────────

/// One frame of [`stencil`]: [`frame`] with a depth/stencil attachment of
/// `depth_format` cleared to stencil 0 and the pass's pipelines bound by
/// `inside`.
fn stencil_frame(
    host: &dyn HostGpu,
    depth_format: Format,
    inside: impl FnOnce(CommandListId) -> Result<()>,
) -> Result<Vec<u8>> {
    use ResourceState::{Common, CopyDest, CopySource, DepthStencilWrite, RenderTarget};
    let target = host.create_texture(
        &TextureDesc::texture_2d(
            WIDTH,
            HEIGHT,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        )
        .starting_in(RenderTarget),
    )?;
    let view =
        host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;
    let depth = host.create_texture(
        &TextureDesc::texture_2d(
            WIDTH,
            HEIGHT,
            depth_format,
            TextureUsage {
                depth_stencil: true,
                ..TextureUsage::NONE
            },
        )
        .starting_in(DepthStencilWrite),
    )?;
    let depth_view = host.create_texture_view(&TextureViewDesc::level_zero(depth, depth_format))?;
    let bytes = u64::from(WIDTH * HEIGHT * 4);
    let readback = host.create_buffer(
        &BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    fill(host, readback, &vec![0xee; bytes as usize])?;
    let list = host.create_command_list(CommandListKind::Graphics)?;
    host.begin_command_list(list)?;
    let clear = [ColorAttachment::clear(
        view,
        CLEAR.map(|c| f32::from(c) / 255.0),
    )];
    let attachment = DepthAttachment {
        view: depth_view,
        depth_load: LoadOp::Clear,
        depth_store: StoreOp::Discard,
        stencil_load: LoadOp::Clear,
        stencil_store: StoreOp::Discard,
        clear_depth: 1.0,
        clear_stencil: 0,
        read_only: false,
        stencil_read_only: None,
    };
    host.begin_render_pass(list, &RenderPassDesc::color(&clear).with_depth(attachment))?;
    host.set_viewports(
        list,
        &[Viewport::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32)],
    )?;
    host.set_scissors(list, &[ScissorRect::new(0, 0, WIDTH, HEIGHT)])?;
    inside(list)?;
    host.end_render_pass(list)?;
    host.barriers(
        list,
        &[
            Barrier::texture(
                target,
                SubresourceRange::single(TextureAspect::Color),
                RenderTarget,
                CopySource,
            ),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    host.copy_texture_to_buffer(
        list,
        &rows(
            readback,
            0,
            WIDTH * 4,
            at(target, TextureAspect::Color, 0, 0, 0, 0),
            Extent3::texture_2d(WIDTH, HEIGHT),
        ),
    )?;
    host.end_command_list(list)?;
    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    let pixels = read(host, readback, bytes)?;
    host.destroy_fence(fence);
    host.destroy_command_list(list);
    host.destroy_buffer(readback);
    host.destroy_texture_view(depth_view);
    host.destroy_texture(depth);
    host.destroy_texture_view(view);
    host.destroy_texture(target);
    Ok(pixels)
}

/// The pixels of [`reference()`]`(drawn)` with the pixels of
/// [`reference()`]`(removed)` put back to the clear colour: the triangles `drawn`
/// paints and `removed` does not.
fn without(drawn: &[(u32, u32)], removed: &[(u32, u32)]) -> Vec<u8> {
    let (all, gone) = (reference(drawn), reference(removed));
    all.chunks(4)
        .zip(gone.chunks(4))
        .flat_map(|(pixel, hole)| if hole == CLEAR { pixel } else { &CLEAR }.iter().copied())
        .collect()
}

/// RFC 0014's mesh pipeline with a stencil test (`DepthState::stencil` on a
/// `MeshPipelineDesc`), drawn on the device and compared with the
/// edge-function reference. One mesh module and two pipelines over a 32x16
/// colour target and a depth/stencil attachment cleared to stencil 0: the
/// marking pipeline always passes, replaces the stencil with the reference
/// and writes no colour; the testing pipeline colours where the stencil equals
/// the reference. Three frames, the reference changed between draws without a
/// new pipeline:
///
/// - mark row 0 (four triangles) with 1, row 0 again (two triangles) and
///   row 1 (two triangles) with 2, then test with 1: only the two triangles of
///   row 0 still holding 1 are coloured, and every other pixel keeps the clear
///   colour;
/// - the same marks, then test with 1 and with 2: row 0's four triangles and
///   row 1's two, and nothing of row 2;
/// - the same marks, then test with 3: nothing is coloured.
///
/// A named `SKIPPED:` line stands in on a device below the mesh floor or
/// without a depth/stencil format.
pub fn stencil(host: &VkHost) -> Result<String> {
    if !host.mesh_limits().meets_floor() {
        return Ok("mesh stencil: SKIPPED: the device is below the mesh floor".to_string());
    }
    let host: &dyn HostGpu = host;
    let Some(depth_format) = super::stencil::stencil_format(host) else {
        return Ok("mesh stencil: SKIPPED: the device has no depth/stencil format".to_string());
    };
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let signature = host.create_root_signature(&RootSignatureDesc::new(&params))?;
    let members: [spirv::Member; 1] = [(0, 1)];
    let fragment = spirv::passthrough_colour(&members);
    let words = module(64);
    let marks = RenderTargetState::new(Format::R8G8B8A8Unorm).with_write_mask(ColorWriteMask::NONE);
    let colours = RenderTargetState::new(Format::R8G8B8A8Unorm);
    let mark_targets = [marks];
    let test_targets = [colours];
    let state = |compare: CompareOp, pass: StencilOp| {
        DepthState::disabled().with_stencil(StencilState::new(
            StencilFaceState::keep()
                .with_compare(compare)
                .with_pass(pass),
        ))
    };
    let mut mark_desc = pipeline_desc(signature, &words, &fragment, &mark_targets, None);
    mark_desc.depth_format = Some(depth_format);
    mark_desc.depth = state(CompareOp::Always, StencilOp::Replace);
    let mut test_desc = pipeline_desc(signature, &words, &fragment, &test_targets, None);
    test_desc.depth_format = Some(depth_format);
    test_desc.depth = state(CompareOp::Equal, StencilOp::Keep);
    let mark = host.create_mesh_pipeline(&mark_desc)?;
    let test = host.create_mesh_pipeline(&test_desc)?;

    // A stencil state without a stencil plane is refused by name on a mesh
    // pipeline too, before anything is built.
    for depth_format in [None, Some(Format::D32Float)] {
        let refused = host.create_mesh_pipeline(&MeshPipelineDesc {
            depth_format,
            depth: state(CompareOp::Equal, StencilOp::Keep),
            ..pipeline_desc(signature, &words, &fragment, &test_targets, None)
        });
        ensure!(
            matches!(
                refused,
                Err(GpuError::InvalidArgument(
                    "stencil state without a stencil format"
                ))
            ),
            "a mesh stencil state on {depth_format:?}: {refused:?}"
        );
    }

    let draw = |list: CommandListId, pipeline, reference: u32, groups: u32, primitives: u32| {
        host.bind_graphics_pipeline(list, pipeline)?;
        host.set_stencil_reference(list, reference)?;
        host.set_root_constants(list, RootConstants::new(0, &[primitives]))?;
        host.draw_mesh_tasks(list, DispatchArgs::new(groups, 1, 1))?;
        anyhow::Ok(())
    };
    let marked = |list: CommandListId| -> Result<()> {
        draw(list, mark, 1, 1, 4)?;
        // Group 0 again with two triangles and group 1 with two, replacing
        // with 2 where it draws: row 0 keeps 1 on its last two triangles.
        draw(list, mark, 2, 2, 2)
    };
    let cases: [(&str, Vec<u8>, &[u32]); 3] = [
        ("test 1", without(&[(0, 4)], &[(0, 2)]), &[1]),
        ("test 1 and 2", reference(&[(0, 4), (1, 2)]), &[1, 2]),
        ("test 3", reference(&[]), &[3]),
    ];
    for (name, want, references) in &cases {
        let got = stencil_frame(host, depth_format, |list| {
            marked(list)?;
            for &reference in *references {
                draw(list, test, reference, 3, 4)?;
            }
            Ok(())
        })?;
        ensure!(
            got == *want,
            "{}",
            mismatch(&format!("mesh stencil {name}"), &got, want)
        );
    }

    host.destroy_graphics_pipeline(test);
    host.destroy_graphics_pipeline(mark);
    host.destroy_root_signature(signature);
    Ok(format!(
        "mesh stencil: 3 frames exact on {depth_format:?} (row 0 marked 1 then 2 on two triangles, row 1 marked 2: test 1 colours 2 triangles, tests 1 and 2 colour 6, test 3 colours none; the reference changes between draws of one pipeline)"
    ))
}

// ── depth bounds and conservative rasterization on a mesh pipeline ───────────

/// One frame of `depth_bounds`: [`frame`] with a `D32Float` attachment
/// cleared to `clear_depth` and the pass's work done by `inside`.
fn depth_frame(
    host: &dyn HostGpu,
    clear_depth: f32,
    inside: impl FnOnce(CommandListId) -> Result<()>,
) -> Result<Vec<u8>> {
    use ResourceState::{Common, CopyDest, CopySource, DepthStencilWrite, RenderTarget};
    let target = host.create_texture(
        &TextureDesc::texture_2d(
            WIDTH,
            HEIGHT,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        )
        .starting_in(RenderTarget),
    )?;
    let view =
        host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;
    let depth = host.create_texture(
        &TextureDesc::texture_2d(
            WIDTH,
            HEIGHT,
            Format::D32Float,
            TextureUsage {
                depth_stencil: true,
                ..TextureUsage::NONE
            },
        )
        .starting_in(DepthStencilWrite),
    )?;
    let depth_view =
        host.create_texture_view(&TextureViewDesc::level_zero(depth, Format::D32Float))?;
    let bytes = u64::from(WIDTH * HEIGHT * 4);
    let readback = host.create_buffer(
        &BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    fill(host, readback, &vec![0xee; bytes as usize])?;
    let list = host.create_command_list(CommandListKind::Graphics)?;
    host.begin_command_list(list)?;
    let clear = [ColorAttachment::clear(
        view,
        CLEAR.map(|c| f32::from(c) / 255.0),
    )];
    let attachment = DepthAttachment {
        view: depth_view,
        depth_load: LoadOp::Clear,
        depth_store: StoreOp::Store,
        stencil_load: LoadOp::Clear,
        stencil_store: StoreOp::Discard,
        clear_depth,
        clear_stencil: 0,
        read_only: false,
        stencil_read_only: None,
    };
    host.begin_render_pass(list, &RenderPassDesc::color(&clear).with_depth(attachment))?;
    host.set_viewports(
        list,
        &[Viewport::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32)],
    )?;
    host.set_scissors(list, &[ScissorRect::new(0, 0, WIDTH, HEIGHT)])?;
    inside(list)?;
    host.end_render_pass(list)?;
    host.barriers(
        list,
        &[
            Barrier::texture(
                target,
                SubresourceRange::single(TextureAspect::Color),
                RenderTarget,
                CopySource,
            ),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    host.copy_texture_to_buffer(
        list,
        &rows(
            readback,
            0,
            WIDTH * 4,
            at(target, TextureAspect::Color, 0, 0, 0, 0),
            Extent3::texture_2d(WIDTH, HEIGHT),
        ),
    )?;
    host.end_command_list(list)?;
    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    let pixels = read(host, readback, bytes)?;
    host.destroy_fence(fence);
    host.destroy_command_list(list);
    host.destroy_buffer(readback);
    host.destroy_texture_view(depth_view);
    host.destroy_texture(depth);
    host.destroy_texture_view(view);
    host.destroy_texture(target);
    Ok(pixels)
}

/// RFC 0014's mesh pipeline with a depth bounds test
/// (`DepthState::depth_bounds_test` on a `MeshPipelineDesc`) and
/// `set_depth_bounds`, drawn over a depth attachment cleared to a known
/// 0.5 and compared with the edge-function reference: a range excluding
/// 0.5 draws nothing, the endpoint range `[0.5, 0.5]` draws four
/// triangles, and the default range (never set) draws two. A bounds test
/// with no depth attachment is refused by name first. A named `SKIPPED:`
/// fragment stands in below the mesh floor or without the feature.
fn mesh_depth_bounds(host: &VkHost) -> Result<String> {
    if !host.mesh_limits().meets_floor() {
        return Ok("SKIPPED: the device is below the mesh floor".to_string());
    }
    let host_dyn: &dyn HostGpu = host;
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let signature = host_dyn.create_root_signature(&RootSignatureDesc::new(&params))?;
    let members: [spirv::Member; 1] = [(0, 1)];
    let fragment = spirv::passthrough_colour(&members);
    let words = module(64);
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let bounded = DepthState {
        test: true,
        write: false,
        compare: CompareOp::Always,
        stencil: None,
        depth_bounds_test: true,
    };
    let mut desc = pipeline_desc(signature, &words, &fragment, &targets, None);
    desc.depth_format = Some(Format::D32Float);
    desc.depth = bounded;

    // No depth attachment, no bounds test, by the shared row.
    let refused = host_dyn.create_mesh_pipeline(&MeshPipelineDesc {
        depth_format: None,
        ..desc
    });
    ensure!(
        matches!(
            refused,
            Err(GpuError::InvalidArgument(
                "depth bounds without a depth format"
            ))
        ),
        "a mesh bounds pipeline with no depth attachment: {refused:?}"
    );
    if !host_dyn.features().depth_bounds {
        host_dyn.destroy_root_signature(signature);
        return Ok(
            "SKIPPED: the device has no depthBounds feature (the bounds pipeline above is \
             refused by name)"
                .to_string(),
        );
    }
    let pipeline = host_dyn.create_mesh_pipeline(&desc)?;

    let cases: [(&str, Option<(f32, f32)>, u32, Vec<u8>); 3] = [
        ("outside", Some((0.75, 1.0)), 4, reference(&[])),
        ("endpoint", Some((0.5, 0.5)), 4, reference(&[(0, 4)])),
        ("default", None, 2, reference(&[(0, 2)])),
    ];
    for (name, range, primitives, want) in &cases {
        let got = depth_frame(host_dyn, 0.5, |list| {
            host_dyn.bind_graphics_pipeline(list, pipeline)?;
            if let Some((min_depth, max_depth)) = range {
                host_dyn.set_depth_bounds(list, *min_depth, *max_depth)?;
            }
            host_dyn.set_root_constants(list, RootConstants::new(0, &[*primitives]))?;
            host_dyn.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))?;
            Ok(())
        })?;
        ensure!(
            got == *want,
            "{}",
            mismatch(&format!("mesh depth bounds {name}"), &got, want)
        );
    }

    host_dyn.destroy_graphics_pipeline(pipeline);
    host_dyn.destroy_root_signature(signature);
    Ok(
        "3 frames exact on D32Float cleared to 0.5 (range [0.75, 1] draws nothing, \
         [0.5, 0.5] draws 4 triangles endpoints included, the unset default draws 2; \
         a bounds test with no depth attachment is refused by name)"
            .to_string(),
    )
}

/// RFC 0014's mesh pipeline with conservative rasterization in overestimate
/// mode, drawn off and on over one triangle and checked against the same
/// documented bound as the graphics draw (`hoststate`): off is the exact
/// centre rule, on draws every touching pixel and none past the bound. A
/// named `SKIPPED:` fragment stands in below the mesh floor or without
/// the extension, where a conservative mesh pipeline is refused by name.
fn mesh_conservative(host: &VkHost) -> Result<String> {
    if !host.mesh_limits().meets_floor() {
        return Ok("SKIPPED: the device is below the mesh floor".to_string());
    }
    let size = host
        .context()
        .features
        .conservative_raster_limits
        .primitive_overestimation_size;
    let host_dyn: &dyn HostGpu = host;
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let signature = host_dyn.create_root_signature(&RootSignatureDesc::new(&params))?;
    let members: [spirv::Member; 1] = [(0, 1)];
    let fragment = spirv::passthrough_colour(&members);
    let words = module(64);
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let make = |mode: ConservativeRaster| {
        let mut desc = pipeline_desc(signature, &words, &fragment, &targets, None);
        desc.raster = RasterState::default().with_conservative_raster(mode);
        host_dyn.create_mesh_pipeline(&desc)
    };
    if !host_dyn.features().conservative_rasterization {
        let refused = make(ConservativeRaster::Overestimate);
        ensure!(
            matches!(
                refused,
                Err(GpuError::Unsupported("conservative rasterization"))
            ),
            "a conservative mesh pipeline without the extension: {refused:?}"
        );
        host_dyn.destroy_root_signature(signature);
        return Ok(
            "SKIPPED: the device has no VK_EXT_conservative_rasterization (a conservative \
             mesh pipeline is refused by name)"
                .to_string(),
        );
    }
    let off = make(ConservativeRaster::Off)?;
    let on = make(ConservativeRaster::Overestimate)?;

    // Triangle 0 of group 0, in pixel coordinates.
    let tri: super::hoststate::Triangle = [[0.0, 0.0], [8.0, 0.0], [0.0, 4.0]];
    let draw_one = |pipeline| -> Result<Vec<u8>> {
        frame(host_dyn, pipeline, None, |list| {
            host_dyn.set_root_constants(list, RootConstants::new(0, &[1]))?;
            host_dyn.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))?;
            Ok(())
        })
    };
    let want_off = reference(&[(0, 1)]);
    let got_off = draw_one(off)?;
    ensure!(
        got_off == want_off,
        "{}",
        mismatch("mesh conservative off", &got_off, &want_off)
    );
    let off_count = want_off
        .chunks_exact(4)
        .map(|pixel| <[u8; 4]>::try_from(pixel).unwrap())
        .filter(|pixel| *pixel != CLEAR)
        .count();
    let touched_count = (0..HEIGHT)
        .map(|y| {
            (0..WIDTH)
                .filter(|&x| super::hoststate::square_intersects(&tri, x, y))
                .count()
        })
        .sum::<usize>();
    ensure!(
        touched_count > off_count,
        "the mesh model draws {off_count} pixels off and touches {touched_count}: it does not separate them"
    );

    let got_on = draw_one(on)?;
    let (drawn, touched, farthest) = super::hoststate::check_overestimate(
        "mesh conservative on",
        &got_on,
        &tri,
        WIDTH,
        HEIGHT,
        colour(0),
        CLEAR,
        size,
    )?;
    ensure!(
        drawn > off_count && touched == touched_count,
        "mesh conservative on drew {drawn} pixels touching {touched}, off drew {off_count} and the model touches {touched_count}"
    );

    host_dyn.destroy_graphics_pipeline(on);
    host_dyn.destroy_graphics_pipeline(off);
    host_dyn.destroy_root_signature(signature);
    Ok(format!(
        "one triangle exact off ({off_count} pixels) and on ({drawn} pixels: every one of \
         the {touched} pixels whose square it touches, none past centre distance \
         {farthest:.3}; bound is the device base size {size} plus a pixel half diagonal \
         and half a pixel)"
    ))
}

/// Both mesh variants, as one fragment of the `resources --vkhost` line.
pub fn host_state(host: &VkHost) -> Result<String> {
    Ok(format!(
        "mesh depth bounds: {} | mesh conservative raster: {}",
        mesh_depth_bounds(host)?,
        mesh_conservative(host)?
    ))
}
