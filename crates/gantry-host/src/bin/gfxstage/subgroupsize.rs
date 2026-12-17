//! Graphics and mesh fragment subgroup-size pinning GPU readback proof (#439).
//!
//! Renders a fullscreen triangle into a 4x4 `R32G32Uint` target where the
//! vertex/fragment shaders read `BuiltIn SubgroupSize` (`Capability
//! GroupNonUniform`), copies the target to a readback buffer, and asserts that
//! every pixel reads back `(expected_vertex_width, expected_fragment_width)` for
//! every device-supported pinning width (and `Unsupported("subgroup size")` for
//! unsupported stages/widths).

use anyhow::{ensure, Result};
use ash::vk;
use gantry_host::context::SubgroupOps;
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DispatchArgs, DrawArgs, Extent3,
    Offset3, RenderPassDesc, ScissorRect, SubmitDesc, TextureSubresource, Viewport,
};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc, MeshPipelineDescEx,
    PrimitiveTopology, RasterState, RenderTargetState, RootSignatureDesc, ShaderCode, ShaderDesc,
    ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{GpuError, HostGpu};

const DEADLINE_NS: u64 = 10_000_000_000;
const TARGET_DIM: u32 = 4;
const ROW_PITCH: u32 = 256;
const READBACK_BYTES: u64 = (ROW_PITCH * TARGET_DIM) as u64;

struct Words {
    words: Vec<u32>,
    next: u32,
}

impl Words {
    fn new(version: u32) -> Self {
        Self {
            words: vec![0x0723_0203, version, 0, 0, 0],
            next: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }

    fn op(&mut self, opcode: u32, operands: &[u32]) {
        self.words
            .push(((operands.len() as u32 + 1) << 16) | opcode);
        self.words.extend_from_slice(operands);
    }

    fn value(&mut self, opcode: u32, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut all = Vec::with_capacity(operands.len() + 2);
        all.push(ty);
        all.push(id);
        all.extend_from_slice(operands);
        self.op(opcode, &all);
        id
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next;
        self.words
    }
}

fn string_words(text: &str) -> Vec<u32> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Fullscreen triangle vertex shader with empty push block (`u32` at offset 0).
/// When `read_subgroup_size` is true, reads `BuiltIn SubgroupSize` (`36`) and
/// writes it to `Location 0` `u32`; otherwise writes `0u32`.
fn vs_subgroup_size(read_subgroup_size: bool) -> Vec<u32> {
    let mut w = Words::new(0x0001_0300);
    let (main, in_vid, out_pos, out_v_sg, push, block) =
        (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
    let in_sg = read_subgroup_size.then(|| w.id());

    w.op(17, &[1]); // OpCapability Shader
    if read_subgroup_size {
        w.op(17, &[61]); // OpCapability GroupNonUniform
    }
    w.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    let mut entry = vec![0, main];
    entry.extend(string_words("main"));
    entry.extend_from_slice(&[in_vid, out_pos, out_v_sg]);
    if let Some(sg) = in_sg {
        entry.push(sg);
    }
    w.op(15, &entry); // OpEntryPoint Vertex

    w.op(71, &[in_vid, 11, 42]); // BuiltIn VertexIndex
    w.op(71, &[out_pos, 11, 0]); // BuiltIn Position
    w.op(71, &[out_v_sg, 30, 0]); // Location 0
    if let Some(sg) = in_sg {
        w.op(71, &[sg, 11, 36]); // BuiltIn SubgroupSize
    }
    w.op(71, &[block, 2]); // Block
    w.op(72, &[block, 0, 35, 0]); // Offset 0

    let (void, fn_ty, bool_ty, uint, float, vec4) =
        (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(19, &[void]);
    w.op(33, &[fn_ty, void]);
    w.op(20, &[bool_ty]);
    w.op(21, &[uint, 32, 0]);
    w.op(22, &[float, 32]);
    w.op(23, &[vec4, float, 4]);
    w.op(30, &[block, uint]);

    let (c0u, c1u, c2u) = (w.id(), w.id(), w.id());
    w.op(43, &[uint, c0u, 0]);
    w.op(43, &[uint, c1u, 1]);
    w.op(43, &[uint, c2u, 2]);
    let (cm1, c3, c0, c1) = (w.id(), w.id(), w.id(), w.id());
    w.op(43, &[float, cm1, (-1.0f32).to_bits()]);
    w.op(43, &[float, c3, 3.0f32.to_bits()]);
    w.op(43, &[float, c0, 0.0f32.to_bits()]);
    w.op(43, &[float, c1, 1.0f32.to_bits()]);

    let (ptr_in_uint, ptr_out_uint, ptr_out_vec4, ptr_push) = (w.id(), w.id(), w.id(), w.id());
    w.op(32, &[ptr_in_uint, 1, uint]);
    w.op(32, &[ptr_out_uint, 3, uint]);
    w.op(32, &[ptr_out_vec4, 3, vec4]);
    w.op(32, &[ptr_push, 9, block]);

    w.op(59, &[ptr_in_uint, in_vid, 1]);
    w.op(59, &[ptr_out_vec4, out_pos, 3]);
    w.op(59, &[ptr_out_uint, out_v_sg, 3]);
    w.op(59, &[ptr_push, push, 9]);
    if let Some(sg) = in_sg {
        w.op(59, &[ptr_in_uint, sg, 1]);
    }

    let label = w.id();
    w.op(54, &[void, main, 0, fn_ty]);
    w.op(248, &[label]);
    let vid = w.value(61, uint, &[in_vid]);
    let is_1 = w.value(170, bool_ty, &[vid, c1u]);
    let is_2 = w.value(170, bool_ty, &[vid, c2u]);
    let x = w.value(169, float, &[is_1, c3, cm1]);
    let y = w.value(169, float, &[is_2, c3, cm1]);
    let pos = w.value(80, vec4, &[x, y, c0, c1]);
    w.op(62, &[out_pos, pos]);
    let v_sg = match in_sg {
        Some(sg) => w.value(61, uint, &[sg]),
        None => c0u,
    };
    w.op(62, &[out_v_sg, v_sg]);
    w.op(253, &[]);
    w.op(56, &[]);
    w.finish()
}

/// Fragment shader reading `Location 0` (`Flat` `u32`) and `BuiltIn SubgroupSize`
/// (`36`, `Flat` `u32`), writing `uvec2(in_v_sg, in_f_sg)` to `Location 0`.
fn fs_subgroup_size() -> Vec<u32> {
    let mut w = Words::new(0x0001_0300);
    let (main, in_v_sg, in_f_sg, out_color, push, block) =
        (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());

    w.op(17, &[1]); // OpCapability Shader
    w.op(17, &[61]); // OpCapability GroupNonUniform
    w.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    let mut entry = vec![4, main];
    entry.extend(string_words("main"));
    entry.extend_from_slice(&[in_v_sg, in_f_sg, out_color]);
    w.op(15, &entry); // OpEntryPoint Fragment
    w.op(16, &[main, 7]); // OriginUpperLeft

    w.op(71, &[in_v_sg, 30, 0]); // Location 0
    w.op(71, &[in_v_sg, 14]); // Flat
    w.op(71, &[in_f_sg, 11, 36]); // BuiltIn SubgroupSize
    w.op(71, &[in_f_sg, 14]); // Flat
    w.op(71, &[out_color, 30, 0]); // Location 0
    w.op(71, &[block, 2]); // Block
    w.op(72, &[block, 0, 35, 0]); // Offset 0

    let (void, fn_ty, uint, uvec2) = (w.id(), w.id(), w.id(), w.id());
    w.op(19, &[void]);
    w.op(33, &[fn_ty, void]);
    w.op(21, &[uint, 32, 0]);
    w.op(23, &[uvec2, uint, 2]);
    w.op(30, &[block, uint]);

    let (ptr_in_uint, ptr_out_uvec2, ptr_push) = (w.id(), w.id(), w.id());
    w.op(32, &[ptr_in_uint, 1, uint]);
    w.op(32, &[ptr_out_uvec2, 3, uvec2]);
    w.op(32, &[ptr_push, 9, block]);

    w.op(59, &[ptr_in_uint, in_v_sg, 1]);
    w.op(59, &[ptr_in_uint, in_f_sg, 1]);
    w.op(59, &[ptr_out_uvec2, out_color, 3]);
    w.op(59, &[ptr_push, push, 9]);

    let label = w.id();
    w.op(54, &[void, main, 0, fn_ty]);
    w.op(248, &[label]);
    let v_sg = w.value(61, uint, &[in_v_sg]);
    let f_sg = w.value(61, uint, &[in_f_sg]);
    let out = w.value(80, uvec2, &[v_sg, f_sg]);
    w.op(62, &[out_color, out]);
    w.op(253, &[]);
    w.op(56, &[]);
    w.finish()
}

/// Fullscreen triangle `MeshEXT` shader (`OutputVertices 3`, `OutputPrimitivesEXT 1`)
/// writing `0u32` to `Location 0` for each vertex.
fn ms_fullscreen() -> Vec<u32> {
    let mut w = Words::new(0x0001_0600);
    let (main, verts, indices, out_v_sg, push, push_block, vtx_block) =
        (w.id(), w.id(), w.id(), w.id(), w.id(), w.id(), w.id());

    w.op(17, &[1]); // OpCapability Shader
    w.op(17, &[5283]); // OpCapability MeshShadingEXT
    w.op(10, &string_words("SPV_EXT_mesh_shader"));
    w.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    let mut entry = vec![5365, main];
    entry.extend(string_words("main"));
    entry.extend_from_slice(&[verts, indices, out_v_sg, push]);
    w.op(15, &entry); // OpEntryPoint MeshEXT
    w.op(16, &[main, 17, 1, 1, 1]); // LocalSize 1 1 1
    w.op(16, &[main, 26, 3]); // OutputVertices 3
    w.op(16, &[main, 5270, 1]); // OutputPrimitivesEXT 1
    w.op(16, &[main, 5298]); // OutputTrianglesEXT

    w.op(71, &[push_block, 2]);
    w.op(72, &[push_block, 0, 35, 0]);
    w.op(71, &[vtx_block, 2]);
    w.op(72, &[vtx_block, 0, 11, 0]); // BuiltIn Position
    w.op(71, &[indices, 11, 5296]); // BuiltIn PrimitiveTriangleIndicesEXT
    w.op(71, &[out_v_sg, 30, 0]); // Location 0

    let (void, fn_ty, uint, float, uvec3, vec4) = (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(19, &[void]);
    w.op(33, &[fn_ty, void]);
    w.op(21, &[uint, 32, 0]);
    w.op(22, &[float, 32]);
    w.op(23, &[uvec3, uint, 3]);
    w.op(23, &[vec4, float, 4]);

    let (c0u, c1u, c2u, c3u) = (w.id(), w.id(), w.id(), w.id());
    w.op(43, &[uint, c0u, 0]);
    w.op(43, &[uint, c1u, 1]);
    w.op(43, &[uint, c2u, 2]);
    w.op(43, &[uint, c3u, 3]);
    let (cm1, c3, c0, c1) = (w.id(), w.id(), w.id(), w.id());
    w.op(43, &[float, cm1, (-1.0f32).to_bits()]);
    w.op(43, &[float, c3, 3.0f32.to_bits()]);
    w.op(43, &[float, c0, 0.0f32.to_bits()]);
    w.op(43, &[float, c1, 1.0f32.to_bits()]);

    let (vtx_arr, idx_arr, sg_arr) = (w.id(), w.id(), w.id());
    w.op(30, &[vtx_block, vec4]);
    w.op(28, &[vtx_arr, vtx_block, c3u]);
    w.op(28, &[idx_arr, uvec3, c1u]);
    w.op(28, &[sg_arr, uint, c3u]);
    w.op(30, &[push_block, uint]);

    let (ptr_verts, ptr_indices, ptr_sg_arr, ptr_vec4, ptr_uvec3, ptr_uint, ptr_push) =
        (w.id(), w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
    w.op(32, &[ptr_verts, 3, vtx_arr]);
    w.op(32, &[ptr_indices, 3, idx_arr]);
    w.op(32, &[ptr_sg_arr, 3, sg_arr]);
    w.op(32, &[ptr_vec4, 3, vec4]);
    w.op(32, &[ptr_uvec3, 3, uvec3]);
    w.op(32, &[ptr_uint, 3, uint]);
    w.op(32, &[ptr_push, 9, push_block]);

    w.op(59, &[ptr_verts, verts, 3]);
    w.op(59, &[ptr_indices, indices, 3]);
    w.op(59, &[ptr_sg_arr, out_v_sg, 3]);
    w.op(59, &[ptr_push, push, 9]);

    let label = w.id();
    w.op(54, &[void, main, 0, fn_ty]);
    w.op(248, &[label]);
    w.op(5295, &[c3u, c1u]); // OpSetMeshOutputsEXT(3, 1)

    for (idx, x, y) in [(c0u, cm1, cm1), (c1u, c3, cm1), (c2u, cm1, c3)] {
        let pos = w.value(80, vec4, &[x, y, c0, c1]);
        let pos_ptr = w.value(65, ptr_vec4, &[verts, idx, c0u]);
        w.op(62, &[pos_ptr, pos]);
        let sg_ptr = w.value(65, ptr_uint, &[out_v_sg, idx]);
        w.op(62, &[sg_ptr, c0u]);
    }
    let tri = w.value(80, uvec3, &[c0u, c1u, c2u]);
    let tri_ptr = w.value(65, ptr_uvec3, &[indices, c0u]);
    w.op(62, &[tri_ptr, tri]);
    w.op(253, &[]);
    w.op(56, &[]);
    w.finish()
}

/// Exercise `create_graphics_pipeline_ex` and `MeshPipelineDescEx::with_fragment_subgroup_size`
/// with live `BuiltIn SubgroupSize` GPU readback for every supported width.
pub(super) fn verify(host: &VkHost) -> Result<String> {
    let features = &host.context().features;
    let min_size = features.min_subgroup_size;
    let max_size = features.max_subgroup_size;
    // The same predicate the host uses: explicit stage control, or RFC 0024's
    // exact default-width fallback when the stage/ops support it. Both shaders
    // declare GroupNonUniform (BASIC).
    let stage_supports = |stage: vk::ShaderStageFlags, width: u32| {
        features
            .subgroup_size_plan(width, stage, SubgroupOps::default(), false, None)
            .is_ok()
    };
    let can_frag_subgroup = features
        .subgroup_supported_stages
        .contains(vk::ShaderStageFlags::FRAGMENT)
        && features
            .subgroup_supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC);
    if !can_frag_subgroup {
        return Ok("gfxstage graphics subgroup-size pinning SKIPPED: fragment stage lacks BASIC subgroup support".into());
    }

    let gpu: &dyn HostGpu = host;
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let vs_plain = vs_subgroup_size(false);
    let vs_sg = vs_subgroup_size(true);
    let fs = fs_subgroup_size();
    let targets = [RenderTargetState::new(Format::R32G32Uint)];
    let base = GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs_plain), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs), "main"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };

    // Invalid and out-of-range sizes must be refused cleanly before any draw.
    for bad in [0u32, 3u32] {
        ensure!(
            gpu.create_graphics_pipeline_ex(
                &GraphicsPipelineDescEx::new(base).with_fragment_subgroup_size(bad),
            ) == Err(GpuError::InvalidArgument("subgroup size")),
            "expected InvalidArgument for fragment size {bad}"
        );
    }
    ensure!(
        gpu.create_graphics_pipeline_ex(
            &GraphicsPipelineDescEx::new(base).with_fragment_subgroup_size(1024),
        ) == Err(GpuError::Unsupported("subgroup size")),
        "expected Unsupported for out-of-range fragment size 1024"
    );

    let rt = gpu.create_texture(&TextureDesc::texture_2d(
        TARGET_DIM,
        TARGET_DIM,
        Format::R32G32Uint,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let view = gpu.create_texture_view(&TextureViewDesc::level_zero(rt, Format::R32G32Uint))?;
    let readback = gpu.create_buffer(
        &BufferDesc::new(READBACK_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let fence = gpu.create_fence(0)?;
    let mut fence_value = 0u64;

    let mut draw_and_read = |pipeline, mesh_draw: bool| -> Result<Vec<[u32; 2]>> {
        gpu.begin_command_list(list)?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                rt,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::Common,
                ResourceState::RenderTarget,
            )],
        )?;
        gpu.begin_render_pass(
            list,
            &RenderPassDesc::color(&[ColorAttachment::clear(view, [0.0; 4])]),
        )?;
        gpu.set_viewports(
            list,
            &[Viewport::new(
                0.0,
                0.0,
                TARGET_DIM as f32,
                TARGET_DIM as f32,
            )],
        )?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, TARGET_DIM, TARGET_DIM)])?;
        gpu.bind_graphics_pipeline(list, pipeline)?;
        if mesh_draw {
            gpu.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))?;
        } else {
            gpu.draw(list, DrawArgs::new(3))?;
        }
        gpu.end_render_pass(list)?;
        let colour = SubresourceRange::single(TextureAspect::Color);
        gpu.barriers(
            list,
            &[
                Barrier::texture(
                    rt,
                    colour,
                    ResourceState::RenderTarget,
                    ResourceState::CopySource,
                ),
                Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
            ],
        )?;
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: 0,
                row_pitch: ROW_PITCH,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: rt,
                    subresource: colour,
                    offset: Offset3::ZERO,
                },
                extent: Extent3::texture_2d(TARGET_DIM, TARGET_DIM),
            },
        )?;
        gpu.barriers(
            list,
            &[
                Barrier::texture(rt, colour, ResourceState::CopySource, ResourceState::Common),
                Barrier::buffer(readback, ResourceState::CopyDest, ResourceState::Common),
            ],
        )?;
        gpu.end_command_list(list)?;
        fence_value += 1;
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, fence_value))?;
        gpu.wait_fence(fence, fence_value, Some(DEADLINE_NS))?;
        let mut raw = vec![0u8; READBACK_BYTES as usize];
        let mut win = gpu.map_buffer(readback, 0, READBACK_BYTES)?;
        win.read(0, &mut raw)?;
        gpu.unmap_buffer(win);
        let mut pixels = Vec::with_capacity((TARGET_DIM * TARGET_DIM) as usize);
        for y in 0..TARGET_DIM as usize {
            let row = &raw[y * ROW_PITCH as usize..][..(TARGET_DIM as usize * 8)];
            for px in row.chunks_exact(8) {
                pixels.push([
                    u32::from_le_bytes([px[0], px[1], px[2], px[3]]),
                    u32::from_le_bytes([px[4], px[5], px[6], px[7]]),
                ]);
            }
        }
        Ok(pixels)
    };

    let mut widths = vec![8u32, 32u32, 64u32];
    if min_size > 0 && !widths.contains(&min_size) {
        widths.push(min_size);
    }
    if max_size > 0 && !widths.contains(&max_size) {
        widths.push(max_size);
    }

    let mut gfx_frag_log = Vec::new();
    for &width in &widths {
        let res = gpu.create_graphics_pipeline_ex(
            &GraphicsPipelineDescEx::new(base).with_fragment_subgroup_size(width),
        );
        if stage_supports(vk::ShaderStageFlags::FRAGMENT, width) {
            let pipe = res?;
            let pixels = draw_and_read(pipe, false)?;
            gpu.destroy_graphics_pipeline(pipe);
            ensure!(
                pixels.iter().all(|&px| px == [0, width]),
                "graphics fragment subgroup size {width} mismatch: {pixels:?}"
            );
            gfx_frag_log.push(format!("{width}->{}", pixels[0][1]));
        } else {
            ensure!(
                res == Err(GpuError::Unsupported("subgroup size")),
                "expected Unsupported for graphics fragment width {width}, got {res:?}"
            );
        }
    }

    let mut gfx_vertex_log = Vec::new();
    let can_vertex_subgroup = features
        .subgroup_supported_stages
        .contains(vk::ShaderStageFlags::VERTEX)
        && features
            .subgroup_supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC);
    if can_vertex_subgroup {
        let vs_base = GraphicsPipelineDesc {
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs_sg), "main"),
            ..base
        };
        for &width in &widths {
            let res = gpu.create_graphics_pipeline_ex(
                &GraphicsPipelineDescEx::new(vs_base).with_vertex_subgroup_size(width),
            );
            if stage_supports(vk::ShaderStageFlags::VERTEX, width) {
                let pipe = res?;
                let pixels = draw_and_read(pipe, false)?;
                gpu.destroy_graphics_pipeline(pipe);
                ensure!(
                    pixels.iter().all(|&px| px[0] == width),
                    "graphics vertex subgroup size {width} mismatch: {pixels:?}"
                );
                gfx_vertex_log.push(format!("{width}->{}", pixels[0][0]));
            } else {
                ensure!(
                    res == Err(GpuError::Unsupported("subgroup size")),
                    "expected Unsupported for graphics vertex width {width}, got {res:?}"
                );
            }
        }
    } else {
        for &width in &widths {
            let res = gpu.create_graphics_pipeline_ex(
                &GraphicsPipelineDescEx::new(base).with_vertex_subgroup_size(width),
            );
            if stage_supports(vk::ShaderStageFlags::VERTEX, width) {
                let pipe = res?;
                gpu.destroy_graphics_pipeline(pipe);
                gfx_vertex_log.push(format!("{width}->ok"));
            } else {
                ensure!(
                    res == Err(GpuError::Unsupported("subgroup size")),
                    "expected Unsupported for graphics vertex width {width}, got {res:?}"
                );
            }
        }
    }
    if gfx_vertex_log.is_empty() {
        gfx_vertex_log.push("unsupported".into());
    }

    let mut mesh_frag_log = Vec::new();
    if gpu.features().mesh_shaders {
        let ms = ms_fullscreen();
        let mesh_base = MeshPipelineDesc {
            root_signature: sig,
            task: None,
            mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&ms), "main"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs), "main"),
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        for &width in &widths {
            let res = gpu.create_mesh_pipeline_ex(
                &MeshPipelineDescEx::new(mesh_base).with_fragment_subgroup_size(width),
            );
            if stage_supports(vk::ShaderStageFlags::FRAGMENT, width) {
                let pipe = res?;
                let pixels = draw_and_read(pipe, true)?;
                gpu.destroy_graphics_pipeline(pipe);
                ensure!(
                    pixels.iter().all(|&px| px == [0, width]),
                    "mesh fragment subgroup size {width} mismatch: {pixels:?}"
                );
                mesh_frag_log.push(format!("{width}->{}", pixels[0][1]));
            } else {
                ensure!(
                    res == Err(GpuError::Unsupported("subgroup size")),
                    "expected Unsupported for mesh fragment width {width}, got {res:?}"
                );
            }
        }
    } else {
        mesh_frag_log.push("no-mesh".into());
    }

    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(rt);
    gpu.destroy_root_signature(sig);

    Ok(format!(
        "gfxstage graphics subgroup-size pinning PASS | graphics_frag=[{}] graphics_vertex=[{}] mesh_frag=[{}]",
        gfx_frag_log.join(", "),
        gfx_vertex_log.join(", "),
        mesh_frag_log.join(", "),
    ))
}
