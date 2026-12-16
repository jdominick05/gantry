//! Scene 6: `depth_blend` (`256x256`) — Raster Graphics proving Z-buffer depth
//! occlusion (`D32Float`), alpha blending (`SrcAlpha`/`OneMinusSrcAlpha`),
//! scissor clipping (`16..240`), and smooth vertex attribute interpolation.

use anyhow::{ensure, Result};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, ColorAttachment, CommandListKind, DepthAttachment, DrawArgs, RenderPassDesc,
    ScissorRect, SubmitDesc, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::CompareOp;
use gantry_host_api::pipeline::{
    BlendFactor, BlendOp, BlendState, DepthState, GraphicsPipelineDesc, PrimitiveTopology,
    RasterState, RenderTargetState, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{
    emit_fragment_root, emit_vertex_root, RootBlock, SpirvModule, VertexOptions,
};

use super::common::{
    assert_rgba_sane, create_depth_target, create_rgba_render_target, input_of, pixel_at,
    readback_texture_2d, Asm, SceneReport, Src, DEADLINE_NS,
};

pub const WIDTH: u32 = 256;
pub const HEIGHT: u32 = 256;
const CLEAR_RGBA: [u8; 4] = [16, 22, 36, 255];

fn compile_vs() -> Result<SpirvModule> {
    let mut a = Asm::new();
    // attr0 = (x, y, z) in v1..v3, attr1 = (r, g, b, a) in v4..v7
    a.v_mov_b32(8, Src::f32_val(1.0));
    a.exp(12, 0xF, [1, 2, 3, 8], true, false);
    a.exp(32, 0xF, [4, 5, 6, 7], false, false);
    a.s_endpgm();

    let words = a.finish();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(1))?,
                Input::Attribute { row: 0, channel: 0 },
            ),
            (
                input_of(&program, Reg::V(2))?,
                Input::Attribute { row: 0, channel: 1 },
            ),
            (
                input_of(&program, Reg::V(3))?,
                Input::Attribute { row: 0, channel: 2 },
            ),
            (
                input_of(&program, Reg::V(4))?,
                Input::Attribute { row: 1, channel: 0 },
            ),
            (
                input_of(&program, Reg::V(5))?,
                Input::Attribute { row: 1, channel: 1 },
            ),
            (
                input_of(&program, Reg::V(6))?,
                Input::Attribute { row: 1, channel: 2 },
            ),
            (
                input_of(&program, Reg::V(7))?,
                Input::Attribute { row: 1, channel: 3 },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_vertex_root(
        &program,
        &io,
        &root,
        &[],
        VertexOptions { flip_y: true },
    )?)
}

fn compile_fs() -> Result<SpirvModule> {
    let mut a = Asm::new();
    for c in 0..4 {
        a.v_interp_p1_f32(2 + c, 0, u32::from(c), 0);
        a.v_interp_p2_f32(2 + c, 0, u32::from(c), 1);
    }
    a.exp(0, 0xF, [2, 3, 4, 5], true, true);
    a.s_endpgm();

    let words = a.finish();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0))?,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(&program, Reg::V(1))?,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root(&program, &io, &root, &[])?)
}

fn push_quad(verts: &mut Vec<f32>, p: [[f32; 3]; 4], c: [[f32; 4]; 4]) {
    for idx in [0usize, 1, 2, 0, 2, 3] {
        verts.extend_from_slice(&p[idx]);
        verts.extend_from_slice(&c[idx]);
    }
}

fn push_disc(verts: &mut Vec<f32>, cx: f32, cy: f32, r: f32, z: f32, col: [f32; 4], segs: usize) {
    let center_col = [col[0], col[1], col[2], (col[3] + 0.15).min(0.95)];
    for i in 0..segs {
        let a0 = (i as f32) * std::f32::consts::TAU / (segs as f32);
        let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (segs as f32);
        verts.extend_from_slice(&[cx, cy, z]);
        verts.extend_from_slice(&center_col);
        verts.extend_from_slice(&[cx + r * a0.cos(), cy + r * a0.sin(), z]);
        verts.extend_from_slice(&col);
        verts.extend_from_slice(&[cx + r * a1.cos(), cy + r * a1.sin(), z]);
        verts.extend_from_slice(&col);
    }
}

pub fn run(host: &VkHost) -> Result<SceneReport> {
    let vs = compile_vs()?;
    let fs = compile_fs()?;
    let gpu: &dyn HostGpu = host;
    let format = Format::R8G8B8A8Unorm;
    let color = SubresourceRange::single(TextureAspect::Color);

    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let vertex_elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
        VertexElement::new(1, 0, 12, VertexFormat::Float32x4),
    ];

    let opaque_targets = [RenderTargetState::new(format)];
    let opaque_pipe = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: &vertex_elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &opaque_targets,
        depth_format: Some(Format::D32Float),
        depth: DepthState::default(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    let blend_state = BlendState {
        enabled: true,
        src: BlendFactor::SrcAlpha,
        dst: BlendFactor::OneMinusSrcAlpha,
        op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::OneMinusSrcAlpha,
        alpha_op: BlendOp::Add,
    };
    let blend_targets = [RenderTargetState::new(format).with_blend(blend_state)];
    let blend_pipe = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: &vertex_elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &blend_targets,
        depth_format: Some(Format::D32Float),
        depth: DepthState {
            test: true,
            write: false,
            compare: CompareOp::LessEqual,
            stencil: None,
            depth_bounds_test: false,
        },
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    let mut verts: Vec<f32> = Vec::new();
    // 1. Background gradient quad (z = 0.95) covering full screen; clipped to 16..240 by scissor.
    push_quad(
        &mut verts,
        [
            [-1.0, -1.0, 0.95],
            [1.0, -1.0, 0.95],
            [1.0, 1.0, 0.95],
            [-1.0, 1.0, 0.95],
        ],
        [
            [0.08, 0.11, 0.22, 1.0],
            [0.12, 0.16, 0.30, 1.0],
            [0.18, 0.12, 0.28, 1.0],
            [0.10, 0.08, 0.20, 1.0],
        ],
    );
    // 2. Intersecting 3D tilted bar A: slopes front-left (z=0.20) to back-right (z=0.80)
    push_quad(
        &mut verts,
        [
            [-0.82, -0.58, 0.20],
            [0.82, -0.15, 0.80],
            [0.82, 0.58, 0.80],
            [-0.82, 0.15, 0.20],
        ],
        [
            [0.05, 0.85, 0.95, 1.0],
            [0.15, 0.30, 0.95, 1.0],
            [0.35, 0.15, 0.85, 1.0],
            [0.20, 0.95, 0.70, 1.0],
        ],
    );
    // 3. Intersecting 3D tilted bar B: slopes back-left (z=0.80) to front-right (z=0.20)
    push_quad(
        &mut verts,
        [
            [-0.82, 0.15, 0.80],
            [0.82, -0.58, 0.20],
            [0.82, 0.15, 0.20],
            [-0.82, 0.58, 0.80],
        ],
        [
            [0.95, 0.20, 0.45, 1.0],
            [1.00, 0.80, 0.15, 1.0],
            [1.00, 0.45, 0.10, 1.0],
            [0.85, 0.15, 0.65, 1.0],
        ],
    );
    let opaque_verts = (verts.len() / 7) as u32;

    // 4. Three overlapping translucent RGB discs at z=0.10 (alpha=0.52)
    let blend_start = opaque_verts;
    push_disc(
        &mut verts,
        0.0,
        0.24,
        0.34,
        0.10,
        [1.0, 0.22, 0.25, 0.52],
        24,
    );
    push_disc(
        &mut verts,
        -0.22,
        -0.16,
        0.34,
        0.10,
        [0.18, 0.95, 0.35, 0.52],
        24,
    );
    push_disc(
        &mut verts,
        0.22,
        -0.16,
        0.34,
        0.10,
        [0.22, 0.50, 1.00, 0.52],
        24,
    );
    let blend_verts = (verts.len() / 7) as u32 - blend_start;

    let vbytes: Vec<u8> = verts.iter().flat_map(|f| f.to_le_bytes()).collect();
    let vbuf = gpu.create_buffer(
        &BufferDesc::new(vbytes.len() as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(vbuf, 0, vbytes.len() as u64)?;
        w.write(0, &vbytes)?;
        gpu.unmap_buffer(w);
    }

    let rt = create_rgba_render_target(gpu, WIDTH, HEIGHT, false)?;
    let rt_view = gpu.create_texture_view(&TextureViewDesc::level_zero(rt, format))?;
    let (depth_tex, depth_view) = create_depth_target(gpu, WIDTH, HEIGHT)?;
    let depth_sub = SubresourceRange::single(TextureAspect::Depth);
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                rt,
                color,
                ResourceState::Common,
                ResourceState::RenderTarget,
            ),
            Barrier::texture(
                depth_tex,
                depth_sub,
                ResourceState::Common,
                ResourceState::DepthStencilWrite,
            ),
        ],
    )?;
    let clear = CLEAR_RGBA.map(|c| f32::from(c) / 255.0);
    let attach = [ColorAttachment::clear(rt_view, clear)];
    let depth_attach = DepthAttachment::clear(depth_view, 1.0);
    gpu.begin_render_pass(
        list,
        &RenderPassDesc::color(&attach).with_depth(depth_attach),
    )?;
    gpu.set_viewports(
        list,
        &[Viewport::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32)],
    )?;
    gpu.set_scissors(list, &[ScissorRect::new(16, 16, WIDTH - 32, HEIGHT - 32)])?;
    gpu.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 28,
            size: vbytes.len() as u64,
        }],
    )?;
    gpu.bind_graphics_pipeline(list, opaque_pipe)?;
    gpu.draw(list, DrawArgs::new(opaque_verts))?;
    gpu.bind_graphics_pipeline(list, blend_pipe)?;
    gpu.draw(
        list,
        DrawArgs {
            vertex_count: blend_verts,
            instance_count: 1,
            first_vertex: blend_start,
            first_instance: 0,
        },
    )?;
    gpu.end_render_pass(list)?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let rgba = readback_texture_2d(
        gpu,
        CommandListKind::Graphics,
        rt,
        ResourceState::RenderTarget,
        WIDTH,
        HEIGHT,
    )?;

    let unique = assert_rgba_sane("depth_blend", WIDTH, HEIGHT, &rgba)?;
    // Scissor border check: outside (16, 16, 224, 224) must stay CLEAR_RGBA.
    ensure!(pixel_at(&rgba, WIDTH, 8, 8) == CLEAR_RGBA);
    ensure!(pixel_at(&rgba, WIDTH, 248, 248) == CLEAR_RGBA);
    // Depth occlusion check (away from blend discs): left bar A (cyan-blue) in front of B, right bar B (gold-orange) in front of A.
    let left_bar = pixel_at(&rgba, WIDTH, 36, 128);
    let right_bar = pixel_at(&rgba, WIDTH, 220, 128);
    ensure!(
        left_bar[2] > left_bar[0] && right_bar[0] > right_bar[2],
        "Z-occlusion mismatch: left={left_bar:?} right={right_bar:?}"
    );
    // Triple-blend center check: balanced translucent RGB overlap.
    let center = pixel_at(&rgba, WIDTH, 128, 128);
    ensure!(
        center[0] > 90 && center[1] > 90 && center[2] > 90,
        "alpha blend center mismatch: {center:?}"
    );

    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_texture_view(depth_view);
    gpu.destroy_texture(depth_tex);
    gpu.destroy_texture_view(rt_view);
    gpu.destroy_texture(rt);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(blend_pipe);
    gpu.destroy_graphics_pipeline(opaque_pipe);
    gpu.destroy_root_signature(sig);

    Ok(SceneReport {
        name: "depth_blend",
        width: WIDTH,
        height: HEIGHT,
        rgba,
        summary: format!(
            "{WIDTH}x{HEIGHT} D32+SrcAlpha+Scissor ({unique} colors, left={left_bar:?}, right={right_bar:?})"
        ),
    })
}
