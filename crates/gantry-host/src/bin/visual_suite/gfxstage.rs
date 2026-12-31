//! Scene 2: `gfxstage` (`256x256`) — VS+PS raster (`emit_vertex_root` + `emit_fragment_root`).
//!
//! Exercises `VertexOptions { flip_y: true }`, `VertexId`, `v_interp_p1/p2_f32`,
//! discard-before-WQM (`OpDemoteToHelperInvocation`), WQM-bracketed
//! `image_sample` over a 64x64 checkerboard texture, and divergent linear-to-sRGB
//! encoding (`v_cmpx_lt_f32` + `v_log_f32`/`v_exp_f32`).

use anyhow::{ensure, Result};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, ColorAttachment, CommandListKind, DrawArgs, RenderPassDesc, RootConstants,
    ScissorRect, SubmitDesc, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{AddressMode, Filter, SamplerDesc};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
    RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, StaticSampler,
    VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{
    emit_fragment_root, emit_vertex_root, RootBlock, RootShape, SgprBinding, SpirvModule,
    TextureReflection, VertexOptions,
};

use super::common::{
    assert_rgba_sane, create_rgba_render_target, input_of, pixel_at, readback_texture_2d,
    upload_texture_2d_mip, Asm, SceneReport, Src, DEADLINE_NS, EXEC_LO,
};

pub const WIDTH: u32 = 256;
pub const HEIGHT: u32 = 256;
const TEX_SIZE: u32 = 64;
const CLEAR_RGBA: [u8; 4] = [20, 28, 42, 255];

fn compile_vs() -> Result<SpirvModule> {
    let mut a = Asm::new();
    a.v_cvt_f32_u32(8, Src::V(0));
    a.v_mul_f32(8, Src::InlineInt(0), Src::V(8));
    a.v_add_f32(1, Src::V(8), Src::V(1));
    a.v_mul_f32(1, Src::S(12), Src::V(1));
    a.v_mul_f32(2, Src::S(13), Src::V(2));
    a.v_mov_b32(9, Src::InlineInt(0));
    a.v_mov_b32(10, Src::f32_val(1.0));
    a.exp(12, 0xF, [1, 2, 9, 10], true, false);
    a.exp(32, 0x3, [3, 4, 0, 0], false, false);
    a.exp(33, 0xF, [5, 6, 7, 10], false, false);
    a.s_endpgm();

    let words = a.finish();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    let io = Io {
        inputs: vec![
            (input_of(&program, Reg::V(0))?, Input::VertexId),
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
                Input::Attribute { row: 1, channel: 0 },
            ),
            (
                input_of(&program, Reg::V(4))?,
                Input::Attribute { row: 1, channel: 1 },
            ),
            (
                input_of(&program, Reg::V(5))?,
                Input::Attribute { row: 2, channel: 0 },
            ),
            (
                input_of(&program, Reg::V(6))?,
                Input::Attribute { row: 2, channel: 1 },
            ),
            (
                input_of(&program, Reg::V(7))?,
                Input::Attribute { row: 2, channel: 2 },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(16)], true)?;
    let bindings = [
        (
            12,
            SgprBinding::Constant {
                field: 0,
                dword: 12,
            },
        ),
        (
            13,
            SgprBinding::Constant {
                field: 0,
                dword: 13,
            },
        ),
    ];
    Ok(emit_vertex_root(
        &program,
        &io,
        &root,
        &bindings,
        VertexOptions { flip_y: true },
    )?)
}

fn emit_srgb_channel(a: &mut Asm, reg: u8) {
    a.sop1(0x04, 14, Src::S(EXEC_LO));
    a.v_cmpx_lt_f32(Src::f32_val(0.02), reg);
    a.v_log_f32(reg, Src::V(reg));
    a.v_mul_f32(reg, Src::f32_val(1.0 / 2.4), Src::V(reg));
    a.v_exp_f32(reg, Src::V(reg));
    a.v_mul_f32(reg, Src::f32_val(1.055), Src::V(reg));
    a.v_sub_f32(reg, Src::V(reg), Src::f32_val(0.055));
    a.s_andn2_b64(EXEC_LO, Src::S(14), Src::S(EXEC_LO));
    a.v_mul_f32(reg, Src::f32_val(12.92), Src::V(reg));
    a.s_mov_b64_exec(14);
}

fn compile_fs() -> Result<SpirvModule> {
    let mut a = Asm::new();
    for (vdst, attr, chan) in [(2, 0, 0), (3, 0, 1), (4, 1, 0), (5, 1, 1), (6, 1, 2)] {
        a.v_interp_p1_f32(vdst, attr, chan, 0);
        a.v_interp_p2_f32(vdst, attr, chan, 1);
    }
    a.v_mov_b32(0, Src::f32_val(0.5));
    a.v_sub_f32(7, Src::V(2), Src::V(0));
    a.v_sub_f32(8, Src::V(3), Src::V(0));
    a.v_mul_f32(7, Src::V(7), Src::V(7));
    a.v_mul_f32(8, Src::V(8), Src::V(8));
    a.v_add_f32(7, Src::V(7), Src::V(8));
    a.v_cmpx_gt_f32(Src::f32_val(0.20), 7);

    a.sop1(0x04, 12, Src::S(EXEC_LO));
    a.s_wqm_b64(EXEC_LO, Src::S(EXEC_LO));
    a.image_sample_2d(8, 2, 0, 8);
    a.v_mul_f32(8, Src::V(4), Src::V(8));
    a.v_mul_f32(9, Src::V(5), Src::V(9));
    a.v_mul_f32(10, Src::V(6), Src::V(10));
    emit_srgb_channel(&mut a, 8);
    emit_srgb_channel(&mut a, 9);
    emit_srgb_channel(&mut a, 10);
    a.s_and_b64(EXEC_LO, Src::S(EXEC_LO), Src::S(12));
    a.v_add_f32(0, Src::V(0), Src::V(0));
    a.exp(0, 0xF, [8, 9, 10, 0], true, true);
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
    let root = RootBlock::layout(&[RootShape::Constants(16)], true)?;
    let bindings: Vec<(u8, SgprBinding)> = (0..12)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let module = emit_fragment_root(&program, &io, &root, &bindings)?;
    ensure!(module.texture == Some(TextureReflection::image_and_sampler()));
    Ok(module)
}

fn build_checker_texture() -> Vec<u8> {
    let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE * 4) as usize);
    for y in 0..TEX_SIZE {
        for x in 0..TEX_SIZE {
            let dx = x as f32 - 31.5;
            let dy = y as f32 - 31.5;
            let r2 = dx * dx + dy * dy;
            let rgba = if r2 <= 81.0 {
                [230, 190, 90, 255]
            } else if ((x / 8) ^ (y / 8)) & 1 == 0 {
                [210, 230, 245, 255]
            } else {
                [2, 2, 2, 255]
            };
            out.extend_from_slice(&rgba);
        }
    }
    out
}

pub fn run(host: &VkHost) -> Result<SceneReport> {
    ensure!(
        host.context().features.shader_demote_to_helper_invocation,
        "device {} lacks shaderDemoteToHelperInvocation",
        host.context().name
    );

    let vs = compile_vs()?;
    let fs = compile_fs()?;
    let gpu: &dyn HostGpu = host;
    let format = Format::R8G8B8A8Unorm;
    let color = SubresourceRange::single(TextureAspect::Color);

    let tex = gpu.create_texture(&TextureDesc::texture_2d(
        TEX_SIZE,
        TEX_SIZE,
        format,
        TextureUsage {
            sampled: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    ))?;
    let tex_view = gpu.create_texture_view(&TextureViewDesc::level_zero(tex, format))?;
    let tex_bytes = build_checker_texture();
    upload_texture_2d_mip(
        gpu,
        tex,
        0,
        TEX_SIZE,
        TEX_SIZE,
        4 * TEX_SIZE,
        &tex_bytes,
        ResourceState::ShaderResource,
    )?;

    let image_slot = host.image_slot(tex_view)?;
    let sampler_desc = SamplerDesc {
        filter: Filter::Nearest,
        mip_filter: Filter::Nearest,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Clamp,
        ..SamplerDesc::default()
    };
    let sampler_slot = host.acquire_sampler_slot(&sampler_desc)?;

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 16,
    }];
    let statics = [StaticSampler {
        shader_register: 0,
        register_space: 0,
        desc: sampler_desc,
    }];
    let sig =
        gpu.create_root_signature(&RootSignatureDesc::new(&params).with_static_samplers(&statics))?;
    let vertex_elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float32x2),
        VertexElement::new(2, 0, 16, VertexFormat::Float32x3),
    ];
    let targets = [RenderTargetState::new(format)];
    let pipeline = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: &vertex_elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    #[rustfmt::skip]
    let verts: [f32; 42] = [
        -0.85, -0.85, 0.0, 1.0, 0.45, 0.85, 1.00,
         0.85, -0.85, 1.0, 1.0, 0.45, 0.85, 1.00,
         0.85,  0.85, 1.0, 0.0, 1.00, 0.90, 0.55,
        -0.85, -0.85, 0.0, 1.0, 0.45, 0.85, 1.00,
         0.85,  0.85, 1.0, 0.0, 1.00, 0.90, 0.55,
        -0.85,  0.85, 0.0, 0.0, 1.00, 0.90, 0.55,
    ];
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
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            rt,
            color,
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )?;
    let clear = CLEAR_RGBA.map(|c| f32::from(c) / 255.0);
    let attach = [ColorAttachment::clear(rt_view, clear)];
    gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
    gpu.set_viewports(
        list,
        &[Viewport::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32)],
    )?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, WIDTH, HEIGHT)])?;
    gpu.bind_graphics_pipeline(list, pipeline)?;
    let mut push = [0u32; 16];
    push[0] = image_slot;
    push[3] = 0x9000_0FAC;
    push[8] = sampler_slot;
    push[12] = 1.0f32.to_bits();
    push[13] = 1.0f32.to_bits();
    gpu.set_root_constants(list, RootConstants::new(0, &push))?;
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
    gpu.draw(list, DrawArgs::new(6))?;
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

    let unique = assert_rgba_sane("gfxstage", WIDTH, HEIGHT, &rgba)?;
    ensure!(pixel_at(&rgba, WIDTH, 4, 4) == CLEAR_RGBA);
    ensure!(pixel_at(&rgba, WIDTH, 32, 32) == CLEAR_RGBA);
    let center = pixel_at(&rgba, WIDTH, 128, 128);
    let upper = pixel_at(&rgba, WIDTH, 96, 80);
    let lower = pixel_at(&rgba, WIDTH, 96, 192);
    ensure!(
        center[0] > 180 && center[1] > 180 && center[2] > 100,
        "center gold disc mismatch: {center:?}"
    );
    ensure!(
        upper[0] > lower[0] && upper[2] < lower[2],
        "flip_y tint order mismatch: upper={upper:?} lower={lower:?}"
    );

    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_texture_view(rt_view);
    gpu.destroy_texture(rt);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    gpu.destroy_texture_view(tex_view);
    gpu.destroy_texture(tex);

    Ok(SceneReport {
        name: "gfxstage",
        width: WIDTH,
        height: HEIGHT,
        rgba,
        summary: format!("{WIDTH}x{HEIGHT} VS+PS ({unique} colors, center={center:?})"),
    })
}
