//! RFC 0015 F1, `gfxstage --f16io`: 16-bit vertex exports and their widening.
//! F2's f16 interpolation draw (`f16interp.rs`) runs after it on the same host.
//!
//! A hand-encoded vertex program exports four constants as halves
//! (`0x0001` the smallest subnormal, `0x7BFF` the largest finite, `0xFBFF`
//! its negative, `0x03FF` the largest subnormal) in the two dwords
//! `0x7BFF_0001` and `0x03FF_FBFF`:
//!
//! ```text
//!   exp param0 v4, v5, off, off compr    ; EN 0xF: a compressed export
//!   exp param1 v4, v5                    ; EN 0x3: the same two dwords, plain
//!   exp param2 v6, v7, off, off compr    ; +inf, -inf, -0, 1.0
//!   exp param3 v8, v9, v10, v11          ; a row that is not a half row
//! ```
//!
//! Rows 0-2 are declared half rows through `ParamWidths`; row 3 is four
//! 32-bit floats. The pixel program is built with the default `ParamWidths`
//! (every row 32-bit, RFC 0015 section 13.1): it reads each component of each
//! row with a flat `v_interp_mov_f32` (the provoking vertex's value, no
//! interpolation arithmetic) and writes row `r` to render target `r`, an
//! `R32G32B32A32Float` image. Every component of every pixel must equal the
//! exact f32 of its half, bit for bit, computed here from the format's
//! definition and not from the emitter. A full-screen triangle covers every
//! pixel, so a mismatch anywhere is a failure.
//!
//! The refusals are device-free and each asserts its `what`: a compressed
//! export to a row not declared 16-bit, a plain export that reaches a half
//! row's dword 2 or 3, a half enable of a compressed export, a compressed
//! position export, and `check_param_link` on a width the stages disagree on.
//!
//! `spirv/tests/half_export.rs` in `gfx10-spv` runs this pair word for word on
//! an interpreter (`the_demo_pair_...`) and the compressed export over all
//! 65,536 half patterns; change both.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DrawArgs, Extent3, Offset3,
    RenderPassDesc, ScissorRect, SubmitDesc, TextureSubresource, VertexBufferView, Viewport,
};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
    RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::{build, Reg};
use gfx10_spv::spirv::{
    check_param_link, emit_fragment_root, emit_fragment_root_with, emit_vertex_root_with,
    ParamWidths, RootBlock, SpirvModule, VertexOptions,
};
use gfx10_spv::ShaderError;

const SIZE: u32 = 16;
const ROWS: usize = 4;
const PIXEL_BYTES: u32 = 16;
pub(super) const DEADLINE_NS: u64 = 10_000_000_000;
pub(super) const S_ENDPGM: u32 = 0xBF81_0000;

pub(super) const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

pub(super) const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

pub(super) fn exp_inst(target: u32, en: u32, v: [u32; 4], compr: bool, done: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((done as u32) << 11) | ((compr as u32) << 10) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

/// The exact f32 bits of an f16 pattern, from the format's definition.
fn widen(half: u32) -> u32 {
    let sign = (half >> 15 & 1) << 31;
    let (e, m) = (half >> 10 & 31, half & 0x3FF);
    if e == 31 {
        return sign | if m == 0 { 0x7F80_0000 } else { 0x7FC0_0000 };
    }
    let magnitude = if e == 0 {
        f64::from(m) * 2f64.powi(-24)
    } else {
        (1.0 + f64::from(m) / 1024.0) * 2f64.powi(e as i32 - 15)
    };
    sign | (magnitude as f32).to_bits()
}

/// The halves each half row holds, low half of dword 0 first, and row 3's
/// floats.
const CONSTANTS: [u32; 4] = [0x0001, 0x7BFF, 0xFBFF, 0x03FF];
const EXTRAS: [u32; 4] = [0x7C00, 0xFC00, 0x8000, 0x3C00];
const FLOATS: [f32; 4] = [0.5, 1.0, 2.0, 4.0];

fn pack(halves: [u32; 4]) -> [u32; 2] {
    [halves[0] | halves[1] << 16, halves[2] | halves[3] << 16]
}

fn widths() -> ParamWidths {
    ParamWidths::with_half_rows([0, 1, 2])
}

fn vertex_program() -> Result<(gfx10_spv::ir::Program, Io)> {
    let [c0, c1] = pack(CONSTANTS);
    let [e0, e1] = pack(EXTRAS);
    let mut words = vec![
        vop1(0x01, 2, 128), // v_mov_b32 v2, 0.0
        vop1(0x01, 3, 242), // v_mov_b32 v3, 1.0
        vop1(0x01, 4, 255), // v_mov_b32 v4, literal
        c0,
        vop1(0x01, 5, 255),
        c1,
        vop1(0x01, 6, 255),
        e0,
        vop1(0x01, 7, 255),
        e1,
        vop1(0x01, 8, 240),  // 0.5
        vop1(0x01, 9, 242),  // 1.0
        vop1(0x01, 10, 244), // 2.0
        vop1(0x01, 11, 246), // 4.0
    ];
    words.extend(exp_inst(12, 0xF, [0, 1, 2, 3], false, false));
    words.extend(exp_inst(32, 0xF, [4, 5, 0, 0], true, false));
    words.extend(exp_inst(33, 0x3, [4, 5, 0, 0], false, false));
    words.extend(exp_inst(34, 0xF, [6, 7, 0, 0], true, false));
    words.extend(exp_inst(35, 0xF, [8, 9, 10, 11], false, true));
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let input = |r: u8| {
        program
            .inputs
            .iter()
            .find(|(x, _)| *x == Reg::V(r))
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("missing program input v{r}"))
    };
    let io = Io {
        inputs: vec![
            (input(0)?, Input::Attribute { row: 0, channel: 0 }),
            (input(1)?, Input::Attribute { row: 0, channel: 1 }),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    Ok((program, io))
}

fn compile_vertex() -> Result<SpirvModule> {
    let (program, io) = vertex_program()?;
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_vertex_root_with(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
        &widths(),
    )?)
}

fn compile_fragment() -> Result<SpirvModule> {
    let mut words = Vec::new();
    for row in 0..ROWS as u32 {
        for chan in 0..4 {
            // v_interp_mov_f32 v(4 row + chan), p0, attr(row).chan
            words.push(vintrp(2, 4 * row + chan, row, chan, 2));
        }
    }
    for row in 0..ROWS as u32 {
        let v = 4 * row;
        words.extend(exp_inst(
            row,
            0xF,
            [v, v + 1, v + 2, v + 3],
            false,
            row == 3,
        ));
    }
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false)?;
    // The default `ParamWidths`: every row is read as 32-bit, which is the
    // raw view of what the vertex stage wrote.
    Ok(emit_fragment_root(&program, &io, &root, &[])?)
}

fn compile_flat_half_fragment() -> Result<SpirvModule> {
    let mut words = vec![
        vintrp(2, 0, 0, 0, 2), // attr0.x -> [0x0001, 0x7BFF]
        vintrp(2, 1, 0, 1, 2), // attr0.y -> [0xFBFF, 0x03FF]
        vintrp(2, 2, 2, 0, 2), // attr2.x -> [0x7C00, 0xFC00]
        vintrp(2, 3, 2, 1, 2), // attr2.y -> [0x8000, 0x3C00]
        vintrp(2, 4, 3, 0, 2), // attr3.x..w -> 32-bit [0.5, 1.0, 2.0, 4.0]
        vintrp(2, 5, 3, 1, 2),
        vintrp(2, 6, 3, 2, 2),
        vintrp(2, 7, 3, 3, 2),
    ];
    words.extend(exp_inst(0, 0xF, [0, 1, 0, 0], true, false));
    words.extend(exp_inst(1, 0xF, [2, 3, 0, 0], true, false));
    words.extend(exp_inst(2, 0xF, [4, 5, 6, 7], false, true));
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root_with(
        &program,
        &io,
        &root,
        &[],
        &widths(),
    )?)
}

fn run_flat_half_mov(
    gpu: &dyn HostGpu,
    sig: gantry_host_api::RootSignatureId,
    vs: &SpirvModule,
    vbuf: gantry_host_api::BufferId,
    vbytes_len: u64,
) -> Result<usize> {
    let fs = compile_flat_half_fragment()?;
    let elements = [VertexElement::new(0, 0, 0, VertexFormat::Float32x2)];
    let target_formats = [
        Format::R16G16B16A16Float,
        Format::R16G16B16A16Float,
        Format::R32G32B32A32Float,
    ];
    let targets: Vec<RenderTargetState> = target_formats
        .iter()
        .map(|&f| RenderTargetState::new(f))
        .collect();
    let pipeline = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: &elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let mut textures = Vec::new();
    let mut views = Vec::new();
    for &fmt in &target_formats {
        let t = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            fmt,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))?;
        views.push(gpu.create_texture_view(&TextureViewDesc::level_zero(t, fmt))?);
        textures.push(t);
    }
    let half_bytes = u64::from(SIZE * SIZE * 8);
    let f32_bytes = u64::from(SIZE * SIZE * 16);
    let total_bytes = 2 * half_bytes + f32_bytes;
    let readback = gpu.create_buffer(
        &BufferDesc::new(total_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    let to_target: Vec<Barrier> = textures
        .iter()
        .map(|&t| {
            Barrier::texture(
                t,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            )
        })
        .collect();
    gpu.barriers(list, &to_target)?;
    let attach: Vec<ColorAttachment> = views
        .iter()
        .map(|&v| ColorAttachment::clear(v, [0.0; 4]))
        .collect();
    gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
    let side = SIZE as f32;
    gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(list, pipeline)?;
    gpu.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 8,
            size: vbytes_len,
        }],
    )?;
    gpu.draw(list, DrawArgs::new(3))?;
    gpu.end_render_pass(list)?;
    let mut to_copy: Vec<Barrier> = textures
        .iter()
        .map(|&t| {
            Barrier::texture(
                t,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            )
        })
        .collect();
    to_copy.push(Barrier::buffer(
        readback,
        ResourceState::Common,
        ResourceState::CopyDest,
    ));
    gpu.barriers(list, &to_copy)?;
    for (idx, (&t, &(buf_off, pitch))) in textures
        .iter()
        .zip(&[
            (0u64, 8 * SIZE),
            (half_bytes, 8 * SIZE),
            (2 * half_bytes, 16 * SIZE),
        ])
        .enumerate()
    {
        let _ = idx;
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: buf_off,
                row_pitch: pitch,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: t,
                    subresource: colour,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(SIZE, SIZE),
            },
        )?;
    }
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut bytes = vec![0u8; total_bytes as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, total_bytes)?;
        win.read(0, &mut bytes)?;
        gpu.unmap_buffer(win);
    }
    let mut checked = 0usize;
    let pixels = (SIZE * SIZE) as usize;
    for (rt, want) in [(0usize, CONSTANTS), (1usize, EXTRAS)] {
        let rt_base = rt * half_bytes as usize;
        for px in 0..pixels {
            for (c, &w) in want.iter().enumerate() {
                let at = rt_base + px * 8 + c * 2;
                let got = u32::from(u16::from_le_bytes(bytes[at..at + 2].try_into()?));
                ensure!(
                    got == w,
                    "F3 flat half mov rt{rt} component {c} at pixel {px}: {got:#06x}, expected {w:#06x}"
                );
                checked += 1;
            }
        }
    }
    let rt2_base = (2 * half_bytes) as usize;
    for px in 0..pixels {
        for (c, &wf) in FLOATS.iter().enumerate() {
            let at = rt2_base + px * 16 + c * 4;
            let got = u32::from_le_bytes(bytes[at..at + 4].try_into()?);
            let w = wf.to_bits();
            ensure!(
                got == w,
                "F3 flat float rt2 component {c} at pixel {px}: {got:#010x}, expected {w:#010x}"
            );
            checked += 1;
        }
    }
    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    for (&v, &t) in views.iter().zip(&textures) {
        gpu.destroy_texture_view(v);
        gpu.destroy_texture(t);
    }
    gpu.destroy_graphics_pipeline(pipeline);
    Ok(checked)
}

fn expected(row: usize) -> [u32; 4] {
    match row {
        0 | 1 => CONSTANTS.map(widen),
        2 => EXTRAS.map(widen),
        _ => FLOATS.map(f32::to_bits),
    }
}

/// Each refusal of RFC 0015 sections 8 and 11 that needs no device.
fn check_refusals() -> Result<usize> {
    fn what(r: Result<SpirvModule, ShaderError>) -> Result<&'static str> {
        match r {
            Err(ShaderError::Unsupported { what, .. }) => Ok(what),
            Err(e) => Err(anyhow!("expected a refusal, got {e}")),
            Ok(_) => Err(anyhow!("expected a refusal, got a module")),
        }
    }
    let root = RootBlock::layout(&[], false)?;
    let emit = |words: &[u32], w: &ParamWidths| -> Result<&'static str> {
        let mut words = words.to_vec();
        words.push(S_ENDPGM);
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let program = build(&code, false, 1)?;
        let io = Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        what(emit_vertex_root_with(
            &program,
            &io,
            &root,
            &[],
            VertexOptions::default(),
            w,
        ))
    };
    let half = ParamWidths::with_half_rows([1]);
    let mut n = 0;
    for (words, w, want) in [
        (
            exp_inst(33, 0xF, [0, 1, 0, 0], true, false),
            ParamWidths::default(),
            "16-bit export on a 32-bit row",
        ),
        (
            exp_inst(33, 0x7, [0, 1, 0, 0], false, false),
            half.clone(),
            "16-bit row dword",
        ),
        (
            exp_inst(33, 0x1, [0, 1, 0, 0], true, false),
            half.clone(),
            "compressed export enable",
        ),
        (
            exp_inst(12, 0xF, [0, 1, 0, 0], true, false),
            half.clone(),
            "compressed export",
        ),
    ] {
        let got = emit(&words, &w)?;
        ensure!(got == want, "refusal `{got}`, expected `{want}`");
        n += 1;
    }
    ensure!(
        check_param_link(&half, &half, &[0, 1]).is_ok()
            && check_param_link(&half, &ParamWidths::default(), &[0]).is_ok(),
        "matching widths and an unread row must link"
    );
    let mismatch = check_param_link(&half, &ParamWidths::default(), &[0, 1]);
    ensure!(
        matches!(
            mismatch,
            Err(ShaderError::Unsupported {
                what: "param width mismatch",
                ..
            })
        ),
        "expected `param width mismatch`, got {mismatch:?}"
    );
    Ok(n + 1)
}

pub fn run(device: Option<usize>, validation: bool, native: bool) -> Result<()> {
    let refusals = check_refusals()?;
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let host = VkHost::new(context)?;
    let vs = compile_vertex()?;
    let fs = compile_fragment()?;
    let gpu: &dyn HostGpu = &host;
    let format = Format::R32G32B32A32Float;
    let colour = SubresourceRange::single(TextureAspect::Color);

    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let elements = [VertexElement::new(0, 0, 0, VertexFormat::Float32x2)];
    let targets = [RenderTargetState::new(format); ROWS];
    let pipeline = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: &elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    // One triangle that covers the whole target.
    let verts: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
    let vbytes: Vec<u8> = verts.iter().flat_map(|f| f.to_le_bytes()).collect();
    let vbuf = gpu.create_buffer(
        &BufferDesc::new(vbytes.len() as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(vbuf, 0, vbytes.len() as u64)?;
        w.write(0, &vbytes)?;
        gpu.unmap_buffer(w);
    }

    let mut textures = Vec::new();
    let mut views = Vec::new();
    for _ in 0..ROWS {
        let t = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            format,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))?;
        views.push(gpu.create_texture_view(&TextureViewDesc::level_zero(t, format))?);
        textures.push(t);
    }
    let target_bytes = u64::from(SIZE * SIZE * PIXEL_BYTES);
    let readback = gpu.create_buffer(
        &BufferDesc::new(target_bytes * ROWS as u64, BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    let to_target: Vec<Barrier> = textures
        .iter()
        .map(|&t| {
            Barrier::texture(
                t,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            )
        })
        .collect();
    gpu.barriers(list, &to_target)?;
    let attach: Vec<ColorAttachment> = views
        .iter()
        .map(|&v| ColorAttachment::clear(v, [0.0; 4]))
        .collect();
    gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
    let side = SIZE as f32;
    gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(list, pipeline)?;
    gpu.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 8,
            size: vbytes.len() as u64,
        }],
    )?;
    gpu.draw(list, DrawArgs::new(3))?;
    gpu.end_render_pass(list)?;
    let mut to_copy: Vec<Barrier> = textures
        .iter()
        .map(|&t| {
            Barrier::texture(
                t,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            )
        })
        .collect();
    to_copy.push(Barrier::buffer(
        readback,
        ResourceState::Common,
        ResourceState::CopyDest,
    ));
    gpu.barriers(list, &to_copy)?;
    for (row, &t) in textures.iter().enumerate() {
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: readback,
                buffer_offset: row as u64 * target_bytes,
                row_pitch: PIXEL_BYTES * SIZE,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: t,
                    subresource: colour,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(SIZE, SIZE),
            },
        )?;
    }
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut bytes = vec![0u8; (target_bytes * ROWS as u64) as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, bytes.len() as u64)?;
        win.read(0, &mut bytes)?;
        gpu.unmap_buffer(win);
    }
    let mut components = 0;
    for row in 0..ROWS {
        let want = expected(row);
        for pixel in 0..(SIZE * SIZE) as usize {
            let base = row * (target_bytes as usize) + pixel * PIXEL_BYTES as usize;
            for (c, &w) in want.iter().enumerate() {
                let at = base + 4 * c;
                let got = u32::from_le_bytes(bytes[at..at + 4].try_into()?);
                ensure!(
                    got == w,
                    "row {row} component {c} at pixel {pixel}: {got:#010x}, expected {w:#010x}"
                );
                components += 1;
            }
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    for (&v, &t) in views.iter().zip(&textures) {
        gpu.destroy_texture_view(v);
        gpu.destroy_texture(t);
    }
    let flat_half_mov = run_flat_half_mov(gpu, sig, &vs, vbuf, vbytes.len() as u64)?;
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    let interpolation = crate::f16interp::run(gpu)?;
    let split = crate::f16split::run_vertex(gpu)?;
    // F4: the native 16-bit interface on a second device over the same
    // physical device; the host's instance validates it too.
    let native = if native {
        Some(crate::f16native::run(host.context())?)
    } else {
        None
    };
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    let hex = |v: &[u32]| {
        v.iter()
            .map(|x| format!("{x:#x}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let native = native.map_or(String::new(), |n| format!(" | {n}"));
    println!(
        "device: {device_name} | gfxstage --f16io (RFC 0015 F1, F2, F3, #363 split half rows) PASS | F1: {components} f32 components exact: compressed and packed halves [{}] -> [{}], extras [{}] -> [{}], a 32-bit row alongside, {refusals} refusals by name | F3 flat half mov: {flat_half_mov} components exact | {interpolation} | {split}{native}",
        hex(&CONSTANTS),
        hex(&expected(0)),
        hex(&EXTRAS),
        hex(&expected(2))
    );
    Ok(())
}
