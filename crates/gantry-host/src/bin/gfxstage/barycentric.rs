//! `gfxstage --barycentric`: raw reads of perspective-centre barycentrics
//! `(i, j)` via `BaryCoordKHR` (issue #373) and opt-in `PerVertexKHR` lowering
//! for unpaired `v_interp_p1_*` and `v_interp_p1lv_f16` (issue #448) on
//! `--device N --validation`.
//!
//! Pass 1 draws:
//! 1. `TriangleList` in three orientations and vertex orders (CCW, CW, rotated);
//! 2. `TriangleStrip` across both even (`t = 0`) and odd (`t = 1`) triangles;
//! 3. `LineList` and `LineStrip` segments;
//!
//! Each draw combines `v_interp_mov_f32` (`p0`, provoking vertex) flat inputs
//! `(P0, P1 - P0, P2 - P0)` with raw perspective-centre `(i, j)` to compute
//! `P0 + i * (P1 - P0) + j * (P2 - P0)` manually (`mrt0`) and compares every
//! covered pixel against hardware `v_interp_p1_f32` / `v_interp_p2_f32`
//! interpolation (`mrt1`) in `R32G32B32A32Float` targets.
//!
//! Pass 2 draws a full-target triangle verifying `PerVertexKHR` lowering
//! (`ParamWidths::with_half_rows([1]).with_raw_barycentrics(true)`):
//! - `R`: direct `v_interp_p1_f32` (`P0 + (P1 - P0) * i`, no `p2`);
//! - `G`: `v_interp_p1_f32 -> v_add_f32(+0.25) -> v_interp_p2_f32`;
//! - `B`: `v_interp_p1lv_f16` (`src2 = 0.5h`) `-> v_interp_p2_f16 -> v_cvt_f32_f16`.
//!
//! Also verifies default-off refusals (`"raw barycentric read"`,
//! `"unpaired interp p1"`, `"interp p1lv"`).

use anyhow::{ensure, Result};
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
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::{build, Reg, Value};
use gfx10_spv::spirv::{
    emit_fragment_root, emit_fragment_root_with, emit_vertex_root, emit_vertex_root_with,
    ParamWidths, RootBlock, SpirvModule, VertexOptions,
};
use gfx10_spv::ShaderError;

const SIZE: u32 = 64;
const CLEAR: [f32; 4] = [-999.0, -999.0, -999.0, 0.0];
const DEADLINE_NS: u64 = 10_000_000_000;
const S_ENDPGM: u32 = 0xBF81_0000;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn exp_inst(target: u32, en: u32, v: [u32; 4], done: bool, vm: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((vm as u32) << 12) | ((done as u32) << 11) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

fn input_of(program: &gfx10_spv::ir::Program, reg: Reg) -> Result<Value> {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .ok_or_else(|| anyhow::anyhow!("missing program input {reg:?}"))
}

fn compile_vertex() -> Result<SpirvModule> {
    // v0,v1 = pos.xy (attr0)
    // v2,v3,v4,v5 = attr1 (interpolated value, weight_p1, weight_p2, unused)
    // v6,v7,v8,v9 = attr2 (flat P0, P1-P0, P2-P0, unused)
    let mut words = vec![
        vop1(0x01, 10, 128), // v10 = 0.0
        vop1(0x01, 11, 242), // v11 = 1.0
    ];
    words.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 10, 11], true, false)); // pos0
    words.extend_from_slice(&exp_inst(32, 0xF, [2, 3, 4, 5], false, false)); // param0
    words.extend_from_slice(&exp_inst(33, 0xF, [6, 7, 8, 9], false, false)); // param1
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let mut inputs = Vec::new();
    for (r, row, channel) in [
        (0, 0, 0),
        (1, 0, 1),
        (2, 1, 0),
        (3, 1, 1),
        (4, 1, 2),
        (5, 1, 3),
        (6, 2, 0),
        (7, 2, 1),
        (8, 2, 2),
        (9, 2, 3),
    ] {
        inputs.push((
            input_of(&program, Reg::V(r))?,
            Input::Attribute { row, channel },
        ));
    }
    let io = Io {
        inputs,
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
        VertexOptions::default(),
    )?)
}

fn fragment_program_and_io() -> Result<(gfx10_spv::ir::Program, Io, RootBlock)> {
    // v0, v1 = PerspectiveCenter (i, j)
    // Hardware-interpolated attr0.x,y,z -> v2, v3, v4
    // Flat provoking-vertex attr1.x,y,z (P0, P1-P0, P2-P0) -> v5, v6, v7
    // Manual: v8 = v5 + v0 * v6 + v1 * v7 (using v_fmac_f32 accumulator)
    // mrt0: (v8, v0, v1, 1.0)
    // mrt1: (v2, v3, v4, 1.0)
    let mut words = vec![
        vintrp(0, 2, 0, 0, 0),     // v2 = p1(attr0.x)
        vintrp(1, 2, 0, 0, 1),     // v2 = p2(attr0.x)
        vintrp(0, 3, 0, 1, 0),     // v3 = p1(attr0.y)
        vintrp(1, 3, 0, 1, 1),     // v3 = p2(attr0.y)
        vintrp(0, 4, 0, 2, 0),     // v4 = p1(attr0.z)
        vintrp(1, 4, 0, 2, 1),     // v4 = p2(attr0.z)
        vintrp(2, 5, 1, 0, 2),     // v5 = mov p0(attr1.x)
        vintrp(2, 6, 1, 1, 2),     // v6 = mov p0(attr1.y)
        vintrp(2, 7, 1, 2, 2),     // v7 = mov p0(attr1.z)
        vop1(0x01, 8, 256 + 5),    // v8 = v5 (P0)
        vop2(0x2B, 8, 256 + 0, 6), // v_fmac_f32 v8, v0, v6 (+ i * (P1 - P0))
        vop2(0x2B, 8, 256 + 1, 7), // v_fmac_f32 v8, v1, v7 (+ j * (P2 - P0))
        vop1(0x01, 9, 242),        // v9 = 1.0
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [8, 0, 1, 9], false, true)); // mrt0
    words.extend_from_slice(&exp_inst(1, 0xF, [2, 3, 4, 9], true, true)); // mrt1
    words.push(S_ENDPGM);

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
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
    Ok((program, io, root))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Vertex {
    pos: [f32; 2],
    attr0: [f32; 4],
    flat_p: [f32; 4],
}

fn vertex_bytes(verts: &[Vertex]) -> Vec<u8> {
    verts
        .iter()
        .flat_map(|v| {
            v.pos
                .iter()
                .chain(&v.attr0)
                .chain(&v.flat_p)
                .flat_map(|f| f.to_le_bytes())
        })
        .collect()
}

struct Readback {
    covered: usize,
    max_val_diff: f32,
    max_ij_diff: f32,
}

fn draw_and_compare(
    gpu: &dyn HostGpu,
    pipe: gantry_host_api::GraphicsPipelineId,
    verts: &[Vertex],
    check_ij: bool,
    label: &str,
) -> Result<Readback> {
    let format = Format::R32G32B32A32Float;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let bytes = vertex_bytes(verts);
    let vbuf = gpu.create_buffer(
        &BufferDesc::new(bytes.len() as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(vbuf, 0, bytes.len() as u64)?;
        w.write(0, &bytes)?;
        gpu.unmap_buffer(w);
    }

    let make_rt = || -> Result<(
        gantry_host_api::TextureId,
        gantry_host_api::TextureViewId,
        gantry_host_api::BufferId,
    )> {
        let tex = gpu.create_texture(&TextureDesc::texture_2d(
            SIZE,
            SIZE,
            format,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))?;
        let view = gpu.create_texture_view(&TextureViewDesc::level_zero(tex, format))?;
        let rb = gpu.create_buffer(
            &BufferDesc::new(u64::from(SIZE * SIZE * 16), BufferUsage::STAGING)
                .in_memory(MemoryClass::Readback),
        )?;
        Ok((tex, view, rb))
    };
    let (rt0, view0, rb0) = make_rt()?;
    let (rt1, view1, rb1) = make_rt()?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                rt0,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            ),
            Barrier::texture(
                rt1,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            ),
        ],
    )?;
    let attach = [
        ColorAttachment::clear(view0, CLEAR),
        ColorAttachment::clear(view1, CLEAR),
    ];
    gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
    let side = SIZE as f32;
    gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(list, pipe)?;
    gpu.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 40,
            size: bytes.len() as u64,
        }],
    )?;
    gpu.draw(list, DrawArgs::new(verts.len() as u32))?;
    gpu.end_render_pass(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                rt0,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                rt1,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ),
            Barrier::buffer(rb0, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(rb1, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    for (tex, buf) in [(rt0, rb0), (rt1, rb1)] {
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: buf,
                buffer_offset: 0,
                row_pitch: SIZE * 16,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex,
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

    let read_f32s = |buf| -> Result<Vec<[f32; 4]>> {
        let byte_len = (SIZE * SIZE * 16) as usize;
        let mut raw = vec![0u8; byte_len];
        let mut w = gpu.map_buffer(buf, 0, byte_len as u64)?;
        w.read(0, &mut raw)?;
        gpu.unmap_buffer(w);
        Ok(raw
            .chunks_exact(16)
            .map(|c| {
                [
                    f32::from_le_bytes(c[0..4].try_into().unwrap()),
                    f32::from_le_bytes(c[4..8].try_into().unwrap()),
                    f32::from_le_bytes(c[8..12].try_into().unwrap()),
                    f32::from_le_bytes(c[12..16].try_into().unwrap()),
                ]
            })
            .collect())
    };
    let p0 = read_f32s(rb0)?;
    let p1 = read_f32s(rb1)?;

    let mut covered = 0usize;
    let mut max_val_diff = 0.0f32;
    let mut max_ij_diff = 0.0f32;
    for (idx, (a, b)) in p0.iter().zip(&p1).enumerate() {
        ensure!(
            a[3] == b[3],
            "{label} pixel {idx}: coverage mismatch mrt0={a:?} mrt1={b:?}"
        );
        if a[3] == 0.0 {
            continue;
        }
        covered += 1;
        let val_diff = (a[0] - b[0]).abs();
        max_val_diff = max_val_diff.max(val_diff);
        ensure!(
            val_diff <= 1e-4,
            "{label} pixel {idx} ({}, {}): manual={a:?} hw={b:?} val_diff={val_diff}",
            idx as u32 % SIZE,
            idx as u32 / SIZE
        );
        if check_ij {
            let i_diff = (a[1] - b[1]).abs();
            let j_diff = (a[2] - b[2]).abs();
            max_ij_diff = max_ij_diff.max(i_diff).max(j_diff);
            ensure!(
                i_diff <= 1e-4 && j_diff <= 1e-4,
                "{label} pixel {idx} ({}, {}): manual={a:?} hw={b:?} ij_diffs=({i_diff}, {j_diff})",
                idx as u32 % SIZE,
                idx as u32 / SIZE
            );
        }
    }
    ensure!(covered > 0, "{label}: no covered pixels");

    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    for (tex, view, rb) in [(rt0, view0, rb0), (rt1, view1, rb1)] {
        gpu.destroy_buffer(rb);
        gpu.destroy_texture_view(view);
        gpu.destroy_texture(tex);
    }
    gpu.destroy_buffer(vbuf);
    Ok(Readback {
        covered,
        max_val_diff,
        max_ij_diff,
    })
}

pub fn run(device: Option<usize>, validation: bool) -> Result<()> {
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let host = VkHost::new(context)?;
    if !host.features().fragment_shader_barycentric {
        println!(
            "SKIPPED: gfxstage --barycentric: device {device_name} lacks VK_KHR_fragment_shader_barycentric"
        );
        drop(host);
        let errors = validation_errors();
        ensure!(errors == 0, "{errors} Vulkan validation error(s)");
        return Ok(());
    }

    let (fs_prog, fs_io, fs_root) = fragment_program_and_io()?;
    match emit_fragment_root(&fs_prog, &fs_io, &fs_root, &[]) {
        Err(ShaderError::Unsupported { what, .. }) => {
            ensure!(
                what == "raw barycentric read",
                "unexpected default refusal: {what}"
            );
        }
        other => anyhow::bail!("expected raw barycentric read refusal, got {other:?}"),
    }
    let widths = ParamWidths::default().with_raw_barycentrics(true);
    let fs = emit_fragment_root_with(&fs_prog, &fs_io, &fs_root, &[], &widths)?;
    let vs = compile_vertex()?;

    let gpu: &dyn HostGpu = &host;
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float32x4),
        VertexElement::new(2, 0, 24, VertexFormat::Float32x4),
    ];
    let targets = [
        RenderTargetState::new(Format::R32G32B32A32Float),
        RenderTargetState::new(Format::R32G32B32A32Float),
    ];
    let make_pipe = |topology: PrimitiveTopology| {
        gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: sig,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
            vertices: &elements,
            topology,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
    };

    // 1. TriangleList: CCW, CW, and rotated/permuted vertex orders.
    let tri_list_pipe = make_pipe(PrimitiveTopology::TriangleList)?;
    let tri_list_verts = [
        // Tri A (CCW): (P0, P1, P2) values (1, 4, 9) -> deltas (3, 8)
        Vertex {
            pos: [-0.9, -0.9],
            attr0: [1.0, 0.0, 0.0, 0.0],
            flat_p: [1.0, 3.0, 8.0, 0.0],
        },
        Vertex {
            pos: [-0.1, -0.9],
            attr0: [4.0, 1.0, 0.0, 0.0],
            flat_p: [1.0, 3.0, 8.0, 0.0],
        },
        Vertex {
            pos: [-0.9, -0.1],
            attr0: [9.0, 0.0, 1.0, 0.0],
            flat_p: [1.0, 3.0, 8.0, 0.0],
        },
        // Tri B (CW): (P0, P1, P2) values (-2, 5, 3) -> deltas (7, 5)
        Vertex {
            pos: [0.1, 0.1],
            attr0: [-2.0, 0.0, 0.0, 0.0],
            flat_p: [-2.0, 7.0, 5.0, 0.0],
        },
        Vertex {
            pos: [0.1, 0.9],
            attr0: [5.0, 1.0, 0.0, 0.0],
            flat_p: [-2.0, 7.0, 5.0, 0.0],
        },
        Vertex {
            pos: [0.9, 0.1],
            attr0: [3.0, 0.0, 1.0, 0.0],
            flat_p: [-2.0, 7.0, 5.0, 0.0],
        },
        // Tri C (rotated): (P0, P1, P2) values (7, 1.5, -3.5) -> deltas (-5.5, -10.5)
        Vertex {
            pos: [0.8, -0.2],
            attr0: [7.0, 0.0, 0.0, 0.0],
            flat_p: [7.0, -5.5, -10.5, 0.0],
        },
        Vertex {
            pos: [0.2, -0.8],
            attr0: [1.5, 1.0, 0.0, 0.0],
            flat_p: [7.0, -5.5, -10.5, 0.0],
        },
        Vertex {
            pos: [0.9, -0.9],
            attr0: [-3.5, 0.0, 1.0, 0.0],
            flat_p: [7.0, -5.5, -10.5, 0.0],
        },
    ];
    let list_rb = draw_and_compare(gpu, tri_list_pipe, &tri_list_verts, true, "TriangleList")?;

    // 2. TriangleStrip: even (t=0) and odd (t=1) triangles.
    // On odd triangle t=1 with provoking vertex V1:
    // Vulkan (triStripVertexOrderIndependentOfProvokingVertex=false, FIRST_VERTEX)
    // orders (A, B, C) = (V1, V3, V2), matching hardware (P0, P1, P2) = (V1, V3, V2).
    // For attr0.y / attr0.z we test val against manual P0 + i*(P1-P0) + j*(P2-P0)
    // and check the strip vertex order explicitly.
    let strip_verts = [
        // V0 (provoking for t=0: (V0, V1, V2), values 1, 3, 7 -> deltas 2, 6)
        Vertex {
            pos: [-0.8, -0.8],
            attr0: [1.0, 0.0, 0.0, 0.0],
            flat_p: [1.0, 2.0, 6.0, 0.0],
        },
        // V1 (provoking for t=1: (V1, V3, V2), values 3, 15, 7 -> deltas 12, 4)
        Vertex {
            pos: [0.0, -0.8],
            attr0: [3.0, 1.0, 0.0, 0.0],
            flat_p: [3.0, 12.0, 4.0, 0.0],
        },
        // V2
        Vertex {
            pos: [-0.8, 0.8],
            attr0: [7.0, 0.0, 1.0, 0.0],
            flat_p: [0.0; 4],
        },
        // V3
        Vertex {
            pos: [0.8, 0.8],
            attr0: [15.0, 1.0, 0.0, 0.0],
            flat_p: [0.0; 4],
        },
    ];
    let strip_rb = if host.context().features.barycentric_tri_strip_independent {
        // Verify VkHost refuses TriangleStrip when triStripVertexOrderIndependentOfProvokingVertex is true.
        match make_pipe(PrimitiveTopology::TriangleStrip) {
            Err(gantry_host_api::GpuError::Unsupported(what)) => {
                ensure!(
                    what == "barycentric triangle strip vertex order",
                    "unexpected strip refusal: {what}"
                );
            }
            other => anyhow::bail!("expected strip refusal, got {other:?}"),
        }
        Readback {
            covered: 0,
            max_val_diff: 0.0,
            max_ij_diff: 0.0,
        }
    } else {
        let tri_strip_pipe = make_pipe(PrimitiveTopology::TriangleStrip)?;
        let rb = draw_and_compare(gpu, tri_strip_pipe, &strip_verts, false, "TriangleStrip")?;
        gpu.destroy_graphics_pipeline(tri_strip_pipe);
        rb
    };

    // 3. LineList & LineStrip: BaryCoordKHR = (1 - t, t, 0), matching (P0, P1, P2) = (V0, V1, _).
    let line_list_pipe = make_pipe(PrimitiveTopology::LineList)?;
    let line_verts = [
        Vertex {
            pos: [-0.8, 0.0],
            attr0: [2.0, 0.0, 0.0, 0.0],
            flat_p: [2.0, 6.0, 99.0, 0.0],
        },
        Vertex {
            pos: [0.8, 0.5],
            attr0: [8.0, 1.0, 0.0, 0.0],
            flat_p: [0.0; 4],
        },
    ];
    let line_list_rb = draw_and_compare(gpu, line_list_pipe, &line_verts, true, "LineList")?;

    let line_strip_pipe = make_pipe(PrimitiveTopology::LineStrip)?;
    let line_strip_verts = [
        Vertex {
            pos: [-0.7, -0.5],
            attr0: [1.0, 0.0, 0.0, 0.0],
            flat_p: [1.0, 4.0, 99.0, 0.0],
        },
        Vertex {
            pos: [0.0, 0.2],
            attr0: [5.0, 1.0, 0.0, 0.0],
            flat_p: [5.0, -3.0, 99.0, 0.0],
        },
        Vertex {
            pos: [0.7, -0.4],
            attr0: [2.0, 0.0, 0.0, 0.0],
            flat_p: [0.0; 4],
        },
    ];
    let line_strip_rb =
        draw_and_compare(gpu, line_strip_pipe, &line_strip_verts, false, "LineStrip")?;

    // 4. PointList (when maintenance5 supplies the default PointSize = 1.0):
    // BaryCoordKHR = (1, 0, 0), matching (i, j) = (0, 0) and P0.
    let point_px = if host.context().features.maintenance5 {
        let point_pipe = make_pipe(PrimitiveTopology::PointList)?;
        let point_verts = [Vertex {
            pos: [0.0, 0.0],
            attr0: [4.5, 0.0, 0.0, 0.0],
            flat_p: [4.5, 99.0, 77.0, 0.0],
        }];
        let rb = draw_and_compare(gpu, point_pipe, &point_verts, true, "PointList")?;
        ensure!(
            rb.max_val_diff == 0.0 && rb.max_ij_diff == 0.0,
            "PointList non-exact diff: val={} ij={}",
            rb.max_val_diff,
            rb.max_ij_diff
        );
        gpu.destroy_graphics_pipeline(point_pipe);
        rb.covered
    } else {
        0
    };

    gpu.destroy_graphics_pipeline(line_strip_pipe);
    gpu.destroy_graphics_pipeline(line_list_pipe);
    gpu.destroy_graphics_pipeline(tri_list_pipe);

    let (pv_covered, pv_max_diff) = run_per_vertex_pass(gpu, sig)?;
    let (copy_covered, copy_max_diff, custom_covered, custom_max_diff) =
        run_copy_and_custom_pass(gpu, sig)?;

    gpu.destroy_root_signature(sig);
    drop(host);

    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");

    println!(
        "device: {device_name} | gfxstage --barycentric PASS | list_px={} list_diff={:.2e}/{:.2e} strip_px={} strip_diff={:.2e} line_px={}+{} line_diff={:.2e} point_px={} pv_px={} pv_diff={:.2e} copy_px={} copy_diff={:.2e} custom_px={} custom_diff={:.2e}",
        list_rb.covered,
        list_rb.max_val_diff,
        list_rb.max_ij_diff,
        strip_rb.covered,
        strip_rb.max_val_diff,
        line_list_rb.covered,
        line_strip_rb.covered,
        line_list_rb.max_val_diff.max(line_strip_rb.max_val_diff),
        point_px,
        pv_covered,
        pv_max_diff,
        copy_covered,
        copy_max_diff,
        custom_covered,
        custom_max_diff,
    );
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PvVertex {
    pos: [f32; 2],
    attr0: [f32; 4],
    half_bits: u32,
}

fn pv_p1lv(vdst: u32, attr: u32, chan: u32, word: u32, vi: u32, vs2: u32) -> [u32; 2] {
    [
        0xD743_0000 | vdst,
        (attr | (chan << 6) | (word << 8)) | ((256 + vi) << 9) | ((256 + vs2) << 18),
    ]
}

fn pv_p2h(vdst: u32, attr: u32, chan: u32, word: u32, vj: u32, vp1: u32, high: bool) -> [u32; 2] {
    [
        0xD75A_0000 | (u32::from(high) << 14) | vdst,
        (attr | (chan << 6) | (word << 8)) | ((256 + vj) << 9) | ((256 + vp1) << 18),
    ]
}

fn compile_per_vertex_vertex(widths: &ParamWidths) -> Result<SpirvModule> {
    let mut words = vec![
        vop1(0x01, 10, 128), // v10 = 0.0
        vop1(0x01, 11, 242), // v11 = 1.0
    ];
    words.extend_from_slice(&exp_inst(32, 0xF, [2, 3, 4, 5], false, false)); // param0 (f32)
    words.extend_from_slice(&[
        0xF800_0400 | (33 << 4) | 0xF,
        6, // exp param1 [v6, 0] compr=1 (half row 1)
    ]);
    words.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 10, 11], true, false)); // pos0
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let mut inputs = Vec::new();
    for (r, row, channel) in [
        (0, 0, 0),
        (1, 0, 1),
        (2, 1, 0),
        (3, 1, 1),
        (4, 1, 2),
        (5, 1, 3),
        (6, 2, 0),
    ] {
        inputs.push((
            input_of(&program, Reg::V(r))?,
            Input::Attribute { row, channel },
        ));
    }
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_vertex_root_with(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
        widths,
    )?)
}

fn per_vertex_fragment_program_and_io() -> Result<(gfx10_spv::ir::Program, Io, RootBlock)> {
    // v0, v1 = PerspectiveCenter (i, j)
    // R (v2): direct v_interp_p1_f32 (no p2) -> P0 + (P1 - P0) * i
    // G (v3): v_interp_p1_f32 -> v_add_f32(+0.25) -> v_interp_p2_f32
    // B (v4): v_interp_p1lv_f16 (src2 = 0.5h) -> v_interp_p2_f16 -> v_cvt_f32_f16
    // A (v5): 1.0
    let mut words = vec![
        vintrp(0, 2, 0, 0, 0), // v2 = p1(attr0.x)
        vintrp(0, 3, 0, 1, 0), // v3 = p1(attr0.y)
        vop2(0x03, 3, 255, 3), // v_add_f32 v3, 0.25, v3
        0x3E80_0000,           // literal 0.25f32
        vintrp(1, 3, 0, 1, 1), // v3 = p2(attr0.y)
        vop1(0x01, 7, 255),    // v7 = { 0.5h, 0.5h }
        0x3800_3800,
    ];
    words.extend_from_slice(&pv_p1lv(4, 1, 0, 0, 0, 7));
    words.extend_from_slice(&pv_p2h(4, 1, 0, 0, 1, 4, false));
    words.push(vop1(0x0B, 4, 256 + 4)); // v_cvt_f32_f16 v4, v4
    words.push(vop1(0x01, 5, 242)); // v5 = 1.0
    words.extend_from_slice(&exp_inst(0, 0xF, [2, 3, 4, 5], true, true)); // mrt0
    words.push(S_ENDPGM);

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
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
    Ok((program, io, root))
}

fn draw_pv_triangle(
    gpu: &dyn HostGpu,
    sig: gantry_host_api::RootSignatureId,
    vs: &SpirvModule,
    fs: &SpirvModule,
) -> Result<Vec<f32>> {
    let elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float32x4),
        VertexElement::new(2, 0, 24, VertexFormat::Float32),
    ];
    let targets = [RenderTargetState::new(Format::R32G32B32A32Float)];
    let pipe = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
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

    let verts = [
        PvVertex {
            pos: [-1.0, -1.0],
            attr0: [1.0, 2.0, 0.0, 0.0],
            half_bits: 0x3F80_3C00, // low 16 bits = 1.0h (normal f32 bit carrier)
        },
        PvVertex {
            pos: [3.0, -1.0],
            attr0: [5.0, 6.0, 0.0, 0.0],
            half_bits: 0x3F80_4500, // low 16 bits = 5.0h
        },
        PvVertex {
            pos: [-1.0, 3.0],
            attr0: [9.0, 10.0, 0.0, 0.0],
            half_bits: 0x3F80_4880, // low 16 bits = 9.0h
        },
    ];
    let vbytes: Vec<u8> = verts
        .iter()
        .flat_map(|v| {
            v.pos
                .iter()
                .chain(&v.attr0)
                .flat_map(|f| f.to_le_bytes())
                .chain(v.half_bits.to_le_bytes())
        })
        .collect();
    let vbuf = gpu.create_buffer(
        &BufferDesc::new(vbytes.len() as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(vbuf, 0, vbytes.len() as u64)?;
        w.write(0, &vbytes)?;
        gpu.unmap_buffer(w);
    }

    let format = Format::R32G32B32A32Float;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let rt = gpu.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        format,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let view = gpu.create_texture_view(&TextureViewDesc::level_zero(rt, format))?;
    let rb = gpu.create_buffer(
        &BufferDesc::new(u64::from(SIZE * SIZE * 16), BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
    )?;

    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            rt,
            colour,
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )?;
    let attach = [ColorAttachment::clear(view, CLEAR)];
    gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
    let side = SIZE as f32;
    gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(list, pipe)?;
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
    gpu.draw(list, DrawArgs::new(verts.len() as u32))?;
    gpu.end_render_pass(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                rt,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ),
            Barrier::buffer(rb, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb,
            buffer_offset: 0,
            row_pitch: SIZE * 16,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: rt,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, SIZE),
        },
    )?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut pixels = vec![0.0f32; (SIZE * SIZE * 4) as usize];
    {
        let mut r = gpu.map_buffer(rb, 0, u64::from(SIZE * SIZE * 16))?;
        let mut raw = vec![0u8; (SIZE * SIZE * 16) as usize];
        r.read(0, &mut raw)?;
        gpu.unmap_buffer(r);
        for (dst, src) in pixels.iter_mut().zip(raw.chunks_exact(4)) {
            *dst = f32::from_le_bytes(src.try_into()?);
        }
    }

    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(rb);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(rt);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipe);
    Ok(pixels)
}

fn run_per_vertex_pass(
    gpu: &dyn HostGpu,
    sig: gantry_host_api::RootSignatureId,
) -> Result<(usize, f32)> {
    let (fs_prog, fs_io, fs_root) = per_vertex_fragment_program_and_io()?;
    let half1_off = ParamWidths::with_half_rows([1]);
    match emit_fragment_root_with(&fs_prog, &fs_io, &fs_root, &[], &half1_off) {
        Err(ShaderError::Unsupported { what, .. }) => {
            ensure!(
                matches!(
                    what,
                    "unpaired interp p1" | "interp p1lv" | "raw barycentric read"
                ),
                "unexpected default refusal for per_vertex fragment: {what}"
            );
        }
        other => {
            anyhow::bail!("expected default-off refusal for per_vertex fragment, got {other:?}")
        }
    }
    let widths = half1_off.with_raw_barycentrics(true);
    let vs = compile_per_vertex_vertex(&widths)?;
    let fs = emit_fragment_root_with(&fs_prog, &fs_io, &fs_root, &[], &widths)?;
    let pixels = draw_pv_triangle(gpu, sig, &vs, &fs)?;

    let mut covered = 0usize;
    let mut max_diff = 0.0f32;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let idx = (y * SIZE + x) as usize;
            let px = &pixels[idx * 4..idx * 4 + 4];
            ensure!(
                px[3] == 1.0,
                "PerVertex pass pixel ({x},{y}) uncovered: {px:?}"
            );
            covered += 1;
            let i = (x as f32 + 0.5) / 128.0;
            let j = (y as f32 + 0.5) / 128.0;
            let r_ref = 1.0 + 4.0 * i;
            let g_ref = 2.25 + 4.0 * i + 8.0 * j;
            let b_ref = 0.5 + 4.0 * i + 8.0 * j;
            let diff = (px[0] - r_ref)
                .abs()
                .max((px[1] - g_ref).abs())
                .max((px[2] - b_ref).abs());
            max_diff = max_diff.max(diff);
            ensure!(
                diff <= 1e-4,
                "PerVertex pixel ({x},{y}) mismatch: got={px:?} ref=({r_ref},{g_ref},{b_ref}) diff={diff}"
            );
        }
    }
    ensure!(covered == (SIZE * SIZE) as usize);
    Ok((covered, max_diff))
}

fn copied_barycentric_fragment_program_and_io() -> Result<(gfx10_spv::ir::Program, Io, RootBlock)> {
    let mut words = vec![
        vop1(0x01, 8, 256 + 0), // v_mov_b32 v8, v0 (copy I)
        vop1(0x01, 9, 256 + 1), // v_mov_b32 v9, v1 (copy J)
        vintrp(0, 2, 0, 0, 8),  // v_interp_p1_f32 v2, v8, attr0.x
        vintrp(1, 2, 0, 0, 9),  // v_interp_p2_f32 v2, v9, attr0.x
        vintrp(0, 3, 0, 1, 8),  // v_interp_p1_f32 v3, v8, attr0.y
        vintrp(1, 3, 0, 1, 9),  // v_interp_p2_f32 v3, v9, attr0.y
        vop1(0x01, 4, 128),     // v4 = 0.0
        vop1(0x01, 5, 242),     // v5 = 1.0
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [2, 3, 4, 5], true, true));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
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
    Ok((program, io, root))
}

fn custom_weights_fragment_program_and_io() -> Result<(gfx10_spv::ir::Program, Io, RootBlock)> {
    let mut words = vec![
        vop2(0x08, 8, 240, 0), // v_mul_f32 v8, 0.5, v0
        vop2(0x03, 8, 255, 8), // v_add_f32 v8, 0.125, v8 (I' = 0.5*i + 0.125)
        0x3E00_0000,
        vop2(0x08, 9, 240, 1), // v_mul_f32 v9, 0.5, v1
        vop2(0x03, 9, 255, 9), // v_add_f32 v9, 0.25, v9 (J' = 0.5*j + 0.25)
        0x3E80_0000,
        vintrp(0, 2, 0, 0, 8), // R (v2): p1(attr0.x) with I'
        vintrp(1, 2, 0, 0, 9), // R (v2): p2(attr0.x) with J'
        vintrp(0, 3, 0, 1, 1), // G (v3): p1(attr0.y) with swapped J (v1)
        vintrp(1, 3, 0, 1, 0), // G (v3): p2(attr0.y) with swapped I (v0)
    ];
    words.extend_from_slice(&[
        0xD742_0004,
        1 | ((256 + 8) << 9),
        0xD75A_0004,
        1 | ((256 + 9) << 9) | ((256 + 4) << 18),
    ]);
    words.push(vop1(0x0B, 4, 256 + 4)); // B (v4): v_cvt_f32_f16 v4, v4
    words.push(vop1(0x01, 5, 242)); // A (v5): 1.0
    words.extend_from_slice(&exp_inst(0, 0xF, [2, 3, 4, 5], true, true));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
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
    Ok((program, io, root))
}

fn run_copy_and_custom_pass(
    gpu: &dyn HostGpu,
    sig: gantry_host_api::RootSignatureId,
) -> Result<(usize, f32, usize, f32)> {
    // 1. Copied entry barycentrics without `raw_barycentrics` (zero FragmentBarycentricKHR).
    let (copy_prog, copy_io, copy_root) = copied_barycentric_fragment_program_and_io()?;
    let copy_vs = compile_per_vertex_vertex(&ParamWidths::with_half_rows([1]))?;
    let copy_fs = emit_fragment_root(&copy_prog, &copy_io, &copy_root, &[])?;
    let copy_pixels = draw_pv_triangle(gpu, sig, &copy_vs, &copy_fs)?;
    let mut copy_covered = 0usize;
    let mut copy_max_diff = 0.0f32;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let idx = (y * SIZE + x) as usize;
            let px = &copy_pixels[idx * 4..idx * 4 + 4];
            ensure!(px[3] == 1.0, "Copy pass pixel ({x},{y}) uncovered: {px:?}");
            copy_covered += 1;
            let i = (x as f32 + 0.5) / 128.0;
            let j = (y as f32 + 0.5) / 128.0;
            let r_ref = 1.0 + 4.0 * i + 8.0 * j;
            let g_ref = 2.0 + 4.0 * i + 8.0 * j;
            let diff = (px[0] - r_ref)
                .abs()
                .max((px[1] - g_ref).abs())
                .max(px[2].abs());
            copy_max_diff = copy_max_diff.max(diff);
            ensure!(
                diff <= 1e-4,
                "Copy pass pixel ({x},{y}) mismatch: got={px:?} ref=({r_ref},{g_ref},0) diff={diff}"
            );
        }
    }

    // 2. Custom ALU-computed weights + swapped (J, I) with `raw_barycentrics = true`.
    let (custom_prog, custom_io, custom_root) = custom_weights_fragment_program_and_io()?;
    let half1_off = ParamWidths::with_half_rows([1]);
    match emit_fragment_root_with(&custom_prog, &custom_io, &custom_root, &[], &half1_off) {
        Err(ShaderError::Unsupported {
            what: "interp p1 barycentric",
            ..
        }) => {}
        other => anyhow::bail!("expected interp p1 barycentric refusal, got {other:?}"),
    }
    let widths = half1_off.with_raw_barycentrics(true);
    let custom_vs = compile_per_vertex_vertex(&widths)?;
    let custom_fs = emit_fragment_root_with(&custom_prog, &custom_io, &custom_root, &[], &widths)?;
    let custom_pixels = draw_pv_triangle(gpu, sig, &custom_vs, &custom_fs)?;
    let mut custom_covered = 0usize;
    let mut custom_max_diff = 0.0f32;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let idx = (y * SIZE + x) as usize;
            let px = &custom_pixels[idx * 4..idx * 4 + 4];
            ensure!(
                px[3] == 1.0,
                "Custom weights pixel ({x},{y}) uncovered: {px:?}"
            );
            custom_covered += 1;
            let i = (x as f32 + 0.5) / 128.0;
            let j = (y as f32 + 0.5) / 128.0;
            let i_prime = 0.5 * i + 0.125;
            let j_prime = 0.5 * j + 0.25;
            let r_ref = 1.0 + 4.0 * i_prime + 8.0 * j_prime;
            let g_ref = 2.0 + 4.0 * j + 8.0 * i;
            let b_ref = r_ref;
            let diff = (px[0] - r_ref)
                .abs()
                .max((px[1] - g_ref).abs())
                .max((px[2] - b_ref).abs());
            custom_max_diff = custom_max_diff.max(diff);
            ensure!(
                diff <= 1e-2,
                "Custom weights pixel ({x},{y}) mismatch: got={px:?} ref=({r_ref},{g_ref},{b_ref}) diff={diff}"
            );
        }
    }
    Ok((copy_covered, copy_max_diff, custom_covered, custom_max_diff))
}
