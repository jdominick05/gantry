//! `gfxstage --pos-outputs`: GPU readback proof for opt-in `PositionOutputs`
//! and Vertex / Mesh `exp pos1..pos3` lowering (issues #455, #456) on `--device N --validation`.
//!
//! 1. **ClipDistance + CullDistance** (compacted `pos1`, `PA_CL_VS_OUT_CNTL = 0x0040_0201`):
//!    draws a 2-triangle quad where triangle 0 has `CullDistance[0] = +1.0` and
//!    `ClipDistance[0] = pos.x` (clipping left half `x < 0`), and triangle 1 has
//!    `CullDistance[0] = -1.0` (culling the whole triangle).
//! 2. **PointSize** (`pos1.x`, `PA_CL_VS_OUT_CNTL = 0x0021_0000`):
//!    draws a `PointList` vertex at target center with `PointSize = 4.0` and
//!    verifies rasterized area (`>= 9` shaded pixels).
//! 3. **Layer + ViewportIndex** (RDNA 2 side-bus `pos1.z`, `PA_CL_VS_OUT_CNTL = 0x012C_0000`):
//!    draws 2 triangles into a 2-layer `D2Array` target with 2 viewports/scissors
//!    (left half = VP 0, right half = VP 1) using `pos1.z = (vp << 16) | layer`
//!    plus masked upper/reserved bit noise (`0x00A0_0800`).
//! 4. **Mesh ClipDistance + CullDistance** (`emit_mesh_root_with`, `PA_CL_VS_OUT_CNTL = 0x0040_0201`):
//!    draws the same 2-triangle half-clip + whole-triangle-cull proof via
//!    `VkHost::draw_mesh_tasks`.
//! 5. **Compile-time refusals:** default `None` -> `"vertex export target"` /
//!    `"mesh export target"`, unallocated slot -> `"vertex export target"` /
//!    `"mesh export target"`, compressed `pos1` -> `"compressed export"` /
//!    `"mesh compressed export"`, unsupported / inconsistent / Layer / Viewport
//!    `PositionOutputs` -> `"vertex output semantic"` / `"mesh output semantic"`.
//!
//! Each GPU subtest prints a named `SKIPPED:` line if the device lacks an
//! optional feature or limit.

use anyhow::{ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DispatchArgs, DrawArgs, Extent3,
    Offset3, RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource,
    VertexBufferView, Viewport,
};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, MeshPipelineDesc, PrimitiveTopology, RasterState,
    RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{BufferId, GraphicsPipelineId, HostGpu, RootSignatureId};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::{build, Reg, Value};
use gfx10_spv::spirv::{
    emit_fragment_root, emit_mesh_root, emit_mesh_root_with, emit_vertex_root,
    emit_vertex_root_with, MeshOptions, MeshShape, MeshTopology, ParamWidths, PosChannel,
    PosSemantic, PositionOutputs, RootBlock, RootShape, SgprBinding, SpirvModule, VertexOptions,
};
use gfx10_spv::ShaderError;

const SIZE: u32 = 64;
const CLEAR_F32: [f32; 4] = [20.0 / 255.0, 28.0 / 255.0, 42.0 / 255.0, 1.0];
const CLEAR_RGBA: [u8; 4] = [20, 28, 42, 255];
const DEADLINE_NS: u64 = 10_000_000_000;
const S_ENDPGM: u32 = 0xBF81_0000;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn exp_inst(
    target: u32,
    en: u32,
    v: [u32; 4],
    compr: bool,
    done: bool,
    vm: bool,
) -> [u32; 2] {
    let w0 = 0xF800_0000
        | ((vm as u32) << 12)
        | ((done as u32) << 11)
        | ((compr as u32) << 10)
        | (target << 4)
        | en;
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

fn clip_cull_vertex() -> Result<SpirvModule> {
    // Mirrored word-for-word in spirv/tests/pos_outputs.rs
    let mut words = vec![vop1(0x01, 3, 128), vop1(0x01, 4, 242)];
    words.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 3, 4], false, true, false));
    words.extend_from_slice(&exp_inst(13, 0x3, [0, 2, 0, 0], false, false, false));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let io = Io {
        inputs: (0..3u8)
            .map(|c| {
                Ok((
                    input_of(&program, Reg::V(c))?,
                    Input::Attribute { row: 0, channel: c },
                ))
            })
            .collect::<Result<Vec<_>>>()?,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(4)], false)?;
    let widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x0040_0201));
    Ok(emit_vertex_root_with(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
        &widths,
    )?)
}

fn point_size_vertex() -> Result<SpirvModule> {
    // Mirrored word-for-word in spirv/tests/pos_outputs.rs
    let mut words = vec![vop1(0x01, 3, 128), vop1(0x01, 4, 242)];
    words.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 3, 4], false, true, false));
    words.extend_from_slice(&exp_inst(13, 0x1, [2, 0, 0, 0], false, false, false));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let io = Io {
        inputs: (0..3u8)
            .map(|c| {
                Ok((
                    input_of(&program, Reg::V(c))?,
                    Input::Attribute { row: 0, channel: c },
                ))
            })
            .collect::<Result<Vec<_>>>()?,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(4)], false)?;
    let widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x0021_0000));
    Ok(emit_vertex_root_with(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
        &widths,
    )?)
}

fn layer_viewport_vertex() -> Result<SpirvModule> {
    // Mirrored word-for-word in spirv/tests/pos_outputs.rs
    let mut words = vec![vop1(0x01, 6, 128), vop1(0x01, 7, 242)];
    words.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 6, 7], false, true, false));
    words.extend_from_slice(&exp_inst(13, 0x4, [0, 0, 2, 0], false, false, false));
    words.extend_from_slice(&exp_inst(32, 0xF, [3, 4, 5, 7], false, false, false));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let inputs = [
        (0u8, 0u8, 0u8),
        (1, 0, 1),
        (2, 1, 0),
        (3, 2, 0),
        (4, 2, 1),
        (5, 2, 2),
    ]
    .into_iter()
    .map(|(r, row, channel)| {
        Ok((
            input_of(&program, Reg::V(r))?,
            Input::Attribute { row, channel },
        ))
    })
    .collect::<Result<Vec<_>>>()?;
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false)?;
    let widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x012C_0000));
    Ok(emit_vertex_root_with(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
        &widths,
    )?)
}

fn solid_color_fragment() -> Result<SpirvModule> {
    // Mirrored word-for-word in spirv/tests/pos_outputs.rs
    let mut words = vec![
        vop1(0x01, 0, 0),
        vop1(0x01, 1, 1),
        vop1(0x01, 2, 2),
        vop1(0x01, 3, 242),
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [0, 1, 2, 3], false, true, true));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let root = RootBlock::layout(&[RootShape::Constants(4)], false)?;
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (2, SgprBinding::Constant { field: 0, dword: 2 }),
    ];
    Ok(emit_fragment_root(
        &program,
        &Io::default(),
        &root,
        &bindings,
    )?)
}

fn flat_color_fragment() -> Result<SpirvModule> {
    // Mirrored word-for-word in spirv/tests/pos_outputs.rs
    let mut words = vec![
        vintrp(2, 0, 0, 0, 2),
        vintrp(2, 1, 0, 1, 2),
        vintrp(2, 2, 0, 2, 2),
        vop1(0x01, 3, 242),
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [0, 1, 2, 3], false, true, true));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_fragment_root(&program, &Io::default(), &root, &[])?)
}

fn clip_cull_mesh() -> Result<SpirvModule> {
    // Mirrored word-for-word in spirv/tests/pos_outputs.rs
    const M0: u32 = 124;
    const ALL_ONES: u32 = 193;
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let mut words = vec![
        sop1(3, M0, 3),
        0xBF90_0009,
        0xD765_0001,
        (128 << 9) | ALL_ONES,
        vop1(1, 2, 129),
        vop2(26, 2, 256 + 1, 2),
        vop1(1, 6, 128),
        vop1(1, 7, 242),
        vop2(27, 3, 128 + 22, 2),
        vopc(0xC5, 128, 3),
        vop2(1, 3, 243, 7),
        vop2(27, 4, 128 + 52, 2),
        vopc(0xC5, 128, 4),
        vop2(1, 4, 243, 7),
        vopc(0xC4, 128 + 3, 1),
        vop2(1, 5, 243, 7),
        vop1(1, 8, 255),
        0x0020_0400,
        vopc(0xC2, 128, 1),
        vop2(1, 8, 255, 8),
        0x0050_1003,
    ];
    words.extend_from_slice(&exp_inst(12, 0xF, [3, 4, 6, 7], false, true, false));
    words.extend_from_slice(&exp_inst(13, 0x3, [3, 5, 0, 0], false, false, false));
    words.extend_from_slice(&exp_inst(20, 0x1, [8, 0, 0, 0], false, false, false));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let root = RootBlock::layout(&[RootShape::Constants(4)], false)?;
    let bindings = [(3, SgprBinding::Constant { field: 0, dword: 3 })];
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 6,
        max_primitives: 2,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let widths = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x0040_0201));
    Ok(emit_mesh_root_with(
        &program,
        &Io::default(),
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
        &widths,
    )?)
}

fn verify_refusals() -> Result<()> {
    let mut words = vec![vop1(0x01, 3, 128), vop1(0x01, 4, 242)];
    words.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 3, 4], false, true, false));
    words.extend_from_slice(&exp_inst(13, 0x1, [2, 0, 0, 0], false, false, false));
    words.push(S_ENDPGM);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let io = Io {
        inputs: (0..3u8)
            .map(|c| {
                Ok((
                    input_of(&program, Reg::V(c))?,
                    Input::Attribute { row: 0, channel: c },
                ))
            })
            .collect::<Result<Vec<_>>>()?,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false)?;

    match emit_vertex_root(&program, &io, &root, &[], VertexOptions::default()) {
        Err(ShaderError::Unsupported { what, .. }) => {
            ensure!(
                what == "vertex export target",
                "unexpected default refusal: {what}"
            );
        }
        other => anyhow::bail!("expected vertex export target refusal, got {other:?}"),
    }

    let empty_pos = ParamWidths::default().with_position_outputs(PositionOutputs::new());
    match emit_vertex_root_with(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
        &empty_pos,
    ) {
        Err(ShaderError::Unsupported { what, .. }) => {
            ensure!(
                what == "vertex export target",
                "unexpected unallocated slot refusal: {what}"
            );
        }
        other => anyhow::bail!("expected vertex export target refusal, got {other:?}"),
    }

    for bad_raw in [1u32 << 17, 1 << 20, 1 << 25, 1 << 16] {
        let bad = ParamWidths::default()
            .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(bad_raw));
        match emit_vertex_root_with(&program, &io, &root, &[], VertexOptions::default(), &bad) {
            Err(ShaderError::Unsupported { what, .. }) => {
                ensure!(
                    what == "vertex output semantic",
                    "unexpected semantic refusal for {bad_raw:#x}: {what}"
                );
            }
            other => anyhow::bail!("expected vertex output semantic refusal, got {other:?}"),
        }
    }

    let mut compr_words = vec![vop1(0x01, 3, 128), vop1(0x01, 4, 242)];
    compr_words.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 3, 4], false, true, false));
    compr_words.extend_from_slice(&exp_inst(13, 0xF, [2, 2, 0, 0], true, false, false));
    compr_words.push(S_ENDPGM);
    let compr_bytes: Vec<u8> = compr_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let compr_prog = build(&compr_bytes, false, 1)?;
    let compr_io = Io {
        inputs: (0..3u8)
            .map(|c| {
                Ok((
                    input_of(&compr_prog, Reg::V(c))?,
                    Input::Attribute { row: 0, channel: c },
                ))
            })
            .collect::<Result<Vec<_>>>()?,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let psize = ParamWidths::default()
        .with_position_outputs(PositionOutputs::from_pa_cl_vs_out_cntl(0x0021_0000));
    match emit_vertex_root_with(
        &compr_prog,
        &compr_io,
        &root,
        &[],
        VertexOptions::default(),
        &psize,
    ) {
        Err(ShaderError::Unsupported { what, .. }) => {
            ensure!(
                what == "compressed export",
                "unexpected compressed pos1 refusal: {what}"
            );
        }
        other => anyhow::bail!("expected compressed export refusal, got {other:?}"),
    }

    // Mesh refusals: default None -> "mesh export target", unallocated -> "mesh export target",
    // Layer / Viewport / PackedLayerViewport / Unsupported -> "mesh output semantic",
    // compressed pos1 -> "mesh compressed export".
    let mut mesh_words = vec![
        0xBE80_0000 | (124 << 16) | (3 << 8),
        0xBF90_0009,
        0xD765_0001,
        (128 << 9) | 193,
        vop1(6, 2, 256 + 1),
        vop1(1, 3, 128),
        vop1(1, 4, 242),
    ];
    mesh_words.extend_from_slice(&exp_inst(12, 0xF, [2, 3, 3, 4], false, true, false));
    mesh_words.extend_from_slice(&exp_inst(13, 0x1, [4, 0, 0, 0], false, false, false));
    mesh_words.push(S_ENDPGM);
    let mesh_bytes: Vec<u8> = mesh_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mesh_prog = build(&mesh_bytes, false, 1)?;
    let mesh_root = RootBlock::layout(&[RootShape::Constants(1)], false)?;
    let mesh_bindings = [(0, SgprBinding::Constant { field: 0, dword: 0 })];
    let mesh_shape = MeshShape {
        group_size: 32,
        max_vertices: 4,
        max_primitives: 1,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    match emit_mesh_root(
        &mesh_prog,
        &Io::default(),
        &mesh_root,
        &mesh_bindings,
        mesh_shape,
        MeshOptions::default(),
    ) {
        Err(ShaderError::Unsupported { what, .. }) => {
            ensure!(
                what == "mesh export target",
                "unexpected default mesh refusal: {what}"
            );
        }
        other => anyhow::bail!("expected mesh export target refusal, got {other:?}"),
    }
    match emit_mesh_root_with(
        &mesh_prog,
        &Io::default(),
        &mesh_root,
        &mesh_bindings,
        mesh_shape,
        MeshOptions::default(),
        &empty_pos,
    ) {
        Err(ShaderError::Unsupported { what, .. }) => {
            ensure!(
                what == "mesh export target",
                "unexpected unallocated mesh refusal: {what}"
            );
        }
        other => anyhow::bail!("expected mesh export target refusal, got {other:?}"),
    }
    for bad_layout in [
        PositionOutputs::from_pa_cl_vs_out_cntl(0x012C_0000),
        PositionOutputs::from_pa_cl_vs_out_cntl(1 << 17),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::Layer),
                PosChannel::Unused,
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
        PositionOutputs::new().with_slot(
            1,
            [
                PosChannel::Scalar(PosSemantic::ViewportIndex),
                PosChannel::Unused,
                PosChannel::Unused,
                PosChannel::Unused,
            ],
        ),
    ] {
        let bad = ParamWidths::default().with_position_outputs(bad_layout);
        match emit_mesh_root_with(
            &mesh_prog,
            &Io::default(),
            &mesh_root,
            &mesh_bindings,
            mesh_shape,
            MeshOptions::default(),
            &bad,
        ) {
            Err(ShaderError::Unsupported { what, .. }) => {
                ensure!(
                    what == "mesh output semantic",
                    "unexpected mesh semantic refusal: {what}"
                );
            }
            other => anyhow::bail!("expected mesh output semantic refusal, got {other:?}"),
        }
    }
    let mut mesh_compr_words = mesh_words[..mesh_words.len() - 3].to_vec();
    mesh_compr_words.extend_from_slice(&exp_inst(13, 0xF, [4, 4, 0, 0], true, false, false));
    mesh_compr_words.push(S_ENDPGM);
    let mesh_compr_bytes: Vec<u8> = mesh_compr_words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let mesh_compr_prog = build(&mesh_compr_bytes, false, 1)?;
    match emit_mesh_root_with(
        &mesh_compr_prog,
        &Io::default(),
        &mesh_root,
        &mesh_bindings,
        mesh_shape,
        MeshOptions::default(),
        &psize,
    ) {
        Err(ShaderError::Unsupported { what, .. }) => {
            ensure!(
                what == "mesh compressed export",
                "unexpected compressed mesh pos1 refusal: {what}"
            );
        }
        other => anyhow::bail!("expected mesh compressed export refusal, got {other:?}"),
    }

    Ok(())
}

fn upload_bytes(gpu: &dyn HostGpu, data: &[u8]) -> Result<BufferId> {
    let buf = gpu.create_buffer(
        &BufferDesc::new(data.len() as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    let mut map = gpu.map_buffer(buf, 0, data.len() as u64)?;
    map.write(0, data)?;
    gpu.unmap_buffer(map);
    Ok(buf)
}

enum DrawInput {
    Vertex {
        vbuf: BufferId,
        vbytes_len: u64,
        stride: u32,
        vertex_count: u32,
    },
    Mesh,
}

fn run_single_layer_draw(
    gpu: &dyn HostGpu,
    pipe: GraphicsPipelineId,
    sig: RootSignatureId,
    push_words: Option<&[u32; 4]>,
    input: DrawInput,
) -> Result<Vec<[u8; 4]>> {
    let tex = gpu.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let view = gpu.create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))?;
    let rb = gpu.create_buffer(
        &BufferDesc::new(u64::from(SIZE * SIZE * 4), BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let color = SubresourceRange::single(TextureAspect::Color);

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            tex,
            color,
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )?;
    gpu.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::clear(view, CLEAR_F32)]),
    )?;
    gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, SIZE as f32, SIZE as f32)])?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(list, pipe)?;
    if let Some(words) = push_words {
        gpu.set_root_constants(list, RootConstants::new(0, words))?;
    }
    match input {
        DrawInput::Vertex {
            vbuf,
            vbytes_len,
            stride,
            vertex_count,
        } => {
            gpu.set_vertex_buffers(
                list,
                0,
                &[VertexBufferView {
                    buffer: vbuf,
                    offset: 0,
                    stride,
                    size: vbytes_len,
                }],
            )?;
            gpu.draw(list, DrawArgs::new(vertex_count))?;
        }
        DrawInput::Mesh => {
            gpu.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))?;
        }
    }
    gpu.end_render_pass(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                tex,
                color,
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
            row_pitch: SIZE * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, SIZE),
        },
    )?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let byte_len = (SIZE * SIZE * 4) as usize;
    let mut raw = vec![0u8; byte_len];
    let mut map = gpu.map_buffer(rb, 0, byte_len as u64)?;
    map.read(0, &mut raw)?;
    gpu.unmap_buffer(map);
    let _ = sig;

    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(rb);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(tex);

    Ok(raw
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect())
}

fn run_clip_cull(
    gpu: &dyn HostGpu,
    device_name: &str,
    ctx: &Context,
    solid_fs: &SpirvModule,
) -> Result<bool> {
    let f = &ctx.features;
    if !(f.shader_clip_distance
        && f.shader_cull_distance
        && f.max_combined_clip_and_cull_distances >= 2)
    {
        println!(
            "SKIPPED: pos-outputs clip/cull: device {device_name} lacks shaderClipDistance/shaderCullDistance/combined>=2"
        );
        return Ok(false);
    }

    let vs = clip_cull_vertex()?;
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    }]))?;
    let elements = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let pipe = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&solid_fs.words),
            "main",
        ),
        vertices: &elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    // Triangle 0: (-1,-1), (1,-1), (1,1) with cull=+1 (upper-right half; clipped at x < 0).
    // Triangle 1: (-1,-1), (1,1), (-1,1) with cull=-1 (culled completely).
    let verts: [[f32; 3]; 6] = [
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
    ];
    let vbytes: Vec<u8> = verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let vbuf = upload_bytes(gpu, &vbytes)?;
    let push = [1.0f32.to_bits(), 0, 0, 0];
    let pixels = run_single_layer_draw(
        gpu,
        pipe,
        sig,
        Some(&push),
        DrawInput::Vertex {
            vbuf,
            vbytes_len: vbytes.len() as u64,
            stride: 12,
            vertex_count: 6,
        },
    )?;

    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipe);
    gpu.destroy_root_signature(sig);

    verify_clip_cull_pixels("clip_cull", &pixels)?;
    Ok(true)
}

fn verify_clip_cull_pixels(label: &str, pixels: &[[u8; 4]]) -> Result<()> {
    let mut drawn = 0usize;
    let mut clipped_or_culled = 0usize;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let px = pixels[(y * SIZE + x) as usize];
            if x < SIZE / 2 {
                ensure!(
                    px == CLEAR_RGBA,
                    "{label}: clipped/culled pixel ({x},{y}) = {px:?}, expected clear {CLEAR_RGBA:?}"
                );
                clipped_or_culled += 1;
            } else if x > y + 1 {
                ensure!(
                    px == [255, 0, 0, 255],
                    "{label}: unclipped pixel ({x},{y}) = {px:?}, expected red"
                );
                drawn += 1;
            } else if y > x + 1 {
                ensure!(
                    px == CLEAR_RGBA,
                    "{label}: culled triangle pixel ({x},{y}) = {px:?}, expected clear {CLEAR_RGBA:?}"
                );
                clipped_or_culled += 1;
            }
        }
    }
    ensure!(
        drawn > 0 && clipped_or_culled > 0,
        "{label}: unexpected coverage drawn={drawn} clear={clipped_or_culled}"
    );
    Ok(())
}

fn run_point_size(
    gpu: &dyn HostGpu,
    device_name: &str,
    ctx: &Context,
    solid_fs: &SpirvModule,
) -> Result<Option<usize>> {
    let f = &ctx.features;
    if !(f.large_points && f.point_size_range[1] >= 4.0) {
        println!(
            "SKIPPED: pos-outputs point-size: device {device_name} lacks largePoints or pointSizeRange[1]>=4.0 (range={:?})",
            f.point_size_range
        );
        return Ok(None);
    }

    let vs = point_size_vertex()?;
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    }]))?;
    let elements = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let pipe = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&solid_fs.words),
            "main",
        ),
        vertices: &elements,
        topology: PrimitiveTopology::PointList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    let vert: [f32; 3] = [0.0, 0.0, 4.0];
    let vbytes: Vec<u8> = vert.iter().flat_map(|f| f.to_le_bytes()).collect();
    let vbuf = upload_bytes(gpu, &vbytes)?;
    let push = [0, 1.0f32.to_bits(), 0, 0];
    let pixels = run_single_layer_draw(
        gpu,
        pipe,
        sig,
        Some(&push),
        DrawInput::Vertex {
            vbuf,
            vbytes_len: vbytes.len() as u64,
            stride: 12,
            vertex_count: 1,
        },
    )?;

    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipe);
    gpu.destroy_root_signature(sig);

    let mut green_count = 0usize;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let px = pixels[(y * SIZE + x) as usize];
            if px == [0, 255, 0, 255] {
                let dx = x.abs_diff(SIZE / 2);
                let dy = y.abs_diff(SIZE / 2);
                ensure!(
                    dx <= 4 && dy <= 4,
                    "point_size: green pixel ({x},{y}) outside center region"
                );
                green_count += 1;
            } else {
                ensure!(
                    px == CLEAR_RGBA,
                    "point_size: unexpected pixel ({x},{y}) = {px:?}"
                );
            }
        }
    }
    ensure!(
        (9..=25).contains(&green_count),
        "point_size: expected 4x4 point (>=9 pixels), got {green_count}"
    );
    Ok(Some(green_count))
}

fn run_layer_viewport(gpu: &dyn HostGpu, device_name: &str, ctx: &Context) -> Result<bool> {
    let f = &ctx.features;
    if !(f.shader_output_layer
        && f.shader_output_viewport_index
        && f.multi_viewport
        && ctx.limits.max_viewports >= 2
        && ctx.limits.max_framebuffer_layers >= 2)
    {
        println!(
            "SKIPPED: pos-outputs layer/viewport: device {device_name} lacks shaderOutputLayer/shaderOutputViewportIndex/multiViewport/limits"
        );
        return Ok(false);
    }

    let vs = layer_viewport_vertex()?;
    let fs = flat_color_fragment()?;
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float32),
        VertexElement::new(2, 0, 12, VertexFormat::Float32x3),
    ];
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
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

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LvVert {
        pos: [f32; 2],
        packed_lv: u32,
        rgb: [f32; 3],
    }
    let tri0_lv = 0x00A0_0800; // layer=0, vp=0 with upper/reserved noise bits masked out
    let tri1_lv = 0x00A0_0800 | (1 << 16) | 1; // layer=1, vp=1 with noise bits
    let verts = [
        // Triangle 0 -> layer 0, viewport 0 (left half), red
        LvVert {
            pos: [-1.0, -1.0],
            packed_lv: tri0_lv,
            rgb: [1.0, 0.0, 0.0],
        },
        LvVert {
            pos: [3.0, -1.0],
            packed_lv: tri0_lv,
            rgb: [1.0, 0.0, 0.0],
        },
        LvVert {
            pos: [-1.0, 3.0],
            packed_lv: tri0_lv,
            rgb: [1.0, 0.0, 0.0],
        },
        // Triangle 1 -> layer 1, viewport 1 (right half), green
        LvVert {
            pos: [-1.0, -1.0],
            packed_lv: tri1_lv,
            rgb: [0.0, 1.0, 0.0],
        },
        LvVert {
            pos: [3.0, -1.0],
            packed_lv: tri1_lv,
            rgb: [0.0, 1.0, 0.0],
        },
        LvVert {
            pos: [-1.0, 3.0],
            packed_lv: tri1_lv,
            rgb: [0.0, 1.0, 0.0],
        },
    ];
    let mut vbytes = Vec::with_capacity(verts.len() * 24);
    for v in &verts {
        for f in v.pos {
            vbytes.extend_from_slice(&f.to_le_bytes());
        }
        vbytes.extend_from_slice(&v.packed_lv.to_le_bytes());
        for f in v.rgb {
            vbytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let vbuf = upload_bytes(gpu, &vbytes)?;

    let mut tex_desc = TextureDesc::texture_2d(
        SIZE,
        SIZE,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    );
    tex_desc.array_layers = 2;
    let tex = gpu.create_texture(&tex_desc)?;
    let view = gpu.create_texture_view(&TextureViewDesc {
        texture: tex,
        dimension: TextureViewDimension::D2Array,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 2,
    })?;
    let layer_bytes = u64::from(SIZE * SIZE * 4);
    let rb = gpu.create_buffer(
        &BufferDesc::new(layer_bytes * 2, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let both_layers = SubresourceRange {
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 2,
    };

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            tex,
            both_layers,
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )?;
    gpu.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::clear(view, CLEAR_F32)]),
    )?;
    let half_w = (SIZE / 2) as f32;
    let h = SIZE as f32;
    gpu.set_viewports(
        list,
        &[
            Viewport::new(0.0, 0.0, half_w, h),
            Viewport::new(half_w, 0.0, half_w, h),
        ],
    )?;
    gpu.set_scissors(
        list,
        &[
            ScissorRect::new(0, 0, SIZE / 2, SIZE),
            ScissorRect::new((SIZE / 2) as i32, 0, SIZE / 2, SIZE),
        ],
    )?;
    gpu.bind_graphics_pipeline(list, pipe)?;
    gpu.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 24,
            size: vbytes.len() as u64,
        }],
    )?;
    gpu.draw(list, DrawArgs::new(6))?;
    gpu.end_render_pass(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                tex,
                both_layers,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ),
            Barrier::buffer(rb, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    for layer in 0..2u32 {
        gpu.copy_texture_to_buffer(
            list,
            &BufferTextureCopy {
                buffer: rb,
                buffer_offset: u64::from(layer) * layer_bytes,
                row_pitch: SIZE * 4,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex,
                    subresource: SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: 0,
                        mip_count: 1,
                        base_layer: layer,
                        layer_count: 1,
                    },
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(SIZE, SIZE),
            },
        )?;
    }
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw = vec![0u8; (layer_bytes * 2) as usize];
    let mut map = gpu.map_buffer(rb, 0, layer_bytes * 2)?;
    map.read(0, &mut raw)?;
    gpu.unmap_buffer(map);

    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(rb);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(tex);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipe);
    gpu.destroy_root_signature(sig);

    let l0 = &raw[..layer_bytes as usize];
    let l1 = &raw[layer_bytes as usize..];
    for y in 0..SIZE {
        for x in 0..SIZE {
            let off = ((y * SIZE + x) * 4) as usize;
            let p0 = [l0[off], l0[off + 1], l0[off + 2], l0[off + 3]];
            let p1 = [l1[off], l1[off + 1], l1[off + 2], l1[off + 3]];
            if x < SIZE / 2 {
                ensure!(p0 == [255, 0, 0, 255], "layer0 left ({x},{y}) = {p0:?}");
                ensure!(p1 == CLEAR_RGBA, "layer1 left ({x},{y}) = {p1:?}");
            } else {
                ensure!(p0 == CLEAR_RGBA, "layer0 right ({x},{y}) = {p0:?}");
                ensure!(p1 == [0, 255, 0, 255], "layer1 right ({x},{y}) = {p1:?}");
            }
        }
    }
    Ok(true)
}

fn run_mesh_clip_cull(
    gpu: &dyn HostGpu,
    device_name: &str,
    ctx: &Context,
    solid_fs: &SpirvModule,
) -> Result<bool> {
    let f = &ctx.features;
    if !(gpu.features().mesh_shaders
        && f.shader_clip_distance
        && f.shader_cull_distance
        && f.max_combined_clip_and_cull_distances >= 2)
    {
        println!(
            "SKIPPED: pos-outputs mesh clip/cull: device {device_name} lacks mesh_shaders/shaderClipDistance/shaderCullDistance/combined>=2"
        );
        return Ok(false);
    }
    if device_name.contains("llvmpipe") || device_name.contains("lavapipe") {
        println!(
            "SKIPPED: pos-outputs mesh clip/cull: software driver {device_name} drops mesh ClipDistance/CullDistance primitives"
        );
        return Ok(false);
    }

    let ms = clip_cull_mesh()?;
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    }]))?;
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let pipe = gpu.create_mesh_pipeline(&MeshPipelineDesc {
        root_signature: sig,
        task: None,
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&ms.words), "main"),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&solid_fs.words),
            "main",
        ),
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

    let push = [1.0f32.to_bits(), 0, 0, 6 | (2 << 12)];
    let pixels = run_single_layer_draw(gpu, pipe, sig, Some(&push), DrawInput::Mesh)?;

    gpu.destroy_graphics_pipeline(pipe);
    gpu.destroy_root_signature(sig);

    verify_clip_cull_pixels("mesh_clip_cull", &pixels)?;
    Ok(true)
}

pub fn run(device: Option<usize>, validation: bool) -> Result<()> {
    verify_refusals()?;

    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let host = VkHost::new(context)?;
    let gpu: &dyn HostGpu = &host;
    let solid_fs = solid_color_fragment()?;

    let clip_cull_ran = run_clip_cull(gpu, &device_name, host.context(), &solid_fs)?;
    let psize_pixels = run_point_size(gpu, &device_name, host.context(), &solid_fs)?;
    let layer_vp_ran = run_layer_viewport(gpu, &device_name, host.context())?;
    let mesh_clip_cull_ran = run_mesh_clip_cull(gpu, &device_name, host.context(), &solid_fs)?;

    println!(
        "device: {device_name} | pos_outputs clip_cull={clip_cull_ran} point_size_px={psize_pixels:?} layer_viewport={layer_vp_ran} mesh_clip_cull={mesh_clip_cull_ran} refusals=ok"
    );

    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    Ok(())
}
