//! Scene 3: `mesh_shader` (`256x256`) — `VK_EXT_mesh_shader` (`emit_mesh_root` + `emit_fragment_root`).
//!
//! Procedurally generates a 25-vertex, 20-triangle 3D scene in one wave32 mesh
//! workgroup (zero vertex/index buffers): an 8-pointed 3D faceted star-jewel
//! pierced by two tilted 3D crystal ribbons sloping across Z (`0.12 .. 0.88`),
//! resolved by hardware `D32Float` depth testing.
//!
//! Obeys the Mesa 25.2.8 `llvmpipe` vector-output contract: single `en = 0xF`
//! `exp pos0` and `exp param0` exports without reading `Output`.

use anyhow::{ensure, Result};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, ColorAttachment, CommandListKind, DepthAttachment, DispatchArgs, RenderPassDesc,
    RootConstants, ScissorRect, SubmitDesc, Viewport,
};
use gantry_host_api::pipeline::{
    DepthState, MeshPipelineDesc, RasterState, RenderTargetState, RootParameter, RootSignatureDesc,
    ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    Format, ResourceState, SubresourceRange, TextureAspect, TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{
    emit_fragment_root, emit_mesh_root, MeshOptions, MeshShape, MeshTopology, RootBlock, RootShape,
    SgprBinding, SpirvModule,
};

use super::common::{
    assert_rgba_sane, create_depth_target, create_rgba_render_target, input_of, pixel_at,
    readback_texture_2d, Asm, SceneReport, Src, DEADLINE_NS, M0, VCC_LO,
};

pub const WIDTH: u32 = 256;
pub const HEIGHT: u32 = 256;
const CLEAR_RGBA: [u8; 4] = [14, 18, 30, 255];
const NUM_VERTS: u32 = 25;
const NUM_PRIMS: u32 = 20;

fn compile_mesh_shader() -> Result<SpirvModule> {
    let mut a = Asm::new();

    // s0 = (NUM_VERTS | (NUM_PRIMS << 12))
    a.s_mov_b32(M0, Src::S(0));
    a.s_sendmsg_alloc();
    // v1 = thread index in wave32 (0..31)
    a.v_mbcnt_lo_u32_b32(1, Src::InlineInt(-1), Src::InlineInt(0));

    // Procedural 8-pointed star rim for t in 0..16:
    // angle = t * (1/16) + 1/32 (turns)
    a.v_cvt_f32_u32(10, Src::V(1));
    a.v_mul_f32(10, Src::V(10), Src::f32_val(1.0 / 16.0));
    a.v_add_f32(10, Src::V(10), Src::f32_val(1.0 / 32.0));
    a.v_cos_f32(11, Src::V(10)); // cos(a)
    a.v_sin_f32(12, Src::V(10)); // sin(a)

    // radius = (t & 1) == 0 ? 0.85 : 0.36
    a.v_and_b32(13, Src::InlineInt(1), 1);
    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(13));
    a.v_mov_b32(14, Src::f32_val(0.36));
    a.v_cndmask_b32(14, Src::V(14), Src::f32_val(0.85), VCC_LO);

    // v2 = x, v3 = y, v4 = z = 0.52 + 0.14 * sin(2*a), v5 = 1.0
    a.v_mul_f32(2, Src::V(14), Src::V(11));
    a.v_mul_f32(3, Src::V(14), Src::V(12));
    a.v_mul_f32(15, Src::V(10), Src::f32_val(2.0));
    a.v_sin_f32(15, Src::V(15));
    a.v_mul_f32(4, Src::V(15), Src::f32_val(0.14));
    a.v_add_f32(4, Src::V(4), Src::f32_val(0.52));
    a.v_mov_b32(5, Src::f32_val(1.0));

    // Rim colors:
    //   inner valleys (t & 1 == 1): deep sapphire (0.12, 0.18, 0.62)
    //   even outer tips (t & 3 == 0): bright cyan (0.10, 0.92, 1.00)
    //   odd outer tips  (t & 3 == 2): warm amber-gold (1.00, 0.70, 0.14)
    a.v_and_b32(15, Src::InlineInt(2), 1);
    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(15));
    a.v_cndmask_b32(6, Src::f32_val(1.00), Src::f32_val(0.10), VCC_LO);
    a.v_mov_b32(7, Src::f32_val(0.70));
    a.v_cndmask_b32(7, Src::V(7), Src::f32_val(0.92), VCC_LO);
    a.v_cndmask_b32(8, Src::f32_val(0.14), Src::f32_val(1.00), VCC_LO);

    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(13));
    a.v_cndmask_b32(6, Src::f32_val(0.12), Src::V(6), VCC_LO);
    a.v_cndmask_b32(7, Src::f32_val(0.18), Src::V(7), VCC_LO);
    a.v_cndmask_b32(8, Src::f32_val(0.62), Src::V(8), VCC_LO);
    a.v_mov_b32(9, Src::f32_val(1.0));

    // Fixed vertices 16..=24 (16 = star apex, 17..20 = crimson/gold ribbon, 21..24 = emerald ribbon):
    #[rustfmt::skip]
    let fixed_verts: [(u32, [f32; 3], [f32; 3]); 9] = [
        (16, [ 0.00,  0.00, 0.22], [1.00, 0.98, 0.92]),
        // Ribbon 1: front-left (z=0.10) to back-right (z=0.90)
        (17, [-0.82,  0.20, 0.10], [1.00, 0.25, 0.45]),
        (18, [-0.62,  0.52, 0.10], [1.00, 0.55, 0.15]),
        (19, [ 0.62, -0.52, 0.90], [0.75, 0.12, 0.55]),
        (20, [ 0.82, -0.20, 0.90], [0.95, 0.30, 0.20]),
        // Ribbon 2: front-bottom-left (z=0.10) to back-top-right (z=0.90)
        (21, [-0.62, -0.52, 0.10], [0.15, 0.95, 0.55]),
        (22, [-0.82, -0.20, 0.10], [0.40, 1.00, 0.30]),
        (23, [ 0.82,  0.20, 0.90], [0.10, 0.65, 0.80]),
        (24, [ 0.62,  0.52, 0.90], [0.20, 0.85, 0.65]),
    ];

    for (idx, pos, col) in fixed_verts {
        a.v_cmp_eq_u32(Src::u32_val(idx), Src::V(1));
        a.v_cndmask_b32(2, Src::V(2), Src::f32_val(pos[0]), VCC_LO);
        a.v_cndmask_b32(3, Src::V(3), Src::f32_val(pos[1]), VCC_LO);
        a.v_cndmask_b32(4, Src::V(4), Src::f32_val(pos[2]), VCC_LO);
        a.v_cndmask_b32(6, Src::V(6), Src::f32_val(col[0]), VCC_LO);
        a.v_cndmask_b32(7, Src::V(7), Src::f32_val(col[1]), VCC_LO);
        a.v_cndmask_b32(8, Src::V(8), Src::f32_val(col[2]), VCC_LO);
    }

    // Export full 4-component v4float pos0 & param0 (single store, zero Output readback).
    a.exp(12, 0xF, [2, 3, 4, 5], false, false);
    a.exp(32, 0xF, [6, 7, 8, 9], false, false);

    // Primitives 0..15: (t, (t + 1) & 15, 16)
    a.v_add_nc_u32(17, Src::InlineInt(1), 1);
    a.v_and_b32(17, Src::InlineInt(15), 17);
    a.v_mov_b32(18, Src::InlineInt(16));
    a.v_mov_b32(16, Src::V(1));

    for (p, [i0, i1, i2]) in [
        (16u32, [17u32, 18, 19]),
        (17, [18, 20, 19]),
        (18, [21, 22, 23]),
        (19, [22, 24, 23]),
    ] {
        a.v_cmp_eq_u32(Src::u32_val(p), Src::V(1));
        a.v_cndmask_b32(16, Src::V(16), Src::u32_val(i0), VCC_LO);
        a.v_cndmask_b32(17, Src::V(17), Src::u32_val(i1), VCC_LO);
        a.v_cndmask_b32(18, Src::V(18), Src::u32_val(i2), VCC_LO);
    }

    a.v_lshlrev_b32(17, 10, 17);
    a.v_lshlrev_b32(18, 20, 18);
    a.v_or_b32(19, Src::V(16), 17);
    a.v_or_b32(19, Src::V(19), 18);
    a.exp(20, 0x1, [19, 0, 0, 0], true, true);
    a.s_endpgm();

    let words = a.finish();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(1)], false)?;
    let bindings = [(0, SgprBinding::Constant { field: 0, dword: 0 })];
    let shape = MeshShape {
        group_size: 32,
        max_vertices: NUM_VERTS,
        max_primitives: NUM_PRIMS,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let module = emit_mesh_root(
        &program,
        &io,
        &root,
        &bindings,
        shape,
        MeshOptions { flip_y: true },
    )?;
    ensure!(module.required_subgroup_size.is_none());
    Ok(module)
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
    let root = RootBlock::layout(&[RootShape::Constants(1)], false)?;
    Ok(emit_fragment_root(&program, &io, &root, &[])?)
}

pub fn run(host: &VkHost) -> Result<SceneReport> {
    ensure!(
        host.features().mesh_shaders,
        "device {} lacks VK_EXT_mesh_shader",
        host.context().name
    );

    let ms = compile_mesh_shader()?;
    let fs = compile_fs()?;
    let gpu: &dyn HostGpu = host;
    let format = Format::R8G8B8A8Unorm;
    let color = SubresourceRange::single(TextureAspect::Color);

    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }]))?;
    let targets = [RenderTargetState::new(format)];
    let pipeline = gpu.create_mesh_pipeline(&MeshPipelineDesc {
        root_signature: sig,
        task: None,
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&ms.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        render_targets: &targets,
        depth_format: Some(Format::D32Float),
        depth: DepthState::default(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;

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
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, WIDTH, HEIGHT)])?;
    gpu.bind_graphics_pipeline(list, pipeline)?;
    let m0 = NUM_VERTS | (NUM_PRIMS << 12);
    gpu.set_root_constants(list, RootConstants::new(0, &[m0]))?;
    gpu.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))?;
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

    let unique = assert_rgba_sane("mesh_shader", WIDTH, HEIGHT, &rgba)?;
    ensure!(pixel_at(&rgba, WIDTH, 4, 4) == CLEAR_RGBA);
    let center = pixel_at(&rgba, WIDTH, 128, 128);
    // Center is the star apex (z=0.22), bright white-gold, occluding deeper ribbon midpoints.
    ensure!(
        center[0] > 220 && center[1] > 220 && center[2] > 200,
        "center star apex mismatch: {center:?}"
    );
    // Left side ribbon 1 (z=0.10, in front of star) must show warm crimson/orange.
    let ribbon_front = pixel_at(&rgba, WIDTH, 50, 82);
    ensure!(
        ribbon_front != CLEAR_RGBA && ribbon_front[0] > 180,
        "front crystal ribbon mismatch: {ribbon_front:?}"
    );

    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_texture_view(depth_view);
    gpu.destroy_texture(depth_tex);
    gpu.destroy_texture_view(rt_view);
    gpu.destroy_texture(rt);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);

    Ok(SceneReport {
        name: "mesh_shader",
        width: WIDTH,
        height: HEIGHT,
        rgba,
        summary: format!(
            "{WIDTH}x{HEIGHT} MeshEXT+D32Float ({unique} colors, center={center:?}, front={ribbon_front:?})"
        ),
    })
}
