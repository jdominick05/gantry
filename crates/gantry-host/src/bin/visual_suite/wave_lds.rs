//! Scene 5: `wave_lds` (`256x256`) — Compute shader proving LDS tile communication
//! (`ds_write_b32`/`ds_read_b32` + `s_barrier`), wave/subgroup quad propagation
//! (`s_wqm_b32` -> `OpGroupNonUniformQuadSwap`), and structured divergent
//! branches/loops (`s_cbranch_scc1`, `s_and_saveexec_b64`, `s_cbranch_execz`).
//!
//! Keeps `required_subgroup_size == None` so it runs identically on both AMD
//! RDNA3 (`subgroupSize = 64`) and Mesa 25.2.8 `llvmpipe` (`subgroupSize = 8`).

use anyhow::{ensure, Result};
use gantry_host::texture;
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, CommandListKind, DescriptorTable, DispatchArgs, SubmitDesc,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    TableRange,
};
use gantry_host_api::resource::{
    Format, ResourceState, SubresourceRange, TextureAspect, TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding, SpirvModule};

use super::common::{
    assert_rgba_sane, create_rgba_render_target, input_of, pixel_at, readback_texture_2d, Asm,
    SceneReport, Src, DEADLINE_NS, VCC_LO,
};

pub const WIDTH: u32 = 256;
pub const HEIGHT: u32 = 256;
const LDS_BYTES: u32 = 16 * 16 * 4;

fn compile_shader() -> Result<SpirvModule> {
    let mut a = Asm::new();

    // s4 = TablePtr32 (slot 0 = StorageTexture)
    // s5 = wg_x (0..16), s6 = wg_y (0..16)
    // v0 = lx (0..16), v1 = ly (0..16)
    a.s_mov_b32(8, Src::S(4));
    a.s_mov_b32(9, Src::InlineInt(0));
    a.s_load_dwordx8(16, 8, Src::InlineInt(0));

    // Pixel coords x = (s5 << 4) | v0, y = (s6 << 4) | v1
    a.v_mov_b32(2, Src::S(5));
    a.v_lshlrev_b32(2, 4, 2);
    a.v_or_b32(2, Src::V(0), 2);
    a.v_mov_b32(3, Src::S(6));
    a.v_lshlrev_b32(3, 4, 3);
    a.v_or_b32(3, Src::V(1), 3);

    // tid = (v1 << 4) | v0 -> v4 (0..255)
    a.v_lshlrev_b32(4, 4, 1);
    a.v_or_b32(4, Src::V(0), 4);

    // Compute local tile coordinate normalized u,v in [-1, 1] -> v6, v7
    a.v_cvt_f32_u32(6, Src::V(0));
    a.v_fma_f32(6, Src::V(6), Src::f32_val(1.0 / 7.5), Src::f32_val(-1.0));
    a.v_cvt_f32_u32(7, Src::V(1));
    a.v_fma_f32(7, Src::V(7), Src::f32_val(1.0 / 7.5), Src::f32_val(-1.0));

    // Global radial frequency + 6-iteration structured wave-interference loop
    a.v_cvt_f32_u32(8, Src::V(2));
    a.v_mul_f32(8, Src::V(8), Src::f32_val(1.0 / 64.0));
    a.v_cvt_f32_u32(9, Src::V(3));
    a.v_mul_f32(9, Src::V(9), Src::f32_val(1.0 / 64.0));

    a.v_mov_b32(10, Src::f32_val(0.0)); // accum energy
    a.s_mov_b32(12, Src::InlineInt(0));
    let loop_top = a.label();
    a.bind(loop_top);
    a.v_cvt_f32_u32(11, Src::S(12));
    a.v_fma_f32(12, Src::V(11), Src::f32_val(0.17), Src::V(8));
    a.v_sin_f32(12, Src::V(12));
    a.v_fma_f32(13, Src::V(11), Src::f32_val(0.13), Src::V(9));
    a.v_cos_f32(13, Src::V(13));
    a.v_mul_f32(12, Src::V(12), Src::V(13));
    a.v_fma_f32(10, Src::V(12), Src::f32_val(0.22), Src::V(10));
    a.s_add_u32(12, Src::S(12), Src::InlineInt(1));
    a.s_cmp_lt_u32(Src::S(12), Src::InlineInt(6));
    a.s_cbranch_scc1(loop_top);

    // Structured divergent if/else via EXEC mask (s_and_saveexec_b64 / s_andn2_b64 / restore):
    // inside circle r < 0.62 -> boost +0.55; outside -> attenuate * 0.72.
    a.v_mul_f32(11, Src::V(6), Src::V(6));
    a.v_fma_f32(11, Src::V(7), Src::V(7), Src::V(11));
    a.v_sqrt_f32(11, Src::V(11));
    a.v_cmp_lt_f32(Src::V(11), Src::f32_val(0.62));
    a.s_and_saveexec_b64_vcc(14);
    a.v_add_f32(10, Src::V(10), Src::f32_val(0.55));
    a.s_andn2_b64(
        super::common::EXEC_LO,
        Src::S(14),
        Src::S(super::common::EXEC_LO),
    );
    a.v_mul_f32(10, Src::V(10), Src::f32_val(0.72));
    a.s_mov_b64_exec(14);

    // Clamp energy to [0, 1] -> v10 and store into LDS[tid * 4]
    a.v_med3_f32(10, Src::V(10), Src::f32_val(0.0), Src::f32_val(1.0));
    a.v_lshlrev_b32(5, 2, 4); // tid * 4 bytes
    a.ds_write_b32(5, 10, 0);
    a.s_barrier();

    // Read transposed + mirrored neighbor from LDS: slot = (lx << 4) | (15 - ly)
    a.v_mov_b32(11, Src::InlineInt(15));
    a.v_sub_nc_u32(11, Src::V(1), 11); // 15 - ly
    a.v_lshlrev_b32(12, 4, 0); // lx << 4
    a.v_or_b32(12, Src::V(12), 11);
    a.v_lshlrev_b32(12, 2, 12);
    a.ds_read_b32(13, 12, 0); // transposed neighbor energy in v13

    // Also read diagonally flipped neighbor: ((ly ^ 7) << 4) | (lx ^ 7)
    a.v_xor_b32(14, Src::InlineInt(7), 1);
    a.v_xor_b32(15, Src::InlineInt(7), 0);
    a.v_lshlrev_b32(14, 4, 14);
    a.v_or_b32(14, Src::V(14), 15);
    a.v_lshlrev_b32(14, 2, 14);
    a.ds_read_b32(14, 14, 0);

    // Wave/Subgroup quad propagation (s_wqm_b32 -> OpGroupNonUniformQuadSwap):
    // Mark diagonal pixel (lx == ly) and propagate across all 4 lanes of the quad!
    a.v_cmp_eq_u32(Src::V(0), Src::V(1));
    a.s_wqm_b32(18, Src::VccLo); // quad-wide mask in s18 (4px horizontal quad highlight)
    a.v_cndmask_b32(15, Src::f32_val(0.0), Src::f32_val(1.0), 18);

    // Compose RGB:
    //   R = 0.18 + 0.75 * lds_transposed + 0.22 * quad_highlight
    //   G = 0.12 + 0.65 * local_energy   + 0.72 * quad_highlight
    //   B = 0.32 + 0.60 * lds_diag_xor   + 0.68 * quad_highlight
    a.v_mul_f32(20, Src::V(13), Src::f32_val(0.75));
    a.v_add_f32(20, Src::V(20), Src::f32_val(0.18));
    a.v_fma_f32(20, Src::V(15), Src::f32_val(0.22), Src::V(20));

    a.v_mul_f32(21, Src::V(10), Src::f32_val(0.65));
    a.v_add_f32(21, Src::V(21), Src::f32_val(0.12));
    a.v_fma_f32(21, Src::V(15), Src::f32_val(0.72), Src::V(21));

    a.v_mul_f32(22, Src::V(14), Src::f32_val(0.60));
    a.v_add_f32(22, Src::V(22), Src::f32_val(0.32));
    a.v_fma_f32(22, Src::V(15), Src::f32_val(0.68), Src::V(22));

    // Crisp 1px tile border on lx==0 or ly==0
    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(0));
    a.v_cndmask_b32(24, Src::InlineInt(0), Src::InlineInt(1), VCC_LO);
    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(1));
    a.v_cndmask_b32(24, Src::V(24), Src::InlineInt(1), VCC_LO);
    a.v_cmp_ne_u32(Src::InlineInt(0), Src::V(24));
    for c in [20u8, 21, 22] {
        a.v_cndmask_b32(c, Src::V(c), Src::f32_val(0.08), VCC_LO);
        a.v_med3_f32(c, Src::V(c), Src::f32_val(0.0), Src::f32_val(1.0));
    }
    a.v_mov_b32(23, Src::f32_val(1.0));

    a.image_store_2d_unorm(20, 2, 16);
    a.s_endpgm();

    let words = a.finish();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 64)?;
    let io = Io {
        inputs: vec![
            (input_of(&program, Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (input_of(&program, Reg::V(1))?, Input::ThreadIdInGroup(1)),
            (input_of(&program, Reg::S(5))?, Input::GroupId(0)),
            (input_of(&program, Reg::S(6))?, Input::GroupId(1)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Table(1)], false)?;
    let bindings = [(4, SgprBinding::TablePtr32 { field: 0, range: 0 })];
    let module = emit_compute_root(&program, &io, &root, &bindings, [16, 16, 1], LDS_BYTES)?;
    ensure!(
        module.required_subgroup_size.is_none(),
        "wave_lds must stay subgroup-size-independent for llvmpipe, got {:?}",
        module.required_subgroup_size
    );
    ensure!(module.lds_array_bytes == LDS_BYTES);
    Ok(module)
}

pub fn run(host: &VkHost) -> Result<SceneReport> {
    texture::check_features(host.context())?;
    let gpu: &dyn HostGpu = host;
    let module = compile_shader()?;

    let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 1)];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges: &ranges,
    }]))?;
    let pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let target = create_rgba_render_target(gpu, WIDTH, HEIGHT, true)?;
    let target_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;

    let heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        1,
    ))?;
    gpu.write_descriptors(heap, 0, &[Descriptor::StorageTexture(target_view)])?;
    gpu.descriptors_written(DescriptorRange::new(heap, 0, 1));

    let list = gpu.create_command_list(CommandListKind::Compute)?;
    let fence = gpu.create_fence(0)?;
    let color = SubresourceRange::single(TextureAspect::Color);

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            target,
            color,
            ResourceState::Common,
            ResourceState::UnorderedAccess,
        )],
    )?;
    gpu.set_descriptor_heaps(list, &[heap])?;
    gpu.bind_compute_pipeline(list, pipeline)?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(0, &[DescriptorRange::new(heap, 0, 1)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(WIDTH / 16, HEIGHT / 16, 1))?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let rgba = readback_texture_2d(
        gpu,
        CommandListKind::Compute,
        target,
        ResourceState::UnorderedAccess,
        WIDTH,
        HEIGHT,
    )?;

    let unique = assert_rgba_sane("wave_lds", WIDTH, HEIGHT, &rgba)?;
    let tile_border = pixel_at(&rgba, WIDTH, 16, 18);
    // (18, 18) -> lx=2, ly=2 (on diagonal lx==ly, quad-amplified to lx=0..3)
    let quad_diag = pixel_at(&rgba, WIDTH, 19, 18);
    let tile_interior = pixel_at(&rgba, WIDTH, 26, 20);
    ensure!(
        tile_border[0] < 30 && tile_border[1] < 30,
        "expected tile border at (16, 18), got {tile_border:?}"
    );
    ensure!(
        u16::from(quad_diag[1]) >= u16::from(tile_interior[1]) + 50
            && u16::from(quad_diag[2]) >= u16::from(tile_interior[2]) + 90,
        "expected s_wqm_b32 quad highlight at (19, 18) > interior (26, 20): {quad_diag:?} vs {tile_interior:?}"
    );

    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_descriptor_heap(heap);
    gpu.destroy_texture_view(target_view);
    gpu.destroy_texture(target);
    gpu.destroy_compute_pipeline(pipeline);
    gpu.destroy_root_signature(sig);

    Ok(SceneReport {
        name: "wave_lds",
        width: WIDTH,
        height: HEIGHT,
        rgba,
        summary: format!(
            "{WIDTH}x{HEIGHT} LDS+QuadWQM+loops ({unique} colors, quad={quad_diag:?}, interior={tile_interior:?})"
        ),
    })
}
