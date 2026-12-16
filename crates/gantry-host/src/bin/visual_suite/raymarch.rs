//! Scene 1: `raymarch` (`320x180`) — Compute SDF raymarcher (`emit_compute_root`).
//!
//! Exercises structured CFG loops/branches, `v_sin`/`v_cos`/`v_rsq`,
//! `s_buffer_load_dwordx4`, and divergent `buffer_load_dwordx4(idxen=true)` on
//! a structured `BufferView` to render a blue sphere, teal torus, orange sphere,
//! checkerboard ground plane, soft shadows, and specular/Fresnel highlights.

use anyhow::{ensure, Result};
use gantry_host::texture;
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, CommandListKind, DescriptorTable, DispatchArgs, RootConstants, SubmitDesc,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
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
    assert_rgba_sane, create_rgba_render_target, create_upload_buffer, input_of, pixel_at,
    readback_texture_2d, Asm, SceneReport, Src, DEADLINE_NS, VCC_LO,
};

pub const WIDTH: u32 = 320;
pub const HEIGHT: u32 = 180;
const TIME: f32 = 0.75;
const PRIMARY_STEPS: u32 = 64;
const SHADOW_STEPS: u32 = 10;
const HIT_EPS: f32 = 0.0015;
const MAX_DIST: f32 = 28.0;
const CBV_ROWS: usize = 14;
const CBV_BYTES: u64 = (CBV_ROWS as u64) * 16;

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let inv = 1.0 / len.max(1e-8);
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn build_uniform_bytes(time: f32) -> Vec<u8> {
    let cam_angle = 0.14 * (time * 0.45).sin();
    let cam_pos = [
        0.55 + 4.25 * cam_angle.sin(),
        0.95 + 0.08 * (time * 0.6).cos(),
        -4.25 * cam_angle.cos(),
    ];
    let target = [0.05, -0.02, 0.0];
    let cam_fwd = norm3([
        target[0] - cam_pos[0],
        target[1] - cam_pos[1],
        target[2] - cam_pos[2],
    ]);
    let cam_right = norm3(cross3([0.0, 1.0, 0.0], cam_fwd));
    let cam_up = cross3(cam_fwd, cam_right);
    let tan_half_fov = 0.50_f32;
    let light_dir = norm3([0.62, 0.62, -0.48]);
    let torus_r_minor = 0.16_f32;

    let s1_y = 0.18 + 0.12 * (time * 1.4).sin();
    let sphere1 = [0.0, s1_y, 0.0, 0.84];
    let orbit_a = time * 0.9;
    let sphere2 = [
        1.68 * orbit_a.cos(),
        -0.18 + 0.24 * (time * 1.7 + 0.4).cos(),
        -1.68 * orbit_a.sin(),
        0.43,
    ];
    let torus_y = -0.58 + 0.08 * (time * 1.1).sin();
    let torus = [0.0, torus_y, 0.0, 1.24];

    let rows: [[f32; 4]; CBV_ROWS] = [
        [cam_pos[0], cam_pos[1], cam_pos[2], tan_half_fov],
        [cam_right[0], cam_right[1], cam_right[2], 0.0],
        [cam_up[0], cam_up[1], cam_up[2], 0.0],
        [cam_fwd[0], cam_fwd[1], cam_fwd[2], 0.0],
        [light_dir[0], light_dir[1], light_dir[2], torus_r_minor],
        sphere1,
        sphere2,
        torus,
        [0.015, 0.035, 0.14, 0.0],
        [0.76, 0.72, 0.65, 0.22],
        [0.045, 0.06, 0.10, 0.35],
        [0.08, 0.36, 0.95, 1.05],
        [0.98, 0.28, 0.08, 0.90],
        [0.05, 0.78, 0.62, 0.95],
    ];
    rows.iter()
        .flat_map(|r| r.iter().flat_map(|f| f.to_le_bytes()))
        .collect()
}

fn compile_shader() -> Result<SpirvModule> {
    let mut a = Asm::new();

    a.s_mov_b32(8, Src::S(4));
    a.s_mov_b32(9, Src::InlineInt(0));
    a.s_load_dwordx4(12, 8, Src::InlineInt(0));
    a.s_load_dwordx8(16, 8, Src::InlineInt(32));

    for (dst, off) in [
        (24, 0),
        (28, 16),
        (32, 32),
        (36, 48),
        (40, 64),
        (44, 80),
        (48, 96),
        (52, 112),
    ] {
        a.s_buffer_load_dwordx4(dst, 12, off);
    }

    a.v_mov_b32(2, Src::S(5));
    a.v_lshlrev_b32(2, 3, 2);
    a.v_or_b32(2, Src::V(0), 2);
    a.v_mov_b32(3, Src::S(6));
    a.v_lshlrev_b32(3, 3, 3);
    a.v_or_b32(3, Src::V(1), 3);

    a.v_cmp_gt_u32(Src::S(0), Src::V(2));
    a.s_and_saveexec_b64_vcc(56);
    a.v_cmpx_gt_u32(Src::S(1), Src::V(3));

    a.v_cvt_f32_u32(10, Src::V(2));
    a.v_add_f32(10, Src::V(10), Src::f32_val(0.5));
    a.v_cvt_f32_u32(11, Src::V(3));
    a.v_add_f32(11, Src::V(11), Src::f32_val(0.5));
    a.v_cvt_f32_u32(12, Src::S(0));
    a.v_cvt_f32_u32(13, Src::S(1));
    a.v_rcp_f32(14, Src::V(13));
    a.v_mul_f32(14, Src::f32_val(2.0), Src::V(14));
    a.v_fma_f32(10, Src::f32_val(-0.5), Src::V(12), Src::V(10));
    a.v_mul_f32(10, Src::V(10), Src::V(14));
    a.v_mul_f32(10, Src::V(10), Src::S(27));
    a.v_fma_f32(11, Src::f32_val(0.5), Src::V(13), Src::f32_val(0.0));
    a.v_cvt_f32_u32(15, Src::V(3));
    a.v_add_f32(15, Src::V(15), Src::f32_val(0.5));
    a.v_sub_f32(11, Src::V(11), Src::V(15));
    a.v_mul_f32(11, Src::V(11), Src::V(14));
    a.v_mul_f32(11, Src::V(11), Src::S(27));

    a.v_fma_f32(4, Src::V(11), Src::S(32), Src::S(36));
    a.v_fma_f32(4, Src::V(10), Src::S(28), Src::V(4));
    a.v_fma_f32(5, Src::V(11), Src::S(33), Src::S(37));
    a.v_fma_f32(5, Src::V(10), Src::S(29), Src::V(5));
    a.v_fma_f32(6, Src::V(11), Src::S(34), Src::S(38));
    a.v_fma_f32(6, Src::V(10), Src::S(30), Src::V(6));

    a.v_mul_f32(10, Src::V(6), Src::V(6));
    a.v_fma_f32(10, Src::V(5), Src::V(5), Src::V(10));
    a.v_fma_f32(10, Src::V(4), Src::V(4), Src::V(10));
    a.v_max_f32(10, Src::V(10), Src::f32_val(1e-8));
    a.v_rsq_f32(10, Src::V(10));
    a.v_mul_f32(4, Src::V(4), Src::V(10));
    a.v_mul_f32(5, Src::V(5), Src::V(10));
    a.v_mul_f32(6, Src::V(6), Src::V(10));

    let emit_objects_sdf = |a: &mut Asm| {
        for (dst, s_off) in [(20, 44u8), (21, 48u8)] {
            a.v_sub_f32(23, Src::V(16), Src::S(s_off));
            a.v_sub_f32(24, Src::V(17), Src::S(s_off + 1));
            a.v_sub_f32(25, Src::V(18), Src::S(s_off + 2));
            a.v_mul_f32(26, Src::V(25), Src::V(25));
            a.v_fma_f32(26, Src::V(24), Src::V(24), Src::V(26));
            a.v_fma_f32(26, Src::V(23), Src::V(23), Src::V(26));
            a.v_max_f32(26, Src::V(26), Src::f32_val(1e-8));
            a.v_sqrt_f32(26, Src::V(26));
            a.v_sub_f32(dst, Src::V(26), Src::S(s_off + 3));
        }
        a.v_sub_f32(23, Src::V(16), Src::S(52));
        a.v_sub_f32(24, Src::V(17), Src::S(53));
        a.v_sub_f32(25, Src::V(18), Src::S(54));
        a.v_mul_f32(26, Src::V(25), Src::V(25));
        a.v_fma_f32(26, Src::V(23), Src::V(23), Src::V(26));
        a.v_max_f32(26, Src::V(26), Src::f32_val(1e-8));
        a.v_sqrt_f32(26, Src::V(26));
        a.v_sub_f32(26, Src::V(26), Src::S(55));
        a.v_mul_f32(27, Src::V(24), Src::V(24));
        a.v_fma_f32(27, Src::V(26), Src::V(26), Src::V(27));
        a.v_max_f32(27, Src::V(27), Src::f32_val(1e-8));
        a.v_sqrt_f32(27, Src::V(27));
        a.v_sub_f32(22, Src::V(27), Src::S(43));
    };

    a.v_mov_b32(7, Src::f32_val(0.0));
    a.v_mov_b32(8, Src::InlineInt(0));
    a.s_mov_b32(58, Src::InlineInt(0));

    let march_loop = a.label();
    a.bind(march_loop);
    a.v_fma_f32(16, Src::V(7), Src::V(4), Src::S(24));
    a.v_fma_f32(17, Src::V(7), Src::V(5), Src::S(25));
    a.v_fma_f32(18, Src::V(7), Src::V(6), Src::S(26));
    emit_objects_sdf(&mut a);

    a.v_add_f32(19, Src::V(17), Src::f32_val(1.0));
    a.v_mov_b32(28, Src::InlineInt(1));
    for (v, p) in [(20, 2), (21, 3), (22, 4)] {
        a.v_cmp_lt_f32(Src::V(v), Src::V(19));
        a.v_min_f32(19, Src::V(v), Src::V(19));
        a.v_cndmask_b32(28, Src::V(28), Src::InlineInt(p), VCC_LO);
    }

    a.v_cmp_lt_f32(Src::V(19), Src::f32_val(HIT_EPS));
    a.v_cndmask_b32(29, Src::InlineInt(0), Src::InlineInt(1), VCC_LO);
    a.v_cmp_lt_f32(Src::V(7), Src::f32_val(MAX_DIST));
    a.v_cndmask_b32(30, Src::InlineInt(0), Src::V(29), VCC_LO);
    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(8));
    a.v_cndmask_b32(30, Src::InlineInt(0), Src::V(30), VCC_LO);

    a.v_max_f32(31, Src::V(19), Src::f32_val(0.0));
    a.v_cndmask_b32(31, Src::f32_val(0.0), Src::V(31), VCC_LO);
    a.v_add_f32(32, Src::V(7), Src::V(31));
    a.v_cmp_ne_u32(Src::InlineInt(0), Src::V(30));
    a.v_cndmask_b32(8, Src::V(8), Src::V(28), VCC_LO);
    a.v_cndmask_b32(7, Src::V(32), Src::V(7), VCC_LO);

    a.s_add_u32(58, Src::S(58), Src::InlineInt(1));
    a.s_cmp_lt_u32(Src::S(58), Src::u32_val(PRIMARY_STEPS));
    a.s_cbranch_scc1(march_loop);

    a.v_fma_f32(16, Src::V(7), Src::V(4), Src::S(24));
    a.v_fma_f32(17, Src::V(7), Src::V(5), Src::S(25));
    a.v_fma_f32(18, Src::V(7), Src::V(6), Src::S(26));

    a.v_mov_b32(33, Src::f32_val(0.0));
    a.v_mov_b32(34, Src::f32_val(1.0));
    a.v_mov_b32(35, Src::f32_val(0.0));

    for (prim_id, s_off) in [(2, 44u8), (3, 48u8)] {
        a.v_sub_f32(23, Src::V(16), Src::S(s_off));
        a.v_sub_f32(24, Src::V(17), Src::S(s_off + 1));
        a.v_sub_f32(25, Src::V(18), Src::S(s_off + 2));
        a.v_mul_f32(26, Src::V(25), Src::V(25));
        a.v_fma_f32(26, Src::V(24), Src::V(24), Src::V(26));
        a.v_fma_f32(26, Src::V(23), Src::V(23), Src::V(26));
        a.v_max_f32(26, Src::V(26), Src::f32_val(1e-8));
        a.v_rsq_f32(26, Src::V(26));
        a.v_mul_f32(23, Src::V(23), Src::V(26));
        a.v_mul_f32(24, Src::V(24), Src::V(26));
        a.v_mul_f32(25, Src::V(25), Src::V(26));
        a.v_cmp_eq_u32(Src::InlineInt(prim_id), Src::V(8));
        a.v_cndmask_b32(33, Src::V(33), Src::V(23), VCC_LO);
        a.v_cndmask_b32(34, Src::V(34), Src::V(24), VCC_LO);
        a.v_cndmask_b32(35, Src::V(35), Src::V(25), VCC_LO);
    }

    a.v_sub_f32(23, Src::V(16), Src::S(52));
    a.v_sub_f32(24, Src::V(17), Src::S(53));
    a.v_sub_f32(25, Src::V(18), Src::S(54));
    a.v_mul_f32(26, Src::V(25), Src::V(25));
    a.v_fma_f32(26, Src::V(23), Src::V(23), Src::V(26));
    a.v_max_f32(26, Src::V(26), Src::f32_val(1e-4));
    a.v_sqrt_f32(26, Src::V(26));
    a.v_rcp_f32(26, Src::V(26));
    a.v_fma_f32(26, Src::S(55), Src::V(26), Src::f32_val(0.0));
    a.v_sub_f32(26, Src::f32_val(1.0), Src::V(26));
    a.v_mul_f32(23, Src::V(23), Src::V(26));
    a.v_mul_f32(25, Src::V(25), Src::V(26));
    a.v_mul_f32(27, Src::V(25), Src::V(25));
    a.v_fma_f32(27, Src::V(24), Src::V(24), Src::V(27));
    a.v_fma_f32(27, Src::V(23), Src::V(23), Src::V(27));
    a.v_max_f32(27, Src::V(27), Src::f32_val(1e-8));
    a.v_rsq_f32(27, Src::V(27));
    a.v_mul_f32(23, Src::V(23), Src::V(27));
    a.v_mul_f32(24, Src::V(24), Src::V(27));
    a.v_mul_f32(25, Src::V(25), Src::V(27));
    a.v_cmp_eq_u32(Src::InlineInt(4), Src::V(8));
    a.v_cndmask_b32(33, Src::V(33), Src::V(23), VCC_LO);
    a.v_cndmask_b32(34, Src::V(34), Src::V(24), VCC_LO);
    a.v_cndmask_b32(35, Src::V(35), Src::V(25), VCC_LO);

    a.v_add_f32(23, Src::V(16), Src::f32_val(0.001));
    a.v_floor_f32(23, Src::V(23));
    a.v_add_f32(24, Src::V(18), Src::f32_val(0.001));
    a.v_floor_f32(24, Src::V(24));
    a.v_add_f32(23, Src::V(23), Src::V(24));
    a.v_mul_f32(23, Src::V(23), Src::f32_val(0.5));
    a.v_fract_f32(23, Src::V(23));
    a.v_cmp_gt_f32(Src::V(23), Src::f32_val(0.25));
    a.v_cndmask_b32(25, Src::InlineInt(9), Src::InlineInt(10), VCC_LO);

    a.v_mov_b32(36, Src::InlineInt(8));
    a.v_cmp_eq_u32(Src::InlineInt(1), Src::V(8));
    a.v_cndmask_b32(36, Src::V(36), Src::V(25), VCC_LO);
    for (p, r) in [(2, 11), (3, 12), (4, 13)] {
        a.v_cmp_eq_u32(Src::InlineInt(p), Src::V(8));
        a.v_cndmask_b32(36, Src::V(36), Src::InlineInt(r), VCC_LO);
    }

    a.buffer_load_dwordx4_idxen(40, 36, 12, 0);

    a.v_fma_f32(44, Src::f32_val(0.02), Src::V(33), Src::V(16));
    a.v_fma_f32(45, Src::f32_val(0.02), Src::V(34), Src::V(17));
    a.v_fma_f32(46, Src::f32_val(0.02), Src::V(35), Src::V(18));
    a.v_mov_b32(47, Src::f32_val(0.03));
    a.v_mov_b32(48, Src::f32_val(1.0));
    a.s_mov_b32(58, Src::InlineInt(0));

    let shadow_loop = a.label();
    a.bind(shadow_loop);
    a.v_fma_f32(16, Src::V(47), Src::S(40), Src::V(44));
    a.v_fma_f32(17, Src::V(47), Src::S(41), Src::V(45));
    a.v_fma_f32(18, Src::V(47), Src::S(42), Src::V(46));
    emit_objects_sdf(&mut a);
    a.v_min_f32(23, Src::V(20), Src::V(21));
    a.v_min_f32(23, Src::V(23), Src::V(22));
    a.v_rcp_f32(24, Src::V(47));
    a.v_mul_f32(25, Src::f32_val(8.0), Src::V(23));
    a.v_mul_f32(25, Src::V(25), Src::V(24));
    a.v_med3_f32(25, Src::V(25), Src::f32_val(0.0), Src::f32_val(1.0));
    a.v_min_f32(48, Src::V(48), Src::V(25));
    a.v_max_f32(26, Src::V(23), Src::f32_val(0.06));
    a.v_min_f32(26, Src::V(26), Src::f32_val(0.45));
    a.v_add_f32(47, Src::V(47), Src::V(26));
    a.s_add_u32(58, Src::S(58), Src::InlineInt(1));
    a.s_cmp_lt_u32(Src::S(58), Src::u32_val(SHADOW_STEPS));
    a.s_cbranch_scc1(shadow_loop);

    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(8));
    a.v_cndmask_b32(48, Src::V(48), Src::f32_val(1.0), VCC_LO);

    a.v_mul_f32(23, Src::V(5), Src::f32_val(2.2));
    a.v_med3_f32(23, Src::V(23), Src::f32_val(0.0), Src::f32_val(1.0));
    a.v_sub_f32(24, Src::f32_val(1.0), Src::V(23));
    a.v_mul_f32(25, Src::V(24), Src::V(24));
    a.v_mul_f32(25, Src::V(25), Src::V(24));

    a.v_mul_f32(26, Src::V(6), Src::S(42));
    a.v_fma_f32(26, Src::V(5), Src::S(41), Src::V(26));
    a.v_fma_f32(26, Src::V(4), Src::S(40), Src::V(26));
    a.v_max_f32(26, Src::V(26), Src::f32_val(0.0));
    a.v_mul_f32(26, Src::V(26), Src::V(26));
    a.v_mul_f32(26, Src::V(26), Src::V(26));
    a.v_mul_f32(26, Src::V(26), Src::V(26));
    a.v_mul_f32(27, Src::V(26), Src::V(26));
    a.v_mul_f32(27, Src::V(27), Src::V(27));
    a.v_mul_f32(27, Src::V(27), Src::V(27));

    a.v_fma_f32(28, Src::V(4), Src::f32_val(0.6), Src::InlineInt(0));
    a.v_fma_f32(28, Src::S(2), Src::f32_val(0.05), Src::V(28));
    a.v_sin_f32(28, Src::V(28));
    a.v_fma_f32(29, Src::V(6), Src::f32_val(0.5), Src::InlineInt(0));
    a.v_fma_f32(29, Src::S(2), Src::f32_val(-0.04), Src::V(29));
    a.v_cos_f32(29, Src::V(29));
    a.v_mul_f32(28, Src::V(28), Src::V(29));
    a.v_fma_f32(28, Src::V(28), Src::f32_val(0.5), Src::f32_val(0.5));
    a.v_mul_f32(28, Src::V(23), Src::V(28));

    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(8));
    a.v_cndmask_b32(30, Src::f32_val(0.015), Src::V(40), VCC_LO);
    a.v_cndmask_b32(31, Src::f32_val(0.035), Src::V(41), VCC_LO);
    a.v_cndmask_b32(32, Src::f32_val(0.14), Src::V(42), VCC_LO);

    for (dst, base, w_s, w_g, w_b, src_zen) in [
        (49u8, 0.92f32, 0.55f32, 1.20f32, 0.01f32, 30u8),
        (50, 0.42, 0.35, 1.00, 0.02, 31),
        (51, 0.22, 0.18, 0.75, 0.04, 32),
    ] {
        a.v_sub_f32(dst, Src::f32_val(base), Src::V(src_zen));
        a.v_fma_f32(dst, Src::V(25), Src::V(dst), Src::V(src_zen));
        a.v_fma_f32(dst, Src::V(26), Src::f32_val(w_s), Src::V(dst));
        a.v_fma_f32(dst, Src::V(27), Src::f32_val(w_g), Src::V(dst));
        a.v_fma_f32(dst, Src::V(28), Src::f32_val(w_b), Src::V(dst));
    }

    a.v_mul_f32(23, Src::V(35), Src::S(42));
    a.v_fma_f32(23, Src::V(34), Src::S(41), Src::V(23));
    a.v_fma_f32(23, Src::V(33), Src::S(40), Src::V(23));
    a.v_max_f32(23, Src::V(23), Src::f32_val(0.0));

    a.v_sub_f32(24, Src::S(40), Src::V(4));
    a.v_sub_f32(25, Src::S(41), Src::V(5));
    a.v_sub_f32(26, Src::S(42), Src::V(6));
    a.v_mul_f32(27, Src::V(26), Src::V(26));
    a.v_fma_f32(27, Src::V(25), Src::V(25), Src::V(27));
    a.v_fma_f32(27, Src::V(24), Src::V(24), Src::V(27));
    a.v_max_f32(27, Src::V(27), Src::f32_val(1e-8));
    a.v_rsq_f32(27, Src::V(27));
    a.v_mul_f32(28, Src::V(35), Src::V(26));
    a.v_fma_f32(28, Src::V(34), Src::V(25), Src::V(28));
    a.v_fma_f32(28, Src::V(33), Src::V(24), Src::V(28));
    a.v_mul_f32(28, Src::V(28), Src::V(27));
    a.v_max_f32(28, Src::V(28), Src::f32_val(0.0));
    for _ in 0..5 {
        a.v_mul_f32(28, Src::V(28), Src::V(28));
    }
    a.v_mul_f32(28, Src::V(28), Src::V(43));
    a.v_mul_f32(28, Src::V(28), Src::V(48));

    a.v_mul_f32(29, Src::V(35), Src::V(6));
    a.v_fma_f32(29, Src::V(34), Src::V(5), Src::V(29));
    a.v_fma_f32(29, Src::V(33), Src::V(4), Src::V(29));
    a.v_sub_f32(29, Src::f32_val(0.0), Src::V(29));
    a.v_max_f32(29, Src::V(29), Src::f32_val(0.0));
    a.v_sub_f32(29, Src::f32_val(1.0), Src::V(29));
    a.v_mul_f32(29, Src::V(29), Src::V(29));
    a.v_mul_f32(29, Src::V(29), Src::V(29));
    a.v_mul_f32(29, Src::V(29), Src::f32_val(0.45));
    a.v_cmp_gt_u32(Src::V(8), Src::InlineInt(1));
    a.v_cndmask_b32(29, Src::f32_val(0.0), Src::V(29), VCC_LO);

    a.v_mul_f32(30, Src::V(23), Src::V(48));
    a.v_mul_f32(30, Src::V(30), Src::f32_val(1.15));
    a.v_add_f32(30, Src::V(30), Src::f32_val(0.10));

    for (dst, alb, spec_w, rim_w) in [
        (52u8, 40u8, 1.0f32, 0.45f32),
        (53, 41, 0.96, 0.55),
        (54, 42, 0.88, 0.95),
    ] {
        a.v_mul_f32(dst, Src::V(alb), Src::V(30));
        a.v_fma_f32(dst, Src::V(28), Src::f32_val(spec_w), Src::V(dst));
        a.v_fma_f32(dst, Src::V(29), Src::f32_val(rim_w), Src::V(dst));
    }

    a.v_mul_f32(31, Src::V(7), Src::V(7));
    a.v_mul_f32(
        31,
        Src::V(31),
        Src::f32_val(-0.0085 * std::f32::consts::LOG2_E),
    );
    a.v_exp_f32(31, Src::V(31));
    a.v_sub_f32(31, Src::f32_val(1.0), Src::V(31));
    a.v_med3_f32(31, Src::V(31), Src::f32_val(0.0), Src::f32_val(1.0));

    for (surf, sky) in [(52u8, 49u8), (53, 50), (54, 51)] {
        a.v_sub_f32(23, Src::V(sky), Src::V(surf));
        a.v_fma_f32(surf, Src::V(31), Src::V(23), Src::V(surf));
    }

    a.v_cmp_eq_u32(Src::InlineInt(0), Src::V(8));
    a.v_cndmask_b32(52, Src::V(52), Src::V(49), VCC_LO);
    a.v_cndmask_b32(53, Src::V(53), Src::V(50), VCC_LO);
    a.v_cndmask_b32(54, Src::V(54), Src::V(51), VCC_LO);

    for (src, dst) in [(52, 55), (53, 56), (54, 57)] {
        a.v_max_f32(23, Src::V(src), Src::f32_val(0.0));
        a.v_add_f32(24, Src::f32_val(1.0), Src::V(23));
        a.v_rcp_f32(24, Src::V(24));
        a.v_mul_f32(23, Src::V(23), Src::V(24));
        a.v_max_f32(23, Src::V(23), Src::f32_val(0.0));
        a.v_sqrt_f32(23, Src::V(23));
        a.v_med3_f32(dst, Src::V(23), Src::f32_val(0.0), Src::f32_val(1.0));
    }

    a.v_mov_b32(64, Src::V(55));
    a.v_mov_b32(65, Src::V(56));
    a.v_mov_b32(66, Src::V(57));
    a.v_mov_b32(67, Src::f32_val(1.0));

    a.image_store_2d_unorm(64, 2, 16);
    a.s_mov_b64_exec(56);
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
    let root = RootBlock::layout(&[RootShape::Constants(4), RootShape::Table(1)], false)?;
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (2, SgprBinding::Constant { field: 0, dword: 2 }),
        (3, SgprBinding::Constant { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let module = emit_compute_root(&program, &io, &root, &bindings, [8, 8, 1], 0)?;
    ensure!(module.required_subgroup_size.is_none());
    Ok(module)
}

pub fn run(host: &VkHost) -> Result<SceneReport> {
    texture::check_features(host.context())?;
    let gpu: &dyn HostGpu = host;
    let module = compile_shader()?;

    let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParameter::Table {
            shader_register: 1,
            register_space: 0,
            ranges: &ranges,
        },
    ]))?;
    let pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let cbv_bytes = build_uniform_bytes(TIME);
    let cbv_buf = create_upload_buffer(gpu, &cbv_bytes)?;
    let cbv_addr = gpu.buffer_address(cbv_buf)?;

    let target = create_rgba_render_target(gpu, WIDTH, HEIGHT, true)?;
    let target_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;

    let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        2,
    ))?;
    gpu.write_descriptors(
        srv_heap,
        0,
        &[
            Descriptor::Buffer(BufferView::structured(cbv_addr, CBV_BYTES, 16)),
            Descriptor::StorageTexture(target_view),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 2));

    let list = gpu.create_command_list(CommandListKind::Compute)?;
    let fence = gpu.create_fence(0)?;
    let color = SubresourceRange::single(TextureAspect::Color);

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::buffer(
                cbv_buf,
                ResourceState::Common,
                ResourceState::ShaderResource,
            ),
            Barrier::texture(
                target,
                color,
                ResourceState::Common,
                ResourceState::UnorderedAccess,
            ),
        ],
    )?;
    gpu.set_descriptor_heaps(list, &[srv_heap])?;
    gpu.bind_compute_pipeline(list, pipeline)?;
    gpu.set_root_constants(
        list,
        RootConstants::new(0, &[WIDTH, HEIGHT, TIME.to_bits(), 0]),
    )?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 2)]),
    )?;
    gpu.dispatch(
        list,
        DispatchArgs::new(WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1),
    )?;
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

    let unique = assert_rgba_sane("raymarch", WIDTH, HEIGHT, &rgba)?;
    // Landmarks: top sky pixel, center blue sphere, lower checkerboard floor.
    let sky = pixel_at(&rgba, WIDTH, 16, 12);
    let sphere = pixel_at(&rgba, WIDTH, WIDTH / 2, HEIGHT / 2 - 12);
    let floor_left = pixel_at(&rgba, WIDTH, 24, HEIGHT - 16);
    ensure!(
        sky[0] > sky[2] || sky[2] > 60,
        "unexpected sky pixel: {sky:?}"
    );
    ensure!(
        sphere[2] > sphere[0],
        "expected blue sphere near center, got {sphere:?}"
    );
    ensure!(
        floor_left[0] > 20 && floor_left[3] == 255,
        "unexpected floor pixel: {floor_left:?}"
    );

    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_descriptor_heap(srv_heap);
    gpu.destroy_texture_view(target_view);
    gpu.destroy_texture(target);
    gpu.destroy_buffer(cbv_buf);
    gpu.destroy_compute_pipeline(pipeline);
    gpu.destroy_root_signature(sig);

    Ok(SceneReport {
        name: "raymarch",
        width: WIDTH,
        height: HEIGHT,
        rgba,
        summary: format!(
            "{WIDTH}x{HEIGHT} compute SDF ({unique} colors, sky={sky:?}, sphere={sphere:?})"
        ),
    })
}
