//! Scene 4: `textures_formats` (`256x256`) — 2x2 visual contact sheet via
//! `VkHost` `VK_EXT_descriptor_buffer` bindless heaps (`ResourceHeap` + `SamplerHeap`).
//!
//! - TL: Hand-encoded **BC3 (`Bc3Unorm`)** compressed 32x32 texture (8x8 blocks)
//!   with non-solid 4x4 diagonal color gradients proving real BCn block decode.
//! - TR: **Explicit Mipmap LOD chain** (`image_sample_l` over 4 mip levels 0..3)
//!   rendered as 4 color-coded bands.
//! - BL: **Sampler filter & address modes** (`Nearest`/`Linear` x `Wrap`/`Mirror`/`Clamp`).
//! - BR: **Multi-format sampling** (`R16G16B16A16Float`, `R10G10B10A2Unorm`,
//!   `R8G8B8A8UnormSrgb`).

use anyhow::{ensure, Result};
use gantry_host::texture;
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{Barrier, CommandListKind, DispatchArgs, SubmitDesc};
use gantry_host_api::descriptor::{
    AddressMode, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange, Filter,
    SamplerDesc,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    Format, ResourceState, SubresourceRange, TextureAspect, TextureDesc, TextureUsage,
    TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{
    emit_compute_root, HeapBinding, HeapKind, RootBlock, RootShape, SgprBinding, SpirvModule,
};

use super::common::{
    assert_rgba_sane, create_rgba_render_target, input_of, pixel_at, readback_texture_2d,
    upload_texture_2d_mip, Asm, SceneReport, Src, DEADLINE_NS, VCC_LO,
};

pub const WIDTH: u32 = 256;
pub const HEIGHT: u32 = 256;

fn f32_to_f16_bits(val: f32) -> u16 {
    let b = val.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = b & 0x7F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn srgb_encode_u8(linear: f32) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

fn rgb565(r: u8, g: u8, b: u8) -> u16 {
    ((u16::from(r) >> 3) << 11) | ((u16::from(g) >> 2) << 5) | (u16::from(b) >> 3)
}

/// Hand-encoded 32x32 `Bc3Unorm` (8x8 blocks of 4x4 texels) with non-trivial
/// interpolated color endpoints and per-pixel 2-bit palette indices inside each block.
fn build_bc3_32x32() -> Vec<u8> {
    let mut out = Vec::with_capacity(8 * 8 * 16);
    for by in 0..8u32 {
        for bx in 0..8u32 {
            let even = ((bx + by) & 1) == 0;
            let (c0, c1) = if even {
                (
                    rgb565(255, (bx * 32) as u8, 40),
                    rgb565(20, 220, (255 - by * 28) as u8),
                )
            } else {
                (
                    rgb565(30, 240, (bx * 32) as u8),
                    rgb565(230, 40, (255 - by * 24) as u8),
                )
            };
            // Guarantee c0 > c1 so 4-color BC3 interpolation mode is active.
            let (c0, c1) = if c0 > c1 { (c0, c1) } else { (c1, c0) };
            // Opaque alpha block (a0=255, a1=255, 6 zero index bytes).
            out.extend_from_slice(&[0xFF, 0xFF, 0, 0, 0, 0, 0, 0]);
            out.extend_from_slice(&c0.to_le_bytes());
            out.extend_from_slice(&c1.to_le_bytes());
            // 4x4 diagonal 2-bit index pattern (0, 2, 3, 1 per row -> smooth gradient inside block).
            let row0: u8 = 0b01_11_10_00;
            let row1: u8 = 0b11_10_00_01;
            let row2: u8 = 0b10_00_01_11;
            let row3: u8 = 0b00_01_11_10;
            out.extend_from_slice(&[row0, row1, row2, row3]);
        }
    }
    out
}

fn build_mip_bytes(size: u32, mip: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let rgba = match mip {
                0 => {
                    if ((x / 4) ^ (y / 4)) & 1 == 0 {
                        [245, 55, 55, 255]
                    } else {
                        [245, 240, 235, 255]
                    }
                }
                1 => {
                    if ((x / 2) + (y / 2)) & 1 == 0 {
                        [45, 225, 85, 255]
                    } else {
                        [245, 225, 45, 255]
                    }
                }
                2 => {
                    if (x ^ y) & 1 == 0 {
                        [40, 210, 245, 255]
                    } else {
                        [35, 85, 235, 255]
                    }
                }
                _ => {
                    if (x == 1 || x == 2) && (y == 1 || y == 2) {
                        [255, 215, 50, 255]
                    } else {
                        [225, 55, 235, 255]
                    }
                }
            };
            out.extend_from_slice(&rgba);
        }
    }
    out
}

fn build_sampler_tile_4x4() -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4u32 {
        for x in 0..4u32 {
            let rgba = if x == 1 && y == 1 {
                [255, 255, 255, 255]
            } else if x < 2 && y < 2 {
                [245, 55, 65, 255]
            } else if x >= 2 && y < 2 {
                [250, 200, 35, 255]
            } else if x < 2 {
                [40, 215, 110, 255]
            } else {
                [50, 120, 250, 255]
            };
            out.extend_from_slice(&rgba);
        }
    }
    out
}

fn build_f16_strip_64x16() -> Vec<u8> {
    let mut out = Vec::with_capacity(64 * 16 * 8);
    for y in 0..16u32 {
        for x in 0..64u32 {
            let u = x as f32 / 63.0;
            let v = y as f32 / 15.0;
            let r = (1.0 - u) * 0.95 + 0.05;
            let g = (1.0 - (u - 0.5).abs() * 2.0).max(0.0);
            let b = u * 0.95 + 0.05;
            let lum = 0.55 + 0.45 * (1.0 - v);
            for c in [r * lum, g * lum, b * lum, 1.0] {
                out.extend_from_slice(&f32_to_f16_bits(c).to_le_bytes());
            }
        }
    }
    out
}

fn build_rgb10a2_strip_64x16() -> Vec<u8> {
    let mut out = Vec::with_capacity(64 * 16 * 4);
    for y in 0..16u32 {
        for x in 0..64u32 {
            let r = (x * 1023) / 63;
            let g = ((15 - y) * 1023) / 15;
            let b = ((63 - x) * 1023) / 63;
            let packed = r | (g << 10) | (b << 20) | (3 << 30);
            out.extend_from_slice(&packed.to_le_bytes());
        }
    }
    out
}

fn build_srgb_strip_64x16() -> Vec<u8> {
    let mut out = Vec::with_capacity(64 * 16 * 4);
    for y in 0..16u32 {
        for x in 0..64u32 {
            let u = x as f32 / 63.0;
            let band = if y < 8 { 1.0 } else { 0.45 };
            let r = srgb_encode_u8(u * band);
            let g = srgb_encode_u8((1.0 - u) * band);
            let b = srgb_encode_u8((0.25 + 0.75 * (1.0 - (u - 0.5).abs() * 2.0)) * band);
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    out
}

fn compile_shader() -> Result<SpirvModule> {
    let mut a = Asm::new();

    // SGPRs:
    //   s8:s9   = ResourceHeap ptr32
    //   s10:s11 = SamplerHeap ptr32
    //   s4 = wg_x (0..32), s5 = wg_y (0..32)
    //   v0 = lx (0..8), v1 = ly (0..8)
    a.s_mov_b32(9, Src::InlineInt(0));
    a.s_mov_b32(11, Src::InlineInt(0));

    // Default: TL (t_idx=0, s_idx=0, lod=0)
    a.s_mov_b32(12, Src::InlineInt(0)); // t_idx
    a.s_mov_b32(13, Src::InlineInt(0)); // s_idx
    a.s_mov_b32(14, Src::InlineInt(0)); // mode: 0=TL, 1=TR, 2=BL, 3=BR

    let check_tr = a.label();
    let check_bl = a.label();
    let check_br = a.label();
    let load_descs = a.label();

    // If wg_y < 16 -> top half (TL or TR), else bottom half (BL or BR)
    a.s_cmp_lt_u32(Src::S(5), Src::InlineInt(16));
    a.s_cbranch_scc0(check_bl);

    // Top half: wg_x < 16 -> TL (0, 0), else TR (1, 0)
    a.s_cmp_lt_u32(Src::S(4), Src::InlineInt(16));
    a.s_cbranch_scc1(load_descs);
    a.bind(check_tr);
    a.s_mov_b32(12, Src::InlineInt(1));
    a.s_mov_b32(13, Src::InlineInt(0));
    a.s_mov_b32(14, Src::InlineInt(1));
    a.s_branch(load_descs);

    // Bottom half:
    a.bind(check_bl);
    a.s_cmp_lt_u32(Src::S(4), Src::InlineInt(16));
    a.s_cbranch_scc0(check_br);

    // BL: T_SAMPLER_TEST (slot 2), S = 1 + ((wg_x >> 3) & 1) + (((wg_y - 16) >> 3) & 1) * 2
    a.s_mov_b32(12, Src::InlineInt(2));
    a.s_mov_b32(14, Src::InlineInt(2));
    a.s_lshr_b32(15, Src::S(4), 3);
    a.s_and_b32(15, Src::S(15), Src::InlineInt(1));
    a.s_lshr_b32(16, Src::S(5), 3);
    a.s_and_b32(16, Src::S(16), Src::InlineInt(1));
    a.s_lshl_b32(16, Src::S(16), 1);
    a.s_add_u32(13, Src::S(15), Src::S(16));
    a.s_add_u32(13, Src::S(13), Src::InlineInt(1));
    a.s_branch(load_descs);

    // BR: wg_y < 21 -> T_F16 (3); wg_y < 26 -> T_RGB10A2 (4); else T_SRGB (5); S = 4 (linear clamp)
    a.bind(check_br);
    a.s_mov_b32(13, Src::InlineInt(4));
    a.s_mov_b32(14, Src::InlineInt(3));
    a.s_mov_b32(12, Src::InlineInt(3));
    a.s_cmp_lt_u32(Src::S(5), Src::InlineInt(21));
    a.s_cbranch_scc1(load_descs);
    a.s_mov_b32(12, Src::InlineInt(4));
    a.s_cmp_lt_u32(Src::S(5), Src::InlineInt(26));
    a.s_cbranch_scc1(load_descs);
    a.s_mov_b32(12, Src::InlineInt(5));

    a.bind(load_descs);
    // Load T# (t_idx * 32) -> s[24:31], S# (s_idx * 16) -> s[32:35], Out T# (slot 6 * 32 = 192) -> s[40:47]
    a.s_lshl_b32(6, Src::S(12), 5);
    a.s_load_dwordx8(24, 8, Src::S(6));
    a.s_lshl_b32(7, Src::S(13), 4);
    a.s_load_dwordx4(32, 10, Src::S(7));
    a.s_load_dwordx8(40, 8, Src::Lit(6 * 32));

    // Pixel coords x = (s4 << 3) | v0, y = (s5 << 3) | v1 -> v[2:3]
    a.v_mov_b32(2, Src::S(4));
    a.v_lshlrev_b32(2, 3, 2);
    a.v_or_b32(2, Src::V(0), 2);
    a.v_mov_b32(3, Src::S(5));
    a.v_lshlrev_b32(3, 3, 3);
    a.v_or_b32(3, Src::V(1), 3);

    // Local coordinates within 128x128 quadrant: qx = x & 127, qy = y & 127
    a.v_and_b32(4, Src::Lit(127), 2);
    a.v_and_b32(5, Src::Lit(127), 3);
    a.v_cvt_f32_u32(6, Src::V(4));
    a.v_add_f32(6, Src::V(6), Src::f32_val(0.5));
    a.v_mul_f32(6, Src::V(6), Src::f32_val(1.0 / 128.0)); // qu
    a.v_cvt_f32_u32(7, Src::V(5));
    a.v_add_f32(7, Src::V(7), Src::f32_val(0.5));
    a.v_mul_f32(7, Src::V(7), Src::f32_val(1.0 / 128.0)); // qv

    // Branch by mode (s14) to compute per-mode UV & sample
    let mode_tr = a.label();
    let mode_bl = a.label();
    let mode_br = a.label();
    let draw_borders = a.label();

    a.s_cmp_eq_u32(Src::S(14), Src::InlineInt(0));
    a.s_cbranch_scc0(mode_tr);
    // TL: sample BC3 at (qu, qv)
    a.image_sample_2d(8, 6, 24, 32);
    a.s_branch(draw_borders);

    // TR: explicit LOD bands (y in 0..32->0, 32..64->1, 64..96->2, 96..128->3)
    a.bind(mode_tr);
    a.s_cmp_eq_u32(Src::S(14), Src::InlineInt(1));
    a.s_cbranch_scc0(mode_bl);
    a.v_lshrrev_b32(8, 5, 5); // qy / 32 (0..3)
    a.v_cvt_f32_u32(8, Src::V(8)); // lod in v8 (v[6:8] = [u, v, lod])
    a.v_mul_f32(7, Src::V(7), Src::f32_val(4.0));
    a.v_fract_f32(7, Src::V(7));
    a.image_sample_l_2d(8, 6, 24, 32);
    a.s_branch(draw_borders);

    // BL: 64x64 subpanels, map [0, 64) -> [-1.0, 2.0] (3x3 tile test for Wrap/Mirror/Clamp)
    a.bind(mode_bl);
    a.s_cmp_eq_u32(Src::S(14), Src::InlineInt(2));
    a.s_cbranch_scc0(mode_br);
    a.v_and_b32(4, Src::InlineInt(63), 2);
    a.v_and_b32(5, Src::InlineInt(63), 3);
    a.v_cvt_f32_u32(6, Src::V(4));
    a.v_add_f32(6, Src::V(6), Src::f32_val(0.5));
    a.v_fma_f32(6, Src::V(6), Src::f32_val(3.0 / 64.0), Src::f32_val(-1.0));
    a.v_cvt_f32_u32(7, Src::V(5));
    a.v_add_f32(7, Src::V(7), Src::f32_val(0.5));
    a.v_fma_f32(7, Src::V(7), Src::f32_val(3.0 / 64.0), Src::f32_val(-1.0));
    a.image_sample_2d(8, 6, 24, 32);
    a.s_branch(draw_borders);

    // BR: multi-format horizontal strips (y=128..168, 168..208, 208..256)
    a.bind(mode_br);
    a.v_sub_nc_u32(5, Src::Lit(128), 3); // y - 128 -> wait: sub_nc is vsrc1 - src0!
                                         // Use v_and_b32 qy = y & 127 and map qy/40 or qy/48 cleanly:
    a.v_and_b32(5, Src::Lit(127), 3);
    a.v_cvt_f32_u32(7, Src::V(5));
    a.v_mov_b32(12, Src::f32_val(0.0));
    a.v_mov_b32(13, Src::f32_val(40.0));
    a.v_cmp_lt_f32(Src::V(7), Src::f32_val(40.0));
    // if qy >= 40 && qy < 80 -> base=40, h=40; if qy >= 80 -> base=80, h=48
    a.v_cndmask_b32(12, Src::f32_val(40.0), Src::V(12), VCC_LO);
    a.v_cmp_lt_f32(Src::V(7), Src::f32_val(80.0));
    a.v_cndmask_b32(12, Src::f32_val(80.0), Src::V(12), VCC_LO);
    a.v_cndmask_b32(13, Src::f32_val(48.0), Src::V(13), VCC_LO);
    a.v_sub_f32(7, Src::V(7), Src::V(12));
    a.v_add_f32(7, Src::V(7), Src::f32_val(0.5));
    a.v_rcp_f32(13, Src::V(13));
    a.v_mul_f32(7, Src::V(7), Src::V(13));
    a.image_sample_2d(8, 6, 24, 32);

    // Paint 2px dark divider lines on quadrant/sub-panel boundaries.
    a.bind(draw_borders);
    a.v_mov_b32(12, Src::InlineInt(0)); // border flag
    for boundary in [127u32, 128] {
        a.v_cmp_eq_u32(Src::Lit(boundary), Src::V(2));
        a.v_cndmask_b32(12, Src::V(12), Src::InlineInt(1), VCC_LO);
        a.v_cmp_eq_u32(Src::Lit(boundary), Src::V(3));
        a.v_cndmask_b32(12, Src::V(12), Src::InlineInt(1), VCC_LO);
    }
    // BL sub-panel crosshairs at x=63..64 (for y>=128) and y=191..192 (for x<128)
    a.v_cmp_lt_u32(Src::V(2), Src::Lit(128));
    a.v_cndmask_b32(13, Src::InlineInt(0), Src::InlineInt(1), VCC_LO);
    a.v_cmp_lt_u32(Src::V(3), Src::Lit(128));
    a.v_cndmask_b32(14, Src::InlineInt(1), Src::InlineInt(0), VCC_LO);
    for b in [63u32, 64] {
        a.v_cmp_eq_u32(Src::u32_val(b), Src::V(2));
        a.v_cndmask_b32(15, Src::InlineInt(0), Src::V(14), VCC_LO);
        a.v_or_b32(12, Src::V(15), 12);
    }
    for b in [191u32, 192] {
        a.v_cmp_eq_u32(Src::Lit(b), Src::V(3));
        a.v_cndmask_b32(15, Src::InlineInt(0), Src::V(13), VCC_LO);
        a.v_or_b32(12, Src::V(15), 12);
    }
    // BR strip dividers at y=167, 207 for x>=128
    a.v_cmp_lt_u32(Src::V(2), Src::Lit(128));
    a.v_cndmask_b32(15, Src::InlineInt(1), Src::InlineInt(0), VCC_LO);
    for b in [167u32, 207] {
        a.v_cmp_eq_u32(Src::Lit(b), Src::V(3));
        a.v_cndmask_b32(16, Src::InlineInt(0), Src::V(15), VCC_LO);
        a.v_or_b32(12, Src::V(16), 12);
    }

    a.v_cmp_ne_u32(Src::InlineInt(0), Src::V(12));
    a.v_cndmask_b32(8, Src::V(8), Src::f32_val(0.07), VCC_LO);
    a.v_cndmask_b32(9, Src::V(9), Src::f32_val(0.09), VCC_LO);
    a.v_cndmask_b32(10, Src::V(10), Src::f32_val(0.12), VCC_LO);
    a.v_mov_b32(11, Src::f32_val(1.0));

    a.image_store_2d_unorm(8, 2, 40);
    a.s_endpgm();

    let words = a.finish();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 64)?;
    let io = Io {
        inputs: vec![
            (input_of(&program, Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (input_of(&program, Reg::V(1))?, Input::ThreadIdInGroup(1)),
            (input_of(&program, Reg::S(4))?, Input::GroupId(0)),
            (input_of(&program, Reg::S(5))?, Input::GroupId(1)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
        ],
        false,
    )?;
    let bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
    ];
    let module = emit_compute_root(&program, &io, &root, &bindings, [8, 8, 1], 0)?;
    ensure!(module.required_subgroup_size.is_none());
    Ok(module)
}

pub fn run(host: &VkHost) -> Result<SceneReport> {
    texture::check_features(host.context())?;
    ensure!(
        host.features().descriptor_heap_roots,
        "device {} lacks descriptor heap roots",
        host.context().name
    );

    let gpu: &dyn HostGpu = host;
    let module = compile_shader()?;

    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[
        RootParameter::ResourceHeap,
        RootParameter::SamplerHeap,
    ]))?;
    let pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let sampled_usage = TextureUsage {
        sampled: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };

    // TL: Bc3Unorm 32x32
    let bc3_tex = gpu.create_texture(&TextureDesc::texture_2d(
        32,
        32,
        Format::Bc3Unorm,
        sampled_usage,
    ))?;
    let bc3_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(bc3_tex, Format::Bc3Unorm))?;
    upload_texture_2d_mip(
        gpu,
        bc3_tex,
        0,
        32,
        32,
        8 * 16,
        &build_bc3_32x32(),
        ResourceState::ShaderResource,
    )?;

    // TR: Mipmap chain 32x32 (4 mips)
    let mip_tex = gpu.create_texture(
        &TextureDesc::texture_2d(32, 32, Format::R8G8B8A8Unorm, sampled_usage).with_mips(4),
    )?;
    let mip_view = gpu.create_texture_view(&TextureViewDesc {
        texture: mip_tex,
        dimension: TextureViewDimension::D2,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 4,
        base_layer: 0,
        layer_count: 1,
    })?;
    for mip in 0..4u32 {
        let dim = 32 >> mip;
        upload_texture_2d_mip(
            gpu,
            mip_tex,
            mip,
            dim,
            dim,
            dim * 4,
            &build_mip_bytes(dim, mip),
            ResourceState::ShaderResource,
        )?;
    }

    // BL: 4x4 vivid sampler test tile
    let samp_tex = gpu.create_texture(&TextureDesc::texture_2d(
        4,
        4,
        Format::R8G8B8A8Unorm,
        sampled_usage,
    ))?;
    let samp_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        samp_tex,
        Format::R8G8B8A8Unorm,
    ))?;
    upload_texture_2d_mip(
        gpu,
        samp_tex,
        0,
        4,
        4,
        4 * 4,
        &build_sampler_tile_4x4(),
        ResourceState::ShaderResource,
    )?;

    // BR: R16G16B16A16Float, R10G10B10A2Unorm, R8G8B8A8UnormSrgb (64x16)
    let f16_tex = gpu.create_texture(&TextureDesc::texture_2d(
        64,
        16,
        Format::R16G16B16A16Float,
        sampled_usage,
    ))?;
    let f16_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        f16_tex,
        Format::R16G16B16A16Float,
    ))?;
    upload_texture_2d_mip(
        gpu,
        f16_tex,
        0,
        64,
        16,
        64 * 8,
        &build_f16_strip_64x16(),
        ResourceState::ShaderResource,
    )?;

    let r10_tex = gpu.create_texture(&TextureDesc::texture_2d(
        64,
        16,
        Format::R10G10B10A2Unorm,
        sampled_usage,
    ))?;
    let r10_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        r10_tex,
        Format::R10G10B10A2Unorm,
    ))?;
    upload_texture_2d_mip(
        gpu,
        r10_tex,
        0,
        64,
        16,
        64 * 4,
        &build_rgb10a2_strip_64x16(),
        ResourceState::ShaderResource,
    )?;

    let srgb_tex = gpu.create_texture(&TextureDesc::texture_2d(
        64,
        16,
        Format::R8G8B8A8UnormSrgb,
        sampled_usage,
    ))?;
    let srgb_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        srgb_tex,
        Format::R8G8B8A8UnormSrgb,
    ))?;
    upload_texture_2d_mip(
        gpu,
        srgb_tex,
        0,
        64,
        16,
        64 * 4,
        &build_srgb_strip_64x16(),
        ResourceState::ShaderResource,
    )?;

    let out_tex = create_rgba_render_target(gpu, WIDTH, HEIGHT, true)?;
    let out_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(out_tex, Format::R8G8B8A8Unorm))?;

    let res_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        7,
    ))?;
    gpu.write_descriptors(
        res_heap,
        0,
        &[
            Descriptor::Texture(bc3_view),
            Descriptor::Texture(mip_view),
            Descriptor::Texture(samp_view),
            Descriptor::Texture(f16_view),
            Descriptor::Texture(r10_view),
            Descriptor::Texture(srgb_view),
            Descriptor::StorageTexture(out_view),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(res_heap, 0, 7));

    let make_sampler = |filter: Filter, addr: AddressMode| SamplerDesc {
        filter,
        mip_filter: Filter::Nearest,
        address_u: addr,
        address_v: addr,
        address_w: addr,
        ..SamplerDesc::default()
    };
    let samp_heap =
        gpu.create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 5))?;
    gpu.write_descriptors(
        samp_heap,
        0,
        &[
            Descriptor::Sampler(make_sampler(Filter::Nearest, AddressMode::Clamp)),
            Descriptor::Sampler(make_sampler(Filter::Nearest, AddressMode::Wrap)),
            Descriptor::Sampler(make_sampler(Filter::Linear, AddressMode::Wrap)),
            Descriptor::Sampler(make_sampler(Filter::Nearest, AddressMode::Mirror)),
            Descriptor::Sampler(make_sampler(Filter::Linear, AddressMode::Clamp)),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(samp_heap, 0, 5));

    let list = gpu.create_command_list(CommandListKind::Compute)?;
    let fence = gpu.create_fence(0)?;
    let color = SubresourceRange::single(TextureAspect::Color);

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            out_tex,
            color,
            ResourceState::Common,
            ResourceState::UnorderedAccess,
        )],
    )?;
    gpu.set_descriptor_heaps(list, &[res_heap, samp_heap])?;
    gpu.bind_compute_pipeline(list, pipeline)?;
    gpu.dispatch(list, DispatchArgs::new(WIDTH / 8, HEIGHT / 8, 1))?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let rgba = readback_texture_2d(
        gpu,
        CommandListKind::Compute,
        out_tex,
        ResourceState::UnorderedAccess,
        WIDTH,
        HEIGHT,
    )?;

    let unique = assert_rgba_sane("textures_formats", WIDTH, HEIGHT, &rgba)?;
    // Verify TR mip bands are visibly distinct across LOD 0, 1, 2, 3.
    let lod0 = pixel_at(&rgba, WIDTH, 140, 16);
    let lod1 = pixel_at(&rgba, WIDTH, 140, 48);
    let lod2 = pixel_at(&rgba, WIDTH, 140, 80);
    let lod3 = pixel_at(&rgba, WIDTH, 140, 112);
    ensure!(
        lod0 != lod1 && lod1 != lod2 && lod2 != lod3,
        "TR mip bands did not select distinct mips: {lod0:?} {lod1:?} {lod2:?} {lod3:?}"
    );
    // Verify TL BC3 decoded non-zero colorful pattern & divider exists.
    let tl = pixel_at(&rgba, WIDTH, 32, 32);
    let border = pixel_at(&rgba, WIDTH, 128, 128);
    ensure!(tl[0] > 0 || tl[1] > 0 || tl[2] > 0, "TL BC3 blank");
    ensure!(
        border[0] < 35 && border[1] < 35 && border[2] < 45,
        "expected dark quadrant divider, got {border:?}"
    );

    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_descriptor_heap(samp_heap);
    gpu.destroy_descriptor_heap(res_heap);
    gpu.destroy_texture_view(out_view);
    gpu.destroy_texture(out_tex);
    for (v, t) in [
        (srgb_view, srgb_tex),
        (r10_view, r10_tex),
        (f16_view, f16_tex),
        (samp_view, samp_tex),
        (mip_view, mip_tex),
        (bc3_view, bc3_tex),
    ] {
        gpu.destroy_texture_view(v);
        gpu.destroy_texture(t);
    }
    gpu.destroy_compute_pipeline(pipeline);
    gpu.destroy_root_signature(sig);

    Ok(SceneReport {
        name: "textures_formats",
        width: WIDTH,
        height: HEIGHT,
        rgba,
        summary: format!(
            "{WIDTH}x{HEIGHT} 2x2 bindless sheet ({unique} colors, lod0={lod0:?}, lod2={lod2:?})"
        ),
    })
}
