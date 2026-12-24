//! (#71) Storage image `image_load`, `image_load_mip`, and `image_get_resinfo`
//! RMW GPU proof on `VkHost`.
//!
//! Occupies binding-0 sampled slot indices with *distinct* sentinel textures
//! while binding-2 holds the matching `Descriptor::StorageTexture` records at
//! the same slot indices, proving that `image_load`, `image_load_mip`, and
//! `image_get_resinfo` route to binding 2 via `STORAGE_IMAGE_FLAG` rather than
//! reading unrelated/sentinel sampled slots. Covers:
//! - `R16G16B16A16Float` 2D (RMW float add + `resinfo` + `load_mip` mip0/mip1/OOB)
//! - `R32Uint` 2D (RMW uint add + `resinfo`)
//! - `R32Sint` 2D (RMW signed add + `resinfo`)
//! - `R16G16B16A16Float` 3D (RMW float add + `resinfo`)
//! - UAV-only (`sampled: false`) `R32Uint` 2D (RMW uint add + `resinfo`)

use anyhow::{ensure, Result};
use gantry_host::context::Context;
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, Extent3, Offset3, RootDescriptor, SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::Io;
use gfx10_spv::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding};

use super::DEADLINE_NS;

const fn mimg_word0(opcode: u32, dim: u32, dmask: u32) -> u32 {
    0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8)
}

const fn mimg_word1(vdata: u8, vaddr: u8, rsrc: u8) -> u32 {
    (vaddr as u32) | ((vdata as u32) << 8) | (((rsrc as u32) >> 2) << 16)
}

fn mov_lit(w: &mut Vec<u32>, v: u32, imm: u32) {
    w.extend([0x7E00_02FF | (v << 17), imm]);
}

fn s_load_x8(w: &mut Vec<u32>, dst: u8, base: u8, off: u32) {
    w.extend([
        0xF40C_0000 | (u32::from(dst) << 6) | (u32::from(base) >> 1),
        0xFA00_0000 | off,
    ]);
}

fn v_add_f32_imm(w: &mut Vec<u32>, dst: u32, src: u32, imm: f32) {
    w.extend([0x0600_00FF | (dst << 17) | (src << 9), imm.to_bits()]);
}

fn v_add_nc_u32_imm(w: &mut Vec<u32>, dst: u32, src: u32, imm: u32) {
    w.extend([0x4A00_00FF | (dst << 17) | (src << 9), imm]);
}

fn store_vec4_to_out(w: &mut Vec<u32>, src_base: u32, off: u32) {
    for i in 0..4u32 {
        mov_lit(w, 0, off + i * 4);
        w.extend([0xDC70_8000, ((src_base + i) << 8) | (12 << 16)]);
    }
}

/// UAV heap table layout at `s[0]` (5 x 32-byte T# records):
/// - offset 0:   `R16G16B16A16Float` 2D (2x2)
/// - offset 32:  `R32Uint` 2D (2x2)
/// - offset 64:  `R32Sint` 2D (2x2)
/// - offset 96:  `R16G16B16A16Float` 3D (2x2x2)
/// - offset 128: UAV-only `R32Uint` 2D (2x2)
///
/// Output buffer VA at `s[2:3]` (copied to `s[12:13]`): 10 x uvec4 (160 bytes):
/// - 0:       resinfo mip 0 of float 2D (expect 2, 2, 0, 1)
/// - 1:       resinfo mip 1 of float 2D (expect 0, 0, 0, 1)
/// - 2:       resinfo mip 0 of r32ui 2D (expect 2, 2, 0, 1)
/// - 3:       resinfo mip 0 of r32si 2D (expect 2, 2, 0, 1)
/// - 4:       resinfo mip 0 of float 3D (expect 2, 2, 2, 1)
/// - 5:       resinfo mip 0 of uav-only r32ui 2D (expect 2, 2, 0, 1)
/// - 6:       load_mip float 2D at (1, 0), mip 0 (post-RMW value)
/// - 7:       load_mip float 2D at (1, 0), mip 1 (expect 0, 0, 0, 0)
/// - 8:       load_mip float 2D at (9, 0), mip 0 (OOB, expect 0, 0, 0, 0)
/// - 9:       load_mip r32ui 2D at (0, 1), mip 0 (post-RMW value)
const OUT_WORDS: usize = 40;
const OUT_BYTES: u64 = (OUT_WORDS * 4) as u64;

fn build_program() -> Vec<u32> {
    let mut w = Vec::new();
    // s10 = TablePtr32(field=0, range=0), s11 = 0
    w.push(0xBE8A_0300); // s_mov_b32 s10, s0
    w.push(0xBE8B_0380); // s_mov_b32 s11, 0
                         // s[12:13] = out buffer VA from s[2:3]
    w.push(0xBE8C_0302); // s_mov_b32 s12, s2
    w.push(0xBE8D_0303); // s_mov_b32 s13, s3

    // Load all 5 storage T# descriptors
    s_load_x8(&mut w, 16, 10, 0); // float 2D
    s_load_x8(&mut w, 24, 10, 32); // r32ui 2D
    s_load_x8(&mut w, 32, 10, 64); // r32si 2D
    s_load_x8(&mut w, 40, 10, 96); // float 3D
    s_load_x8(&mut w, 48, 10, 128); // uav-only r32ui 2D

    // 1. Float 2D RMW at (1, 0): load, add (1.0, 2.0, 3.0, 4.0), store back
    mov_lit(&mut w, 1, 1);
    mov_lit(&mut w, 2, 0);
    w.extend([mimg_word0(0x000, 1, 0xF), mimg_word1(4, 1, 16)]);
    v_add_f32_imm(&mut w, 4, 4, 1.0);
    v_add_f32_imm(&mut w, 5, 5, 2.0);
    v_add_f32_imm(&mut w, 6, 6, 3.0);
    v_add_f32_imm(&mut w, 7, 7, 4.0);
    w.extend([mimg_word0(0x008, 1, 0xF), mimg_word1(4, 1, 16)]);

    // 2. R32Uint 2D RMW at (0, 1): load, add 100, store back
    mov_lit(&mut w, 1, 0);
    mov_lit(&mut w, 2, 1);
    w.extend([mimg_word0(0x000, 1, 0xF), mimg_word1(4, 1, 24)]);
    v_add_nc_u32_imm(&mut w, 4, 4, 100);
    w.extend([mimg_word0(0x008, 1, 0xF), mimg_word1(4, 1, 24)]);

    // 3. R32Sint 2D RMW at (1, 1): load, add (-7 as u32), store back
    mov_lit(&mut w, 1, 1);
    mov_lit(&mut w, 2, 1);
    w.extend([mimg_word0(0x000, 1, 0xF), mimg_word1(4, 1, 32)]);
    v_add_nc_u32_imm(&mut w, 4, 4, (-7i32) as u32);
    w.extend([mimg_word0(0x008, 1, 0xF), mimg_word1(4, 1, 32)]);

    // 4. Float 3D RMW at (1, 0, 1): load, add (2.5, -1.5, 0.5, 0.0), store back
    mov_lit(&mut w, 1, 1);
    mov_lit(&mut w, 2, 0);
    mov_lit(&mut w, 3, 1);
    w.extend([mimg_word0(0x000, 2, 0xF), mimg_word1(4, 1, 40)]);
    v_add_f32_imm(&mut w, 4, 4, 2.5);
    v_add_f32_imm(&mut w, 5, 5, -1.5);
    v_add_f32_imm(&mut w, 6, 6, 0.5);
    w.extend([mimg_word0(0x008, 2, 0xF), mimg_word1(4, 1, 40)]);

    // 5. UAV-only R32Uint 2D RMW at (1, 0): load, add 55, store back
    mov_lit(&mut w, 1, 1);
    mov_lit(&mut w, 2, 0);
    w.extend([mimg_word0(0x000, 1, 0xF), mimg_word1(4, 1, 48)]);
    v_add_nc_u32_imm(&mut w, 4, 4, 55);
    w.extend([mimg_word0(0x008, 1, 0xF), mimg_word1(4, 1, 48)]);

    // resinfo mip 0 for float 2D -> out[0..4]
    mov_lit(&mut w, 1, 0);
    w.extend([mimg_word0(0x00E, 1, 0xF), mimg_word1(4, 1, 16)]);
    store_vec4_to_out(&mut w, 4, 0);

    // resinfo mip 1 for float 2D -> out[4..8]
    mov_lit(&mut w, 1, 1);
    w.extend([mimg_word0(0x00E, 1, 0xF), mimg_word1(4, 1, 16)]);
    store_vec4_to_out(&mut w, 4, 16);

    // resinfo mip 0 for r32ui 2D -> out[8..12]
    mov_lit(&mut w, 1, 0);
    w.extend([mimg_word0(0x00E, 1, 0xF), mimg_word1(4, 1, 24)]);
    store_vec4_to_out(&mut w, 4, 32);

    // resinfo mip 0 for r32si 2D -> out[12..16]
    mov_lit(&mut w, 1, 0);
    w.extend([mimg_word0(0x00E, 1, 0xF), mimg_word1(4, 1, 32)]);
    store_vec4_to_out(&mut w, 4, 48);

    // resinfo mip 0 for float 3D -> out[16..20]
    mov_lit(&mut w, 1, 0);
    w.extend([mimg_word0(0x00E, 2, 0xF), mimg_word1(4, 1, 40)]);
    store_vec4_to_out(&mut w, 4, 64);

    // resinfo mip 0 for uav-only r32ui 2D -> out[20..24]
    mov_lit(&mut w, 1, 0);
    w.extend([mimg_word0(0x00E, 1, 0xF), mimg_word1(4, 1, 48)]);
    store_vec4_to_out(&mut w, 4, 80);

    // load_mip float 2D at (1, 0) mip 0 -> out[24..28] (post-RMW value!)
    mov_lit(&mut w, 1, 1);
    mov_lit(&mut w, 2, 0);
    mov_lit(&mut w, 3, 0);
    w.extend([mimg_word0(0x001, 1, 0xF), mimg_word1(4, 1, 16)]);
    store_vec4_to_out(&mut w, 4, 96);

    // load_mip float 2D at (1, 0) mip 1 -> out[28..32] (expect 0, 0, 0, 0)
    mov_lit(&mut w, 1, 1);
    mov_lit(&mut w, 2, 0);
    mov_lit(&mut w, 3, 1);
    w.extend([mimg_word0(0x001, 1, 0xF), mimg_word1(4, 1, 16)]);
    store_vec4_to_out(&mut w, 4, 112);

    // load_mip float 2D at (9, 0) mip 0 -> out[32..36] (OOB, expect 0, 0, 0, 0)
    mov_lit(&mut w, 1, 9);
    mov_lit(&mut w, 2, 0);
    mov_lit(&mut w, 3, 0);
    w.extend([mimg_word0(0x001, 1, 0xF), mimg_word1(4, 1, 16)]);
    store_vec4_to_out(&mut w, 4, 128);

    // load_mip r32ui 2D at (0, 1) mip 0 -> out[36..40] (post-RMW value!)
    mov_lit(&mut w, 1, 0);
    mov_lit(&mut w, 2, 1);
    mov_lit(&mut w, 3, 0);
    w.extend([mimg_word0(0x001, 1, 0xF), mimg_word1(4, 1, 24)]);
    store_vec4_to_out(&mut w, 4, 144);

    w.push(0xBF81_0000); // s_endpgm
    w
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    if exp == 0 {
        return sign;
    }
    let e16 = exp - 127 + 15;
    if e16 <= 0 {
        return sign;
    }
    if e16 >= 31 {
        return sign | 0x7C00;
    }
    sign | ((e16 as u16) << 10) | ((mant >> 13) as u16)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = u32::from(h & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = mant;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
}

fn pack_rgba16f(rgba: [f32; 4]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for (i, &v) in rgba.iter().enumerate() {
        let h = f32_to_f16_bits(v).to_le_bytes();
        out[i * 2] = h[0];
        out[i * 2 + 1] = h[1];
    }
    out
}

fn unpack_rgba16f(bytes: &[u8]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        out[i] = f16_to_f32(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]));
    }
    out
}

fn upload_buf(gpu: &dyn HostGpu, data: &[u8]) -> Result<gantry_host_api::BufferId> {
    let buf = gpu.create_buffer(
        &BufferDesc::new(data.len() as u64, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
    )?;
    let mut map = gpu.map_buffer(buf, 0, data.len() as u64)?;
    map.write(0, data)?;
    gpu.unmap_buffer(map);
    Ok(buf)
}

fn readback_bytes(gpu: &dyn HostGpu, buf: gantry_host_api::BufferId, len: u64) -> Result<Vec<u8>> {
    let mut out = vec![0u8; len as usize];
    let mut map = gpu.map_buffer(buf, 0, len)?;
    map.read(0, &mut out)?;
    gpu.unmap_buffer(map);
    Ok(out)
}

/// Run the binding-2 storage RMW + resinfo + load_mip proof on a fresh `VkHost`
/// so binding-0 sentinel slots and binding-2 storage slots start at the exact
/// same slot index (`1..=5`).
pub(super) fn verify(context_validation: bool, device: Option<usize>) -> Result<String> {
    let context = Context::new(context_validation, device, None)?;
    if !context.features.shader_storage_image_read_without_format {
        return Ok("SKIPPED: device lacks shaderStorageImageReadWithoutFormat".to_string());
    }
    let host = VkHost::new(context)?;
    let summary = verify_on(&host)?;
    drop(host);
    Ok(summary)
}

fn verify_on(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;

    let words = build_program();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let root_block = RootBlock::layout(&[RootShape::Table(1), RootShape::Descriptor], false)?;
    let bindings = [
        (0, SgprBinding::TablePtr32 { field: 0, range: 0 }),
        (2, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (3, SgprBinding::Descriptor { field: 1, dword: 1 }),
    ];
    let module = emit_compute_root(
        &program,
        &Io::default(),
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
    )?;

    let rw_usage = TextureUsage {
        unordered_access: true,
        sampled: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let uav_only_usage = TextureUsage {
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let sent_usage = TextureUsage {
        sampled: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };

    // Actual storage textures (binding 2 slots 1..=5)
    let f2d_tex = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R16G16B16A16Float,
        rw_usage,
    ))?;
    let r32u_tex = gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R32Uint, rw_usage))?;
    let r32s_tex = gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R32Sint, rw_usage))?;
    let f3d_tex = gpu.create_texture(&TextureDesc::texture_3d(
        2,
        2,
        2,
        Format::R16G16B16A16Float,
        rw_usage,
    ))?;
    let uav_only_tex = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R32Uint,
        uav_only_usage,
    ))?;

    let f2d_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        f2d_tex,
        Format::R16G16B16A16Float,
    ))?;
    let r32u_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(r32u_tex, Format::R32Uint))?;
    let r32s_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(r32s_tex, Format::R32Sint))?;
    let f3d_view = gpu.create_texture_view(&TextureViewDesc {
        texture: f3d_tex,
        dimension: TextureViewDimension::D3,
        format: Format::R16G16B16A16Float,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;
    let uav_only_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(uav_only_tex, Format::R32Uint))?;

    // Distinct sentinel sampled textures (binding 0 slots 1..=5) — same slot indices!
    let sent_f2d_tex = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R16G16B16A16Float,
        sent_usage,
    ))?;
    let sent_r32u_tex =
        gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R32Uint, sent_usage))?;
    let sent_r32s_tex =
        gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R32Sint, sent_usage))?;
    let sent_f3d_tex = gpu.create_texture(&TextureDesc::texture_3d(
        2,
        2,
        2,
        Format::R16G16B16A16Float,
        sent_usage,
    ))?;
    let sent_uav_only_tex =
        gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R32Uint, sent_usage))?;

    let sent_f2d_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        sent_f2d_tex,
        Format::R16G16B16A16Float,
    ))?;
    let sent_r32u_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(sent_r32u_tex, Format::R32Uint))?;
    let sent_r32s_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(sent_r32s_tex, Format::R32Sint))?;
    let sent_f3d_view = gpu.create_texture_view(&TextureViewDesc {
        texture: sent_f3d_tex,
        dimension: TextureViewDimension::D3,
        format: Format::R16G16B16A16Float,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;
    let sent_uav_only_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        sent_uav_only_tex,
        Format::R32Uint,
    ))?;

    // Write sentinel sampled textures into SRV heap FIRST (takes binding-0 slots 1..=5)
    let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        5,
    ))?;
    gpu.write_descriptors(
        srv_heap,
        0,
        &[
            Descriptor::Texture(sent_f2d_view),
            Descriptor::Texture(sent_r32u_view),
            Descriptor::Texture(sent_r32s_view),
            Descriptor::Texture(sent_f3d_view),
            Descriptor::Texture(sent_uav_only_view),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 5));

    // Write storage textures into UAV heap (takes binding-2 slots 1..=5)
    let uav_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        5,
    ))?;
    gpu.write_descriptors(
        uav_heap,
        0,
        &[
            Descriptor::StorageTexture(f2d_view),
            Descriptor::StorageTexture(r32u_view),
            Descriptor::StorageTexture(r32s_view),
            Descriptor::StorageTexture(f3d_view),
            Descriptor::StorageTexture(uav_only_view),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(uav_heap, 0, 5));

    // Initial storage contents
    let mut f2d_init = Vec::new();
    for y in 0..2 {
        for x in 0..2 {
            let v = [
                (x + y * 2) as f32 + 10.0,
                20.0 + x as f32,
                30.0 + y as f32,
                1.0,
            ];
            f2d_init.extend_from_slice(&pack_rgba16f(v));
        }
    }
    let r32u_init: Vec<u8> = [10u32, 20, 30, 40]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let r32s_init: Vec<u8> = [-10i32, -20, 5, -3]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut f3d_init = Vec::new();
    for z in 0..2 {
        for y in 0..2 {
            for x in 0..2 {
                let base = (z * 4 + y * 2 + x) as f32;
                f3d_init.extend_from_slice(&pack_rgba16f([base, base + 4.0, base + 8.0, 2.0]));
            }
        }
    }
    let uav_only_init: Vec<u8> = [1000u32, 2000, 3000, 4000]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    // Sentinel sampled contents (completely different!)
    let sent_f2d_init: Vec<u8> = (0..4)
        .flat_map(|_| pack_rgba16f([999.0, 888.0, 777.0, 666.0]))
        .collect();
    let sent_r32u_init: Vec<u8> = [0xDEAD_BEEFu32; 4]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let sent_r32s_init: Vec<u8> = [-9999i32; 4]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let sent_f3d_init: Vec<u8> = (0..8)
        .flat_map(|_| pack_rgba16f([-500.0, -400.0, -300.0, -200.0]))
        .collect();

    let up_f2d = upload_buf(gpu, &f2d_init)?;
    let up_r32u = upload_buf(gpu, &r32u_init)?;
    let up_r32s = upload_buf(gpu, &r32s_init)?;
    let up_f3d = upload_buf(gpu, &f3d_init)?;
    let up_uav_only = upload_buf(gpu, &uav_only_init)?;
    let up_sent_f2d = upload_buf(gpu, &sent_f2d_init)?;
    let up_sent_r32u = upload_buf(gpu, &sent_r32u_init)?;
    let up_sent_r32s = upload_buf(gpu, &sent_r32s_init)?;
    let up_sent_f3d = upload_buf(gpu, &sent_f3d_init)?;

    let out_buf = gpu.create_buffer(&BufferDesc::new(
        OUT_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    ))?;
    let rb_out = gpu.create_buffer(
        &BufferDesc::new(OUT_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_f2d = gpu.create_buffer(
        &BufferDesc::new(f2d_init.len() as u64, BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
    )?;
    let rb_r32u = gpu.create_buffer(
        &BufferDesc::new(r32u_init.len() as u64, BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
    )?;
    let rb_r32s = gpu.create_buffer(
        &BufferDesc::new(r32s_init.len() as u64, BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
    )?;
    let rb_f3d = gpu.create_buffer(
        &BufferDesc::new(f3d_init.len() as u64, BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
    )?;
    let rb_uav_only = gpu.create_buffer(
        &BufferDesc::new(uav_only_init.len() as u64, BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
    )?;

    let ranges = [TableRange::new(DescriptorKind::UnorderedAccessView, 5)];
    let root_params = [
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        },
        RootParameter::Uav {
            shader_register: 5,
            register_space: 0,
        },
    ];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&root_params))?;
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;

    let all_2d = SubresourceRange::whole(TextureAspect::Color, 1, 1);
    gpu.barriers(
        list,
        &[
            Barrier::texture(f2d_tex, all_2d, Common, CopyDest),
            Barrier::texture(r32u_tex, all_2d, Common, CopyDest),
            Barrier::texture(r32s_tex, all_2d, Common, CopyDest),
            Barrier::texture(f3d_tex, all_2d, Common, CopyDest),
            Barrier::texture(uav_only_tex, all_2d, Common, CopyDest),
            Barrier::texture(sent_f2d_tex, all_2d, Common, CopyDest),
            Barrier::texture(sent_r32u_tex, all_2d, Common, CopyDest),
            Barrier::texture(sent_r32s_tex, all_2d, Common, CopyDest),
            Barrier::texture(sent_f3d_tex, all_2d, Common, CopyDest),
            Barrier::texture(sent_uav_only_tex, all_2d, Common, CopyDest),
            Barrier::buffer(out_buf, Common, UnorderedAccess),
            Barrier::buffer(rb_out, Common, CopyDest),
            Barrier::buffer(rb_f2d, Common, CopyDest),
            Barrier::buffer(rb_r32u, Common, CopyDest),
            Barrier::buffer(rb_r32s, Common, CopyDest),
            Barrier::buffer(rb_f3d, Common, CopyDest),
            Barrier::buffer(rb_uav_only, Common, CopyDest),
        ],
    )?;

    let copy_2d = |buf, tex, row_bytes| BufferTextureCopy {
        buffer: buf,
        buffer_offset: 0,
        row_pitch: row_bytes,
        slice_pitch: row_bytes * 2,
        texture: TextureSubresource {
            texture: tex,
            subresource: all_2d,
            offset: Offset3::new(0, 0, 0),
        },
        extent: Extent3::texture_2d(2, 2),
    };
    let copy_3d = |buf, tex| BufferTextureCopy {
        buffer: buf,
        buffer_offset: 0,
        row_pitch: 16,
        slice_pitch: 32,
        texture: TextureSubresource {
            texture: tex,
            subresource: all_2d,
            offset: Offset3::new(0, 0, 0),
        },
        extent: Extent3::new(2, 2, 2),
    };
    gpu.copy_buffer_to_texture(list, &copy_2d(up_f2d, f2d_tex, 16))?;
    gpu.copy_buffer_to_texture(list, &copy_2d(up_r32u, r32u_tex, 8))?;
    gpu.copy_buffer_to_texture(list, &copy_2d(up_r32s, r32s_tex, 8))?;
    gpu.copy_buffer_to_texture(list, &copy_3d(up_f3d, f3d_tex))?;
    gpu.copy_buffer_to_texture(list, &copy_2d(up_uav_only, uav_only_tex, 8))?;
    gpu.copy_buffer_to_texture(list, &copy_2d(up_sent_f2d, sent_f2d_tex, 16))?;
    gpu.copy_buffer_to_texture(list, &copy_2d(up_sent_r32u, sent_r32u_tex, 8))?;
    gpu.copy_buffer_to_texture(list, &copy_2d(up_sent_r32s, sent_r32s_tex, 8))?;
    gpu.copy_buffer_to_texture(list, &copy_3d(up_sent_f3d, sent_f3d_tex))?;
    gpu.copy_buffer_to_texture(list, &copy_2d(up_sent_r32u, sent_uav_only_tex, 8))?;

    gpu.barriers(
        list,
        &[
            Barrier::texture(f2d_tex, all_2d, CopyDest, UnorderedAccess),
            Barrier::texture(r32u_tex, all_2d, CopyDest, UnorderedAccess),
            Barrier::texture(r32s_tex, all_2d, CopyDest, UnorderedAccess),
            Barrier::texture(f3d_tex, all_2d, CopyDest, UnorderedAccess),
            Barrier::texture(uav_only_tex, all_2d, CopyDest, UnorderedAccess),
            Barrier::texture(sent_f2d_tex, all_2d, CopyDest, ShaderResource),
            Barrier::texture(sent_r32u_tex, all_2d, CopyDest, ShaderResource),
            Barrier::texture(sent_r32s_tex, all_2d, CopyDest, ShaderResource),
            Barrier::texture(sent_f3d_tex, all_2d, CopyDest, ShaderResource),
            Barrier::texture(sent_uav_only_tex, all_2d, CopyDest, ShaderResource),
        ],
    )?;

    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(0, &[DescriptorRange::new(uav_heap, 0, 5)]),
    )?;
    gpu.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 1,
            address: gpu.buffer_address(out_buf)?,
            size: OUT_BYTES,
        },
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;

    gpu.barriers(
        list,
        &[
            Barrier::texture(f2d_tex, all_2d, UnorderedAccess, CopySource),
            Barrier::texture(r32u_tex, all_2d, UnorderedAccess, CopySource),
            Barrier::texture(r32s_tex, all_2d, UnorderedAccess, CopySource),
            Barrier::texture(f3d_tex, all_2d, UnorderedAccess, CopySource),
            Barrier::texture(uav_only_tex, all_2d, UnorderedAccess, CopySource),
            Barrier::buffer(out_buf, UnorderedAccess, CopySource),
        ],
    )?;

    gpu.copy_texture_to_buffer(list, &copy_2d(rb_f2d, f2d_tex, 16))?;
    gpu.copy_texture_to_buffer(list, &copy_2d(rb_r32u, r32u_tex, 8))?;
    gpu.copy_texture_to_buffer(list, &copy_2d(rb_r32s, r32s_tex, 8))?;
    gpu.copy_texture_to_buffer(list, &copy_3d(rb_f3d, f3d_tex))?;
    gpu.copy_texture_to_buffer(list, &copy_2d(rb_uav_only, uav_only_tex, 8))?;
    gpu.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), rb_out, 0),
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let f2d_raw = readback_bytes(gpu, rb_f2d, f2d_init.len() as u64)?;
    let r32u_raw = readback_bytes(gpu, rb_r32u, r32u_init.len() as u64)?;
    let r32s_raw = readback_bytes(gpu, rb_r32s, r32s_init.len() as u64)?;
    let f3d_raw = readback_bytes(gpu, rb_f3d, f3d_init.len() as u64)?;
    let uav_only_raw = readback_bytes(gpu, rb_uav_only, uav_only_init.len() as u64)?;
    let out_raw = readback_bytes(gpu, rb_out, OUT_BYTES)?;

    // Check RMW results
    let f2d_t1 = unpack_rgba16f(&f2d_raw[8..16]);
    ensure!(
        f2d_t1 == [12.0, 23.0, 33.0, 5.0],
        "float 2D RMW mismatch at (1,0): {f2d_t1:?}"
    );
    let r32u_t2 = u32::from_le_bytes(r32u_raw[8..12].try_into().unwrap());
    ensure!(
        r32u_t2 == 130,
        "R32Uint 2D RMW mismatch at (0,1): got {r32u_t2}, expected 130"
    );
    let r32s_t3 = i32::from_le_bytes(r32s_raw[12..16].try_into().unwrap());
    ensure!(
        r32s_t3 == -10,
        "R32Sint 2D RMW mismatch at (1,1): got {r32s_t3}, expected -10"
    );
    // 3D (1, 0, 1) -> index = (1 * 2 + 0) * 2 + 1 = 5
    let f3d_t5 = unpack_rgba16f(&f3d_raw[5 * 8..6 * 8]);
    ensure!(
        f3d_t5 == [7.5, 7.5, 13.5, 2.0],
        "float 3D RMW mismatch at (1,0,1): {f3d_t5:?}"
    );
    let uav_only_t1 = u32::from_le_bytes(uav_only_raw[4..8].try_into().unwrap());
    ensure!(
        uav_only_t1 == 2055,
        "UAV-only R32Uint RMW mismatch at (1,0): got {uav_only_t1}, expected 2055"
    );

    // Check resinfo + load_mip outputs
    let out_words: Vec<u32> = out_raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let vec4 = |i: usize| -> [u32; 4] {
        [
            out_words[i * 4],
            out_words[i * 4 + 1],
            out_words[i * 4 + 2],
            out_words[i * 4 + 3],
        ]
    };
    ensure!(
        vec4(0) == [2, 2, 0, 1],
        "resinfo float2d mip0: {:?}",
        vec4(0)
    );
    ensure!(
        vec4(1) == [0, 0, 0, 1],
        "resinfo float2d mip1: {:?}",
        vec4(1)
    );
    ensure!(vec4(2) == [2, 2, 0, 1], "resinfo r32ui mip0: {:?}", vec4(2));
    ensure!(vec4(3) == [2, 2, 0, 1], "resinfo r32si mip0: {:?}", vec4(3));
    ensure!(
        vec4(4) == [2, 2, 2, 1],
        "resinfo float3d mip0: {:?}",
        vec4(4)
    );
    ensure!(
        vec4(5) == [2, 2, 0, 1],
        "resinfo uav-only mip0: {:?}",
        vec4(5)
    );
    let lm_f2d = vec4(6).map(f32::from_bits);
    ensure!(
        lm_f2d == [12.0, 23.0, 33.0, 5.0],
        "load_mip float2d mip0: {lm_f2d:?}"
    );
    ensure!(
        vec4(7) == [0, 0, 0, 0],
        "load_mip float2d mip1: {:?}",
        vec4(7)
    );
    ensure!(
        vec4(8) == [0, 0, 0, 0],
        "load_mip float2d OOB: {:?}",
        vec4(8)
    );
    ensure!(vec4(9)[0] == 130, "load_mip r32ui mip0: {:?}", vec4(9));

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_descriptor_heap(uav_heap);
    gpu.destroy_descriptor_heap(srv_heap);
    for buf in [
        rb_uav_only,
        rb_f3d,
        rb_r32s,
        rb_r32u,
        rb_f2d,
        rb_out,
        out_buf,
        up_sent_f3d,
        up_sent_r32s,
        up_sent_r32u,
        up_sent_f2d,
        up_uav_only,
        up_f3d,
        up_r32s,
        up_r32u,
        up_f2d,
    ] {
        gpu.destroy_buffer(buf);
    }
    for view in [
        sent_uav_only_view,
        sent_f3d_view,
        sent_r32s_view,
        sent_r32u_view,
        sent_f2d_view,
        uav_only_view,
        f3d_view,
        r32s_view,
        r32u_view,
        f2d_view,
    ] {
        gpu.destroy_texture_view(view);
    }
    for tex in [
        sent_uav_only_tex,
        sent_f3d_tex,
        sent_r32s_tex,
        sent_r32u_tex,
        sent_f2d_tex,
        uav_only_tex,
        f3d_tex,
        r32s_tex,
        r32u_tex,
        f2d_tex,
    ] {
        gpu.destroy_texture(tex);
    }

    Ok("storage RMW + resinfo + load_mip (float2D, R32Uint, R32Sint, float3D, UAV-only; binding-0 sentinel aliasing proof)".to_string())
}
