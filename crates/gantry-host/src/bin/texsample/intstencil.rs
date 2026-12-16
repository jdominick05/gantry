//! (#429) Integer and stencil-only sampled slot GPU proof (`texsample --vkhost`).
//!
//! Creates 2-mip 2x2 textures for `R32Uint`, `R16Uint`, and `R32Sint` (including
//! negative values and `0x7F80_0001` sNaN bits), plus a 2x2 `D32FloatS8Uint`
//! texture whose stencil plane is uploaded via `TextureAspect::Stencil` buffer
//! copy and viewed with `TextureAspect::Stencil`.
//!
//! Compiles a GFX10 machine-code compute shader via `emit_compute_root` that
//! executes `image_load`, `image_load_mip`, and `image_get_resinfo` across all
//! four SRVs in a single `ShaderResourceView` descriptor table and verifies
//! bit-exact GPU readback (including `(0, stencil, 0, 1)` for stencil views).

use anyhow::{ensure, Result};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, Extent3, Offset3, RootConstants, SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    AddressMode, BorderColor, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    Filter, SamplerDesc,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    StaticSampler, TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{HostGpu, TextureId};
use gfx10_spv::io::Io;
use gfx10_spv::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding};

const DEADLINE_NS: u64 = 5_000_000_000;

const fn mimg_word0(opcode: u32, dim: u32, dmask: u32) -> u32 {
    0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8)
}

const fn mimg_word1(vdata: u8, vaddr: u8, rsrc: u8) -> u32 {
    (vaddr as u32) | ((vdata as u32) << 8) | (((rsrc as u32) >> 2) << 16)
}

const fn mimg_word1_samp(vdata: u8, vaddr: u8, rsrc: u8, samp: u8) -> u32 {
    mimg_word1(vdata, vaddr, rsrc) | (((samp as u32) >> 2) << 21)
}

fn build_program() -> Vec<u32> {
    let mut w = Vec::new();
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };
    let s_load_x8 = |w: &mut Vec<u32>, dst: u8, base: u8, off: u32| {
        w.extend([
            0xF40C_0000 | (u32::from(dst) << 6) | (u32::from(base) >> 1),
            0xFA00_0000 | off,
        ]);
    };
    let store_v4 = |w: &mut Vec<u32>, base_v: u8, base_off: u32| {
        for ch in 0..4u32 {
            w.extend([
                0xDC70_8000 | (base_off + ch * 4),
                (u32::from(base_v) + ch) << 8, // vaddr=v0 (0), saddr=s[0:1] (0)
            ]);
        }
    };

    // s[0:1] = out_addr (Constants(2)); s2 = SRV table ptr (TablePtr32);
    // s3 = static sampler table ptr (SamplerTablePtr32).
    w.push(0xBE8A_0302); // s_mov_b32 s10, s2
    w.push(0xBE8B_0380); // s_mov_b32 s11, 0
    s_load_x8(&mut w, 16, 10, 0); // slot 0: R32Uint
    s_load_x8(&mut w, 24, 10, 32); // slot 1: R16Uint
    s_load_x8(&mut w, 32, 10, 64); // slot 2: R32Sint
    s_load_x8(&mut w, 40, 10, 96); // slot 3: D32FloatS8Uint (Stencil)
    w.push(0xBE8A_0303); // s_mov_b32 s10, s3
    w.push(0xBE8B_0380); // s_mov_b32 s11, 0
    w.extend([0xF408_0305, 0xFA00_0000]); // s_load_dwordx4 s[12:15], s[10:11], 0  (Clamp+Nearest)
    w.extend([0xF408_0C05, 0xFA00_0010]); // s_load_dwordx4 s[48:51], s[10:11], 16 (Border+Nearest)

    mov_lit(&mut w, 0, 0); // v0 = 0 (base byte offset for global_store_dword)

    let mut out_idx = 0u32;
    let emit_load = |w: &mut Vec<u32>, out_idx: &mut u32, rsrc: u8, x: u32, y: u32| {
        mov_lit(w, 1, x);
        mov_lit(w, 2, y);
        w.extend([mimg_word0(0x000, 1, 0xF), mimg_word1(4, 1, rsrc)]);
        store_v4(w, 4, *out_idx * 16);
        *out_idx += 1;
    };
    let emit_load_mip =
        |w: &mut Vec<u32>, out_idx: &mut u32, rsrc: u8, x: u32, y: u32, mip: u32| {
            mov_lit(w, 1, x);
            mov_lit(w, 2, y);
            mov_lit(w, 3, mip);
            w.extend([mimg_word0(0x001, 1, 0xF), mimg_word1(4, 1, rsrc)]);
            store_v4(w, 4, *out_idx * 16);
            *out_idx += 1;
        };
    let emit_resinfo = |w: &mut Vec<u32>, out_idx: &mut u32, rsrc: u8, mip: u32| {
        mov_lit(w, 1, mip);
        w.extend([mimg_word0(0x00E, 1, 0xF), mimg_word1(4, 1, rsrc)]);
        store_v4(w, 4, *out_idx * 16);
        *out_idx += 1;
    };

    // 0..3: R32Uint (s[16:23])
    emit_load(&mut w, &mut out_idx, 16, 0, 0);
    emit_load_mip(&mut w, &mut out_idx, 16, 0, 0, 1);
    emit_resinfo(&mut w, &mut out_idx, 16, 0);
    emit_resinfo(&mut w, &mut out_idx, 16, 1);

    // 4..7: R16Uint (s[24:31])
    emit_load(&mut w, &mut out_idx, 24, 1, 0);
    emit_load(&mut w, &mut out_idx, 24, 1, 1);
    emit_load_mip(&mut w, &mut out_idx, 24, 0, 0, 1);
    emit_resinfo(&mut w, &mut out_idx, 24, 0);

    // 8..12: R32Sint (s[32:39])
    emit_load(&mut w, &mut out_idx, 32, 0, 0);
    emit_load(&mut w, &mut out_idx, 32, 1, 0);
    emit_load(&mut w, &mut out_idx, 32, 0, 1);
    emit_load_mip(&mut w, &mut out_idx, 32, 0, 0, 1);
    emit_resinfo(&mut w, &mut out_idx, 32, 0);

    // 13..18: Stencil (s[40:47])
    emit_load(&mut w, &mut out_idx, 40, 0, 0);
    emit_load(&mut w, &mut out_idx, 40, 1, 0);
    emit_load(&mut w, &mut out_idx, 40, 0, 1);
    emit_load(&mut w, &mut out_idx, 40, 1, 1);
    emit_load_mip(&mut w, &mut out_idx, 40, 0, 0, 0);
    emit_resinfo(&mut w, &mut out_idx, 40, 0);

    let emit_sample_lz =
        |w: &mut Vec<u32>, out_idx: &mut u32, rsrc: u8, samp: u8, u: f32, v: f32| {
            mov_lit(w, 1, u.to_bits());
            mov_lit(w, 2, v.to_bits());
            w.extend([mimg_word0(0x027, 1, 0xF), mimg_word1_samp(4, 1, rsrc, samp)]);
            store_v4(w, 4, *out_idx * 16);
            *out_idx += 1;
        };
    let emit_gather4_lz =
        |w: &mut Vec<u32>, out_idx: &mut u32, rsrc: u8, samp: u8, dmask: u32, u: f32, v: f32| {
            mov_lit(w, 1, u.to_bits());
            mov_lit(w, 2, v.to_bits());
            w.extend([
                mimg_word0(0x047, 1, dmask),
                mimg_word1_samp(4, 1, rsrc, samp),
            ]);
            store_v4(w, 4, *out_idx * 16);
            *out_idx += 1;
        };

    // 19..23: image_sample_lz (nearest clamp S# in s[12:15])
    emit_sample_lz(&mut w, &mut out_idx, 16, 12, 0.75, 0.25); // R32Uint (1,0)
    emit_sample_lz(&mut w, &mut out_idx, 32, 12, 0.25, 0.25); // R32Sint (0,0) = -1
    emit_sample_lz(&mut w, &mut out_idx, 32, 12, 0.25, 0.75); // R32Sint (0,1) = raw_snan
    emit_sample_lz(&mut w, &mut out_idx, 40, 12, 0.75, 0.25); // Stencil (1,0) = (0,0xA5,0,1)
    emit_sample_lz(&mut w, &mut out_idx, 40, 12, 0.75, 0.75); // Stencil (1,1) = (0,0xFF,0,1)

    // 24..28: image_gather4_lz at UV (0.5, 0.5) -> [(0,1), (1,1), (1,0), (0,0)]
    emit_gather4_lz(&mut w, &mut out_idx, 16, 12, 0x1, 0.5, 0.5); // R32Uint R
    emit_gather4_lz(&mut w, &mut out_idx, 32, 12, 0x1, 0.5, 0.5); // R32Sint R
    emit_gather4_lz(&mut w, &mut out_idx, 40, 12, 0x2, 0.5, 0.5); // Stencil G
    emit_gather4_lz(&mut w, &mut out_idx, 40, 12, 0x8, 0.5, 0.5); // Stencil A
    emit_gather4_lz(&mut w, &mut out_idx, 40, 12, 0x1, 0.5, 0.5); // Stencil R

    // 29..32: Border (FLOAT_* border) sampler in s[48:51] hits SAMPLER_FLOAT_ONLY
    // safeguard cleanly on integer/stencil views and returns zero without UB.
    emit_sample_lz(&mut w, &mut out_idx, 16, 48, 0.75, 0.25); // R32Uint Border
    emit_sample_lz(&mut w, &mut out_idx, 32, 48, 0.25, 0.25); // R32Sint Border
    emit_sample_lz(&mut w, &mut out_idx, 40, 48, 0.75, 0.25); // Stencil Border
    emit_gather4_lz(&mut w, &mut out_idx, 40, 48, 0x2, 0.5, 0.5); // Stencil Gather Border

    let _ = out_idx;
    w.push(0xBF81_0000); // s_endpgm
    w
}

pub(super) fn verify(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, ShaderResource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;

    let words = build_program();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let root_block = RootBlock::layout(&[RootShape::Constants(2), RootShape::Table(1)], true)?;
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (2, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (3, SgprBinding::SamplerTablePtr32),
    ];
    let module = emit_compute_root(
        &program,
        &Io::default(),
        &root_block,
        &bindings,
        [1, 1, 1],
        0,
    )?;

    let sampled_copy = TextureUsage {
        sampled: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let r32u_tex = gpu.create_texture(
        &TextureDesc::texture_2d(2, 2, Format::R32Uint, sampled_copy).with_mips(2),
    )?;
    let r16u_tex = gpu.create_texture(
        &TextureDesc::texture_2d(2, 2, Format::R16Uint, sampled_copy).with_mips(2),
    )?;
    let r32s_tex = gpu.create_texture(
        &TextureDesc::texture_2d(2, 2, Format::R32Sint, sampled_copy).with_mips(2),
    )?;
    let ds_tex = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::D32FloatS8Uint,
        TextureUsage {
            sampled: true,
            depth_stencil: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    ))?;

    let r32u_view = gpu.create_texture_view(
        &TextureViewDesc::level_zero(r32u_tex, Format::R32Uint).with_mips(0, 2),
    )?;
    let r16u_view = gpu.create_texture_view(
        &TextureViewDesc::level_zero(r16u_tex, Format::R16Uint).with_mips(0, 2),
    )?;
    let r32s_view = gpu.create_texture_view(
        &TextureViewDesc::level_zero(r32s_tex, Format::R32Sint).with_mips(0, 2),
    )?;
    let stencil_view = gpu.create_texture_view(&TextureViewDesc {
        aspect: TextureAspect::Stencil,
        ..TextureViewDesc::level_zero(ds_tex, Format::D32FloatS8Uint)
    })?;

    let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        4,
    ))?;
    gpu.write_descriptors(
        srv_heap,
        0,
        &[
            Descriptor::Texture(r32u_view),
            Descriptor::Texture(r16u_view),
            Descriptor::Texture(r32s_view),
            Descriptor::Texture(stencil_view),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 4));

    // Pack upload staging buffer (4-byte aligned offsets for every copy, including stencil).
    let raw_snan = 0x7F80_0001u32;
    let neg_one = (-1i32) as u32;
    let i32_min = i32::MIN as u32;
    let neg_999 = (-999i32) as u32;

    let mut upload_bytes = Vec::<u8>::new();
    let push_slice = |buf: &mut Vec<u8>, bytes: &[u8]| -> u64 {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        let off = buf.len() as u64;
        buf.extend_from_slice(bytes);
        off
    };
    let r32u_m0_off = push_slice(
        &mut upload_bytes,
        &[0xDEAD_BEEFu32, 123, 456, 789]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let r32u_m1_off = push_slice(&mut upload_bytes, &0xCAFE_BABEu32.to_le_bytes());
    let r16u_m0_off = push_slice(
        &mut upload_bytes,
        &[100u16, 200, 300, 65535]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let r16u_m1_off = push_slice(&mut upload_bytes, &4321u16.to_le_bytes());
    let r32s_m0_off = push_slice(
        &mut upload_bytes,
        &[neg_one, i32_min, raw_snan, 42]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let r32s_m1_off = push_slice(&mut upload_bytes, &neg_999.to_le_bytes());
    let stencil_off = push_slice(&mut upload_bytes, &[0x5A, 0xA5, 0x01, 0xFF]);

    let upload = gpu.create_buffer(
        &BufferDesc::new(upload_bytes.len() as u64, BufferUsage::STAGING)
            .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut map = gpu.map_buffer(upload, 0, upload_bytes.len() as u64)?;
        map.write(0, &upload_bytes)?;
        gpu.unmap_buffer(map);
    }

    const OUT_RECORDS: usize = 33;
    const OUT_BYTES: u64 = (OUT_RECORDS * 16) as u64;
    let out_buf = gpu.create_buffer(&BufferDesc::new(
        OUT_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    ))?;
    let readback = gpu.create_buffer(
        &BufferDesc::new(OUT_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let out_addr = gpu.buffer_address(out_buf)?;

    let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 4)];
    let root_params = [
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParameter::Table {
            shader_register: 1,
            register_space: 0,
            ranges: &table_ranges,
        },
    ];
    let static_samplers = [
        StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc {
                filter: Filter::Nearest,
                mip_filter: Filter::Nearest,
                address_u: AddressMode::Clamp,
                address_v: AddressMode::Clamp,
                address_w: AddressMode::Clamp,
                ..SamplerDesc::linear_wrap()
            },
        },
        StaticSampler {
            shader_register: 1,
            register_space: 0,
            desc: SamplerDesc {
                filter: Filter::Nearest,
                mip_filter: Filter::Nearest,
                address_u: AddressMode::Border,
                address_v: AddressMode::Border,
                address_w: AddressMode::Border,
                border_color: BorderColor::OpaqueWhite,
                ..SamplerDesc::linear_wrap()
            },
        },
    ];
    let signature = gpu.create_root_signature(
        &RootSignatureDesc::new(&root_params).with_static_samplers(&static_samplers),
    )?;
    let pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        signature,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let color_all = SubresourceRange::whole(TextureAspect::Color, 2, 1);
    let ds_all = SubresourceRange::single(TextureAspect::DepthStencil);
    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(r32u_tex, color_all, Common, CopyDest),
            Barrier::texture(r16u_tex, color_all, Common, CopyDest),
            Barrier::texture(r32s_tex, color_all, Common, CopyDest),
            Barrier::texture(ds_tex, ds_all, Common, CopyDest),
            Barrier::buffer(out_buf, Common, UnorderedAccess),
        ],
    )?;
    let copy_mip =
        |tex: TextureId, aspect: TextureAspect, mip: u32, off: u64, w: u32, pitch: u32| {
            BufferTextureCopy {
                buffer: upload,
                buffer_offset: off,
                row_pitch: pitch,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex,
                    subresource: SubresourceRange {
                        aspect,
                        base_mip: mip,
                        mip_count: 1,
                        base_layer: 0,
                        layer_count: 1,
                    },
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(w, w),
            }
        };
    gpu.copy_buffer_to_texture(
        list,
        &copy_mip(r32u_tex, TextureAspect::Color, 0, r32u_m0_off, 2, 8),
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &copy_mip(r32u_tex, TextureAspect::Color, 1, r32u_m1_off, 1, 4),
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &copy_mip(r16u_tex, TextureAspect::Color, 0, r16u_m0_off, 2, 4),
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &copy_mip(r16u_tex, TextureAspect::Color, 1, r16u_m1_off, 1, 2),
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &copy_mip(r32s_tex, TextureAspect::Color, 0, r32s_m0_off, 2, 8),
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &copy_mip(r32s_tex, TextureAspect::Color, 1, r32s_m1_off, 1, 4),
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &copy_mip(ds_tex, TextureAspect::Stencil, 0, stencil_off, 2, 2),
    )?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(r32u_tex, color_all, CopyDest, ShaderResource),
            Barrier::texture(r16u_tex, color_all, CopyDest, ShaderResource),
            Barrier::texture(r32s_tex, color_all, CopyDest, ShaderResource),
            Barrier::texture(ds_tex, ds_all, CopyDest, ShaderResource),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipeline)?;
    gpu.set_root_constants(
        list,
        RootConstants::new(0, &[out_addr as u32, (out_addr >> 32) as u32]),
    )?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 4)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    gpu.barriers(
        list,
        &[
            Barrier::buffer(out_buf, UnorderedAccess, ResourceState::CopySource),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    gpu.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), readback, 0),
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw = vec![0u8; OUT_BYTES as usize];
    {
        let mut map = gpu.map_buffer(readback, 0, OUT_BYTES)?;
        map.read(0, &mut raw)?;
        gpu.unmap_buffer(map);
    }
    let got: Vec<[u32; 4]> = raw
        .chunks_exact(16)
        .map(|chunk| {
            [
                u32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                u32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                u32::from_le_bytes(chunk[8..12].try_into().unwrap()),
                u32::from_le_bytes(chunk[12..16].try_into().unwrap()),
            ]
        })
        .collect();

    let expected: [(&str, [u32; 4]); OUT_RECORDS] = [
        ("R32Uint load(0,0)", [0xDEAD_BEEF, 0, 0, 1]),
        ("R32Uint load_mip(0,0,1)", [0xCAFE_BABE, 0, 0, 1]),
        ("R32Uint resinfo(0)", [2, 2, 0, 2]),
        ("R32Uint resinfo(1)", [1, 1, 0, 2]),
        ("R16Uint load(1,0)", [200, 0, 0, 1]),
        ("R16Uint load(1,1)", [65535, 0, 0, 1]),
        ("R16Uint load_mip(0,0,1)", [4321, 0, 0, 1]),
        ("R16Uint resinfo(0)", [2, 2, 0, 2]),
        ("R32Sint load(0,0)=-1", [neg_one, 0, 0, 1]),
        ("R32Sint load(1,0)=MIN", [i32_min, 0, 0, 1]),
        ("R32Sint load(0,1)=sNaN_bits", [raw_snan, 0, 0, 1]),
        ("R32Sint load_mip(0,0,1)=-999", [neg_999, 0, 0, 1]),
        ("R32Sint resinfo(0)", [2, 2, 0, 2]),
        ("Stencil load(0,0)", [0, 0x5A, 0, 1]),
        ("Stencil load(1,0)", [0, 0xA5, 0, 1]),
        ("Stencil load(0,1)", [0, 0x01, 0, 1]),
        ("Stencil load(1,1)", [0, 0xFF, 0, 1]),
        ("Stencil load_mip(0,0,0)", [0, 0x5A, 0, 1]),
        ("Stencil resinfo(0)", [2, 2, 0, 1]),
        ("R32Uint sample_lz(0.75,0.25)", [123, 0, 0, 1]),
        ("R32Sint sample_lz(0.25,0.25)=-1", [neg_one, 0, 0, 1]),
        ("R32Sint sample_lz(0.25,0.75)=sNaN", [raw_snan, 0, 0, 1]),
        ("Stencil sample_lz(0.75,0.25)", [0, 0xA5, 0, 1]),
        ("Stencil sample_lz(0.75,0.75)", [0, 0xFF, 0, 1]),
        ("R32Uint gather4_lz R", [456, 789, 123, 0xDEAD_BEEF]),
        ("R32Sint gather4_lz R", [raw_snan, 42, i32_min, neg_one]),
        ("Stencil gather4_lz G", [0x01, 0xFF, 0xA5, 0x5A]),
        ("Stencil gather4_lz A", [1, 1, 1, 1]),
        ("Stencil gather4_lz R", [0, 0, 0, 0]),
        ("R32Uint Border sample_lz", [0, 0, 0, 0]),
        ("R32Sint Border sample_lz", [0, 0, 0, 0]),
        ("Stencil Border sample_lz", [0, 0, 0, 0]),
        ("Stencil Border gather4_lz G", [0, 0, 0, 0]),
    ];
    for (idx, (label, want)) in expected.iter().enumerate() {
        ensure!(
            got[idx] == *want,
            "{label}: got {:?} ({:#010x?}), expected {:?} ({:#010x?})",
            got[idx],
            got[idx],
            want,
            want
        );
    }

    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_compute_pipeline(pipeline);
    gpu.destroy_root_signature(signature);
    gpu.destroy_descriptor_heap(srv_heap);
    for buf in [readback, out_buf, upload] {
        gpu.destroy_buffer(buf);
    }
    for view in [r32u_view, r16u_view, r32s_view, stencil_view] {
        gpu.destroy_texture_view(view);
    }
    for tex in [r32u_tex, r16u_tex, r32s_tex, ds_tex] {
        gpu.destroy_texture(tex);
    }

    Ok("integer/stencil slots: R32Uint/R16Uint/R32Sint(-1/MIN/sNaN) load/load_mip/resinfo/sample_lz/gather4_lz + border guard + D32FloatS8Uint Stencil (0,s,0,1) exact".to_string())
}
