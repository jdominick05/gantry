//! RFC 0005 binding 2 (`STORAGE_IMAGE`, 2D and 3D) proof on `VkHost`.
//!
//! Creates a 2D `R8G8B8A8Unorm` (`4x4`) and a 3D `R16G16B16A16Float` (`4x4x3`)
//! `STORAGE | COPY_SRC` texture, writes both views into a shader-visible
//! `DescriptorKind::UnorderedAccessView` heap, runs `VkHost` compute dispatches
//! whose hand-written SPIR-V modules read each storage slot from the UAV heap
//! record via an RFC 0008 root table address and write every texel through
//! `OpTypeImage %float 2D/3D 0 0 0 2 Unknown` + `OpImageWrite` at set 0
//! binding 2, transitions `UnorderedAccess -> CopySource`, copies both textures
//! back to host readback buffers, and asserts exact texel readback for every
//! 2D texel and every 3D slice, dual sampled+storage slot independence, slot
//! reuse after view destruction, UAV `copy_descriptors` / stale-view
//! `InvalidHandle`, and all named storage-slot refusals with zero Vulkan
//! validation errors.
//!
//! Also compiles multi-workgroup GFX10 machine-code compute shaders via both
//! `gfx10_spv::spirv::emit_compute` and `gfx10_spv::spirv::emit_compute_root`
//! (with `RootParameter::Constants`, `RootParameter::Table` over SRV+UAV+CBV
//! heaps, `StaticSampler`, `TablePtr32`, `Input::GroupId(0..2)`,
//! `Input::ThreadIdInGroup(0..2)`, `image_load` (`unorm=1, a16=1`), a slot-0
//! sentinel `image_store`, and EXEC-masked 2D (`unorm=1`) + 3D (`unorm=1, a16=1`)
//! `image_store`s, plus a mixed-view-heap `ShaderResourceView` table holding
//! `Descriptor::Texture`, `Descriptor::StorageTexture`, and
//! `Descriptor::Buffer` behind a single `TablePtr32`) on `VkHost`, verifying
//! every written texel and untouched sentinel.
//!
//! `cargo run --release --bin texstore -- [--device N] [--validation]`

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::texture::{self, TranslatedImageDescriptor, FORMAT_RGBA8_UNORM};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, Extent3, Offset3, RootConstants, RootDescriptor, SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    SamplerDesc,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    StaticSampler, TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{GpuError, GpuResult, HostGpu};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{
    emit_compute, emit_compute_root, RootBlock, RootShape, SgprBinding, TextureReflection,
};

// Cargo's bin discovery would take `src/bin/srgb.rs` for a binary of its own.
#[path = "texstore/int.rs"]
mod int;
#[path = "texstore/partial.rs"]
mod partial;
#[path = "texstore/rmw.rs"]
mod rmw;
#[path = "texstore/srgb.rs"]
mod srgb;

const W: u32 = 4;
const H: u32 = 4;
const D: u32 = 3;
const BYTES_2D: u64 = (W * H * 4) as u64;
const ROW_PITCH_3D: u32 = W * 8;
const SLICE_PITCH_3D: u32 = ROW_PITCH_3D * H;
const BYTES_3D: u64 = (SLICE_PITCH_3D * D) as u64;
const DEADLINE_NS: u64 = 5_000_000_000;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    let name = context.name.clone();
    let host = VkHost::new(context)?;
    let summary = verify(&host)?;
    drop(host);
    let rmw_summary = rmw::verify(validation, device)?;
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!("device: {name} | {summary} | {rmw_summary}");
    Ok(())
}

#[allow(dead_code)]
fn run(context: Context) -> Result<()> {
    // RFC 0005 section 6: refuse cleanly when a required feature is missing.
    texture::check_features(&context)?;
    let name = context.name.clone();
    let host = VkHost::new(context)?;
    let summary = verify(&host)?;
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!("device: {name} | {summary}");
    Ok(())
}

fn refused<T>(what: &str, result: GpuResult<T>, expected: GpuError) -> Result<()> {
    match result {
        Err(error) if error == expected => Ok(()),
        Err(error) => Err(anyhow!("{what}: expected {expected:?}, got {error:?}")),
        Ok(_) => Err(anyhow!("{what}: expected {expected:?}, got success")),
    }
}

fn expected_2d(x: u32, y: u32) -> [u8; 4] {
    let r = (x * 51 + 17) as u8;
    let g = (y * 63 + 23) as u8;
    let b = (x * 16 + y * 32 + 5) as u8;
    let a = (255 - (x * 16 + y * 16)) as u8;
    [r, g, b, a]
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0 {
        return sign;
    }
    let half_exp = exp - 127 + 15;
    debug_assert!(
        (1..=30).contains(&half_exp) && (mant & 0x1FFF) == 0,
        "expected exact normal binary16 value, got {value}"
    );
    sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
}

fn expected_3d_bits(x: u32, y: u32, z: u32) -> [u16; 4] {
    let r = (x * 2 + 1) as f32 * 0.125;
    let g = (y * 2 + 3) as f32 * 0.125;
    let b = (z * 4 + 1) as f32 * 0.125;
    let a = (x + y * 4 + z * 16 + 1) as f32 * 0.125;
    [
        f32_to_f16_bits(r),
        f32_to_f16_bits(g),
        f32_to_f16_bits(b),
        f32_to_f16_bits(a),
    ]
}

fn read(host: &dyn HostGpu, buffer: gantry_host_api::BufferId, len: u64) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; len as usize];
    let mut window = host.map_buffer(buffer, 0, len)?;
    window.read(0, &mut bytes)?;
    host.unmap_buffer(window);
    Ok(bytes)
}

fn verify(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;
    let color = SubresourceRange::single(TextureAspect::Color);

    // 1. Dual SAMPLED | STORAGE view independence + slot reuse after destroy.
    let dual_usage = TextureUsage {
        sampled: true,
        unordered_access: true,
        ..TextureUsage::NONE
    };
    let dual_tex = gpu.create_texture(&TextureDesc::texture_2d(
        W,
        H,
        Format::R8G8B8A8Unorm,
        dual_usage,
    ))?;
    let dual_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        dual_tex,
        Format::R8G8B8A8Unorm,
    ))?;
    let dual_srv = host.image_slot(dual_view)?;
    let dual_uav = host.storage_image_slot(dual_view)?;
    ensure!(
        dual_srv == 1 && dual_uav == 1,
        "dual view expected (srv=1, uav=1), got ({dual_srv}, {dual_uav})"
    );
    ensure!(
        host.image_slot(dual_view)? == dual_srv && host.storage_image_slot(dual_view)? == dual_uav,
        "repeated slot queries did not return the same slots"
    );
    gpu.destroy_texture_view(dual_view);
    gpu.wait_idle()?;

    // 2. Named refusals (checked before allocating the main test views).
    let sampled_tex = gpu.create_texture(&TextureDesc::texture_2d(
        W,
        H,
        Format::R8G8B8A8Unorm,
        TextureUsage::SAMPLED,
    ))?;
    let sampled_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        sampled_tex,
        Format::R8G8B8A8Unorm,
    ))?;
    let uav_only = TextureUsage {
        unordered_access: true,
        ..TextureUsage::NONE
    };
    let layered_tex = gpu.create_texture(
        &TextureDesc::texture_2d(W, H, Format::R8G8B8A8Unorm, uav_only).with_layers(6),
    )?;
    let array_view = gpu.create_texture_view(&TextureViewDesc {
        texture: layered_tex,
        dimension: TextureViewDimension::Cube,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 6,
    })?;
    let mipped_tex = gpu.create_texture(
        &TextureDesc::texture_2d(W, H, Format::R8G8B8A8Unorm, uav_only).with_mips(2),
    )?;
    let mipped_view = gpu.create_texture_view(&TextureViewDesc {
        mip_count: 2,
        ..TextureViewDesc::level_zero(mipped_tex, Format::R8G8B8A8Unorm)
    })?;
    let int_tex = gpu.create_texture(&TextureDesc::texture_2d(W, H, Format::R16Uint, uav_only))?;
    let int_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(int_tex, Format::R16Uint))?;

    let probe_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        1,
    ))?;
    let refusals = [
        (
            "dead view storage_image_slot",
            host.storage_image_slot(dual_view),
            GpuError::InvalidHandle,
        ),
        (
            "sampled-only storage_image_slot",
            host.storage_image_slot(sampled_view),
            GpuError::InvalidArgument("storage slot needs a storage view"),
        ),
        (
            "sampled-only UAV write_descriptors",
            gpu.write_descriptors(probe_heap, 0, &[Descriptor::Texture(sampled_view)])
                .map(|()| 0),
            GpuError::InvalidArgument("texture is not an unordered access"),
        ),
        (
            "cube storage_image_slot",
            host.storage_image_slot(array_view),
            GpuError::Unsupported("storage slot view"),
        ),
        (
            "multi-mip storage_image_slot",
            host.storage_image_slot(mipped_view),
            GpuError::Unsupported("storage slot view"),
        ),
    ];
    let refusal_count = refusals.len();
    for (what, result, expected) in refusals {
        refused(what, result, expected)?;
    }

    // 3. Create 2D R8G8B8A8Unorm and 3D R16G16B16A16Float STORAGE | COPY_SRC textures.
    let storage_copy = TextureUsage {
        unordered_access: true,
        copy_source: true,
        ..TextureUsage::NONE
    };
    let tex_2d = gpu.create_texture(&TextureDesc::texture_2d(
        W,
        H,
        Format::R8G8B8A8Unorm,
        storage_copy,
    ))?;
    let view_2d =
        gpu.create_texture_view(&TextureViewDesc::level_zero(tex_2d, Format::R8G8B8A8Unorm))?;

    let tex_3d = gpu.create_texture(&TextureDesc::texture_3d(
        W,
        H,
        D,
        Format::R16G16B16A16Float,
        storage_copy,
    ))?;
    let view_3d = gpu.create_texture_view(&TextureViewDesc {
        texture: tex_3d,
        dimension: TextureViewDimension::D3,
        format: Format::R16G16B16A16Float,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;

    // 4. Write both views into a shader-visible UAV heap, plus copy_descriptors
    //    and stale-view InvalidHandle check.
    let uav_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        4,
    ))?;
    let decoy = gpu.create_buffer(&BufferDesc::new(
        64,
        BufferUsage {
            unordered_access: true,
            ..BufferUsage::NONE
        },
    ))?;
    let decoy_addr = gpu.buffer_address(decoy)?;
    gpu.write_descriptors(
        uav_heap,
        0,
        &[Descriptor::Buffer(BufferView::raw(decoy_addr, 64))],
    )?;
    gpu.write_descriptors(
        uav_heap,
        1,
        &[Descriptor::Texture(view_2d), Descriptor::Texture(view_3d)],
    )?;
    // Copy slot 1 (view_2d) to slot 3 and verify copy_descriptors succeeds.
    gpu.copy_descriptors(&[DescriptorCopy::new(
        DescriptorRange::new(uav_heap, 3, 1),
        DescriptorRange::new(uav_heap, 1, 1),
    )])?;
    gpu.descriptors_written(DescriptorRange::new(uav_heap, 0, 4));

    let slot_2d = host.storage_image_slot(view_2d)?;
    let slot_3d = host.storage_image_slot(view_3d)?;
    ensure!(
        slot_2d == 1 && slot_3d == 2,
        "expected reused storage slot 1 for 2D and slot 2 for 3D, got ({slot_2d}, {slot_3d})"
    );

    // 5. Pipelines, table signature, dispatches, and readbacks.
    let table_ranges = [TableRange::new(DescriptorKind::UnorderedAccessView, 2)];
    let params = [RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges: &table_ranges,
    }];
    let signature = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;

    let spv_2d = spirv::store_shader(false);
    let spv_3d = spirv::store_shader(true);
    let pipe_2d = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        signature,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&spv_2d), "main"),
    ))?;
    let pipe_3d = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        signature,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&spv_3d), "main"),
    ))?;

    // Stale-view check on a bound UAV range before the main dispatches.
    let temp_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(tex_2d, Format::R8G8B8A8Unorm))?;
    let temp_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        2,
    ))?;
    gpu.write_descriptors(
        temp_heap,
        0,
        &[Descriptor::Texture(view_2d), Descriptor::Texture(temp_view)],
    )?;
    let stale_list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(stale_list)?;
    gpu.bind_compute_pipeline(stale_list, pipe_2d)?;
    gpu.set_descriptor_table(
        stale_list,
        DescriptorTable::new(0, &[DescriptorRange::new(temp_heap, 0, 2)]),
    )?;
    gpu.destroy_texture_view(temp_view);
    refused(
        "dispatch after UAV table view destroyed",
        gpu.dispatch(stale_list, DispatchArgs::new(1, 1, 1)),
        GpuError::InvalidHandle,
    )?;
    gpu.reset_command_list(stale_list)?;
    gpu.destroy_command_list(stale_list);
    gpu.destroy_descriptor_heap(temp_heap);

    let readback_2d = gpu.create_buffer(
        &BufferDesc::new(BYTES_2D, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let readback_3d = gpu.create_buffer(
        &BufferDesc::new(BYTES_3D, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_2d, color, Common, UnorderedAccess),
            Barrier::texture(tex_3d, color, Common, UnorderedAccess),
            Barrier::buffer(readback_2d, Common, CopyDest),
            Barrier::buffer(readback_3d, Common, CopyDest),
        ],
    )?;
    let table_range = [DescriptorRange::new(uav_heap, 1, 2)];
    gpu.bind_compute_pipeline(list, pipe_2d)?;
    gpu.set_descriptor_table(list, DescriptorTable::new(0, &table_range))?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;

    gpu.bind_compute_pipeline(list, pipe_3d)?;
    gpu.set_descriptor_table(list, DescriptorTable::new(0, &table_range))?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;

    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_2d, color, UnorderedAccess, CopySource),
            Barrier::texture(tex_3d, color, UnorderedAccess, CopySource),
        ],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback_2d,
            buffer_offset: 0,
            row_pitch: W * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex_2d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(W, H),
        },
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback_3d,
            buffer_offset: 0,
            row_pitch: ROW_PITCH_3D,
            slice_pitch: SLICE_PITCH_3D,
            texture: TextureSubresource {
                texture: tex_3d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::new(W, H, D),
        },
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    // 6. Verify every 2D texel and every 3D texel across all 3 slices.
    let got_2d = read(gpu, readback_2d, BYTES_2D)?;
    for y in 0..H {
        for x in 0..W {
            let idx = ((y * W + x) * 4) as usize;
            let got = [
                got_2d[idx],
                got_2d[idx + 1],
                got_2d[idx + 2],
                got_2d[idx + 3],
            ];
            let want = expected_2d(x, y);
            ensure!(
                got == want,
                "2D texel ({x}, {y}) mismatch: got {got:?}, expected {want:?}"
            );
        }
    }

    let got_3d = read(gpu, readback_3d, BYTES_3D)?;
    for z in 0..D {
        for y in 0..H {
            for x in 0..W {
                let idx = (z * SLICE_PITCH_3D + y * ROW_PITCH_3D + x * 8) as usize;
                let got = [
                    u16::from_le_bytes([got_3d[idx], got_3d[idx + 1]]),
                    u16::from_le_bytes([got_3d[idx + 2], got_3d[idx + 3]]),
                    u16::from_le_bytes([got_3d[idx + 4], got_3d[idx + 5]]),
                    u16::from_le_bytes([got_3d[idx + 6], got_3d[idx + 7]]),
                ];
                let want = expected_3d_bits(x, y, z);
                ensure!(
                    got == want,
                    "3D texel ({x}, {y}, {z}) mismatch: got {got:#06x?}, expected {want:#06x?}"
                );
            }
        }
    }

    // 7. Slot reuse after view destruction.
    gpu.destroy_texture_view(view_2d);
    gpu.wait_idle()?;
    let reused_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(tex_2d, Format::R8G8B8A8Unorm))?;
    let reused_slot = host.storage_image_slot(reused_view)?;
    ensure!(
        reused_slot == 1,
        "expected reused storage slot 1 after view destroy, got {reused_slot}"
    );

    gpu.wait_idle()?;
    let gfx10_summary = verify_gfx10_emitted(host)?;
    gpu.wait_idle()?;
    let root_summary = verify_gfx10_compute_root(host)?;
    gpu.wait_idle()?;
    let mixed_summary = verify_gfx10_mixed_view_heap(host)?;
    gpu.wait_idle()?;
    let nsa_summary = verify_gfx10_nsa(host)?;
    gpu.wait_idle()?;
    let dims_summary = verify_dimensions_store(host)?;
    gpu.wait_idle()?;
    let atomic_summary = verify_gfx10_atomics_and_store_mip(host)?;
    gpu.wait_idle()?;
    let srgb_summary = srgb::verify(host)?;
    gpu.wait_idle()?;
    // Non-`R32Uint` integer storage views are accepted when the format supports
    // `STORAGE_WRITE_WITHOUT_FORMAT`, and refused as `"storage slot write without format"` otherwise.
    match host.storage_image_slot(int_view) {
        Ok(slot) => {
            ensure!(slot > 0, "R16Uint storage slot was 0");
            gpu.write_descriptors(probe_heap, 0, &[Descriptor::Texture(int_view)])?;
        }
        Err(GpuError::Unsupported("storage slot write without format")) => {
            refused(
                "integer UAV write_descriptors without write_without_format",
                gpu.write_descriptors(probe_heap, 0, &[Descriptor::Texture(int_view)])
                    .map(|()| 0),
                GpuError::Unsupported("storage slot write without format"),
            )?;
        }
        Err(other) => anyhow::bail!("unexpected R16Uint storage_image_slot error: {other:?}"),
    }
    let int_summary = int::verify(host)?;
    gpu.wait_idle()?;
    let d16_summary = verify_d16_store(host)?;
    gpu.wait_idle()?;
    let partial_summary = partial::verify(host)?;

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe_3d);
    gpu.destroy_compute_pipeline(pipe_2d);
    gpu.destroy_root_signature(signature);
    for heap in [uav_heap, probe_heap] {
        gpu.destroy_descriptor_heap(heap);
    }
    for buf in [readback_3d, readback_2d, decoy] {
        gpu.destroy_buffer(buf);
    }
    for view in [
        reused_view,
        view_3d,
        int_view,
        mipped_view,
        array_view,
        sampled_view,
    ] {
        gpu.destroy_texture_view(view);
    }
    for tex in [
        tex_3d,
        tex_2d,
        int_tex,
        mipped_tex,
        layered_tex,
        sampled_tex,
        dual_tex,
    ] {
        gpu.destroy_texture(tex);
    }

    Ok(format!(
        "2D 4x4 R8G8B8A8Unorm (16/16 texels exact) + 3D 4x4x3 R16G16B16A16Float (48/48 texels exact across 3 slices) via UAV heap + binding 2 | {gfx10_summary} | {root_summary} | {mixed_summary} | {nsa_summary} | {dims_summary} | {atomic_summary} | {srgb_summary} | {int_summary} | {d16_summary} | {partial_summary} | slots (2D={slot_2d}, 3D={slot_3d}, reused={reused_slot}, dual srv={dual_srv}/uav={dual_uav}) | {refusal_count} refusals"
    ))
}

const STORE_DIMS_PROGRAM: [u32; 27] = [
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0
    0xFA00_0000,
    0xF40C_0402, // s_load_dwordx8 s[16:23], s[4:5], 32
    0xFA00_0020,
    0xF40C_0602, // s_load_dwordx8 s[24:31], s[4:5], 64
    0xFA00_0040,
    0x7E10_0D00, // v_cvt_f32_u32 v8, v0
    0x1010_10FF, // v_mul_f32 v8, 0.25, v8
    0x3E80_0000,
    0x7E12_0D01, // v_cvt_f32_u32 v9, v1
    0x1012_12FF, // v_mul_f32 v9, 0.25, v9
    0x3E80_0000,
    0x7E14_0D02, // v_cvt_f32_u32 v10, v2
    0x1014_14F0, // v_mul_f32 v10, 0.5, v10
    0x7E16_02F2, // v_mov_b32 v11, 1.0
    0xF020_1F28, // image_store v[8:11], v[0:2], s[24:31] dmask:0xf dim:2D_ARRAY unorm:1
    0x0006_0800,
    0x7DA4_0480, // v_cmpx_eq_u32 0, v2
    0x7DA8_0283, // v_cmpx_gt_u32 3, v1
    0xF020_1F20, // image_store v[8:11], v[0:1], s[16:23] dmask:0xf dim:1D_ARRAY unorm:1
    0x0004_0800,
    0x7DA4_0280, // v_cmpx_eq_u32 0, v1
    0xF020_1F00, // image_store v[8:11], v0, s[8:15] dmask:0xf dim:1D unorm:1
    0x0002_0800,
    0xBF81_0000, // s_endpgm
];

fn verify_dimensions_store(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;
    let code: Vec<u8> = STORE_DIMS_PROGRAM
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let input = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("missing input register {reg:?}"))
    };
    let io = Io {
        inputs: vec![
            (input(Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (input(Reg::V(1))?, Input::ThreadIdInGroup(1)),
            (input(Reg::V(2))?, Input::ThreadIdInGroup(2)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Table(1)], false)?;
    let bindings = [(0, SgprBinding::TablePtr32 { field: 0, range: 0 })];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [4, 4, 2], 0)?;
    ensure!(
        module.texture == Some(TextureReflection::storage_only()),
        "unexpected dims store reflection: {:?}",
        module.texture
    );

    let uav_copy = TextureUsage {
        unordered_access: true,
        copy_source: true,
        ..TextureUsage::NONE
    };
    let tex_1d =
        gpu.create_texture(&TextureDesc::texture_1d(4, Format::R8G8B8A8Unorm, uav_copy))?;
    let view_1d = gpu.create_texture_view(&TextureViewDesc {
        texture: tex_1d,
        dimension: TextureViewDimension::D1,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;
    let tex_1da = gpu.create_texture(
        &TextureDesc::texture_1d(4, Format::R8G8B8A8Unorm, uav_copy).with_layers(3),
    )?;
    let view_1da = gpu.create_texture_view(&TextureViewDesc {
        texture: tex_1da,
        dimension: TextureViewDimension::D1Array,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 3,
    })?;
    let tex_2da = gpu.create_texture(
        &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, uav_copy).with_layers(2),
    )?;
    let view_2da =
        gpu.create_texture_view(&TextureViewDesc::array(tex_2da, Format::R8G8B8A8Unorm, 2))?;

    let uav_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        3,
    ))?;
    gpu.write_descriptors(
        uav_heap,
        0,
        &[
            Descriptor::StorageTexture(view_1d),
            Descriptor::StorageTexture(view_1da),
            Descriptor::StorageTexture(view_2da),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(uav_heap, 0, 3));

    let ranges = [TableRange::new(DescriptorKind::UnorderedAccessView, 3)];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges: &ranges,
    }]))?;
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let rb_1d = gpu.create_buffer(
        &BufferDesc::new(16, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_1da = gpu.create_buffer(
        &BufferDesc::new(48, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_2da = gpu.create_buffer(
        &BufferDesc::new(128, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let all_1d = SubresourceRange::single(TextureAspect::Color);
    let all_1da = SubresourceRange::whole(TextureAspect::Color, 1, 3);
    let all_2da = SubresourceRange::whole(TextureAspect::Color, 1, 2);

    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_1d, all_1d, Common, UnorderedAccess),
            Barrier::texture(tex_1da, all_1da, Common, UnorderedAccess),
            Barrier::texture(tex_2da, all_2da, Common, UnorderedAccess),
            Barrier::buffer(rb_1d, Common, CopyDest),
            Barrier::buffer(rb_1da, Common, CopyDest),
            Barrier::buffer(rb_2da, Common, CopyDest),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(0, &[DescriptorRange::new(uav_heap, 0, 3)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_1d, all_1d, UnorderedAccess, CopySource),
            Barrier::texture(tex_1da, all_1da, UnorderedAccess, CopySource),
            Barrier::texture(tex_2da, all_2da, UnorderedAccess, CopySource),
        ],
    )?;
    for (tex, rb, slice, layers, ext) in [
        (tex_1d, rb_1d, 0u32, 1, Extent3::new(4, 1, 1)),
        (tex_1da, rb_1da, 16, 3, Extent3::new(4, 1, 1)),
        (tex_2da, rb_2da, 64, 2, Extent3::new(4, 4, 1)),
    ] {
        for layer in 0..layers {
            gpu.copy_texture_to_buffer(
                list,
                &BufferTextureCopy {
                    buffer: rb,
                    buffer_offset: u64::from(layer) * u64::from(slice),
                    row_pitch: 16,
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
                    extent: ext,
                },
            )?;
        }
    }
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let check_texel = |got: &[u8], x: u32, y: u32, z: u32, label: &str| -> Result<()> {
        let want = [
            (x as f32 * 0.25 * 255.0).round() as u8,
            (y as f32 * 0.25 * 255.0).round() as u8,
            (z as f32 * 0.5 * 255.0).round() as u8,
            255u8,
        ];
        for ch in 0..4 {
            ensure!(
                got[ch].abs_diff(want[ch]) <= 1,
                "{label} ({x},{y},{z}) ch={ch}: got {}, expected {}",
                got[ch],
                want[ch]
            );
        }
        Ok(())
    };
    let got_1d = read(gpu, rb_1d, 16)?;
    for x in 0..4 {
        check_texel(&got_1d[(x * 4) as usize..], x, 0, 0, "store 1D")?;
    }
    let got_1da = read(gpu, rb_1da, 48)?;
    for l in 0..3 {
        for x in 0..4 {
            check_texel(
                &got_1da[((l * 4 + x) * 4) as usize..],
                x,
                l,
                0,
                "store 1DArray",
            )?;
        }
    }
    let got_2da = read(gpu, rb_2da, 128)?;
    for l in 0..2 {
        for y in 0..4 {
            for x in 0..4 {
                check_texel(
                    &got_2da[(((l * 4 + y) * 4 + x) * 4) as usize..],
                    x,
                    y,
                    l,
                    "store 2DArray",
                )?;
            }
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_descriptor_heap(uav_heap);
    for buf in [rb_2da, rb_1da, rb_1d] {
        gpu.destroy_buffer(buf);
    }
    for view in [view_2da, view_1da, view_1d] {
        gpu.destroy_texture_view(view);
    }
    for tex in [tex_2da, tex_1da, tex_1d] {
        gpu.destroy_texture(tex);
    }
    Ok("GFX10 1D/1DArray/2DArray EXEC-masked image_store: 48/48 texels exact".to_string())
}

/// Multi-workgroup (`[2, 2, 2]` x `[2, 2, 2]`) GFX10 program compiled by
/// `gfx10_spv::spirv::emit_compute`:
/// - `s[0:1]` = descriptor table address (`push_dwords = 2`)
/// - `s[2:4]` = `GroupId(0..2)`
/// - `v[0:2]` = `ThreadIdInGroup(0..2)`
/// - Loads 4 T#s from `s[0:1]` (+0: 2D SRV, +32: 2D UAV, +64: 3D UAV, +96: null slot 0)
/// - `image_load` (`unorm=1, a16=1`) from 2D SRV at `(x, y)`
/// - `image_store` (`dim=2D, unorm=1, a16=1`) to null T# (`slot == 0`)
/// - EXEC-masked (`z == 0 && (x + y) < 6`) 2D `image_store` (`unorm=1`)
/// - Restores EXEC, then EXEC-masked (`z < 3 && (x + y + z) < 8`) 3D
///   `image_store` (`unorm=1, a16=1`)
///
/// `spirv/tests/image.rs` duplicates these words in
/// `texstore_demo_program_emits_and_executes`; change both.
const GFX10_PROGRAM: [u32; 57] = [
    0x7E06_0202, // v_mov_b32 v3, s2
    0x3406_0681, // v_lshlrev_b32 v3, 1, v3
    0x3806_0103, // v_or_b32 v3, v3, v0          ; x = (wg_x << 1) | tid_x
    0x7E08_0203, // v_mov_b32 v4, s3
    0x3408_0881, // v_lshlrev_b32 v4, 1, v4
    0x3808_0304, // v_or_b32 v4, v4, v1          ; y = (wg_y << 1) | tid_y
    0x7E0A_0204, // v_mov_b32 v5, s4
    0x340A_0A81, // v_lshlrev_b32 v5, 1, v5
    0x380A_0505, // v_or_b32 v5, v5, v2          ; z = (wg_z << 1) | tid_z
    0x340C_0890, // v_lshlrev_b32 v6, 16, v4
    0x380C_0706, // v_or_b32 v6, v6, v3          ; a16 packed (y << 16) | x
    0x7E0E_0305, // v_mov_b32 v7, v5             ; a16 z
    0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null   ; 2D SRV T#
    0xFA00_0000,
    0xF40C_0400, // s_load_dwordx8 s[16:23], s[0:1], 32    ; 2D UAV T#
    0xFA00_0020,
    0xF40C_0600, // s_load_dwordx8 s[24:31], s[0:1], 64    ; 3D UAV T#
    0xFA00_0040,
    0xF40C_0800, // s_load_dwordx8 s[32:39], s[0:1], 96    ; null slot-0 T#
    0xFA00_0060,
    0xF000_1F08, // image_load v[8:11], v6, s[8:15] dmask:0xf dim:2D unorm:1 a16:1
    0x4002_0806,
    0xF020_1F08, // image_store v[8:11], v6, s[32:39] dmask:0xf dim:2D unorm:1 a16:1
    0x4008_0806,
    0x7D84_0A80, // v_cmp_eq_u32 vcc, 0, v5
    0xBEA8_246A, // s_and_saveexec_b64 s[40:41], vcc
    0x4A18_0903, // v_add_nc_u32 v12, v3, v4
    0x7D88_1886, // v_cmp_gt_u32 vcc, 6, v12
    0xBEAA_246A, // s_and_saveexec_b64 s[42:43], vcc
    0xF020_1F08, // image_store v[8:11], v[3:4], s[16:23] dmask:0xf dim:2D unorm:1
    0x0004_0803,
    0xBEFE_0428, // s_mov_b64 exec, s[40:41]
    0x7DA8_0A83, // v_cmpx_gt_u32 3, v5
    0x4A18_0903, // v_add_nc_u32 v12, v3, v4
    0x4A18_0B0C, // v_add_nc_u32 v12, v12, v5
    0x7DA8_1888, // v_cmpx_gt_u32 8, v12
    0x7E1C_0D03, // v_cvt_f32_u32 v14, v3
    0x101C_1CFF, // v_mul_f32 v14, lit(0.25), v14
    0x3E80_0000,
    0x061C_1CFF, // v_add_f32 v14, lit(0.125), v14
    0x3E00_0000,
    0x7E1E_0D04, // v_cvt_f32_u32 v15, v4
    0x101E_1EFF, // v_mul_f32 v15, lit(0.25), v15
    0x3E80_0000,
    0x061E_1EFF, // v_add_f32 v15, lit(0.125), v15
    0x3E00_0000,
    0x7E20_0D05, // v_cvt_f32_u32 v16, v5
    0x1020_20F0, // v_mul_f32 v16, 0.5, v16
    0x0620_20FF, // v_add_f32 v16, lit(0.125), v16
    0x3E00_0000,
    0x7E22_0D05, // v_cvt_f32_u32 v17, v5
    0x1022_22FF, // v_mul_f32 v17, lit(0.25), v17
    0x3E80_0000,
    0x0622_230B, // v_add_f32 v17, v11, v17
    0xF020_1F10, // image_store v[14:17], v[6:7], s[24:31] dmask:0xf dim:3D unorm:1 a16:1
    0x4006_0E06,
    0xBF81_0000, // s_endpgm
];

fn gfx10_source_texel(x: u32, y: u32) -> [u8; 4] {
    let base = expected_2d(x, y);
    let a = if ((x ^ y) & 1) != 0 { 255 } else { 0 };
    [base[0], base[1], base[2], a]
}

fn verify_gfx10_emitted(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;
    let color = SubresourceRange::single(TextureAspect::Color);

    let code: Vec<u8> = GFX10_PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let input = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("missing input register {reg:?}"))
    };
    let io = Io {
        inputs: vec![
            (input(Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (input(Reg::V(1))?, Input::ThreadIdInGroup(1)),
            (input(Reg::V(2))?, Input::ThreadIdInGroup(2)),
            (input(Reg::S(2))?, Input::GroupId(0)),
            (input(Reg::S(3))?, Input::GroupId(1)),
            (input(Reg::S(4))?, Input::GroupId(2)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 2, [2, 2, 2])?;
    let reflection = module
        .texture
        .ok_or_else(|| anyhow!("emitted shader missing texture reflection"))?;
    ensure!(
        reflection
            == TextureReflection {
                set: 0,
                image_binding: 0,
                sampler_binding: 1,
                storage_image_binding: 2,
                uses_images: true,
                uses_samplers: false,
                uses_storage_images: true,
            },
        "unexpected reflection {reflection:?}"
    );

    let srv_usage = TextureUsage {
        sampled: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let uav_usage = TextureUsage {
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let src_tex = gpu.create_texture(&TextureDesc::texture_2d(
        W,
        H,
        Format::R8G8B8A8Unorm,
        srv_usage,
    ))?;
    let src_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(src_tex, Format::R8G8B8A8Unorm))?;
    let dst_2d = gpu.create_texture(&TextureDesc::texture_2d(
        W,
        H,
        Format::R8G8B8A8Unorm,
        uav_usage,
    ))?;
    let dst_2d_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(dst_2d, Format::R8G8B8A8Unorm))?;
    let dst_3d = gpu.create_texture(&TextureDesc::texture_3d(
        W,
        H,
        D,
        Format::R16G16B16A16Float,
        uav_usage,
    ))?;
    let dst_3d_view = gpu.create_texture_view(&TextureViewDesc {
        texture: dst_3d,
        dimension: TextureViewDimension::D3,
        format: Format::R16G16B16A16Float,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;

    let src_slot = host.image_slot(src_view)?;
    let dst_2d_slot = host.storage_image_slot(dst_2d_view)?;
    let dst_3d_slot = host.storage_image_slot(dst_3d_view)?;

    let src_t = TranslatedImageDescriptor::new(src_slot, FORMAT_RGBA8_UNORM, W, H)?;
    let mut table_words = [0u32; 32]; // 4 x 8-dword T#s (4th is all zeros -> slot 0)
    table_words[0..8].copy_from_slice(&src_t.words());
    table_words[8] = dst_2d_slot;
    table_words[16] = dst_3d_slot;
    let table_bytes: Vec<u8> = table_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let table_buf = gpu.create_buffer(
        &BufferDesc::new(
            table_bytes.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(table_buf, 0, table_bytes.len() as u64)?;
        w.write(0, &table_bytes)?;
        gpu.unmap_buffer(w);
    }

    let mut src_bytes = Vec::with_capacity(BYTES_2D as usize);
    for y in 0..H {
        for x in 0..W {
            src_bytes.extend_from_slice(&gfx10_source_texel(x, y));
        }
    }
    const SENTINEL_2D: [u8; 4] = [0x11, 0x22, 0x33, 0x44];
    let sentinel_2d_bytes: Vec<u8> = SENTINEL_2D.repeat((W * H) as usize);
    const SENTINEL_3D: [u16; 4] = [0x3C00, 0x4000, 0x4200, 0x4400]; // 1, 2, 3, 4 in f16
    let sentinel_3d_bytes: Vec<u8> = SENTINEL_3D
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .cycle()
        .take(BYTES_3D as usize)
        .collect();

    let make_upload = |bytes: &[u8]| -> Result<gantry_host_api::BufferId> {
        let buf = gpu.create_buffer(
            &BufferDesc::new(
                bytes.len() as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let mut w = gpu.map_buffer(buf, 0, bytes.len() as u64)?;
        w.write(0, bytes)?;
        gpu.unmap_buffer(w);
        Ok(buf)
    };
    let up_src = make_upload(&src_bytes)?;
    let up_2d = make_upload(&sentinel_2d_bytes)?;
    let up_3d = make_upload(&sentinel_3d_bytes)?;

    let rb_2d = gpu.create_buffer(
        &BufferDesc::new(BYTES_2D, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_3d = gpu.create_buffer(
        &BufferDesc::new(BYTES_3D, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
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
    gpu.barriers(
        list,
        &[
            Barrier::texture(src_tex, color, Common, CopyDest),
            Barrier::texture(dst_2d, color, Common, CopyDest),
            Barrier::texture(dst_3d, color, Common, CopyDest),
            Barrier::buffer(rb_2d, Common, CopyDest),
            Barrier::buffer(rb_3d, Common, CopyDest),
        ],
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_src,
            buffer_offset: 0,
            row_pitch: W * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: src_tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(W, H),
        },
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_2d,
            buffer_offset: 0,
            row_pitch: W * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: dst_2d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(W, H),
        },
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_3d,
            buffer_offset: 0,
            row_pitch: ROW_PITCH_3D,
            slice_pitch: SLICE_PITCH_3D,
            texture: TextureSubresource {
                texture: dst_3d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::new(W, H, D),
        },
    )?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(src_tex, color, CopyDest, ShaderResource),
            Barrier::texture(dst_2d, color, CopyDest, UnorderedAccess),
            Barrier::texture(dst_3d, color, CopyDest, UnorderedAccess),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    let table_addr = gpu.buffer_address(table_buf)?;
    gpu.set_root_constants(
        list,
        RootConstants::new(0, &[table_addr as u32, (table_addr >> 32) as u32]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(2, 2, 2))?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(dst_2d, color, UnorderedAccess, CopySource),
            Barrier::texture(dst_3d, color, UnorderedAccess, CopySource),
        ],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_2d,
            buffer_offset: 0,
            row_pitch: W * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: dst_2d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(W, H),
        },
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_3d,
            buffer_offset: 0,
            row_pitch: ROW_PITCH_3D,
            slice_pitch: SLICE_PITCH_3D,
            texture: TextureSubresource {
                texture: dst_3d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::new(W, H, D),
        },
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let got_2d = read(gpu, rb_2d, BYTES_2D)?;
    for y in 0..H {
        for x in 0..W {
            let idx = ((y * W + x) * 4) as usize;
            let got = [
                got_2d[idx],
                got_2d[idx + 1],
                got_2d[idx + 2],
                got_2d[idx + 3],
            ];
            let want = if x + y < 6 {
                gfx10_source_texel(x, y)
            } else {
                SENTINEL_2D
            };
            ensure!(
                got == want,
                "GFX10 2D texel ({x}, {y}) mismatch: got {got:?}, expected {want:?}"
            );
        }
    }

    let got_3d = read(gpu, rb_3d, BYTES_3D)?;
    for z in 0..D {
        for y in 0..H {
            for x in 0..W {
                let idx = (z * SLICE_PITCH_3D + y * ROW_PITCH_3D + x * 8) as usize;
                let got = [
                    u16::from_le_bytes([got_3d[idx], got_3d[idx + 1]]),
                    u16::from_le_bytes([got_3d[idx + 2], got_3d[idx + 3]]),
                    u16::from_le_bytes([got_3d[idx + 4], got_3d[idx + 5]]),
                    u16::from_le_bytes([got_3d[idx + 6], got_3d[idx + 7]]),
                ];
                let want = if x + y + z < 8 {
                    let src_a = if ((x ^ y) & 1) != 0 { 1.0f32 } else { 0.0f32 };
                    [
                        f32_to_f16_bits(x as f32 * 0.25 + 0.125),
                        f32_to_f16_bits(y as f32 * 0.25 + 0.125),
                        f32_to_f16_bits(z as f32 * 0.5 + 0.125),
                        f32_to_f16_bits(src_a + z as f32 * 0.25),
                    ]
                } else {
                    SENTINEL_3D
                };
                ensure!(
                    got == want,
                    "GFX10 3D texel ({x}, {y}, {z}) mismatch: got {got:#06x?}, expected {want:#06x?}"
                );
            }
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    for buf in [rb_3d, rb_2d, up_3d, up_2d, up_src, table_buf] {
        gpu.destroy_buffer(buf);
    }
    for view in [dst_3d_view, dst_2d_view, src_view] {
        gpu.destroy_texture_view(view);
    }
    for tex in [dst_3d, dst_2d, src_tex] {
        gpu.destroy_texture(tex);
    }

    Ok("GFX10 emit_compute (2x2x2 workgroups, GroupId+ThreadId, image_load unorm/a16, slot-0 guard, EXEC-masked 2D+3D image_store: 16/16 2D + 48/48 3D exact)".to_string())
}

/// Multi-workgroup (`[2, 2, 2]` x `[2, 2, 2]`) GFX10 program compiled by
/// `gfx10_spv::spirv::emit_compute_root`:
/// - `s[0..2]` = `RootParameter::Constants(3)` (`c0 = 0`, `c1 = 0.25`, `c2 = 0.125`)
/// - `s3` = `TablePtr32(field=1, range=0)` (SRV heap, copied to `s10` + high word `0`)
/// - `s4` = `TablePtr32(field=1, range=1)` (UAV heap, copied to `s12` + high word `1`)
/// - `s5` = `TablePtr32(field=1, range=2)` (CBV heap, copied to `s14` + high word `0`)
/// - `s[6..8]` = `GroupId(0..2)`
/// - `v[0..2]` = `ThreadIdInGroup(0..2)`
/// - Static sampler in `RootSignatureDesc` -> trailing `sampler_table` `uvec2` checked by VkHost §6.3
const GFX10_ROOT_PROGRAM: [u32; 58] = [
    0xBE8A_0303, // s_mov_b32 s10, s3
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF40C_0405, // s_load_dwordx8 s[16:23], s[10:11], null   ; 2D SRV T#
    0xFA00_0000,
    0xBE8C_0304, // s_mov_b32 s12, s4
    0xBE8D_0381, // s_mov_b32 s13, 1                         ; nonzero constant high word
    0xF40C_0606, // s_load_dwordx8 s[24:31], s[12:13], null   ; 2D UAV T#
    0xFA00_0000,
    0xF40C_0806, // s_load_dwordx8 s[32:39], s[12:13], 32     ; 3D UAV T#
    0xFA00_0020,
    0xBE8E_0305, // s_mov_b32 s14, s5
    0xBE8F_0380, // s_mov_b32 s15, 0
    0xF408_0A07, // s_load_dwordx4 s[40:43], s[14:15], null   ; CBV V#
    0xFA00_0000,
    0xF428_0B14, // s_buffer_load_dwordx4 s[44:47], s[40:43], null
    0xFA00_0000,
    0x7E06_0206, // v_mov_b32 v3, s6
    0x3406_0681, // v_lshlrev_b32 v3, 1, v3
    0x3806_0103, // v_or_b32 v3, v3, v0          ; x = (wg_x << 1) | tid_x
    0x7E08_0207, // v_mov_b32 v4, s7
    0x3408_0881, // v_lshlrev_b32 v4, 1, v4
    0x3808_0304, // v_or_b32 v4, v4, v1          ; y = (wg_y << 1) | tid_y
    0x7E0A_0208, // v_mov_b32 v5, s8
    0x340A_0A81, // v_lshlrev_b32 v5, 1, v5
    0x380A_0505, // v_or_b32 v5, v5, v2          ; z = (wg_z << 1) | tid_z
    0x340C_0890, // v_lshlrev_b32 v6, 16, v4
    0x380C_0706, // v_or_b32 v6, v6, v3          ; a16 packed (y << 16) | x
    0x7E0E_0305, // v_mov_b32 v7, v5             ; a16 z
    0xF000_1F08, // image_load v[8:11], v6, s[16:23] dmask:0xf dim:2D unorm:1 a16:1
    0x4004_0806,
    0x7D84_0A80, // v_cmp_eq_u32 vcc, 0, v5
    0xBEB0_246A, // s_and_saveexec_b64 s[48:49], vcc
    0x4A18_0903, // v_add_nc_u32 v12, v3, v4
    0x7D88_1886, // v_cmp_gt_u32 vcc, 6, v12
    0xBEB2_246A, // s_and_saveexec_b64 s[50:51], vcc
    0xF020_1F08, // image_store v[8:11], v[3:4], s[24:31] dmask:0xf dim:2D unorm:1
    0x0006_0803,
    0xBEFE_0430, // s_mov_b64 exec, s[48:49]
    0x7DA8_0A83, // v_cmpx_gt_u32 3, v5
    0x4A18_0903, // v_add_nc_u32 v12, v3, v4
    0x4A18_0B0C, // v_add_nc_u32 v12, v12, v5
    0x7DA8_1888, // v_cmpx_gt_u32 8, v12
    0x7E1C_0D03, // v_cvt_f32_u32 v14, v3
    0x101C_1C01, // v_mul_f32 v14, s1, v14
    0x061C_1C02, // v_add_f32 v14, s2, v14       ; x * 0.25 + 0.125
    0x7E1E_0D04, // v_cvt_f32_u32 v15, v4
    0x101E_1E2D, // v_mul_f32 v15, s45, v15
    0x061E_1E2E, // v_add_f32 v15, s46, v15      ; y * cb1(0.25) + cb2(0.125)
    0x7E20_0D05, // v_cvt_f32_u32 v16, v5
    0x1020_202C, // v_mul_f32 v16, s44, v16
    0x0620_2002, // v_add_f32 v16, s2, v16       ; z * cb0(0.5) + 0.125
    0x7E22_0D05, // v_cvt_f32_u32 v17, v5
    0x1022_2201, // v_mul_f32 v17, s1, v17
    0x0622_230B, // v_add_f32 v17, v11, v17
    0x0622_222F, // v_add_f32 v17, s47, v17      ; v11 + z * 0.25 + cb3(0.0)
    0xF020_1F10, // image_store v[14:17], v[6:7], s[32:39] dmask:0xf dim:3D unorm:1 a16:1
    0x4008_0E06,
    0xBF81_0000, // s_endpgm
];

fn verify_gfx10_compute_root(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;
    let color = SubresourceRange::single(TextureAspect::Color);

    let code: Vec<u8> = GFX10_ROOT_PROGRAM
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let input = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("missing input register {reg:?}"))
    };
    let io = Io {
        inputs: vec![
            (input(Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (input(Reg::V(1))?, Input::ThreadIdInGroup(1)),
            (input(Reg::V(2))?, Input::ThreadIdInGroup(2)),
            (input(Reg::S(6))?, Input::GroupId(0)),
            (input(Reg::S(7))?, Input::GroupId(1)),
            (input(Reg::S(8))?, Input::GroupId(2)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Constants(3), RootShape::Table(3)], true)?;
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
        (2, SgprBinding::Constant { field: 0, dword: 2 }),
        (3, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 1 }),
        (5, SgprBinding::TablePtr32 { field: 1, range: 2 }),
    ];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [2, 2, 2], 0)?;

    let srv_usage = TextureUsage {
        sampled: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let uav_usage = TextureUsage {
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let src_tex = gpu.create_texture(&TextureDesc::texture_2d(
        W,
        H,
        Format::R8G8B8A8Unorm,
        srv_usage,
    ))?;
    let src_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(src_tex, Format::R8G8B8A8Unorm))?;
    let dst_2d = gpu.create_texture(&TextureDesc::texture_2d(
        W,
        H,
        Format::R8G8B8A8Unorm,
        uav_usage,
    ))?;
    let dst_2d_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(dst_2d, Format::R8G8B8A8Unorm))?;
    let dst_3d = gpu.create_texture(&TextureDesc::texture_3d(
        W,
        H,
        D,
        Format::R16G16B16A16Float,
        uav_usage,
    ))?;
    let dst_3d_view = gpu.create_texture_view(&TextureViewDesc {
        texture: dst_3d,
        dimension: TextureViewDimension::D3,
        format: Format::R16G16B16A16Float,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;

    let cbv_data: Vec<u8> = [0.5f32, 0.25, 0.125, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let cbv_buf = gpu.create_buffer(
        &BufferDesc::new(
            cbv_data.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(cbv_buf, 0, cbv_data.len() as u64)?;
        w.write(0, &cbv_data)?;
        gpu.unmap_buffer(w);
    }
    let cbv_addr = gpu.buffer_address(cbv_buf)?;

    let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        1,
    ))?;
    gpu.write_descriptors(srv_heap, 0, &[Descriptor::Texture(src_view)])?;
    let uav_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        2,
    ))?;
    gpu.write_descriptors(
        uav_heap,
        0,
        &[
            Descriptor::Texture(dst_2d_view),
            Descriptor::Texture(dst_3d_view),
        ],
    )?;
    let cbv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ConstantBufferView,
        1,
    ))?;
    gpu.write_descriptors(
        cbv_heap,
        0,
        &[Descriptor::Buffer(BufferView::raw(
            cbv_addr,
            cbv_data.len() as u64,
        ))],
    )?;
    gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 1));
    gpu.descriptors_written(DescriptorRange::new(uav_heap, 0, 2));
    gpu.descriptors_written(DescriptorRange::new(cbv_heap, 0, 1));

    let mut src_bytes = Vec::with_capacity(BYTES_2D as usize);
    for y in 0..H {
        for x in 0..W {
            src_bytes.extend_from_slice(&gfx10_source_texel(x, y));
        }
    }
    const SENTINEL_2D: [u8; 4] = [0x11, 0x22, 0x33, 0x44];
    let sentinel_2d_bytes: Vec<u8> = SENTINEL_2D.repeat((W * H) as usize);
    const SENTINEL_3D: [u16; 4] = [0x3C00, 0x4000, 0x4200, 0x4400];
    let sentinel_3d_bytes: Vec<u8> = SENTINEL_3D
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .cycle()
        .take(BYTES_3D as usize)
        .collect();

    let make_upload = |bytes: &[u8]| -> Result<gantry_host_api::BufferId> {
        let buf = gpu.create_buffer(
            &BufferDesc::new(
                bytes.len() as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let mut w = gpu.map_buffer(buf, 0, bytes.len() as u64)?;
        w.write(0, bytes)?;
        gpu.unmap_buffer(w);
        Ok(buf)
    };
    let up_src = make_upload(&src_bytes)?;
    let up_2d = make_upload(&sentinel_2d_bytes)?;
    let up_3d = make_upload(&sentinel_3d_bytes)?;

    let rb_2d = gpu.create_buffer(
        &BufferDesc::new(BYTES_2D, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_3d = gpu.create_buffer(
        &BufferDesc::new(BYTES_3D, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let table_ranges = [
        TableRange::new(DescriptorKind::ShaderResourceView, 1),
        TableRange::new(DescriptorKind::UnorderedAccessView, 2),
        TableRange::new(DescriptorKind::ConstantBufferView, 1),
    ];
    let params = [
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 3,
        },
        RootParameter::Table {
            shader_register: 1,
            register_space: 0,
            ranges: &table_ranges,
        },
    ];
    let static_samplers = [StaticSampler {
        shader_register: 0,
        register_space: 0,
        desc: SamplerDesc::linear_wrap(),
    }];
    let sig = gpu.create_root_signature(
        &RootSignatureDesc::new(&params).with_static_samplers(&static_samplers),
    )?;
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
    gpu.barriers(
        list,
        &[
            Barrier::texture(src_tex, color, Common, CopyDest),
            Barrier::texture(dst_2d, color, Common, CopyDest),
            Barrier::texture(dst_3d, color, Common, CopyDest),
            Barrier::buffer(rb_2d, Common, CopyDest),
            Barrier::buffer(rb_3d, Common, CopyDest),
        ],
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_src,
            buffer_offset: 0,
            row_pitch: W * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: src_tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(W, H),
        },
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_2d,
            buffer_offset: 0,
            row_pitch: W * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: dst_2d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(W, H),
        },
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_3d,
            buffer_offset: 0,
            row_pitch: ROW_PITCH_3D,
            slice_pitch: SLICE_PITCH_3D,
            texture: TextureSubresource {
                texture: dst_3d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::new(W, H, D),
        },
    )?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(src_tex, color, CopyDest, ShaderResource),
            Barrier::texture(dst_2d, color, CopyDest, UnorderedAccess),
            Barrier::texture(dst_3d, color, CopyDest, UnorderedAccess),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_root_constants(
        list,
        RootConstants::new(0, &[0, 0.25f32.to_bits(), 0.125f32.to_bits()]),
    )?;
    let ranges = [
        DescriptorRange::new(srv_heap, 0, 1),
        DescriptorRange::new(uav_heap, 0, 2),
        DescriptorRange::new(cbv_heap, 0, 1),
    ];
    gpu.set_descriptor_table(list, DescriptorTable::new(1, &ranges))?;
    gpu.dispatch(list, DispatchArgs::new(2, 2, 2))?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(dst_2d, color, UnorderedAccess, CopySource),
            Barrier::texture(dst_3d, color, UnorderedAccess, CopySource),
        ],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_2d,
            buffer_offset: 0,
            row_pitch: W * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: dst_2d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(W, H),
        },
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_3d,
            buffer_offset: 0,
            row_pitch: ROW_PITCH_3D,
            slice_pitch: SLICE_PITCH_3D,
            texture: TextureSubresource {
                texture: dst_3d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::new(W, H, D),
        },
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let got_2d = read(gpu, rb_2d, BYTES_2D)?;
    for y in 0..H {
        for x in 0..W {
            let idx = ((y * W + x) * 4) as usize;
            let got = [
                got_2d[idx],
                got_2d[idx + 1],
                got_2d[idx + 2],
                got_2d[idx + 3],
            ];
            let want = if x + y < 6 {
                gfx10_source_texel(x, y)
            } else {
                SENTINEL_2D
            };
            ensure!(
                got == want,
                "GFX10 root 2D texel ({x}, {y}) mismatch: got {got:?}, expected {want:?}"
            );
        }
    }

    let got_3d = read(gpu, rb_3d, BYTES_3D)?;
    for z in 0..D {
        for y in 0..H {
            for x in 0..W {
                let idx = (z * SLICE_PITCH_3D + y * ROW_PITCH_3D + x * 8) as usize;
                let got = [
                    u16::from_le_bytes([got_3d[idx], got_3d[idx + 1]]),
                    u16::from_le_bytes([got_3d[idx + 2], got_3d[idx + 3]]),
                    u16::from_le_bytes([got_3d[idx + 4], got_3d[idx + 5]]),
                    u16::from_le_bytes([got_3d[idx + 6], got_3d[idx + 7]]),
                ];
                let want = if x + y + z < 8 {
                    let src_a = if ((x ^ y) & 1) != 0 { 1.0f32 } else { 0.0f32 };
                    [
                        f32_to_f16_bits(x as f32 * 0.25 + 0.125),
                        f32_to_f16_bits(y as f32 * 0.25 + 0.125),
                        f32_to_f16_bits(z as f32 * 0.5 + 0.125),
                        f32_to_f16_bits(src_a + z as f32 * 0.25),
                    ]
                } else {
                    SENTINEL_3D
                };
                ensure!(
                    got == want,
                    "GFX10 root 3D texel ({x}, {y}, {z}) mismatch: got {got:#06x?}, expected {want:#06x?}"
                );
            }
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    for heap in [cbv_heap, uav_heap, srv_heap] {
        gpu.destroy_descriptor_heap(heap);
    }
    for buf in [rb_3d, rb_2d, up_3d, up_2d, up_src, cbv_buf] {
        gpu.destroy_buffer(buf);
    }
    for view in [dst_3d_view, dst_2d_view, src_view] {
        gpu.destroy_texture_view(view);
    }
    for tex in [dst_3d, dst_2d, src_tex] {
        gpu.destroy_texture(tex);
    }

    Ok("GFX10 emit_compute_root (Constants(3)+Table(SRV+UAV+CBV)+StaticSampler, TablePtr32, s_load_dwordx8/x4, s_buffer_load_dwordx4, 16/16 2D + 48/48 3D exact)".to_string())
}

/// Multi-workgroup (`[2, 2, 2]` x `[2, 2, 2]`) GFX10 program compiled by
/// `gfx10_spv::spirv::emit_compute_root` for a single mixed-view
/// `ShaderResourceView` heap:
/// - `s0` = `TablePtr32(field=0, range=0)` pointing at:
///   - offset 0 (slot 0): `Descriptor::Texture(srv_2d_view)` (binding 0)
///   - offset 32 (slot 1): `Descriptor::StorageTexture(uav_3d_view)` (binding 2)
///   - offset 64 (slot 2): `Descriptor::Buffer(cbv_view)` (V# record)
/// - `s[1..3]` = `GroupId(0..2)`
/// - `v[0..2]` = `ThreadIdInGroup(0..2)`
///
/// `spirv/tests/root.rs` duplicates these words in
/// `texstore_gfx10_mixed_heap_program_emits_and_runs`; change both.
const GFX10_MIXED_HEAP_PROGRAM: [u32; 44] = [
    0xBE8A_0300, // s_mov_b32 s10, s0
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF40C_0405, // s_load_dwordx8 s[16:23], s[10:11], null   ; slot 0: 2D SRV T#
    0xFA00_0000,
    0xF40C_0605, // s_load_dwordx8 s[24:31], s[10:11], 32     ; slot 1: 3D StorageTexture T#
    0xFA00_0020,
    0xF408_0805, // s_load_dwordx4 s[32:35], s[10:11], 64     ; slot 2: CBV V#
    0xFA00_0040,
    0xF428_0910, // s_buffer_load_dwordx4 s[36:39], s[32:35], null
    0xFA00_0000,
    0x7E06_0201, // v_mov_b32 v3, s1
    0x3406_0681, // v_lshlrev_b32 v3, 1, v3
    0x3806_0103, // v_or_b32 v3, v3, v0                       ; x = (wg_x << 1) | tid_x
    0x7E08_0202, // v_mov_b32 v4, s2
    0x3408_0881, // v_lshlrev_b32 v4, 1, v4
    0x3808_0304, // v_or_b32 v4, v4, v1                       ; y = (wg_y << 1) | tid_y
    0x7E0A_0203, // v_mov_b32 v5, s3
    0x340A_0A81, // v_lshlrev_b32 v5, 1, v5
    0x380A_0505, // v_or_b32 v5, v5, v2                       ; z = (wg_z << 1) | tid_z
    0x340C_0890, // v_lshlrev_b32 v6, 16, v4
    0x380C_0706, // v_or_b32 v6, v6, v3                       ; a16 packed (y << 16) | x
    0x7E0E_0305, // v_mov_b32 v7, v5                          ; a16 z
    0xF000_1F08, // image_load v[8:11], v6, s[16:23] dmask:0xf dim:2D unorm:1 a16:1
    0x4004_0806,
    0x7DA8_0A83, // v_cmpx_gt_u32 3, v5
    0x4A18_0903, // v_add_nc_u32 v12, v3, v4
    0x4A18_0B0C, // v_add_nc_u32 v12, v12, v5
    0x7DA8_1888, // v_cmpx_gt_u32 8, v12
    0x7E1C_0D03, // v_cvt_f32_u32 v14, v3
    0x101C_1C25, // v_mul_f32 v14, s37, v14
    0x061C_1C26, // v_add_f32 v14, s38, v14                   ; x * cb1(0.25) + cb2(0.125)
    0x7E1E_0D04, // v_cvt_f32_u32 v15, v4
    0x101E_1E25, // v_mul_f32 v15, s37, v15
    0x061E_1E26, // v_add_f32 v15, s38, v15                   ; y * cb1(0.25) + cb2(0.125)
    0x7E20_0D05, // v_cvt_f32_u32 v16, v5
    0x1020_2024, // v_mul_f32 v16, s36, v16
    0x0620_2026, // v_add_f32 v16, s38, v16                   ; z * cb0(0.5) + cb2(0.125)
    0x7E22_0D05, // v_cvt_f32_u32 v17, v5
    0x1022_2225, // v_mul_f32 v17, s37, v17
    0x0622_230B, // v_add_f32 v17, v11, v17
    0x0622_2227, // v_add_f32 v17, s39, v17                   ; v11 + z * cb1(0.25) + cb3(0.0)
    0xF020_1F10, // image_store v[14:17], v[6:7], s[24:31] dmask:0xf dim:3D unorm:1 a16:1
    0x4006_0E06,
    0xBF81_0000, // s_endpgm
];

fn verify_gfx10_mixed_view_heap(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;
    let color = SubresourceRange::single(TextureAspect::Color);

    let code: Vec<u8> = GFX10_MIXED_HEAP_PROGRAM
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let input = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("missing input register {reg:?}"))
    };
    let io = Io {
        inputs: vec![
            (input(Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (input(Reg::V(1))?, Input::ThreadIdInGroup(1)),
            (input(Reg::V(2))?, Input::ThreadIdInGroup(2)),
            (input(Reg::S(1))?, Input::GroupId(0)),
            (input(Reg::S(2))?, Input::GroupId(1)),
            (input(Reg::S(3))?, Input::GroupId(2)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Table(1)], false)?;
    let bindings = [(0, SgprBinding::TablePtr32 { field: 0, range: 0 })];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [2, 2, 2], 0)?;

    let srv_usage = TextureUsage {
        sampled: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let uav_usage = TextureUsage {
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let src_tex = gpu.create_texture(&TextureDesc::texture_2d(
        W,
        H,
        Format::R8G8B8A8Unorm,
        srv_usage,
    ))?;
    let srv_2d_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(src_tex, Format::R8G8B8A8Unorm))?;
    let dst_3d = gpu.create_texture(&TextureDesc::texture_3d(
        W,
        H,
        D,
        Format::R16G16B16A16Float,
        uav_usage,
    ))?;
    let uav_3d_view = gpu.create_texture_view(&TextureViewDesc {
        texture: dst_3d,
        dimension: TextureViewDimension::D3,
        format: Format::R16G16B16A16Float,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;

    let cbv_data: Vec<u8> = [0.5f32, 0.25, 0.125, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let cbv_buf = gpu.create_buffer(
        &BufferDesc::new(
            cbv_data.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(cbv_buf, 0, cbv_data.len() as u64)?;
        w.write(0, &cbv_data)?;
        gpu.unmap_buffer(w);
    }
    let cbv_addr = gpu.buffer_address(cbv_buf)?;

    // ONE shader-visible ShaderResourceView heap holding SRV 2D + StorageTexture 3D + CBV V#.
    let mixed_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        3,
    ))?;
    gpu.write_descriptors(
        mixed_heap,
        0,
        &[
            Descriptor::Texture(srv_2d_view),
            Descriptor::StorageTexture(uav_3d_view),
            Descriptor::Buffer(BufferView::raw(cbv_addr, cbv_data.len() as u64)),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(mixed_heap, 0, 3));

    let mut src_bytes = Vec::with_capacity(BYTES_2D as usize);
    for y in 0..H {
        for x in 0..W {
            src_bytes.extend_from_slice(&gfx10_source_texel(x, y));
        }
    }
    const SENTINEL_3D: [u16; 4] = [0x3C00, 0x4000, 0x4200, 0x4400];
    let sentinel_3d_bytes: Vec<u8> = SENTINEL_3D
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .cycle()
        .take(BYTES_3D as usize)
        .collect();

    let make_upload = |bytes: &[u8]| -> Result<gantry_host_api::BufferId> {
        let buf = gpu.create_buffer(
            &BufferDesc::new(
                bytes.len() as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let mut w = gpu.map_buffer(buf, 0, bytes.len() as u64)?;
        w.write(0, bytes)?;
        gpu.unmap_buffer(w);
        Ok(buf)
    };
    let up_src = make_upload(&src_bytes)?;
    let up_3d = make_upload(&sentinel_3d_bytes)?;
    let rb_3d = gpu.create_buffer(
        &BufferDesc::new(BYTES_3D, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 3)];
    let params = [RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges: &table_ranges,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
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
    gpu.barriers(
        list,
        &[
            Barrier::texture(src_tex, color, Common, CopyDest),
            Barrier::texture(dst_3d, color, Common, CopyDest),
            Barrier::buffer(rb_3d, Common, CopyDest),
        ],
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_src,
            buffer_offset: 0,
            row_pitch: W * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: src_tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(W, H),
        },
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_3d,
            buffer_offset: 0,
            row_pitch: ROW_PITCH_3D,
            slice_pitch: SLICE_PITCH_3D,
            texture: TextureSubresource {
                texture: dst_3d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::new(W, H, D),
        },
    )?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(src_tex, color, CopyDest, ShaderResource),
            Barrier::texture(dst_3d, color, CopyDest, UnorderedAccess),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(0, &[DescriptorRange::new(mixed_heap, 0, 3)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(2, 2, 2))?;
    gpu.barriers(
        list,
        &[Barrier::texture(dst_3d, color, UnorderedAccess, CopySource)],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_3d,
            buffer_offset: 0,
            row_pitch: ROW_PITCH_3D,
            slice_pitch: SLICE_PITCH_3D,
            texture: TextureSubresource {
                texture: dst_3d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::new(W, H, D),
        },
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let got_3d = read(gpu, rb_3d, BYTES_3D)?;
    for z in 0..D {
        for y in 0..H {
            for x in 0..W {
                let idx = (z * SLICE_PITCH_3D + y * ROW_PITCH_3D + x * 8) as usize;
                let got = [
                    u16::from_le_bytes([got_3d[idx], got_3d[idx + 1]]),
                    u16::from_le_bytes([got_3d[idx + 2], got_3d[idx + 3]]),
                    u16::from_le_bytes([got_3d[idx + 4], got_3d[idx + 5]]),
                    u16::from_le_bytes([got_3d[idx + 6], got_3d[idx + 7]]),
                ];
                let want = if x + y + z < 8 {
                    let src_a = if ((x ^ y) & 1) != 0 { 1.0f32 } else { 0.0f32 };
                    [
                        f32_to_f16_bits(x as f32 * 0.25 + 0.125),
                        f32_to_f16_bits(y as f32 * 0.25 + 0.125),
                        f32_to_f16_bits(z as f32 * 0.5 + 0.125),
                        f32_to_f16_bits(src_a + z as f32 * 0.25),
                    ]
                } else {
                    SENTINEL_3D
                };
                ensure!(
                    got == want,
                    "GFX10 mixed-heap 3D texel ({x}, {y}, {z}) mismatch: got {got:#06x?}, expected {want:#06x?}"
                );
            }
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_descriptor_heap(mixed_heap);
    for buf in [rb_3d, up_3d, up_src, cbv_buf] {
        gpu.destroy_buffer(buf);
    }
    for view in [uav_3d_view, srv_2d_view] {
        gpu.destroy_texture_view(view);
    }
    for tex in [dst_3d, src_tex] {
        gpu.destroy_texture(tex);
    }

    Ok(
        "GFX10 mixed SRV heap (TablePtr32 -> SRV 2D + StorageTexture 3D + CBV V#, 48/48 3D exact)"
            .to_string(),
    )
}

/// Multi-workgroup (`[2, 2, 2]` x `[2, 2, 2]`) GFX10 NSA program compiled by
/// `gfx10_spv::spirv::emit_compute`:
/// - `s[0:1]` = descriptor table address (`push_dwords = 2`)
/// - `s[2:4]` = `GroupId(0..2)`
/// - `v[0:2]` = `ThreadIdInGroup(0..2)`
/// - Non-contiguous coordinate VGPRs: `v7 = x`, `v3 = y`, `v9 = z`
/// - NSA 2D `image_load` (`[v7, v3]`, `unorm=1`) from 2D SRV
/// - EXEC-masked (`z < 3 && (x + y + z) < 8`) NSA 3D `image_store`
///   (`[v7, v3, v9]`, `unorm=1, a16=0`)
///
/// `spirv/tests/image.rs` duplicates these words in
/// `TEXSTORE_GFX10_NSA_WORDS`; change both.
const GFX10_NSA_PROGRAM: [u32; 42] = [
    0x7E0E_0202, // v_mov_b32 v7, s2
    0x340E_0E81, // v_lshlrev_b32 v7, 1, v7
    0x380E_0107, // v_or_b32 v7, v7, v0                      ; x = (wg_x << 1) | tid_x
    0x7E06_0203, // v_mov_b32 v3, s3
    0x3406_0681, // v_lshlrev_b32 v3, 1, v3
    0x3806_0303, // v_or_b32 v3, v3, v1                      ; y = (wg_y << 1) | tid_y
    0x7E12_0204, // v_mov_b32 v9, s4
    0x3412_1281, // v_lshlrev_b32 v9, 1, v9
    0x3812_0509, // v_or_b32 v9, v9, v2                      ; z = (wg_z << 1) | tid_z
    0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null     ; 2D SRV T#
    0xFA00_0000,
    0xF40C_0400, // s_load_dwordx8 s[16:23], s[0:1], 32      ; 3D UAV T#
    0xFA00_0020,
    0xF000_1F0A, // image_load v[10:13], [v7, v3], s[8:15] dmask:0xf dim:2D unorm:1 nsize:1
    0x0002_0A07,
    0x0000_0003,
    0x7DA8_1283, // v_cmpx_gt_u32 3, v9
    0x4A18_0707, // v_add_nc_u32 v12, v7, v3
    0x4A18_130C, // v_add_nc_u32 v12, v12, v9
    0x7DA8_1888, // v_cmpx_gt_u32 8, v12
    0x7E1C_0D07, // v_cvt_f32_u32 v14, v7
    0x101C_1CFF, // v_mul_f32 v14, lit(0.25), v14
    0x3E80_0000,
    0x061C_1CFF, // v_add_f32 v14, lit(0.125), v14
    0x3E00_0000,
    0x7E1E_0D03, // v_cvt_f32_u32 v15, v3
    0x101E_1EFF, // v_mul_f32 v15, lit(0.25), v15
    0x3E80_0000,
    0x061E_1EFF, // v_add_f32 v15, lit(0.125), v15
    0x3E00_0000,
    0x7E20_0D09, // v_cvt_f32_u32 v16, v9
    0x1020_20F0, // v_mul_f32 v16, 0.5, v16
    0x0620_20FF, // v_add_f32 v16, lit(0.125), v16
    0x3E00_0000,
    0x7E22_0D09, // v_cvt_f32_u32 v17, v9
    0x1022_22FF, // v_mul_f32 v17, lit(0.25), v17
    0x3E80_0000,
    0x0622_230D, // v_add_f32 v17, v13, v17
    0xF020_1F12, // image_store v[14:17], [v7, v3, v9], s[16:23] dmask:0xf dim:3D unorm:1 nsize:1
    0x0004_0E07,
    0x0000_0903,
    0xBF81_0000, // s_endpgm
];

fn verify_gfx10_nsa(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;
    let color = SubresourceRange::single(TextureAspect::Color);

    let code: Vec<u8> = GFX10_NSA_PROGRAM
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let input = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("missing input register {reg:?}"))
    };
    let io = Io {
        inputs: vec![
            (input(Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (input(Reg::V(1))?, Input::ThreadIdInGroup(1)),
            (input(Reg::V(2))?, Input::ThreadIdInGroup(2)),
            (input(Reg::S(2))?, Input::GroupId(0)),
            (input(Reg::S(3))?, Input::GroupId(1)),
            (input(Reg::S(4))?, Input::GroupId(2)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 2, [2, 2, 2])?;

    let srv_usage = TextureUsage {
        sampled: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let uav_usage = TextureUsage {
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let src_tex = gpu.create_texture(&TextureDesc::texture_2d(
        W,
        H,
        Format::R8G8B8A8Unorm,
        srv_usage,
    ))?;
    let src_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(src_tex, Format::R8G8B8A8Unorm))?;
    let dst_3d = gpu.create_texture(&TextureDesc::texture_3d(
        W,
        H,
        D,
        Format::R16G16B16A16Float,
        uav_usage,
    ))?;
    let dst_3d_view = gpu.create_texture_view(&TextureViewDesc {
        texture: dst_3d,
        dimension: TextureViewDimension::D3,
        format: Format::R16G16B16A16Float,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;

    let src_slot = host.image_slot(src_view)?;
    let dst_3d_slot = host.storage_image_slot(dst_3d_view)?;
    let src_t = TranslatedImageDescriptor::new(src_slot, FORMAT_RGBA8_UNORM, W, H)?;
    let mut table_words = [0u32; 16];
    table_words[0..8].copy_from_slice(&src_t.words());
    table_words[8] = dst_3d_slot;
    let table_bytes: Vec<u8> = table_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let table_buf = gpu.create_buffer(
        &BufferDesc::new(
            table_bytes.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(table_buf, 0, table_bytes.len() as u64)?;
        w.write(0, &table_bytes)?;
        gpu.unmap_buffer(w);
    }

    let mut src_bytes = Vec::with_capacity(BYTES_2D as usize);
    for y in 0..H {
        for x in 0..W {
            src_bytes.extend_from_slice(&gfx10_source_texel(x, y));
        }
    }
    const SENTINEL_3D: [u16; 4] = [0x3C00, 0x4000, 0x4200, 0x4400];
    let sentinel_3d_bytes: Vec<u8> = SENTINEL_3D
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .cycle()
        .take(BYTES_3D as usize)
        .collect();

    let make_upload = |bytes: &[u8]| -> Result<gantry_host_api::BufferId> {
        let buf = gpu.create_buffer(
            &BufferDesc::new(
                bytes.len() as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let mut w = gpu.map_buffer(buf, 0, bytes.len() as u64)?;
        w.write(0, bytes)?;
        gpu.unmap_buffer(w);
        Ok(buf)
    };
    let up_src = make_upload(&src_bytes)?;
    let up_3d = make_upload(&sentinel_3d_bytes)?;
    let rb_3d = gpu.create_buffer(
        &BufferDesc::new(BYTES_3D, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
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
    gpu.barriers(
        list,
        &[
            Barrier::texture(src_tex, color, Common, CopyDest),
            Barrier::texture(dst_3d, color, Common, CopyDest),
            Barrier::buffer(rb_3d, Common, CopyDest),
        ],
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_src,
            buffer_offset: 0,
            row_pitch: W * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: src_tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(W, H),
        },
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_3d,
            buffer_offset: 0,
            row_pitch: ROW_PITCH_3D,
            slice_pitch: SLICE_PITCH_3D,
            texture: TextureSubresource {
                texture: dst_3d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::new(W, H, D),
        },
    )?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(src_tex, color, CopyDest, ShaderResource),
            Barrier::texture(dst_3d, color, CopyDest, UnorderedAccess),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    let table_addr = gpu.buffer_address(table_buf)?;
    gpu.set_root_constants(
        list,
        RootConstants::new(0, &[table_addr as u32, (table_addr >> 32) as u32]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(2, 2, 2))?;
    gpu.barriers(
        list,
        &[Barrier::texture(dst_3d, color, UnorderedAccess, CopySource)],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_3d,
            buffer_offset: 0,
            row_pitch: ROW_PITCH_3D,
            slice_pitch: SLICE_PITCH_3D,
            texture: TextureSubresource {
                texture: dst_3d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::new(W, H, D),
        },
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let got_3d = read(gpu, rb_3d, BYTES_3D)?;
    for z in 0..D {
        for y in 0..H {
            for x in 0..W {
                let idx = (z * SLICE_PITCH_3D + y * ROW_PITCH_3D + x * 8) as usize;
                let got = [
                    u16::from_le_bytes([got_3d[idx], got_3d[idx + 1]]),
                    u16::from_le_bytes([got_3d[idx + 2], got_3d[idx + 3]]),
                    u16::from_le_bytes([got_3d[idx + 4], got_3d[idx + 5]]),
                    u16::from_le_bytes([got_3d[idx + 6], got_3d[idx + 7]]),
                ];
                let want = if x + y + z < 8 {
                    let src_a = if ((x ^ y) & 1) != 0 { 1.0f32 } else { 0.0f32 };
                    [
                        f32_to_f16_bits(x as f32 * 0.25 + 0.125),
                        f32_to_f16_bits(y as f32 * 0.25 + 0.125),
                        f32_to_f16_bits(z as f32 * 0.5 + 0.125),
                        f32_to_f16_bits(src_a + z as f32 * 0.25),
                    ]
                } else {
                    SENTINEL_3D
                };
                ensure!(
                    got == want,
                    "GFX10 NSA 3D texel ({x}, {y}, {z}) mismatch: got {got:#06x?}, expected {want:#06x?}"
                );
            }
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    for buf in [rb_3d, up_3d, up_src, table_buf] {
        gpu.destroy_buffer(buf);
    }
    for view in [dst_3d_view, src_view] {
        gpu.destroy_texture_view(view);
    }
    for tex in [dst_3d, src_tex] {
        gpu.destroy_texture(tex);
    }

    Ok("GFX10 NSA (image_load [v7,v3] + EXEC-masked 3D image_store [v7,v3,v9] unorm=1: 48/48 3D exact)".to_string())
}

fn verify_gfx10_atomics_and_store_mip(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, UnorderedAccess};
    const THREADS: u32 = 4;
    const OUT_BYTES: u64 = (THREADS * 8) as u64;
    const TEX_BYTES: u64 = (THREADS * 4) as u64;

    let gpu: &dyn HostGpu = host;
    let mimg = |op: u32, dmask: u32, dim: u32, glc: bool, vdata: u32, vaddr: u32, srsrc: u32| {
        let w0 = 0xF000_0000
            | ((op & 0x7F) << 18)
            | (op >> 7)
            | (if glc { 0x2000 } else { 0 })
            | (dmask << 8)
            | (dim << 3);
        let w1 = (vaddr & 0xFF) | ((vdata & 0xFF) << 8) | ((srsrc >> 2) << 16);
        [w0, w1]
    };

    // s[0:3] = root UAV V# (out_buf: 2x u32/thread), s4 = UAV heap [r32ui_view, rgba_view]
    let mut words = vec![
        0xBE86_0304, // s_mov_b32 s6, s4
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF40C_0203, // s_load_dwordx8 s[8:15], s[6:7], 0   (r32ui UAV T#)
        0xFA00_0000,
        0xF40C_0403, // s_load_dwordx8 s[16:23], s[6:7], 32 (rgba8 UAV T#)
        0xFA00_0020,
        0x7E02_0280, // v_mov_b32 v1, 0 (y = 0)
        0x3428_0083, // v_lshlrev_b32 v20, 3, v0  (8 * tid)
        0x342A_0081, // v_lshlrev_b32 v21, 1, v0  (2 * tid)
        0x4A28_2B14, // v_add_nc_u32 v20, v20, v21 (10 * tid)
        0x4A28_288A, // v_add_nc_u32 v20, 10, v20  (10 * tid + 10)
        0x7E2A_0280, // v_mov_b32 v21, 0
        0x7E2C_0280, // v_mov_b32 v22, 0
        0x7E2E_0280, // v_mov_b32 v23, 0
        0x7E06_0285, // v_mov_b32 v3, 5 (atomic add operand)
        0x7E08_02FF, // v_mov_b32 v4, 99 (cmpswap new value)
        99u32,
        0x7E0A_02FF, // v_mov_b32 v5, 25 (cmpswap comparator)
        25u32,
    ];
    words.extend_from_slice(&mimg(0x008, 0xF, 1, false, 20, 0, 8)); // image_store v[20:23], v[0:1], s[8:15] (R32Uint)
    words.extend_from_slice(&mimg(0x011, 0x1, 1, true, 3, 0, 8)); // image_atomic_add v3, v[0:1], s[8:15] glc
    words.extend_from_slice(&mimg(0x010, 0x3, 1, true, 4, 0, 8)); // image_atomic_cmpswap v[4:5], v[0:1], s[8:15] glc
    words.extend_from_slice(&[
        0x7E10_02FF, // v_mov_b32 v8, 0.25
        0.25f32.to_bits(),
        0x7E12_02F0, // v_mov_b32 v9, 0.5
        0x7E14_02FF, // v_mov_b32 v10, 0.75
        0.75f32.to_bits(),
        0x7E16_02F2, // v_mov_b32 v11, 1.0
        0x7E18_0300, // v_mov_b32 v12, v0 (x)
        0x7E1A_0280, // v_mov_b32 v13, 0 (y)
        0x7E1C_0280, // v_mov_b32 v14, 0 (mip=0)
    ]);
    words.extend_from_slice(&mimg(0x009, 0xF, 1, false, 8, 12, 16)); // image_store_mip v[8:11], v[12:14], s[16:23] dim:2D
    words.extend_from_slice(&[
        0x341E_0083, // v_lshlrev_b32 v15, 3, v0 (tid * 8 bytes)
        0xE074_1000, // buffer_store_dwordx2 v[3:4], v15, s[0:3], null offen
        0x7D00_030F,
        0xBF81_0000, // s_endpgm
    ]);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let thread = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|(_, v)| *v)
        .ok_or_else(|| anyhow!("atomics shader missing v0"))?;
    let io = Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], false)?;
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [THREADS, 1, 1], 0)?;
    ensure!(
        module.texture == Some(TextureReflection::storage_only()),
        "unexpected atomics reflection: {:?}",
        module.texture
    );

    let r32_tex = gpu.create_texture(&TextureDesc::texture_2d(
        THREADS,
        1,
        Format::R32Uint,
        TextureUsage {
            unordered_access: true,
            copy_source: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    ))?;
    let r32_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(r32_tex, Format::R32Uint))?;

    let rgba_tex = gpu.create_texture(&TextureDesc::texture_2d(
        THREADS,
        1,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            unordered_access: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let rgba_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        rgba_tex,
        Format::R8G8B8A8Unorm,
    ))?;

    // Pre-fill sentinel [1, 2, 3, 4] so image_store must overwrite it with [10, 20, 30, 40]
    // before image_atomic_add / image_atomic_cmpswap execute.
    let init_r32: Vec<u8> = [1u32, 2, 3, 4]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let up_r32 = gpu.create_buffer(
        &BufferDesc::new(
            TEX_BYTES,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut m = gpu.map_buffer(up_r32, 0, TEX_BYTES)?;
        m.write(0, &init_r32)?;
        gpu.unmap_buffer(m);
    }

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
    let rb_r32 = gpu.create_buffer(
        &BufferDesc::new(TEX_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_rgba = gpu.create_buffer(
        &BufferDesc::new(TEX_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let uav_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        2,
    ))?;
    gpu.write_descriptors(
        uav_heap,
        0,
        &[
            Descriptor::StorageTexture(r32_view),
            Descriptor::StorageTexture(rgba_view),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(uav_heap, 0, 2));

    let ranges = [TableRange::new(DescriptorKind::UnorderedAccessView, 2)];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Table {
            shader_register: 1,
            register_space: 0,
            ranges: &ranges,
        },
    ]))?;
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let color = SubresourceRange::single(TextureAspect::Color);
    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(r32_tex, color, Common, CopyDest),
            Barrier::texture(rgba_tex, color, Common, UnorderedAccess),
            Barrier::buffer(out_buf, Common, UnorderedAccess),
            Barrier::buffer(rb_out, Common, CopyDest),
            Barrier::buffer(rb_r32, Common, CopyDest),
            Barrier::buffer(rb_rgba, Common, CopyDest),
        ],
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_r32,
            buffer_offset: 0,
            row_pitch: 16,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: r32_tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(THREADS, 1),
        },
    )?;
    gpu.barriers(
        list,
        &[Barrier::texture(r32_tex, color, CopyDest, UnorderedAccess)],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: gpu.buffer_address(out_buf)?,
            size: OUT_BYTES,
        },
    )?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(1, &[DescriptorRange::new(uav_heap, 0, 2)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    gpu.barriers(
        list,
        &[
            Barrier::buffer(out_buf, UnorderedAccess, CopySource),
            Barrier::texture(r32_tex, color, UnorderedAccess, CopySource),
            Barrier::texture(rgba_tex, color, UnorderedAccess, CopySource),
        ],
    )?;
    gpu.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), rb_out, 0),
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_r32,
            buffer_offset: 0,
            row_pitch: 16,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: r32_tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(THREADS, 1),
        },
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_rgba,
            buffer_offset: 0,
            row_pitch: 16,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: rgba_tex,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(THREADS, 1),
        },
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let got_out = read(gpu, rb_out, OUT_BYTES)?;
    let got_r32 = read(gpu, rb_r32, TEX_BYTES)?;
    let got_rgba = read(gpu, rb_rgba, TEX_BYTES)?;
    let want_old_add = [10u32, 20, 30, 40];
    let want_old_cmp = [15u32, 25, 35, 45];
    let want_final_r32 = [15u32, 99, 35, 45];
    for tid in 0..THREADS as usize {
        let old_add = u32::from_le_bytes(got_out[tid * 8..tid * 8 + 4].try_into().unwrap());
        let old_cmp = u32::from_le_bytes(got_out[tid * 8 + 4..tid * 8 + 8].try_into().unwrap());
        let final_r32 = u32::from_le_bytes(got_r32[tid * 4..tid * 4 + 4].try_into().unwrap());
        ensure!(
            old_add == want_old_add[tid],
            "image_atomic_add old[{tid}]: got {old_add}, expected {}",
            want_old_add[tid]
        );
        ensure!(
            old_cmp == want_old_cmp[tid],
            "image_atomic_cmpswap old[{tid}]: got {old_cmp}, expected {}",
            want_old_cmp[tid]
        );
        ensure!(
            final_r32 == want_final_r32[tid],
            "R32Uint final[{tid}]: got {final_r32}, expected {}",
            want_final_r32[tid]
        );
        let rgba = &got_rgba[tid * 4..tid * 4 + 4];
        ensure!(
            rgba == [64, 128, 191, 255],
            "image_store_mip(mip=0)[{tid}]: got {rgba:?}, expected [64, 128, 191, 255]"
        );
    }

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_descriptor_heap(uav_heap);
    for buf in [rb_rgba, rb_r32, rb_out, out_buf, up_r32] {
        gpu.destroy_buffer(buf);
    }
    for view in [rgba_view, r32_view] {
        gpu.destroy_texture_view(view);
    }
    for tex in [rgba_tex, r32_tex] {
        gpu.destroy_texture(tex);
    }

    Ok(
        "R32Uint image_store + image_atomic_add/cmpswap + image_store_mip(mip=0): 4/4 exact"
            .to_string(),
    )
}

mod spirv {
    use gfx10_spv::spirv::TextureReflection;

    use super::{D, H, W};

    struct Writer {
        words: Vec<u32>,
        next_id: u32,
    }

    impl Writer {
        fn new() -> Self {
            Self {
                words: vec![0x0723_0203, 0x0001_0600, 0, 0, 0],
                next_id: 1,
            }
        }

        fn id(&mut self) -> u32 {
            let id = self.next_id;
            self.next_id += 1;
            id
        }

        fn op(&mut self, opcode: u32, operands: &[u32]) {
            self.words
                .push((((operands.len() as u32) + 1) << 16) | opcode);
            self.words.extend_from_slice(operands);
        }

        fn u32_const(&mut self, uint: u32, val: u32) -> u32 {
            let id = self.id();
            self.op(43, &[uint, id, val]);
            id
        }

        fn f32_const(&mut self, float: u32, val: f32) -> u32 {
            let id = self.id();
            self.op(43, &[float, id, val.to_bits()]);
            id
        }

        fn scaled(&mut self, float: u32, u_val: u32, factor: u32) -> u32 {
            let (f_val, out) = (self.id(), self.id());
            self.op(112, &[float, f_val, u_val]);
            self.op(133, &[float, out, f_val, factor]);
            out
        }

        fn norm(&mut self, float: u32, u_val: u32, denom: u32) -> u32 {
            let (f_val, out) = (self.id(), self.id());
            self.op(112, &[float, f_val, u_val]);
            self.op(136, &[float, out, f_val, denom]);
            out
        }

        fn finish(mut self) -> Vec<u32> {
            self.words[3] = self.next_id;
            self.words
        }
    }

    fn string_words(text: &str) -> Vec<u32> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        bytes.resize(bytes.len().div_ceil(4) * 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Compute shader that reads the UAV heap T# record (record 0 for 2D,
    /// record 1 at byte offset 32 for 3D) from the RFC 0008 table address in
    /// push constants, indexes set 0 binding 2 with word 0 (`storage_slot`),
    /// and writes deterministic texels with `OpImageWrite`.
    pub fn store_shader(is_3d: bool) -> Vec<u32> {
        let mut w = Writer::new();
        // Capabilities.
        w.op(17, &[1]); // Shader
        w.op(17, &[11]); // Int64
        w.op(17, &[56]); // StorageImageWriteWithoutFormat
        w.op(17, &[5301]); // ShaderNonUniform
        w.op(17, &[5302]); // RuntimeDescriptorArray
        w.op(17, &[5309]); // StorageImageArrayNonUniformIndexing
        w.op(17, &[5347]); // PhysicalStorageBufferAddresses
        w.op(10, &string_words("SPV_KHR_physical_storage_buffer"));
        w.op(14, &[5348, 1]); // PhysicalStorageBuffer64, GLSL450

        let (main, push, gid, storage_images) = (w.id(), w.id(), w.id(), w.id());
        let mut entry = vec![5, main];
        entry.extend(string_words("main"));
        entry.extend([push, gid, storage_images]);
        w.op(15, &entry);
        let depth = if is_3d { D } else { 1 };
        w.op(16, &[main, 17, W, H, depth]); // LocalSize

        // Decorations.
        let block = w.id();
        w.op(71, &[block, 2]); // Block
        w.op(72, &[block, 0, 35, 0]); // Offset 0
        w.op(71, &[gid, 11, 28]); // BuiltIn GlobalInvocationId
        w.op(71, &[storage_images, 34, TextureReflection::SET]);
        w.op(
            71,
            &[storage_images, 33, TextureReflection::STORAGE_IMAGE_BINDING],
        );
        let (slot, img) = (w.id(), w.id());
        w.op(71, &[slot, 5300]); // NonUniform
        w.op(71, &[img, 5300]); // NonUniform

        // Types & constants.
        let (void, fn_ty, uint, ulong, float) = (w.id(), w.id(), w.id(), w.id(), w.id());
        let (uvec2, uvec3, vec4) = (w.id(), w.id(), w.id());
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(21, &[ulong, 64, 0]);
        w.op(22, &[float, 32]);
        w.op(23, &[uvec2, uint, 2]);
        w.op(23, &[uvec3, uint, 3]);
        w.op(23, &[vec4, float, 4]);

        w.op(30, &[block, uvec2]);
        let (push_ptr, uvec2_push_ptr) = (w.id(), w.id());
        w.op(32, &[push_ptr, 9, block]);
        w.op(59, &[push_ptr, push, 9]);
        w.op(32, &[uvec2_push_ptr, 9, uvec2]);

        let (gid_ptr, u32_psb_ptr) = (w.id(), w.id());
        w.op(32, &[gid_ptr, 1, uvec3]);
        w.op(59, &[gid_ptr, gid, 1]);
        w.op(32, &[u32_psb_ptr, 5349, uint]);

        let (img_ty, img_elem_ptr, img_arr, img_arr_ptr) = (w.id(), w.id(), w.id(), w.id());
        let dim = if is_3d { 2 } else { 1 };
        // OpTypeImage %float <2D|3D> depth=0 arrayed=0 ms=0 sampled=2 format=Unknown(0)
        w.op(25, &[img_ty, float, dim, 0, 0, 0, 2, 0]);
        w.op(32, &[img_elem_ptr, 0, img_ty]);
        w.op(29, &[img_arr, img_ty]);
        w.op(32, &[img_arr_ptr, 0, img_arr]);
        w.op(59, &[img_arr_ptr, storage_images, 0]);

        let c_0 = w.u32_const(uint, 0);
        let c_offset = w.id();
        let offset_bytes: u64 = if is_3d { 32 } else { 0 };
        w.op(
            43,
            &[
                ulong,
                c_offset,
                offset_bytes as u32,
                (offset_bytes >> 32) as u32,
            ],
        );
        let (c_1, c_2, c_3, c_4, c_16, f_eighth) = (
            w.u32_const(uint, 1),
            w.u32_const(uint, 2),
            w.u32_const(uint, 3),
            w.u32_const(uint, 4),
            w.u32_const(uint, 16),
            w.f32_const(float, 0.125),
        );
        let (c_5, c_17, c_23, c_32, c_51, c_63, c_255, f_255) = (
            w.u32_const(uint, 5),
            w.u32_const(uint, 17),
            w.u32_const(uint, 23),
            w.u32_const(uint, 32),
            w.u32_const(uint, 51),
            w.u32_const(uint, 63),
            w.u32_const(uint, 255),
            w.f32_const(float, 255.0),
        );

        // Function body.
        w.op(54, &[void, main, 0, fn_ty]);
        let label = w.id();
        w.op(248, &[label]);

        let (table_ptr, table_uvec2, table_u64, record_addr, record_ptr) =
            (w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(65, &[uvec2_push_ptr, table_ptr, push, c_0]);
        w.op(61, &[uvec2, table_uvec2, table_ptr]);
        w.op(124, &[ulong, table_u64, table_uvec2]);
        w.op(128, &[ulong, record_addr, table_u64, c_offset]);
        w.op(120, &[u32_psb_ptr, record_ptr, record_addr]);
        w.op(61, &[uint, slot, record_ptr, 2, 4]);

        let elem = w.id();
        w.op(65, &[img_elem_ptr, elem, storage_images, slot]);
        w.op(61, &[img_ty, img, elem]);

        let (gid_val, x, y) = (w.id(), w.id(), w.id());
        w.op(61, &[uvec3, gid_val, gid]);
        w.op(81, &[uint, x, gid_val, 0]);
        w.op(81, &[uint, y, gid_val, 1]);

        let (coord, texel) = if is_3d {
            let z = w.id();
            w.op(81, &[uint, z, gid_val, 2]);
            let (x2, r_u) = (w.id(), w.id());
            w.op(132, &[uint, x2, x, c_2]);
            w.op(128, &[uint, r_u, x2, c_1]);
            let (y2, g_u) = (w.id(), w.id());
            w.op(132, &[uint, y2, y, c_2]);
            w.op(128, &[uint, g_u, y2, c_3]);
            let (z4, b_u) = (w.id(), w.id());
            w.op(132, &[uint, z4, z, c_4]);
            w.op(128, &[uint, b_u, z4, c_1]);
            let (y4, z16, xy, xyz, a_u) = (w.id(), w.id(), w.id(), w.id(), w.id());
            w.op(132, &[uint, y4, y, c_4]);
            w.op(132, &[uint, z16, z, c_16]);
            w.op(128, &[uint, xy, x, y4]);
            w.op(128, &[uint, xyz, xy, z16]);
            w.op(128, &[uint, a_u, xyz, c_1]);
            let rf = w.scaled(float, r_u, f_eighth);
            let gf = w.scaled(float, g_u, f_eighth);
            let bf = w.scaled(float, b_u, f_eighth);
            let af = w.scaled(float, a_u, f_eighth);
            let texel = w.id();
            w.op(80, &[vec4, texel, rf, gf, bf, af]);
            (gid_val, texel)
        } else {
            let (x51, r_u) = (w.id(), w.id());
            w.op(132, &[uint, x51, x, c_51]);
            w.op(128, &[uint, r_u, x51, c_17]);
            let (y63, g_u) = (w.id(), w.id());
            w.op(132, &[uint, y63, y, c_63]);
            w.op(128, &[uint, g_u, y63, c_23]);
            let (x16, y32, xy, b_u) = (w.id(), w.id(), w.id(), w.id());
            w.op(132, &[uint, x16, x, c_16]);
            w.op(132, &[uint, y32, y, c_32]);
            w.op(128, &[uint, xy, x16, y32]);
            w.op(128, &[uint, b_u, xy, c_5]);
            let (y16, sum16, a_u) = (w.id(), w.id(), w.id());
            w.op(132, &[uint, y16, y, c_16]);
            w.op(128, &[uint, sum16, x16, y16]);
            w.op(130, &[uint, a_u, c_255, sum16]);
            let rf = w.norm(float, r_u, f_255);
            let gf = w.norm(float, g_u, f_255);
            let bf = w.norm(float, b_u, f_255);
            let af = w.norm(float, a_u, f_255);
            let (coord, texel) = (w.id(), w.id());
            w.op(80, &[uvec2, coord, x, y]);
            w.op(80, &[vec4, texel, rf, gf, bf, af]);
            (coord, texel)
        };

        w.op(99, &[img, coord, texel]); // OpImageWrite
        w.op(253, &[]);
        w.op(56, &[]);
        w.finish()
    }

    /// (#328) Compute shader that reads one texel per invocation of the 4x4
    /// `OpImageFetch` target `images[slot]` (set 0 binding 0) and stores each
    /// texel's four floats at `out + 16 * (4 * y + x)`. The push block is three
    /// `u32` constants `{ out low, out high, slot }` (a `Constants { 3 }` root
    /// parameter), so one module reads any sampled view.
    pub fn fetch_shader() -> Vec<u32> {
        let mut w = Writer::new();
        w.op(17, &[1]); // Shader
        w.op(17, &[11]); // Int64
        w.op(17, &[5301]); // ShaderNonUniform
        w.op(17, &[5302]); // RuntimeDescriptorArray
        w.op(17, &[5307]); // SampledImageArrayNonUniformIndexing
        w.op(17, &[5347]); // PhysicalStorageBufferAddresses
        w.op(10, &string_words("SPV_KHR_physical_storage_buffer"));
        w.op(14, &[5348, 1]); // PhysicalStorageBuffer64, GLSL450

        let (main, push, gid, images) = (w.id(), w.id(), w.id(), w.id());
        let mut entry = vec![5, main];
        entry.extend(string_words("main"));
        entry.extend([push, gid, images]);
        w.op(15, &entry);
        w.op(16, &[main, 17, W, H, 1]); // LocalSize

        let block = w.id();
        w.op(71, &[block, 2]); // Block
        w.op(72, &[block, 0, 35, 0]); // member 0: Offset 0
        w.op(72, &[block, 1, 35, 4]); // member 1: Offset 4
        w.op(72, &[block, 2, 35, 8]); // member 2: Offset 8
        w.op(71, &[gid, 11, 28]); // BuiltIn GlobalInvocationId
        w.op(71, &[images, 34, TextureReflection::SET]);
        w.op(71, &[images, 33, TextureReflection::IMAGE_BINDING]);
        let (slot, img) = (w.id(), w.id());
        w.op(71, &[slot, 5300]); // NonUniform
        w.op(71, &[img, 5300]); // NonUniform

        let (void, fn_ty, uint, ulong, float) = (w.id(), w.id(), w.id(), w.id(), w.id());
        let (uvec2, uvec3, vec4) = (w.id(), w.id(), w.id());
        w.op(19, &[void]);
        w.op(33, &[fn_ty, void]);
        w.op(21, &[uint, 32, 0]);
        w.op(21, &[ulong, 64, 0]);
        w.op(22, &[float, 32]);
        w.op(23, &[uvec2, uint, 2]);
        w.op(23, &[uvec3, uint, 3]);
        w.op(23, &[vec4, float, 4]);

        w.op(30, &[block, uint, uint, uint]);
        let (push_ptr, uint_ptr) = (w.id(), w.id());
        w.op(32, &[push_ptr, 9, block]);
        w.op(59, &[push_ptr, push, 9]);
        w.op(32, &[uint_ptr, 9, uint]);

        let (gid_ptr, vec4_psb_ptr) = (w.id(), w.id());
        w.op(32, &[gid_ptr, 1, uvec3]);
        w.op(59, &[gid_ptr, gid, 1]);
        w.op(32, &[vec4_psb_ptr, 5349, vec4]);

        let (img_ty, img_elem_ptr, img_arr, img_arr_ptr) = (w.id(), w.id(), w.id(), w.id());
        // OpTypeImage %float 2D depth=0 arrayed=0 ms=0 sampled=1 Unknown
        w.op(25, &[img_ty, float, 1, 0, 0, 0, 1, 0]);
        w.op(32, &[img_elem_ptr, 0, img_ty]);
        w.op(29, &[img_arr, img_ty]);
        w.op(32, &[img_arr_ptr, 0, img_arr]);
        w.op(59, &[img_arr_ptr, images, 0]);

        let (c_0, c_1, c_2, c_4) = (
            w.u32_const(uint, 0),
            w.u32_const(uint, 1),
            w.u32_const(uint, 2),
            w.u32_const(uint, 4),
        );
        let c_16 = w.id();
        w.op(43, &[ulong, c_16, 16, 0]);

        w.op(54, &[void, main, 0, fn_ty]);
        let label = w.id();
        w.op(248, &[label]);

        let (lo_ptr, hi_ptr, slot_ptr) = (w.id(), w.id(), w.id());
        let (lo, hi, out_uvec2, out_u64) = (w.id(), w.id(), w.id(), w.id());
        w.op(65, &[uint_ptr, lo_ptr, push, c_0]);
        w.op(61, &[uint, lo, lo_ptr]);
        w.op(65, &[uint_ptr, hi_ptr, push, c_1]);
        w.op(61, &[uint, hi, hi_ptr]);
        w.op(80, &[uvec2, out_uvec2, lo, hi]);
        w.op(124, &[ulong, out_u64, out_uvec2]);
        w.op(65, &[uint_ptr, slot_ptr, push, c_2]);
        w.op(61, &[uint, slot, slot_ptr]);

        let elem = w.id();
        w.op(65, &[img_elem_ptr, elem, images, slot]);
        w.op(61, &[img_ty, img, elem]);

        let (gid_val, x, y, coord, texel) = (w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(61, &[uvec3, gid_val, gid]);
        w.op(81, &[uint, x, gid_val, 0]);
        w.op(81, &[uint, y, gid_val, 1]);
        w.op(80, &[uvec2, coord, x, y]);
        w.op(95, &[vec4, texel, img, coord, 2, c_0]); // OpImageFetch, Lod 0

        let (row, index, wide, offset, address, target) =
            (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
        w.op(132, &[uint, row, y, c_4]);
        w.op(128, &[uint, index, row, x]);
        w.op(113, &[ulong, wide, index]);
        w.op(132, &[ulong, offset, wide, c_16]);
        w.op(128, &[ulong, address, out_u64, offset]);
        w.op(120, &[vec4_psb_ptr, target, address]);
        w.op(62, &[target, texel, 2, 16]); // OpStore, Aligned 16
        w.op(253, &[]);
        w.op(56, &[]);
        w.finish()
    }
}

fn d16_store_program() -> Vec<u32> {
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
    let image_store_d16_a16 = |w: &mut Vec<u32>, dim: u32, vdata: u8, vaddr: u8, rsrc: u8| {
        w.extend([
            0xF020_0F00 | (dim << 3), // image_store dmask:0xf
            u32::from(vaddr)
                | (u32::from(vdata) << 8)
                | ((u32::from(rsrc) >> 2) << 16)
                | (1 << 30)
                | (1 << 31),
        ]);
    };

    // s0 = TablePtr32(field=0, range=0) -> [2D_F16, 3D_F16, 2D_U16, 2D_S32]
    w.push(0xBE8A_0300); // s_mov_b32 s10, s0
    w.push(0xBE8B_0380); // s_mov_b32 s11, 0
    s_load_x8(&mut w, 16, 10, 0); // 2D R16G16B16A16Float
    s_load_x8(&mut w, 24, 10, 32); // 3D R16G16B16A16Float
    s_load_x8(&mut w, 32, 10, 64); // 2D R16Uint
    s_load_x8(&mut w, 40, 10, 96); // 2D R32Sint

    // 2D packed coord v2 = v0 | (v1 << 16)
    w.extend([
        0x3406_0290, // v_lshlrev_b32 v3, 16, v1
        0x3804_0700, // v_or_b32 v2, v0, v3
    ]);
    // 2D R16G16B16A16Float: (0.5, -1.5, 2.0, 0.25)
    mov_lit(&mut w, 4, 0xBE00_3800);
    mov_lit(&mut w, 5, 0x3400_4000);
    image_store_d16_a16(&mut w, 1, 4, 2, 16);

    // 3D R16G16B16A16Float: z=0 -> (1.0, 3.0, -0.5, 4.0), z=1 -> (-2.0, 0.125, 1.5, 0.75)
    w.push(0x7E10_0302); // v8 = v2
    mov_lit(&mut w, 9, 0); // z = 0
    mov_lit(&mut w, 6, 0x4200_3C00);
    mov_lit(&mut w, 7, 0x4400_B800);
    image_store_d16_a16(&mut w, 2, 6, 8, 24);
    mov_lit(&mut w, 9, 1); // z = 1
    mov_lit(&mut w, 6, 0x3000_C000);
    mov_lit(&mut w, 7, 0x3A00_3E00);
    image_store_d16_a16(&mut w, 2, 6, 8, 24);

    // 2D R16Uint: 54321 (0xD431) zero-extended
    mov_lit(&mut w, 10, 0x0000_D431);
    mov_lit(&mut w, 11, 0);
    image_store_d16_a16(&mut w, 1, 10, 2, 32);

    // 2D R32Sint: -12345 (0xCFC7) at (0,0)/(0,1) and 32767 (0x7FFF) at (1,0)/(1,1)
    mov_lit(&mut w, 12, 0x0000_CFC7);
    mov_lit(&mut w, 13, 0);
    w.extend([
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0 (x == 0)
    ]);
    image_store_d16_a16(&mut w, 1, 12, 2, 40);
    w.extend([
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7DA4_0081, // v_cmpx_eq_u32 1, v0 (x == 1)
    ]);
    mov_lit(&mut w, 12, 0x0000_7FFF);
    image_store_d16_a16(&mut w, 1, 12, 2, 40);
    w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    w.push(0xBF81_0000); // s_endpgm
    w
}

fn verify_d16_store(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;

    let words = d16_store_program();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let input = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("d16_store shader missing {reg:?}"))
    };
    let io = Io {
        inputs: vec![
            (input(Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (input(Reg::V(1))?, Input::ThreadIdInGroup(1)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Table(1)], false)?;
    let bindings = [(0, SgprBinding::TablePtr32 { field: 0, range: 0 })];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [2, 2, 1], 0)?;

    let uav_copy = TextureUsage {
        unordered_access: true,
        copy_source: true,
        ..TextureUsage::NONE
    };
    let tex_2d = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R16G16B16A16Float,
        uav_copy,
    ))?;
    let tex_3d = gpu.create_texture(&TextureDesc::texture_3d(
        2,
        2,
        2,
        Format::R16G16B16A16Float,
        uav_copy,
    ))?;
    let tex_u16 = gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R16Uint, uav_copy))?;
    let tex_s32 = gpu.create_texture(&TextureDesc::texture_2d(2, 2, Format::R32Sint, uav_copy))?;

    let view_2d = gpu.create_texture_view(&TextureViewDesc::level_zero(
        tex_2d,
        Format::R16G16B16A16Float,
    ))?;
    let view_3d = gpu.create_texture_view(&TextureViewDesc {
        texture: tex_3d,
        dimension: TextureViewDimension::D3,
        format: Format::R16G16B16A16Float,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;
    let view_u16 =
        gpu.create_texture_view(&TextureViewDesc::level_zero(tex_u16, Format::R16Uint))?;
    let view_s32 =
        gpu.create_texture_view(&TextureViewDesc::level_zero(tex_s32, Format::R32Sint))?;

    let uav_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        4,
    ))?;
    gpu.write_descriptors(
        uav_heap,
        0,
        &[
            Descriptor::Texture(view_2d),
            Descriptor::Texture(view_3d),
            Descriptor::Texture(view_u16),
            Descriptor::Texture(view_s32),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(uav_heap, 0, 4));

    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges: &[TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
    }]))?;
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let rb_2d = gpu.create_buffer(
        &BufferDesc::new(32, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_3d = gpu.create_buffer(
        &BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_u16 = gpu.create_buffer(
        &BufferDesc::new(8, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let rb_s32 = gpu.create_buffer(
        &BufferDesc::new(16, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let color = SubresourceRange::single(TextureAspect::Color);
    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_2d, color, Common, UnorderedAccess),
            Barrier::texture(tex_3d, color, Common, UnorderedAccess),
            Barrier::texture(tex_u16, color, Common, UnorderedAccess),
            Barrier::texture(tex_s32, color, Common, UnorderedAccess),
            Barrier::buffer(rb_2d, Common, CopyDest),
            Barrier::buffer(rb_3d, Common, CopyDest),
            Barrier::buffer(rb_u16, Common, CopyDest),
            Barrier::buffer(rb_s32, Common, CopyDest),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(0, &[DescriptorRange::new(uav_heap, 0, 4)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_2d, color, UnorderedAccess, CopySource),
            Barrier::texture(tex_3d, color, UnorderedAccess, CopySource),
            Barrier::texture(tex_u16, color, UnorderedAccess, CopySource),
            Barrier::texture(tex_s32, color, UnorderedAccess, CopySource),
        ],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_2d,
            buffer_offset: 0,
            row_pitch: 16,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex_2d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(2, 2),
        },
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_3d,
            buffer_offset: 0,
            row_pitch: 16,
            slice_pitch: 32,
            texture: TextureSubresource {
                texture: tex_3d,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::new(2, 2, 2),
        },
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_u16,
            buffer_offset: 0,
            row_pitch: 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex_u16,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(2, 2),
        },
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: rb_s32,
            buffer_offset: 0,
            row_pitch: 8,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex_s32,
                subresource: color,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(2, 2),
        },
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let got_2d: Vec<u16> = read(gpu, rb_2d, 32)?
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    for texel in got_2d.chunks_exact(4) {
        ensure!(
            texel == [0x3800, 0xBE00, 0x4000, 0x3400],
            "d16 2D f16: {texel:?}"
        );
    }
    let got_3d: Vec<u16> = read(gpu, rb_3d, 64)?
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    for texel in got_3d[..16].chunks_exact(4) {
        ensure!(
            texel == [0x3C00, 0x4200, 0xB800, 0x4400],
            "d16 3D z0 f16: {texel:?}"
        );
    }
    for texel in got_3d[16..].chunks_exact(4) {
        ensure!(
            texel == [0xC000, 0x3000, 0x3E00, 0x3A00],
            "d16 3D z1 f16: {texel:?}"
        );
    }
    let got_u16: Vec<u16> = read(gpu, rb_u16, 8)?
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    ensure!(got_u16 == [54321; 4], "d16 R16Uint: {got_u16:?}");
    let got_s32: Vec<i32> = read(gpu, rb_s32, 16)?
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    ensure!(
        got_s32 == [-12345, 32767, -12345, 32767],
        "d16 R32Sint sign-ext: {got_s32:?}"
    );

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_descriptor_heap(uav_heap);
    for buf in [rb_s32, rb_u16, rb_3d, rb_2d] {
        gpu.destroy_buffer(buf);
    }
    for view in [view_s32, view_u16, view_3d, view_2d] {
        gpu.destroy_texture_view(view);
    }
    for tex in [tex_s32, tex_u16, tex_3d, tex_2d] {
        gpu.destroy_texture(tex);
    }

    Ok("d16+a16 image_store (2D/3D RGBA16F + R16Uint + R32Sint sign-ext)".to_string())
}
