//! (#328) A texture created in an sRGB format with the unordered-access usage,
//! the way a D3D12 title makes one: Vulkan has no storage on sRGB formats, so
//! `VkHost` creates the image mutable-format and extended-usage with both
//! formats listed, and its storage view is the linear partner's.
//!
//! One 4x4 `R8G8B8A8UnormSrgb` texture with `SAMPLED | STORAGE | COPY_SRC |
//! COPY_DEST`:
//!
//! 1. a `R8G8B8A8Unorm` view is written through binding 2 by a compute
//!    dispatch, and the raw bytes copied back are exactly the stored pattern;
//! 2. the same texels are fetched through an `R8G8B8A8UnormSrgb` sampled view
//!    (decoded: every colour channel re-encodes to its byte, alpha stays
//!    linear) and through the `R8G8B8A8Unorm` view (`byte / 255`, bit for bit
//!    on hardware), and the two differ on every colour channel that is neither
//!    0 nor 255;
//! 3. bytes uploaded as 0 and 255 in every combination read back bit-exact
//!    through both views (sRGB decode maps 0 to 0.0 and 255 to 1.0);
//! 4. an `R8G8B8A8UnormSrgb` view as a storage view is refused by name, both
//!    as a slot and as a UAV record.
//!
//! On a device where neither format has storage the texture is refused as
//! before and the case prints a named `SKIPPED:`.

use std::cell::Cell;

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, Extent3, Offset3, RootConstants, SubmitDesc, TextureSubresource,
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
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{BufferId, CommandListId, FenceId, GpuError, GpuResult, HostGpu, TextureId};

use super::{expected_2d, read, refused, spirv, BYTES_2D, DEADLINE_NS, H, W};

/// One fetch dispatch's output: 16 texels of four `f32`.
const FETCH_BYTES: u64 = (W * H * 16) as u64;

/// A host, a fence, and a list recorded and run to completion per step.
pub(super) struct Run<'a> {
    pub(super) gpu: &'a dyn HostGpu,
    pub(super) fence: FenceId,
    pub(super) value: Cell<u64>,
}

impl Run<'_> {
    pub(super) fn exec(
        &self,
        record: impl FnOnce(&dyn HostGpu, CommandListId) -> GpuResult<()>,
    ) -> Result<()> {
        let list = self.gpu.create_command_list(CommandListKind::Compute)?;
        self.gpu.begin_command_list(list)?;
        record(self.gpu, list)?;
        self.gpu.end_command_list(list)?;
        let value = self.value.get() + 1;
        self.gpu
            .submit(&SubmitDesc::new(&[list]).signalling(self.fence, value))?;
        self.gpu.wait_fence(self.fence, value, Some(DEADLINE_NS))?;
        self.value.set(value);
        self.gpu.destroy_command_list(list);
        Ok(())
    }
}

pub(super) fn colour() -> SubresourceRange {
    SubresourceRange::single(TextureAspect::Color)
}

pub(super) fn whole(texture: TextureId, buffer: BufferId) -> BufferTextureCopy {
    BufferTextureCopy {
        buffer,
        buffer_offset: 0,
        row_pitch: W * 4,
        slice_pitch: 0,
        texture: TextureSubresource {
            texture,
            subresource: colour(),
            offset: Offset3::new(0, 0, 0),
        },
        extent: Extent3::texture_2d(W, H),
    }
}

pub(super) fn buffer(
    gpu: &dyn HostGpu,
    size: u64,
    usage: BufferUsage,
    memory: MemoryClass,
) -> Result<BufferId> {
    Ok(gpu.create_buffer(&BufferDesc::new(size, usage).in_memory(memory))?)
}

pub(super) fn fill(gpu: &dyn HostGpu, buffer: BufferId, bytes: &[u8]) -> Result<()> {
    let mut window = gpu.map_buffer(buffer, 0, bytes.len() as u64)?;
    window.write(0, bytes)?;
    gpu.unmap_buffer(window);
    Ok(())
}

/// The texel bytes `expected_2d` stores, row by row.
fn stored_pattern() -> Vec<u8> {
    (0..H)
        .flat_map(|y| (0..W).flat_map(move |x| expected_2d(x, y)))
        .collect()
}

/// Bytes of 0 and 255 in every combination: texel `i`'s channel `c` is 255
/// when bit `c` of `i` is set (alpha is bit 3).
fn endpoint_pattern() -> Vec<u8> {
    (0..16u32)
        .flat_map(|texel| {
            (0..4).map(move |channel| if texel >> channel & 1 == 1 { 255 } else { 0 })
        })
        .collect()
}

/// The linear value of an sRGB-encoded byte (the standard transfer function).
fn decode(byte: u8) -> f64 {
    let c = f64::from(byte) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// The sRGB-encoded byte of a linear value.
fn encode(linear: f64) -> u8 {
    let c = if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (c.clamp(0.0, 1.0) * 255.0).round() as u8
}

pub(super) fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|word| f32::from_bits(u32::from_le_bytes(word.try_into().unwrap())))
        .collect()
}

/// How a fetch is read: through the view `Unorm` (raw `byte / 255`) or the
/// view `Srgb` (colour channels decoded, alpha raw).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Read {
    Unorm,
    Srgb,
}

/// Compare one fetch's 16 texels with the bytes the texture holds. Returns the
/// count of channels read bit-exact.
fn check_fetch(what: &str, read: Read, got: &[f32], bytes: &[u8], software: bool) -> Result<usize> {
    ensure!(got.len() == bytes.len(), "{what}: {} floats", got.len());
    let mut exact = 0;
    for (index, (&value, &byte)) in got.iter().zip(bytes).enumerate() {
        let colour = index % 4 != 3;
        let (texel, channel) = (index / 4, index % 4);
        let want = if read == Read::Srgb && colour {
            decode(byte)
        } else {
            f64::from(byte) / 255.0
        };
        let bits = (want as f32).to_bits();
        // 0 and 255 are exact under both transfer functions; every other
        // byte of the unorm read is the nearest `f32` of `byte / 255`, which
        // a CPU implementation may be one ulp off. The decode of any other
        // byte is not bit-specified: it must re-encode to its byte and sit
        // within 4e-3 of the formula (the hardware decode is a piecewise approximation).
        let is_exact_case = read == Read::Unorm || !colour || byte == 0 || byte == 255;
        if is_exact_case {
            let close = software && value.to_bits().abs_diff(bits) <= 1;
            ensure!(
                value.to_bits() == bits || close,
                "{what}: texel {texel} channel {channel} (byte {byte}) read {value} ({:#010x}), expected {} ({bits:#010x})",
                value.to_bits(),
                want as f32
            );
            exact += usize::from(value.to_bits() == bits);
        } else {
            ensure!(
                encode(f64::from(value)) == byte && (f64::from(value) - want).abs() < 4e-3,
                "{what}: texel {texel} channel {channel} (byte {byte}) read {value}, expected about {want}"
            );
        }
    }
    Ok(exact)
}

pub(super) fn verify(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;
    let context = host.context();
    let features = |format| {
        unsafe {
            context
                .instance
                .get_physical_device_format_properties(context.pd, format)
        }
        .optimal_tiling_features
    };
    let srgb_storage =
        features(vk::Format::R8G8B8A8_SRGB).contains(vk::FormatFeatureFlags::STORAGE_IMAGE);
    let unorm_storage =
        features(vk::Format::R8G8B8A8_UNORM).contains(vk::FormatFeatureFlags::STORAGE_IMAGE);
    let software = unsafe { context.instance.get_physical_device_properties(context.pd) }
        .device_type
        == vk::PhysicalDeviceType::CPU;

    let usage = TextureUsage {
        sampled: true,
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let desc = TextureDesc::texture_2d(W, H, Format::R8G8B8A8UnormSrgb, usage);
    // 1. The texture, its views, and the refusals of an sRGB storage view. A
    // device with storage on neither format, or one that will not extend the
    // image's usage to the linear view, keeps the usage's named refusal.
    let texture = match gpu.create_texture(&desc) {
        Ok(texture) => texture,
        Err(GpuError::Unsupported("texture format usage: R8G8B8A8UnormSrgb storage"))
            if !srgb_storage =>
        {
            return Ok(format!(
                "srgb storage: SKIPPED: the device cannot create it (storage on R8G8B8A8_UNORM: {unorm_storage}), refused by name"
            ));
        }
        Err(error) => return Err(error.into()),
    };
    let unorm_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))?;
    let srgb_view = gpu.create_texture_view(&TextureViewDesc::level_zero(
        texture,
        Format::R8G8B8A8UnormSrgb,
    ))?;
    let uav_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::UnorderedAccessView,
        1,
    ))?;
    refused(
        "sRGB UAV record",
        gpu.write_descriptors(uav_heap, 0, &[Descriptor::Texture(srgb_view)])
            .map(|()| 0),
        GpuError::InvalidArgument("storage view in an sRGB format"),
    )?;
    refused(
        "sRGB storage record",
        gpu.write_descriptors(uav_heap, 0, &[Descriptor::StorageTexture(srgb_view)])
            .map(|()| 0),
        GpuError::InvalidArgument("storage view in an sRGB format"),
    )?;
    if !srgb_storage {
        refused(
            "sRGB storage slot",
            host.storage_image_slot(srgb_view),
            GpuError::InvalidArgument("storage slot needs a storage view"),
        )?;
    }
    gpu.write_descriptors(uav_heap, 0, &[Descriptor::Texture(unorm_view)])?;
    gpu.descriptors_written(DescriptorRange::new(uav_heap, 0, 1));
    let unorm_slot = host.image_slot(unorm_view)?;
    let srgb_slot = host.image_slot(srgb_view)?;
    ensure!(
        unorm_slot != srgb_slot,
        "the two views share image slot {unorm_slot}"
    );

    // 2. Write through the linear view, copy the raw bytes back.
    let ranges = [TableRange::new(DescriptorKind::UnorderedAccessView, 1)];
    let params = [RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges: &ranges,
    }];
    let store_signature = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
    let store_spv = spirv::store_shader(false);
    let store = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        store_signature,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&store_spv), "main"),
    ))?;
    let constants = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 3,
    }];
    let fetch_signature = gpu.create_root_signature(&RootSignatureDesc::new(&constants))?;
    let fetch_spv = spirv::fetch_shader();
    let fetch = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        fetch_signature,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&fetch_spv), "main"),
    ))?;

    let run = Run {
        gpu,
        fence: gpu.create_fence(0)?,
        value: Cell::new(0),
    };
    let raw = buffer(gpu, BYTES_2D, BufferUsage::STAGING, MemoryClass::Readback)?;
    run.exec(|gpu, list| {
        gpu.barriers(
            list,
            &[
                Barrier::texture(texture, colour(), Common, UnorderedAccess),
                Barrier::buffer(raw, Common, CopyDest),
            ],
        )?;
        gpu.bind_compute_pipeline(list, store)?;
        gpu.set_descriptor_table(
            list,
            DescriptorTable::new(0, &[DescriptorRange::new(uav_heap, 0, 1)]),
        )?;
        gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                texture,
                colour(),
                UnorderedAccess,
                CopySource,
            )],
        )?;
        gpu.copy_texture_to_buffer(list, &whole(texture, raw))
    })?;
    let stored = read(gpu, raw, BYTES_2D)?;
    let want = stored_pattern();
    if let Some(at) = stored.iter().zip(&want).position(|(a, b)| a != b) {
        return Err(anyhow!(
            "stored byte {at} is {}, expected {}",
            stored[at],
            want[at]
        ));
    }

    // 3. Fetch it through each view.
    let fetch_through = |slot: u32, before: ResourceState| -> Result<Vec<f32>> {
        let output = buffer(
            gpu,
            FETCH_BYTES,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
            MemoryClass::Device,
        )?;
        let readback = buffer(
            gpu,
            FETCH_BYTES,
            BufferUsage::STAGING,
            MemoryClass::Readback,
        )?;
        run.exec(|gpu, list| {
            gpu.barriers(
                list,
                &[
                    Barrier::texture(texture, colour(), before, ShaderResource),
                    Barrier::buffer(output, Common, UnorderedAccess),
                ],
            )?;
            gpu.bind_compute_pipeline(list, fetch)?;
            let address = gpu.buffer_address(output)?;
            gpu.set_root_constants(
                list,
                RootConstants::new(0, &[address as u32, (address >> 32) as u32, slot]),
            )?;
            gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
            gpu.barriers(
                list,
                &[
                    Barrier::buffer(output, UnorderedAccess, CopySource),
                    Barrier::buffer(readback, Common, CopyDest),
                ],
            )?;
            gpu.copy_buffer(
                list,
                &BufferCopy::new(BufferRange::new(output, 0, FETCH_BYTES), readback, 0),
            )
        })?;
        let bytes = read(gpu, readback, FETCH_BYTES)?;
        gpu.destroy_buffer(readback);
        gpu.destroy_buffer(output);
        Ok(floats(&bytes))
    };
    let linear = fetch_through(unorm_slot, CopySource)?;
    let decoded = fetch_through(srgb_slot, ShaderResource)?;
    let unorm_exact = check_fetch("unorm view", Read::Unorm, &linear, &want, software)?;
    let srgb_exact = check_fetch("sRGB view", Read::Srgb, &decoded, &want, software)?;
    // The same bytes read two ways: every colour channel that is neither 0
    // nor 255 decodes to something other than its `byte / 255`.
    let mut differing = 0;
    for (index, (&byte, (&a, &b))) in want.iter().zip(linear.iter().zip(&decoded)).enumerate() {
        if index % 4 != 3 && byte != 0 && byte != 255 {
            ensure!(
                (a - b).abs() > 0.01,
                "channel {index} (byte {byte}) reads {a} through the unorm view and {b} through the sRGB view"
            );
            differing += 1;
        }
    }

    // 4. Upload bytes of 0 and 255 into the same texture and read them again.
    let endpoints = endpoint_pattern();
    let upload = buffer(gpu, BYTES_2D, BufferUsage::STAGING, MemoryClass::Upload)?;
    fill(gpu, upload, &endpoints)?;
    run.exec(|gpu, list| {
        gpu.barriers(
            list,
            &[
                Barrier::texture(texture, colour(), ShaderResource, CopyDest),
                Barrier::buffer(upload, Common, CopySource),
            ],
        )?;
        gpu.copy_buffer_to_texture(list, &whole(texture, upload))
    })?;
    let linear_endpoints = fetch_through(unorm_slot, CopyDest)?;
    let decoded_endpoints = fetch_through(srgb_slot, ShaderResource)?;
    let endpoint_unorm = check_fetch(
        "unorm view endpoints",
        Read::Unorm,
        &linear_endpoints,
        &endpoints,
        software,
    )?;
    let endpoint_srgb = check_fetch(
        "sRGB view endpoints",
        Read::Srgb,
        &decoded_endpoints,
        &endpoints,
        software,
    )?;
    ensure!(
        linear_endpoints == decoded_endpoints,
        "0 and 255 read differently through the two views"
    );

    gpu.wait_idle()?;
    gpu.destroy_fence(run.fence);
    for pipeline in [fetch, store] {
        gpu.destroy_compute_pipeline(pipeline);
    }
    for signature in [fetch_signature, store_signature] {
        gpu.destroy_root_signature(signature);
    }
    gpu.destroy_descriptor_heap(uav_heap);
    for buffer in [upload, raw] {
        gpu.destroy_buffer(buffer);
    }
    gpu.destroy_texture_view(srgb_view);
    gpu.destroy_texture_view(unorm_view);
    gpu.destroy_texture(texture);

    Ok(format!(
        "srgb storage 4x4 R8G8B8A8UnormSrgb (storage {} on sRGB, {} on linear): written through the unorm view, 64/64 raw bytes exact, unorm fetch {unorm_exact}/64 bit-exact, sRGB fetch decoded ({srgb_exact} channels bit-exact, {differing} colour channels differ from the unorm read), 0/255 endpoints {endpoint_unorm}/64 and {endpoint_srgb}/64 bit-exact through both views, sRGB storage view refused by name",
        if srgb_storage { "yes" } else { "no" },
        if unorm_storage { "yes" } else { "no" },
    ))
}
