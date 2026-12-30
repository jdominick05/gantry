//! A shader samples through views with a component mapping: what it reads is
//! the selection, channel by channel.
//!
//! One 4x4 `R8G8B8A8Unorm` texture, every channel of every texel a different
//! byte, is uploaded and then fetched by a compute dispatch through a plain
//! view and through three mapped views (all four channels moved, one spread
//! with alpha forced, and forced values beside a moved channel). A mapped view
//! of the same texture is refused as a storage image by name.
//!
//! A device that reports `Features::view_component_mapping` off prints a named
//! `SKIPPED:`.

use std::cell::Cell;

use anyhow::{ensure, Result};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, DispatchArgs, RootConstants};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferUsage, ComponentMapping, ComponentSelect as S, Format, MemoryClass, ResourceState,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{GpuError, HostGpu};

use super::srgb::{buffer, colour, fill, floats, whole, Run};
use super::{read, refused, spirv, BYTES_2D, H, W};

/// One fetch dispatch's output: 16 texels of four `f32`.
const FETCH_BYTES: u64 = (W * H * 16) as u64;

/// Texel `i`'s channel `c` is the byte `64 * c + 3 * i + 1`: no two channels
/// share a value, and none is 0 or 255.
fn pattern() -> Vec<u8> {
    (0..W * H)
        .flat_map(|texel| (0..4).map(move |channel| (64 * channel + 3 * texel + 1) as u8))
        .collect()
}

/// What `select` reads from a texel holding `texel`.
fn selected(select: S, texel: &[u8]) -> f32 {
    let channel = |index: usize| f32::from(texel[index]) / 255.0;
    match select {
        S::Red => channel(0),
        S::Green => channel(1),
        S::Blue => channel(2),
        S::Alpha => channel(3),
        S::Zero => 0.0,
        S::One => 1.0,
    }
}

pub(super) fn verify(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;
    if !gpu.features().view_component_mapping {
        return Ok("mapped views: SKIPPED: the device has no component mapping".to_owned());
    }
    // With the unordered-access usage too, so a plain view of it could be
    // written and only the mapping keeps a mapped one from it.
    let usage = TextureUsage {
        sampled: true,
        unordered_access: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let texture =
        gpu.create_texture(&TextureDesc::texture_2d(W, H, Format::R8G8B8A8Unorm, usage))?;
    let desc = TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm);
    let mappings = [
        ("identity", ComponentMapping::IDENTITY),
        (
            "every channel moved",
            ComponentMapping {
                r: S::Blue,
                g: S::Alpha,
                b: S::Red,
                a: S::Green,
            },
        ),
        (
            "green spread, alpha one",
            ComponentMapping {
                r: S::Green,
                g: S::Green,
                b: S::Green,
                a: S::One,
            },
        ),
        (
            "forced values",
            ComponentMapping {
                r: S::Zero,
                g: S::One,
                b: S::Red,
                a: S::Zero,
            },
        ),
    ];

    let constants = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 3,
    }];
    let signature = gpu.create_root_signature(&RootSignatureDesc::new(&constants))?;
    let fetch_spv = spirv::fetch_shader();
    let fetch = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        signature,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&fetch_spv), "main"),
    ))?;
    let run = Run {
        gpu,
        fence: gpu.create_fence(0)?,
        value: Cell::new(0),
    };

    let bytes = pattern();
    let upload = buffer(gpu, BYTES_2D, BufferUsage::STAGING, MemoryClass::Upload)?;
    fill(gpu, upload, &bytes)?;
    run.exec(|gpu, list| {
        gpu.barriers(
            list,
            &[
                Barrier::texture(texture, colour(), Common, CopyDest),
                Barrier::buffer(upload, Common, CopySource),
            ],
        )?;
        gpu.copy_buffer_to_texture(list, &whole(texture, upload))?;
        gpu.barriers(
            list,
            &[Barrier::texture(
                texture,
                colour(),
                CopyDest,
                ShaderResource,
            )],
        )
    })?;

    let mut views = Vec::new();
    for (what, mapping) in mappings {
        let view = if mapping.is_identity() {
            gpu.create_texture_view(&desc)?
        } else {
            gpu.create_texture_view_mapped(&desc, mapping)?
        };
        views.push(view);
        let slot = host.image_slot(view)?;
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
            gpu.barriers(list, &[Barrier::buffer(output, Common, UnorderedAccess)])?;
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
        let got = floats(&read(gpu, readback, FETCH_BYTES)?);
        gpu.destroy_buffer(readback);
        gpu.destroy_buffer(output);
        let selects = [mapping.r, mapping.g, mapping.b, mapping.a];
        for (index, &value) in got.iter().enumerate() {
            let (texel, channel) = (index / 4, index % 4);
            let want = selected(selects[channel], &bytes[4 * texel..4 * texel + 4]);
            // A CPU implementation may be an ulp off `byte / 255`; two bytes
            // are 1/255 apart.
            ensure!(
                (value - want).abs() < 1e-4,
                "{what}: texel {texel} channel {channel} read {value}, expected {want}"
            );
        }
        ensure!(
            got.len() == bytes.len(),
            "{what}: {} floats read",
            got.len()
        );
    }
    refused(
        "storage slot of a mapped view",
        host.storage_image_slot(views[1]),
        GpuError::InvalidArgument("storage slot needs a storage view"),
    )?;

    gpu.wait_idle()?;
    gpu.destroy_fence(run.fence);
    gpu.destroy_compute_pipeline(fetch);
    gpu.destroy_root_signature(signature);
    gpu.destroy_buffer(upload);
    for view in views {
        gpu.destroy_texture_view(view);
    }
    gpu.destroy_texture(texture);
    Ok(
        "mapped views 4x4 R8G8B8A8Unorm: a plain and 3 mapped views fetched, 64/64 channels each, a mapped view refused as storage"
            .to_owned(),
    )
}
