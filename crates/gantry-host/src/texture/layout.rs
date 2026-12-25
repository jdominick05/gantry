use anyhow::{anyhow, ensure, Result};
use ash::vk;

use crate::descriptors::DescriptorBuffer;
use crate::pipeline::{Binding, BindingKind, DescriptorLayout};
use gfx10_spv::spirv::TextureReflection;

#[cfg(doc)]
use super::slots::slot_budget;
use super::slots::{fitting_slots, settle, BindingOffsets, SlotCounts};

/// The slot count and the fixed set layout: binding 0 a `SAMPLED_IMAGE` runtime
/// array, binding 1 a `SAMPLER` runtime array, binding 2 a `STORAGE_IMAGE`
/// runtime array, all `PARTIALLY_BOUND`, on a descriptor buffer.
///
/// Every translated texture module uses these numbers
/// ([`TextureReflection`]); the module's reflection record names the same
/// constants. The count comes from [`slot_budget`], but the binding offsets
/// are only known once a layout exists, so a count that does not fit after the
/// offsets is reduced and the layout rebuilt (at most a few times, since the
/// count only shrinks).
pub fn layout(
    device: &ash::Device,
    descriptor_buffer: &DescriptorBuffer,
    limits: &vk::PhysicalDeviceLimits,
    wanted: u32,
) -> Result<(u32, DescriptorLayout)> {
    let sizes = descriptor_buffer.sizes();
    let mut budget = wanted
        .min(limits.max_per_stage_descriptor_sampled_images)
        .min(limits.max_per_stage_descriptor_samplers)
        .min(limits.max_per_stage_descriptor_storage_images)
        .max(1);
    loop {
        let layout = fixed_layout(device, STAGES, budget, budget, budget)?;
        let image_offset =
            descriptor_buffer.binding_offset(layout.layout, TextureReflection::IMAGE_BINDING);
        let sampler_offset =
            descriptor_buffer.binding_offset(layout.layout, TextureReflection::SAMPLER_BINDING);
        let storage_image_offset = descriptor_buffer
            .binding_offset(layout.layout, TextureReflection::STORAGE_IMAGE_BINDING);
        let fit = fitting_slots(
            limits,
            sizes,
            budget,
            image_offset,
            sampler_offset,
            storage_image_offset,
        );
        if fit == u64::from(budget) {
            return Ok((budget, layout));
        }
        layout.destroy(device);
        // A trial whose offsets exhaust a range may still shrink into a
        // fitting layout, because the offsets move with the count. Zero
        // therefore halves the trial rather than proving the device has no
        // room for any texture slot.
        budget = if fit == 0 {
            budget / 2
        } else {
            u32::try_from(fit).map_err(|_| anyhow!("texture slot budget overflows"))?
        };
        ensure!(
            budget > 0,
            "the device has no room for one sampled image, sampler and storage image slot"
        );
    }
}

/// The fixed set layout with a separate count per array (RFC 0013 section
/// 8.3), visible to `stages` (the device's
/// [`Features::pipeline_stages`](crate::context::Features::pipeline_stages):
/// [`STAGES`] and, where the device enabled it, the mesh stage), and the counts it holds: each of `wanted` lowered by the device's
/// limits and by the descriptor-buffer ranges, never raised. The device's
/// answer is returned, not refused: a device that holds fewer than
/// [`SlotCounts::BINDLESS`] still gets a working set, and the caller reads
/// [`SlotCounts::shortfalls`] to say which array fell short. It fails only
/// when an array cannot hold one slot.
///
/// The offsets of the bindings are only known once a layout exists, and they
/// move with the counts (the sampler array starts after the image array), so
/// a trial that does not fit its own offsets is rebuilt smaller.
pub fn layout_counts(
    device: &ash::Device,
    descriptor_buffer: &DescriptorBuffer,
    limits: &vk::PhysicalDeviceLimits,
    wanted: SlotCounts,
    stages: vk::ShaderStageFlags,
) -> Result<(SlotCounts, DescriptorLayout)> {
    settle(
        limits,
        descriptor_buffer.sizes(),
        wanted,
        |counts| {
            let layout = fixed_layout(
                device,
                stages,
                counts.images,
                counts.samplers,
                counts.storage_images,
            )?;
            let offsets = BindingOffsets {
                images: descriptor_buffer
                    .binding_offset(layout.layout, TextureReflection::IMAGE_BINDING),
                samplers: descriptor_buffer
                    .binding_offset(layout.layout, TextureReflection::SAMPLER_BINDING),
                storage_images: descriptor_buffer
                    .binding_offset(layout.layout, TextureReflection::STORAGE_IMAGE_BINDING),
            };
            Ok((layout, offsets))
        },
        |layout| layout.destroy(device),
    )
}

/// The stages the fixed set is visible to on a device without mesh shaders:
/// every stage the host builds a vertex, fragment or compute pipeline for.
/// S5e's modules are compute-only, but `VkHost`'s graphics pipelines read the
/// same set (#168), and a layout may name stages a pipeline does not use; the
/// per-stage slot limits apply to each stage alike. A device that enabled
/// `VK_EXT_mesh_shader` adds the mesh stage
/// ([`Features::pipeline_stages`](crate::context::Features::pipeline_stages),
/// RFC 0014 section 7.2).
pub const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw()
        | vk::ShaderStageFlags::FRAGMENT.as_raw()
        | vk::ShaderStageFlags::COMPUTE.as_raw(),
);

/// The three bindings of the fixed set for the legacy update-after-bind
/// backend: runtime-array counts are the fitted slot counts, and all three
/// carry `PARTIALLY_BOUND | UPDATE_AFTER_BIND` (RFC 0023).
pub fn legacy_bindings(stages: vk::ShaderStageFlags, counts: SlotCounts) -> [Binding; 3] {
    [
        Binding::new(TextureReflection::IMAGE_BINDING, BindingKind::SampledImage)
            .count(counts.images)
            .stages(stages)
            .partially_bound()
            .update_after_bind(),
        Binding::new(TextureReflection::SAMPLER_BINDING, BindingKind::Sampler)
            .count(counts.samplers)
            .stages(stages)
            .partially_bound()
            .update_after_bind(),
        Binding::new(
            TextureReflection::STORAGE_IMAGE_BINDING,
            BindingKind::StorageImage,
        )
        .count(counts.storage_images)
        .stages(stages)
        .partially_bound()
        .update_after_bind(),
    ]
}

/// The fixed layout for the legacy update-after-bind backend (RFC 0023).
pub fn fixed_layout_legacy(
    device: &ash::Device,
    stages: vk::ShaderStageFlags,
    counts: SlotCounts,
) -> Result<DescriptorLayout> {
    ensure!(
        counts.images > 0 && counts.samplers > 0 && counts.storage_images > 0,
        "the fixed texture set needs at least one image, sampler and storage image slot"
    );
    let bindings = legacy_bindings(stages, counts);
    DescriptorLayout::new_update_after_bind(device, &bindings)
}

/// The fixed layout at exactly these counts.
fn fixed_layout(
    device: &ash::Device,
    stages: vk::ShaderStageFlags,
    images: u32,
    samplers: u32,
    storage_images: u32,
) -> Result<DescriptorLayout> {
    ensure!(
        images > 0 && samplers > 0 && storage_images > 0,
        "the fixed texture set needs at least one image, sampler and storage image slot"
    );
    let bindings = [
        Binding::new(TextureReflection::IMAGE_BINDING, BindingKind::SampledImage)
            .count(images)
            .stages(stages)
            .partially_bound(),
        Binding::new(TextureReflection::SAMPLER_BINDING, BindingKind::Sampler)
            .count(samplers)
            .stages(stages)
            .partially_bound(),
        Binding::new(
            TextureReflection::STORAGE_IMAGE_BINDING,
            BindingKind::StorageImage,
        )
        .count(storage_images)
        .stages(stages)
        .partially_bound(),
    ];
    DescriptorLayout::new_descriptor_buffer(device, &bindings)
}
