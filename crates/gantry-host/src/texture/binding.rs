use anyhow::{anyhow, Result};
use ash::vk;

use crate::context::{Context, Features, UpdateAfterBindLimits};

use super::slots::{fit_counts_legacy, SlotCounts};

/// The selected backend for RFC 0005's fixed texture set (RFC 0023).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureBindingPath {
    /// `VK_EXT_descriptor_buffer` heap + descriptor-buffer set layout.
    DescriptorBuffer,
    /// Ordinary descriptor set from an update-after-bind pool, with
    /// `PARTIALLY_BOUND | UPDATE_AFTER_BIND` runtime-array bindings.
    LegacyUpdateAfterBind,
}

/// Device capabilities that decide the fixed texture set's backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureBindingCaps {
    pub descriptor_buffer: bool,
    pub descriptor_indexing: bool,
    pub runtime_descriptor_array: bool,
    pub descriptor_binding_partially_bound: bool,
    pub shader_sampled_image_array_non_uniform_indexing: bool,
    pub shader_storage_image_array_non_uniform_indexing: bool,
    pub shader_storage_image_write_without_format: bool,
    pub descriptor_binding_sampled_image_update_after_bind: bool,
    pub descriptor_binding_storage_image_update_after_bind: bool,
}

impl TextureBindingCaps {
    pub fn from_features(features: &Features) -> Self {
        Self {
            descriptor_buffer: features.descriptor_buffer,
            descriptor_indexing: features.descriptor_indexing,
            runtime_descriptor_array: features.runtime_descriptor_array,
            descriptor_binding_partially_bound: features.descriptor_binding_partially_bound,
            shader_sampled_image_array_non_uniform_indexing: features
                .shader_sampled_image_array_non_uniform_indexing,
            shader_storage_image_array_non_uniform_indexing: features
                .shader_storage_image_array_non_uniform_indexing,
            shader_storage_image_write_without_format: features
                .shader_storage_image_write_without_format,
            descriptor_binding_sampled_image_update_after_bind: features
                .descriptor_binding_sampled_image_update_after_bind,
            descriptor_binding_storage_image_update_after_bind: features
                .descriptor_binding_storage_image_update_after_bind,
        }
    }
}

/// Choose RFC 0005's fixed-set backend from advertised capabilities and
/// update-after-bind limits (RFC 0023).
///
/// Descriptor buffers are preferred whenever enabled, preserving the existing
/// Windows/Linux path. Otherwise the legacy update-after-bind path is chosen
/// only when every required feature and a usable fit (at least two slots per
/// array: the sentinel plus one usable slot) are present. The error string
/// names each missing feature or limiting field; nothing is approximated.
pub fn select_binding(
    caps: &TextureBindingCaps,
    limits: &vk::PhysicalDeviceLimits,
    uab: &UpdateAfterBindLimits,
    wanted: SlotCounts,
) -> std::result::Result<(TextureBindingPath, SlotCounts), String> {
    let mut missing = Vec::new();
    for (present, name) in [
        (caps.descriptor_indexing, "descriptorIndexing"),
        (caps.runtime_descriptor_array, "runtimeDescriptorArray"),
        (
            caps.descriptor_binding_partially_bound,
            "descriptorBindingPartiallyBound",
        ),
        (
            caps.shader_sampled_image_array_non_uniform_indexing,
            "shaderSampledImageArrayNonUniformIndexing",
        ),
        (
            caps.shader_storage_image_array_non_uniform_indexing,
            "shaderStorageImageArrayNonUniformIndexing",
        ),
        (
            caps.shader_storage_image_write_without_format,
            "shaderStorageImageWriteWithoutFormat",
        ),
    ] {
        if !present {
            missing.push(name);
        }
    }
    if caps.descriptor_buffer {
        if missing.is_empty() {
            return Ok((TextureBindingPath::DescriptorBuffer, wanted));
        }
        return Err(format!(
            "needs {}, which the device does not offer",
            missing.join(", ")
        ));
    }
    for (present, name) in [
        (
            caps.descriptor_binding_sampled_image_update_after_bind,
            "descriptorBindingSampledImageUpdateAfterBind",
        ),
        (
            caps.descriptor_binding_storage_image_update_after_bind,
            "descriptorBindingStorageImageUpdateAfterBind",
        ),
    ] {
        if !present {
            missing.push(name);
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "needs {} (VK_EXT_descriptor_buffer is not enabled), which the device does not offer",
            missing.join(", ")
        ));
    }
    let fit = fit_counts_legacy(limits, uab, wanted);
    if fit.images < 2 || fit.samplers < 2 || fit.storage_images < 2 {
        return Err(format!(
            "needs at least two slots per array under update-after-bind limits \
             (requested {} images / {} samplers / {} storage images, fitted {} / {} / {}; \
             maxPerStageDescriptorUpdateAfterBindSampledImages={}, \
             maxPerStageDescriptorUpdateAfterBindSamplers={}, \
             maxPerStageDescriptorUpdateAfterBindStorageImages={}, \
             maxDescriptorSetUpdateAfterBindSampledImages={}, \
             maxDescriptorSetUpdateAfterBindSamplers={}, \
             maxDescriptorSetUpdateAfterBindStorageImages={}, \
             maxSamplerAllocationCount={}, maxPerStageUpdateAfterBindResources={}, \
             maxUpdateAfterBindDescriptorsInAllPools={}, maxPerSetDescriptors={})",
            wanted.images,
            wanted.samplers,
            wanted.storage_images,
            fit.images,
            fit.samplers,
            fit.storage_images,
            uab.max_per_stage_descriptor_sampled_images,
            uab.max_per_stage_descriptor_samplers,
            uab.max_per_stage_descriptor_storage_images,
            uab.max_descriptor_set_sampled_images,
            uab.max_descriptor_set_samplers,
            uab.max_descriptor_set_storage_images,
            limits.max_sampler_allocation_count,
            uab.max_per_stage_resources,
            uab.max_descriptors_in_all_pools,
            uab.max_per_set_descriptors,
        ));
    }
    Ok((TextureBindingPath::LegacyUpdateAfterBind, fit))
}

/// Refuse a device that offers neither the descriptor-buffer path nor the
/// legacy update-after-bind path with usable limits.
///
/// The descriptor-buffer path keeps RFC 0005's seven features and is
/// preferred whenever enabled; the legacy path requires the indexing features
/// plus the two update-after-bind features and a fit of at least two slots per
/// array (RFC 0023).
pub fn check_features(context: &Context) -> Result<()> {
    let caps = TextureBindingCaps::from_features(&context.features);
    select_binding(
        &caps,
        &context.limits,
        &context.update_after_bind,
        SlotCounts::BINDLESS,
    )
    .map(|_| ())
    .map_err(|why| anyhow!("texture binding on {}: {why}", context.name))
}
