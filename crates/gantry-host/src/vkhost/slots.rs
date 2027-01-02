//! RFC 0005 fixed texture/sampler set slots and format feature queries for
//! [`VkHost`].

use std::sync::Mutex;

use ash::vk;
use gantry_host_api::descriptor::{DescriptorKind, SamplerDesc, SamplerDescEx, TextureViewSlots};
use gantry_host_api::device::A8Path;
use gantry_host_api::handle::TextureViewId;
use gantry_host_api::resource::{Format, TextureDesc, TextureViewDimension};
use gantry_host_api::{GpuError, GpuResult};

use super::heaps::check_texture_view_mock;
use super::pipelines::{TextureSet, TextureSetBinder, VkPipeline};
use super::records::ViewRecordShape;
use super::roots::{self, check_sampler_for_device, Roots, SetSlot};
use super::textures::{
    a8_path, check_image_slot, check_storage_image_slot, view_vk_format, TextureTable,
    FALLBACK_SLOT_SWIZZLE,
};
use super::{write_set, SignaturePayload, VkHost, VkTexture, VkView};
use crate::texture;

impl VkHost {
    // ── RFC 0005's fixed set (#168) ──────────────────────────────────────────
    //
    /// Whether the device offers linear filtering of `format`'s sampled
    /// images in optimal tiling, which every image slot needs (RFC 0011
    /// section 6.4) for a view of `texture` as `format`, in the Vulkan format
    /// its path stores (an `A8Unorm` view of a fallback texture is
    /// `R8_UNORM`). A format with no mapping is not filterable.
    pub(crate) fn linear_filterable(&self, texture: &TextureDesc, format: Format) -> bool {
        let Ok(format) = view_vk_format(texture, format, &self.features.a8) else {
            return false;
        };
        self.format_features(format)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    }

    /// (#210) Whether the device offers `STORAGE_WRITE_WITHOUT_FORMAT` for
    /// `format`'s optimal-tiling storage images, which every binding-2 storage
    /// slot needs (`OpTypeImage ... Unknown`). A format with no mapping is not
    /// writable without format.
    pub(crate) fn storage_write_without_format(
        &self,
        texture: &TextureDesc,
        format: Format,
    ) -> bool {
        let Ok(format) = view_vk_format(texture, format, &self.features.a8) else {
            return false;
        };
        self.format_features2(format)
            .contains(vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT)
    }

    /// The `VkImageView` an image slot writes for `view` (RFC 0011 sections
    /// 6.4 and 7.1): the view's own identity view, except for a fallback
    /// `A8Unorm` texture, whose slot reads a second `R8_UNORM` view over the
    /// same subresources with components `(ZERO, ZERO, ZERO, R)`, so a read
    /// returns `(0, 0, 0, a)`. It is created at the first call, kept on the
    /// view, and destroyed with the view or its texture. The caller holds the
    /// texture lock and has checked the view against `check_image_slot`.
    pub(super) fn slot_image_view(
        &self,
        textures: &mut TextureTable<VkTexture, VkView>,
        view: TextureViewId,
    ) -> GpuResult<vk::ImageView> {
        let (desc, payload) = textures.view(view)?;
        let texture = textures.get(desc.texture)?;
        // A mapped view already composes its mapping with a fallback texture's.
        if payload.mapped || a8_path(&texture.desc, &self.features.a8) != Some(A8Path::Fallback) {
            return Ok(payload.view);
        }
        if !self
            .context
            .features
            .portability_subset
            .allows_image_view_format_swizzle()
        {
            return Err(GpuError::Unsupported("image view format swizzle"));
        }
        if let Some(existing) = payload.slot_view {
            return Ok(existing);
        }
        let view_type = match desc.dimension {
            TextureViewDimension::D1 => vk::ImageViewType::TYPE_1D,
            TextureViewDimension::D1Array => vk::ImageViewType::TYPE_1D_ARRAY,
            TextureViewDimension::D2 => vk::ImageViewType::TYPE_2D,
            TextureViewDimension::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
            TextureViewDimension::D3 => vk::ImageViewType::TYPE_3D,
            TextureViewDimension::Cube => vk::ImageViewType::CUBE,
            TextureViewDimension::CubeArray => vk::ImageViewType::CUBE_ARRAY,
        };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let info = vk::ImageViewCreateInfo::default()
            .image(texture.payload.image)
            .view_type(view_type)
            .format(vk::Format::R8_UNORM)
            .components(FALLBACK_SLOT_SWIZZLE)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: desc.base_mip,
                level_count: desc.mip_count,
                base_array_layer: desc.base_layer,
                layer_count: desc.layer_count,
            })
            .push_next(&mut usage);
        let created = unsafe { self.context.device.create_image_view(&info, None) }
            .map_err(|err| self.map_vk_error("create_image_view", err))?;
        match textures.view_payload_mut(view) {
            Ok(payload) => {
                payload.slot_view = Some(created);
                self.allocator.ledger().record_image_views_created(1);
                Ok(created)
            }
            Err(err) => {
                unsafe { self.context.device.destroy_image_view(created, None) };
                Err(err)
            }
        }
    }

    /// (RFC 0012 section 14.1, P6) Whether a reduction sampler (`Min` or
    /// `Max`) may sample `view`: the Vulkan format the view is stored in has
    /// `SAMPLED_IMAGE_FILTER_MINMAX` in its optimal-tiling features (an
    /// `A8Unorm` view of a fallback texture is `R8_UNORM`). A sampler and a
    /// view meet in the shader, so the host cannot refuse the pairing at
    /// creation, and Vulkan makes the other pairing invalid usage; a caller
    /// that sees both asks this first. It answers the format rule alone: a
    /// reduction sampler still needs `Features::sampler_reduction` (P3), and a
    /// format with no Vulkan mapping is `false`. `InvalidHandle` for a dead
    /// view.
    pub fn view_supports_reduction(&self, view: TextureViewId) -> GpuResult<bool> {
        let textures = self.textures_read();
        let (desc, _) = textures.view(view)?;
        let texture = textures.desc(desc.texture)?;
        let Ok(format) = view_vk_format(&texture, desc.format, &self.features.a8) else {
            return Ok(false);
        };
        Ok(self
            .format_features(format)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX))
    }

    /// The device's optimal-tiling features of `format`. `A8_UNORM` belongs to
    /// `VK_KHR_maintenance5` on this host's 1.3 device, so it is asked about
    /// only when the feature is enabled; otherwise it has none.
    pub(super) fn format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        if format == vk::Format::A8_UNORM_KHR && !self.context.features.maintenance5 {
            return vk::FormatFeatureFlags::empty();
        }
        let (instance, pd) = (&self.context.instance, self.context.pd);
        unsafe { instance.get_physical_device_format_properties(pd, format) }
            .optimal_tiling_features
    }

    /// The device's Vulkan 1.3 optimal-tiling features (`VkFormatProperties3`)
    /// of `format`. `A8_UNORM` belongs to `VK_KHR_maintenance5` on this host's
    /// 1.3 device, so it is asked about only when the feature is enabled;
    /// otherwise it has none.
    pub(super) fn format_features2(&self, format: vk::Format) -> vk::FormatFeatureFlags2 {
        if format == vk::Format::A8_UNORM_KHR && !self.context.features.maintenance5 {
            return vk::FormatFeatureFlags2::empty();
        }
        let mut props3 = vk::FormatProperties3::default();
        let mut props2 = vk::FormatProperties2::default().push_next(&mut props3);
        let (instance, pd) = (&self.context.instance, self.context.pd);
        unsafe { instance.get_physical_device_format_properties2(pd, format, &mut props2) };
        props3.optimal_tiling_features
    }

    // Host-specific, not `HostGpu` (RFC 0005 section 5 is the exception the
    // neutral API does not carry): the runtime that translates a T# or an S#
    // asks for the slot it writes into the descriptor's word 0. A draw or
    // dispatch whose pipeline declares set 0 binds the set itself.

    /// The RFC 0005 image slot that holds `view`, for word 0 of a translated
    /// T#. The first call writes the view into a free slot of the fixed set's
    /// image array; later calls return the same slot. The slot belongs to the
    /// view: destroying the view, or its texture, lets it go, and it is reused
    /// only once every submission made before that destroy has completed. A
    /// full array collects completed retirements before it answers
    /// `Unsupported("image slots exhausted")`. Slot 0, the null sentinel, is
    /// never returned.
    ///
    /// A shader reads the view in the layout of the `ShaderResource` state,
    /// so the caller moves the texture there before the submission that reads
    /// it, as on D3D12. Refused: `Unsupported("texture binding features")` on
    /// a device without RFC 0005's set, `InvalidHandle` for a dead view,
    /// `InvalidArgument("texture slot needs a sampled view")`,
    /// `Unsupported("texture slot view")` for anything but a single-sampled
    /// view whose shape/layer invariants fail, `Unsupported("texture slot format")`
    /// for an integer or depth/stencil format, and
    /// `Unsupported("image slots exhausted")`.
    ///
    /// (RFC 0011 section 6.4) A shader picks its sampler at run time, so any
    /// S# may filter a slot's view: a view whose format lacks
    /// `SAMPLED_IMAGE_FILTER_LINEAR` is `Unsupported("texture slot filter")`.
    pub fn image_slot(&self, view: TextureViewId) -> GpuResult<u32> {
        let set = self.texture_set()?;
        if let Some(slot) = self.textures_read().view(view)?.1.slot {
            return Ok(slot);
        }
        let completed = self.poll_timeline_completed();
        let mut textures = self.textures_write();
        let (desc, payload) = textures.view(view)?;
        if let Some(slot) = payload.slot {
            return Ok(slot);
        }
        let sampled = payload.usage.contains(vk::ImageUsageFlags::SAMPLED);
        let texture = textures.desc(desc.texture)?;
        let filterable = self.linear_filterable(&texture, desc.format);
        check_image_slot(&desc, &texture, sampled, filterable)?;
        // The texture lock is held, so the view is still live below.
        let layout = if payload
            .usage
            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            if self.context.features.separate_depth_stencil_layouts {
                match desc.aspect {
                    gantry_host_api::resource::TextureAspect::Depth => {
                        vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
                    }
                    gantry_host_api::resource::TextureAspect::Stencil => {
                        vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL
                    }
                    _ => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                }
            } else {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            }
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let image_view = self.slot_image_view(&mut textures, view)?;
        let mut set_guard = write_set(set);
        let slot = set_guard.write_image(&self.context.device, image_view, layout, completed)?;
        self.cache_address_from_bound_slot(&mut textures, &set_guard, desc, slot, false);
        let srv_words = check_texture_view_mock(
            DescriptorKind::ShaderResourceView,
            false,
            texture.usage,
            desc.format,
            desc.aspect,
        )
        .ok()
        .and_then(|()| {
            let shape = ViewRecordShape::from_descs(&desc, &texture).ok()?;
            Some(shape.words(view, (slot, 0), false, self.empty_high()))
        });
        match textures.view_payload_mut(view) {
            Ok(payload) => {
                payload.slot = Some(slot);
                if let Some(words) = srv_words {
                    payload.srv_words = Some(words);
                }
            }
            Err(err) => {
                set_guard.release_image_now(&self.context.device, slot);
                return Err(err);
            }
        }
        Ok(slot)
    }

    /// The slots `view` already holds, for
    /// [`HostGpu::texture_view_slots`](gantry_host_api::HostGpu::texture_view_slots).
    /// Unlike [`image_slot`](Self::image_slot) it takes none.
    pub(super) fn held_view_slots(&self, view: TextureViewId) -> GpuResult<TextureViewSlots> {
        self.texture_set()?;
        let textures = self.textures_read();
        let (_, payload) = textures.view(view)?;
        Ok(TextureViewSlots {
            sampled: payload.slot,
            storage: payload.storage_slot,
            storage_atomic64: payload.storage_slot_r64,
        })
    }

    /// (#210) The RFC 0005 storage-image slot (binding 2) that holds `view`,
    /// for word 0 of a UAV T#. The first call writes the view into a free
    /// slot of binding 2 in `VK_IMAGE_LAYOUT_GENERAL`; later calls return the
    /// same slot. Tracked independently of [`image_slot`](Self::image_slot),
    /// so a `SAMPLED | STORAGE` view may hold both. Slot 0 is never returned.
    pub fn storage_image_slot(&self, view: TextureViewId) -> GpuResult<u32> {
        let set = self.texture_set()?;
        if let Some(slot) = self.textures_read().view(view)?.1.storage_slot {
            return Ok(slot);
        }
        let completed = self.poll_timeline_completed();
        let mut textures = self.textures_write();
        let (desc, payload) = textures.view(view)?;
        if let Some(slot) = payload.storage_slot {
            return Ok(slot);
        }
        let existing_r64 = payload.storage_slot_r64;
        let storage = payload.usage.contains(vk::ImageUsageFlags::STORAGE);
        let texture = textures.desc(desc.texture)?;
        let write_without_format = self.storage_write_without_format(&texture, desc.format);
        check_storage_image_slot(&desc, &texture, storage, write_without_format)?;
        // Storage slots always use the identity view (`A8Unorm` fallback does
        // not support `unordered_access`).
        let image_view = payload.view;
        let mut set_guard = write_set(set);
        let slot = set_guard.write_storage_image(&self.context.device, image_view, completed)?;
        self.cache_address_from_bound_slot(&mut textures, &set_guard, desc, slot, true);
        let wants_64 = self.needs_r64_storage_slot(&desc, &texture);
        let uav_words = (!wants_64)
            .then_some(0)
            .or(existing_r64)
            .and_then(|slot64| {
                check_texture_view_mock(
                    DescriptorKind::UnorderedAccessView,
                    true,
                    texture.usage,
                    desc.format,
                    desc.aspect,
                )
                .ok()?;
                let shape = ViewRecordShape::from_descs(&desc, &texture).ok()?;
                Some(shape.words(view, (slot, slot64), true, self.empty_high()))
            });
        match textures.view_payload_mut(view) {
            Ok(payload) => {
                payload.storage_slot = Some(slot);
                if let Some(words) = uav_words {
                    payload.uav_words = Some(words);
                }
            }
            Err(err) => {
                set_guard.release_storage_image_now(&self.context.device, slot);
                return Err(err);
            }
        }
        Ok(slot)
    }

    /// A hold on the RFC 0005 sampler slot of a sampler for `desc`, for word
    /// 0 of a translated S#. Equal descriptions share one slot and one
    /// `VkSampler`, a signature's static samplers included (RFC 0005 section
    /// 4.6); each call takes one more hold, which
    /// [`release_sampler_slot`](Self::release_sampler_slot) gives back. A
    /// description is checked by a static sampler's rows:
    /// `Unsupported("sampler anisotropy")`, `"sampler mirror once"` (only
    /// when `Features::sampler_mirror_once` is false), `"sampler lod bias"` and `"sampler lod range"`;
    /// `Unsupported("texture binding features")` on a device without RFC 0005's
    /// set and `Unsupported("sampler slots exhausted")` when the array is full
    /// after completed retirements are collected.
    pub fn acquire_sampler_slot(&self, desc: &SamplerDesc) -> GpuResult<u32> {
        self.acquire_sampler_slot_ex(&SamplerDescEx::from_legacy(desc))
    }

    /// [`acquire_sampler_slot`](Self::acquire_sampler_slot) for an extended
    /// description (RFC 0012): separate min/mag/mip filters. Equal
    /// descriptions share one slot and one `VkSampler` whichever form named
    /// them, so `acquire_sampler_slot(&d)` and
    /// `acquire_sampler_slot_ex(&SamplerDescEx::from_legacy(&d))` return one
    /// slot, and so do two colours equal by value. Beyond the legacy rows, the
    /// shared `SamplerDescEx::check` rows (P1, P2) are `InvalidArgument`; a
    /// `Min`/`Max` reduction is `Unsupported("sampler reduction")` (P3) when
    /// `Features::sampler_reduction` is false, a custom border colour that is
    /// not a built-in one is `Unsupported("sampler custom border colour")`
    /// (P4) when `Features::sampler_custom_border_colors` is false, and a new
    /// custom-colour sampler past `Features::max_custom_border_colors` live
    /// ones (retired but not yet destroyed included, after completed
    /// retirements are collected) is `Unsupported("custom border colour
    /// samplers exhausted")` (P5, section 14.2).
    pub fn acquire_sampler_slot_ex(&self, desc: &SamplerDescEx) -> GpuResult<u32> {
        let set = self.texture_set()?;
        check_sampler_for_device(
            desc,
            self.max_lod_bias,
            self.max_sampler_anisotropy,
            self.features.sampler_mirror_once,
            self.features.sampler_reduction,
            self.features.sampler_custom_border_colors,
            self.context
                .features
                .portability_subset
                .allows_mutable_comparison_samplers(),
        )?;
        let completed = self.poll_timeline_completed();
        let result = write_set(set).hold_sampler(&self.context.device, desc, completed);
        result.map_err(|err| self.note_gpu_error("create_sampler", err))
    }

    /// (RFC 0012 section 14.2) How many samplers with a custom border colour
    /// this host has created and not yet destroyed: the number the device's
    /// `maxCustomBorderColorSamplers` limits. A slot let go keeps its sampler,
    /// and its count, until the submissions that could read it complete. A
    /// colour equal to a built-in one is the built-in sampler and is not
    /// counted. `Unsupported("texture binding features")` on a device without
    /// RFC 0005's set.
    pub fn custom_border_samplers(&self) -> GpuResult<usize> {
        Ok(write_set(self.texture_set()?).custom_border_samplers())
    }

    /// (RFC 0013 VH2, section 8.3; RFC 0023) How many slots each array of
    /// RFC 0005's set holds on this device: what
    /// [`texture::SlotCounts::BINDLESS`] asked for, lowered on the
    /// descriptor-buffer backend by the device's per-stage limits,
    /// `maxSamplerAllocationCount` and its descriptor-buffer ranges, and on
    /// the legacy backend by the update-after-bind per-stage/per-set limits,
    /// `maxSamplerAllocationCount`, `maxPerStageUpdateAfterBindResources` and
    /// `maxUpdateAfterBindDescriptorsInAllPools`. Slot 0 of each array is the
    /// null sentinel, so one less is usable. `Unsupported("texture binding
    /// features")` on a device without RFC 0005's set.
    pub fn texture_slot_counts(&self) -> GpuResult<texture::SlotCounts> {
        Ok(write_set(self.texture_set()?).counts())
    }

    /// (RFC 0023) The selected backend: `DescriptorBuffer` when
    /// `VK_EXT_descriptor_buffer` is enabled, otherwise the legacy
    /// update-after-bind descriptor set when its features and limits fit.
    pub fn texture_binding_path(&self) -> Option<texture::TextureBindingPath> {
        self.texture_set.as_ref().map(|set| write_set(set).path())
    }

    /// Give back one hold [`acquire_sampler_slot`](Self::acquire_sampler_slot)
    /// took on `slot`. The slot keeps its sampler until every submission made
    /// before this call has completed; then, if that was its last user, the
    /// sampler is destroyed and the slot is free for another description. A
    /// slot the caller holds no hold on is ignored, so a stray release never
    /// takes a static sampler's slot away.
    pub fn release_sampler_slot(&self, slot: u32) {
        self.retire_slots([SetSlot::Sampler(slot)]);
    }

    /// RFC 0005's set, or the refusal on a device without its features.
    pub(super) fn texture_set(&self) -> GpuResult<&Mutex<TextureSet>> {
        self.texture_set
            .as_ref()
            .ok_or(GpuError::Unsupported("texture binding features"))
    }

    /// Retire `slots` against the last submission made so far, then release
    /// whatever is due. Takes the submission lock, then the set's, and only
    /// when there is a slot; the caller holds neither.
    pub(super) fn retire_slots(&self, slots: impl IntoIterator<Item = SetSlot>) {
        let slots: Vec<SetSlot> = slots.into_iter().collect();
        let Some(set) = self.texture_set.as_ref().filter(|_| !slots.is_empty()) else {
            return;
        };
        let submission = self.submission();
        let (value, completed) = (submission.timeline.value(), self.completed(&submission));
        drop(submission);
        let mut set = write_set(set);
        set.retire(&self.context.device, slots, value, completed);
        if set.has_retired() {
            self.note_other_retired(completed.saturating_add(1));
        }
    }

    /// The lock-free binder and bound pipeline layout when a checked draw or
    /// dispatch reads RFC 0005's set, resolved before anything is recorded.
    pub(super) fn set_binding(
        &self,
        reads: bool,
        roots: &Roots<SignaturePayload, VkPipeline>,
        bound: Option<&roots::Bound>,
    ) -> GpuResult<Option<(&TextureSetBinder, vk::PipelineLayout)>> {
        if !reads {
            return Ok(None);
        }
        // A pipeline that declares the set exists only where the set does,
        // and the check that returned `reads` resolved the bound pipeline.
        let binder = self
            .texture_binder
            .as_ref()
            .ok_or(GpuError::Unsupported("texture binding features"))?;
        let bound = bound.ok_or(GpuError::InvalidHandle)?;
        Ok(Some((
            binder,
            roots.pipeline(bound.pipeline)?.payload.layout,
        )))
    }
}
