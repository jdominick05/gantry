//! V5 (#177): the Vulkan half of `VkHost`'s descriptor heaps and tables;
//! `heaps.rs` holds the rules and the record encodings.
//!
//! - A shader-visible heap is one upload buffer from the shared allocator
//!   (`STORAGE_BUFFER`, and `SHADER_DEVICE_ADDRESS` as every buffer), zeroed
//!   at creation and written through its persistent, coherent mapping. A
//!   staging heap has no memory: its records are only a copy source.
//! - `write_descriptors` and `copy_descriptors` write the records into that
//!   mapping as they change. The memory is `HOST_COHERENT`, and a host write
//!   is visible to every later `vkQueueSubmit2`, so `descriptors_written`
//!   needs no flush. It stays the observation point the trait names: a heap
//!   in non-coherent or device-local memory would flush or upload there.
//! - A T# takes the view's RFC 0005 image slot (the one
//!   [`VkHost::image_slot`] answers) and an S# one use of a sampler slot
//!   shared with every equal description; overwriting the record or
//!   destroying its heap lets the use go once every submission made before
//!   then has completed.
//! - `set_descriptor_table` writes each range's address into the table's
//!   `uvec2` fields of the list's root shadow and pushes exactly those
//!   dwords, so the command buffer's block stays equal to the shadow (RFC
//!   0008 section 7.2). Each range is marked used (`Used::Range`): the shader
//!   reads the heap when the list runs, so every later recording call, the
//!   end and the submission check the range's current records again. A
//!   record rewritten to a live view is read as written; a destroyed heap, a
//!   slot a copy emptied, or a T# whose view was destroyed after the binding
//!   (even one written after it) invalidates the recording instead of
//!   letting the shader read a freed or reused slot.

use std::sync::atomic::Ordering;
use std::sync::MutexGuard;

use ash::vk;
use gantry_host_api::command::{CommandListKind, DescriptorTable};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange, SamplerDescEx,
};
use gantry_host_api::resource::{Format, TextureAspect, TextureViewDimension};
use gantry_host_api::{CommandListId, DescriptorHeapId, GpuError, GpuResult, TextureViewId};

use super::commands::{Used, WRONG_KIND};
use super::heaps::{
    buffer_descriptor_record, buffer_record, check_copies, check_heap, check_texture_extent,
    check_write, counted_buffer_record, sampler_record_for, texture_record_shaped_formatted, Heap,
    Names, Record,
};
use super::pipelines::{push, TextureSet};
use super::pool_cache::CMD_PUSH_BYTES;
use super::roots::{check_sampler_for_device, heap_pair, SetSlot};
use super::scrub::HeapMemory;
use super::textures::{check_image_slot, check_storage_image_slot};
use super::{lock_list_live, write_set, Submission, VkHost};
use crate::resources::{Buffer, MemoryKind};

/// A descriptor that passed every row, before its RFC 0005 slot is taken.
enum Planned {
    /// A V#, whole already.
    Ready(Record),
    /// A T# of `view`, `width` x `height` x `depth_or_layers`, once the view
    /// has its image or storage-image slot.
    Texture {
        view: TextureViewId,
        dimension: TextureViewDimension,
        width: u32,
        height: u32,
        depth_or_layers: u32,
        storage: bool,
        format_field: u32,
    },
    /// An S#, once its description has a sampler slot.
    Sampler(gantry_host_api::descriptor::SamplerDescEx),
}

/// Copy `bytes` into a shader-visible heap's memory at `offset`, or zero
/// `len` bytes there when `bytes` is `None`.
fn write_memory(buffer: &Buffer, offset: u64, len: usize, bytes: Option<&[u8]>) -> GpuResult<()> {
    let base = buffer
        .mapped()
        .ok_or(GpuError::Unsupported("host-visible memory"))?;
    let end = offset.checked_add(len as u64);
    if end.is_none_or(|end| end > buffer.size) || bytes.is_some_and(|bytes| bytes.len() != len) {
        return Err(GpuError::OutOfRange);
    }
    // SAFETY: a shader-visible heap's buffer is upload memory, persistently
    // mapped and at least `count * stride` bytes long, and `offset + len` was
    // checked against its size above. Exclusive host access to `[offset,
    // offset + len)` is guaranteed by the caller:
    // - `create_heap_now` writes a brand-new buffer not yet published to
    //   `heaps` or `Scrub`;
    // - the pure-buffer fast path in `write_heap_now` holds `heaps_write()`
    //   (excluding every other heap write/copy/destroy) and only enters when
    //   every overwritten slot holds a buffer/empty record (`!has_non_buffer`),
    //   so no slot in the range is indexed in `Scrub` and `Scrub::scrub`
    //   cannot touch any byte in `[offset, offset + len)`;
    // - every other path in `write_heap_now` and `copy_heap_now` holds
    //   `heaps_write()` and `texture_set` (when present), excluding both
    //   other heap writers and `Scrub::scrub`.
    // A submission reading the range while it runs is the caller's race, as
    // on D3D12, where a descriptor in use must not be rewritten.
    unsafe {
        let target = base.add(offset as usize);
        match bytes {
            Some(bytes) => std::ptr::copy_nonoverlapping(bytes.as_ptr(), target, len),
            None => std::ptr::write_bytes(target, 0, len),
        }
    }
    Ok(())
}

/// Write `count` slots of `heap` from `first` into its memory, if it has
/// any.
fn write_slots(heap: &Heap<Buffer>, first: u32, count: u32) -> GpuResult<()> {
    match &heap.memory {
        Some(buffer) => {
            let offset = u64::from(first) * u64::from(heap.stride());
            let bytes = heap.bytes(first, count);
            write_memory(buffer, offset, bytes.len(), Some(&bytes))
        }
        None => Ok(()),
    }
}

/// The mapping of a shader-visible heap, as the scrub writes it (RFC 0013
/// section 8.4); `None` for a staging heap.
fn heap_memory(heap: &Heap<Buffer>) -> Option<HeapMemory> {
    let buffer = heap.memory.as_ref()?;
    let base = buffer.mapped()?;
    // SAFETY: the buffer is the heap's upload memory, persistently mapped and
    // at least `bytes_len` long (it was created with that size); the scrub
    // forgets the heap before the buffer is released (`destroy_heap_now`,
    // `VkHost::drop`) and writes under the texture set's lock.
    Some(unsafe { HeapMemory::new(base, heap.bytes_len().min(buffer.size), heap.stride()) })
}

impl VkHost {
    pub(super) fn create_heap_now(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        check_heap(desc, self.features.max_descriptor_heap_size)?;
        let mut heap = Heap::new(*desc, None, 0);
        if desc.shader_visible {
            let bytes = heap.bytes_len();
            let buffer = self
                .allocator
                .create_buffer(
                    bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    MemoryKind::Upload,
                )
                .map_err(|error| self.map_allocation_error("create_descriptor_heap", &error))?;
            // Unwritten records read as zero, never as an earlier owner's
            // bytes; a table address is dword-aligned like every record load.
            let zeroed = if buffer.address == 0 || buffer.address % 4 != 0 {
                Err(GpuError::Unsupported("dword-aligned buffer address"))
            } else {
                write_memory(&buffer, 0, bytes as usize, None)
            };
            if let Err(error) = zeroed {
                self.allocator.destroy_buffer(buffer);
                return Err(error);
            }
            heap.address = buffer.address;
            heap.memory = Some(buffer);
        }
        Ok(self.heaps_write().insert(heap))
    }

    pub(super) fn destroy_heap_now(&self, heap: DescriptorHeapId) {
        let submission = self.submission();
        let completed = self.completed(&submission);
        let last = submission.timeline.value();
        let destroyed = {
            let mut heaps = self.heaps_write();
            let out = heaps.destroy(heap, last, completed);
            self.bump_destroy_epoch();
            out
        };
        // (RFC 0013 VH2) The scrub stops naming the heap's records before its
        // memory can be released, here or by `release_due`, and its S# sampler
        // uses retire against the same `last` under `submission`.
        if let Some(set) = &self.texture_set {
            let mut set = write_set(set);
            set.forget_heap(heap);
            if let Some(destroyed) = destroyed.as_ref() {
                set.defer_retire(
                    destroyed.samplers.iter().copied().map(SetSlot::Record),
                    last,
                );
            }
        }
        self.release_due(submission, completed);
        if let Some(buffer) = destroyed.and_then(|destroyed| destroyed.memory) {
            self.allocator.destroy_buffer(buffer);
        }
    }

    /// The submission lock where a heap write needs it, and the host-timeline
    /// values it retires against.
    ///
    /// Only a sampler heap holds S# records, whose replaced uses are let go
    /// once the last submission completes, so only its writes hold
    /// `submission`, with the value read under it. A queue submit holds that
    /// lock, and no other write has a use to retire against the value.
    fn heap_write_point(&self, samplers: bool) -> (Option<MutexGuard<'_, Submission>>, u64, u64) {
        if samplers {
            let submission = self.submission();
            let (last, completed) = (submission.timeline.value(), self.completed(&submission));
            (Some(submission), last, completed)
        } else {
            let last = self.last_submitted.load(Ordering::Acquire);
            (None, last, self.poll_timeline_completed())
        }
    }

    pub(super) fn write_heap_now(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let needs_textures_or_samplers = descriptors
            .iter()
            .any(|d| !matches!(d, Descriptor::Buffer(_) | Descriptor::CountedBuffer { .. }));
        // Fast path for pure-buffer writes: avoid touching `submission`, `textures`,
        // or `texture_set` locks unless an overwritten slot held a sampler/T# record.
        if !needs_textures_or_samplers {
            let mut heaps = self.heaps_write();
            let entry = heaps.get(heap)?;
            check_write(entry, first, descriptors, |_| {
                Err(GpuError::InvalidArgument("descriptor kind mismatch"))
            })?;
            let kind = entry.desc.kind;
            let mut records = Vec::with_capacity(descriptors.len());
            for descriptor in descriptors {
                let Some(record) = buffer_descriptor_record(descriptor, kind) else {
                    return Err(GpuError::InvalidArgument("descriptor kind mismatch"));
                };
                records.push(Some(record?));
            }
            let count = records.len() as u32;
            if !entry.has_non_buffer(first, count) {
                let entry = heaps.get_mut(heap)?;
                let _ = entry.store(first, records);
                return write_slots(entry, first, count);
            }
            // At least one replaced slot holds a T# or S#: drop `heaps` and
            // re-enter in strict lock order (`submission -> heaps -> texture_set`)
            // so `Scrub::scrub`, under the set's lock, cannot race
            // `write_slots`.
            let samplers = entry.desc.kind.is_sampler();
            drop(heaps);
            let (_submission, last, completed) = self.heap_write_point(samplers);
            let mut heaps = self.heaps_write();
            let entry = heaps.get_mut(heap)?;
            let mut set = self.texture_set.as_ref().map(write_set);
            let replaced = entry.store(first, records);
            let written = write_slots(entry, first, count);
            if let Some(set) = set.as_deref_mut() {
                let memory = heap_memory(entry);
                for at in 0..count {
                    set.note_record(heap, first + at, None, memory);
                }
                let uses = replaced.iter().filter_map(Record::sampler_slot);
                set.retire(device, uses.map(SetSlot::Record), last, completed);
                if set.has_retired() {
                    self.note_other_retired(completed.saturating_add(1));
                }
            }
            return written;
        }
        let samplers = self.heaps_read().get(heap)?.desc.kind.is_sampler();
        let (submission, last, completed) = self.heap_write_point(samplers);
        let mut heaps = self.heaps_write();
        let mut textures = self.textures_write();
        let entry = heaps.get(heap)?;
        // `MockHost`'s rows for the whole run, then VkHost's, before any slot
        // is taken or any record changes.
        check_write(entry, first, descriptors, |view| {
            let (desc, _) = textures.view(view)?;
            Ok((textures.desc(desc.texture)?.usage, desc.format, desc.aspect))
        })?;
        let kind = entry.desc.kind;
        let mut plans = Vec::with_capacity(descriptors.len());
        for descriptor in descriptors {
            plans.push(match descriptor {
                Descriptor::Buffer(view) => Planned::Ready(buffer_record(view, kind)?),
                Descriptor::CountedBuffer {
                    view,
                    counter_address,
                } => Planned::Ready(counted_buffer_record(view, *counter_address, kind)?),
                Descriptor::Texture(view) | Descriptor::StorageTexture(view) => {
                    self.texture_set()?;
                    let (desc, payload) = textures.view(*view)?;
                    let texture = textures.desc(desc.texture)?;
                    let storage = matches!(descriptor, Descriptor::StorageTexture(_))
                        || kind == DescriptorKind::UnorderedAccessView;
                    if storage {
                        let has_storage = payload.usage.contains(vk::ImageUsageFlags::STORAGE);
                        let write_without_format =
                            self.storage_write_without_format(&texture, desc.format);
                        check_storage_image_slot(
                            &desc,
                            &texture,
                            has_storage,
                            write_without_format,
                        )?;
                    } else {
                        let sampled = payload.usage.contains(vk::ImageUsageFlags::SAMPLED);
                        let filterable = self.linear_filterable(&texture, desc.format);
                        check_image_slot(&desc, &texture, sampled, filterable)?;
                    }
                    let (width, height, depth) = texture.mip_extent(desc.base_mip);
                    check_texture_extent(width, height, depth)?;
                    let depth_or_layers = match desc.dimension {
                        TextureViewDimension::D3 => depth,
                        TextureViewDimension::D1Array
                        | TextureViewDimension::D2Array
                        | TextureViewDimension::CubeArray => desc.layer_count,
                        TextureViewDimension::D1
                        | TextureViewDimension::D2
                        | TextureViewDimension::Cube => 1,
                    };
                    if depth_or_layers > (1 << 13) {
                        return Err(GpuError::Unsupported("texture descriptor extent"));
                    }
                    let format_field = if desc.aspect == TextureAspect::Stencil {
                        crate::texture::FORMAT_STENCIL_UINT
                    } else if desc.format == Format::R32Uint {
                        crate::texture::FORMAT_R32_UINT
                    } else if desc.format.is_unsigned_integer() {
                        crate::texture::FORMAT_UINT_UNKNOWN
                    } else if desc.format.is_signed_integer() {
                        crate::texture::FORMAT_SINT_UNKNOWN
                    } else {
                        0
                    };
                    Planned::Texture {
                        view: *view,
                        dimension: desc.dimension,
                        width,
                        height,
                        depth_or_layers,
                        storage,
                        format_field,
                    }
                }
                Descriptor::Sampler(_) | Descriptor::SamplerEx(_) => {
                    self.texture_set()?;
                    // A legacy sampler is its `from_legacy` form: one check,
                    // one key, one `VkSampler` (RFC 0012 section 15).
                    let desc = match descriptor {
                        Descriptor::SamplerEx(desc) => *desc,
                        Descriptor::Sampler(desc) => SamplerDescEx::from_legacy(desc),
                        _ => return Err(GpuError::InvalidArgument("descriptor kind mismatch")),
                    };
                    check_sampler_for_device(
                        &desc,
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
                    Planned::Sampler(desc)
                }
                // `check_write` refused every other descriptor by kind.
                _ => return Err(GpuError::InvalidArgument("descriptor kind mismatch")),
            });
        }
        // The slots: a view keeps its image slot (taken now if it has none),
        // and each S# takes one use of its description's sampler slot. A
        // refusal here gives back every use taken so far.
        let mut set = self.texture_set.as_ref().map(write_set);
        let mut records = Vec::with_capacity(plans.len());
        // The image slot each T# record names (RFC 0013 section 8.4).
        let mut named = Vec::with_capacity(plans.len());
        let mut taken = Vec::new();
        for plan in plans {
            let storage_plan = matches!(&plan, Planned::Texture { storage: true, .. });
            let record = match (plan, set.as_deref_mut()) {
                (Planned::Ready(record), _) => Ok(record),
                (
                    Planned::Texture {
                        view,
                        dimension,
                        width,
                        height,
                        depth_or_layers,
                        storage,
                        format_field,
                    },
                    Some(set),
                ) => {
                    let slots = if storage {
                        self.view_storage_slot(&mut textures, set, view, completed)
                            .and_then(|slot| {
                                let slot64 = self.view_storage_slot_r64(
                                    &mut textures,
                                    set,
                                    view,
                                    completed,
                                )?;
                                Ok((slot, slot64))
                            })
                    } else {
                        self.view_slot(&mut textures, set, view, completed)
                            .map(|slot| (slot, 0))
                    };
                    slots.map(|(slot, slot64)| {
                        let mut record = texture_record_shaped_formatted(
                            view,
                            slot,
                            dimension,
                            format_field,
                            width,
                            height,
                            depth_or_layers,
                        );
                        if storage {
                            record.words[1] |= crate::texture::STORAGE_IMAGE_FLAG;
                        }
                        record.words[1] |=
                            self.empty_range.as_ref().map_or(0, |range| range.high());
                        record.words[7] = slot64;
                        record
                    })
                }
                (Planned::Sampler(desc), Some(set)) => {
                    set.acquire_sampler(device, &desc, completed).map(|slot| {
                        taken.push(slot);
                        sampler_record_for(slot, &desc)
                    })
                }
                // The plan's rows found the set.
                (_, None) => Err(GpuError::Unsupported("texture binding features")),
            };
            match record {
                Ok(record) => {
                    named.push(
                        (record.names != Names::Buffer && record.names != Names::Sampler).then(
                            || {
                                let slot = record.words[0];
                                if storage_plan {
                                    SetSlot::StorageImage(slot)
                                } else {
                                    SetSlot::Image(slot)
                                }
                            },
                        ),
                    );
                    records.push(Some(record));
                }
                Err(error) => {
                    if error == GpuError::DeviceLost {
                        drop(set);
                        drop(textures);
                        drop(heaps);
                        drop(submission);
                        self.report_device_lost("write_descriptors");
                        if !taken.is_empty() {
                            if let Some(set_mutex) = self.texture_set.as_ref() {
                                let mut set = write_set(set_mutex);
                                for slot in taken {
                                    set.release_sampler(device, slot);
                                }
                            }
                        }
                        return Err(error);
                    }
                    if let Some(set) = set.as_deref_mut() {
                        for slot in taken {
                            set.release_sampler(device, slot);
                        }
                    }
                    return Err(error);
                }
            }
        }
        let count = records.len() as u32;
        let entry = heaps.get_mut(heap)?;
        let replaced = entry.store(first, records);
        let written = write_slots(entry, first, count);
        let uses = replaced.iter().filter_map(Record::sampler_slot);
        if let Some(set) = set.as_deref_mut() {
            // (RFC 0013 section 8.4) Each record now names the slot its T#
            // holds, or none, so a release scrubs exactly what names it.
            let memory = heap_memory(entry);
            for (at, slot) in named.into_iter().enumerate() {
                set.note_record(heap, first + at as u32, slot, memory);
            }
            set.retire(device, uses.map(SetSlot::Record), last, completed);
            if set.has_retired() {
                self.note_other_retired(completed.saturating_add(1));
            }
        }
        written
    }

    /// The image slot of `view`, taken now if it has none; the caller holds
    /// the texture lock and the set's, in that order.
    fn view_slot(
        &self,
        textures: &mut super::TextureTable<super::VkTexture, super::VkView>,
        set: &mut TextureSet,
        view: TextureViewId,
        completed: u64,
    ) -> GpuResult<u32> {
        let (desc, payload) = textures.view(view)?;
        if let Some(slot) = payload.slot {
            return Ok(slot);
        }
        // A fallback A8 texture's slot reads its swizzled view (RFC 0011
        // section 7.1), created with the slot and owned by the view.
        let layout = if payload
            .usage
            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            if self.context.features.separate_depth_stencil_layouts {
                match desc.aspect {
                    TextureAspect::Depth => vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL,
                    TextureAspect::Stencil => vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL,
                    _ => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                }
            } else {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            }
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let image_view = self.slot_image_view(textures, view)?;
        let slot = set.write_image(&self.context.device, image_view, layout, completed)?;
        self.cache_address_from_bound_slot(textures, set, desc, slot, false);
        match textures.view_payload_mut(view) {
            Ok(payload) => payload.slot = Some(slot),
            Err(err) => {
                set.release_image_now(&self.context.device, slot);
                return Err(err);
            }
        }
        Ok(slot)
    }

    /// (#210) The storage-image slot of `view`, taken now if it has none; the
    /// caller holds the texture lock and the set's, in that order.
    fn view_storage_slot(
        &self,
        textures: &mut super::TextureTable<super::VkTexture, super::VkView>,
        set: &mut TextureSet,
        view: TextureViewId,
        completed: u64,
    ) -> GpuResult<u32> {
        let (desc, payload) = textures.view(view)?;
        if let Some(slot) = payload.storage_slot {
            return Ok(slot);
        }
        let slot = set.write_storage_image(&self.context.device, payload.view, completed)?;
        self.cache_address_from_bound_slot(textures, set, desc, slot, true);
        match textures.view_payload_mut(view) {
            Ok(payload) => payload.storage_slot = Some(slot),
            Err(err) => {
                set.release_storage_image_now(&self.context.device, slot);
                return Err(err);
            }
        }
        Ok(slot)
    }

    pub(super) fn r64_storage_atomic_supported(&self) -> bool {
        self.context.features.shader_image_int64_atomics
            && self
                .context
                .features
                .portability_subset
                .allows_image_view_format_reinterpretation()
            && self
                .format_features(vk::Format::R64_UINT)
                .contains(vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC)
    }

    /// Lazy `VK_FORMAT_R64_UINT` binding-2 storage slot for `R32G32Uint`
    /// storage views so 64-bit `image_atomic_*` has a spec-valid `R64ui` view.
    fn view_storage_slot_r64(
        &self,
        textures: &mut super::TextureTable<super::VkTexture, super::VkView>,
        set: &mut TextureSet,
        view: TextureViewId,
        completed: u64,
    ) -> GpuResult<u32> {
        let (desc, payload) = textures.view(view)?;
        if desc.format != Format::R32G32Uint || !self.r64_storage_atomic_supported() {
            return Ok(0);
        }
        if let Some(slot) = payload.storage_slot_r64 {
            return Ok(slot);
        }
        let texture = textures.get(desc.texture)?;
        if !texture.desc.usage.unordered_access {
            return Ok(0);
        }
        let view_type = match desc.dimension {
            TextureViewDimension::D1 => vk::ImageViewType::TYPE_1D,
            TextureViewDimension::D2 => vk::ImageViewType::TYPE_2D,
            TextureViewDimension::D3 => vk::ImageViewType::TYPE_3D,
            TextureViewDimension::D1Array => vk::ImageViewType::TYPE_1D_ARRAY,
            TextureViewDimension::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
            TextureViewDimension::Cube | TextureViewDimension::CubeArray => return Ok(0),
        };
        let mut usage_info =
            vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: desc.base_mip,
            level_count: desc.mip_count,
            base_array_layer: desc.base_layer,
            layer_count: desc.layer_count,
        };
        let info = vk::ImageViewCreateInfo::default()
            .image(texture.payload.image)
            .view_type(view_type)
            .format(vk::Format::R64_UINT)
            .subresource_range(range)
            .push_next(&mut usage_info);
        let r64_view = unsafe { self.context.device.create_image_view(&info, None) }
            .map_err(|err| self.map_vk_error("create_image_view", err))?;
        let slot = match set.write_storage_image(&self.context.device, r64_view, completed) {
            Ok(slot) => slot,
            Err(err) => {
                unsafe { self.context.device.destroy_image_view(r64_view, None) };
                return Err(err);
            }
        };
        let p = match textures.view_payload_mut(view) {
            Ok(p) => p,
            Err(err) => {
                set.release_storage_image_now(&self.context.device, slot);
                unsafe { self.context.device.destroy_image_view(r64_view, None) };
                return Err(err);
            }
        };
        p.r64_view = Some(r64_view);
        p.storage_slot_r64 = Some(slot);
        self.allocator.ledger().record_image_views_created(1);
        Ok(slot)
    }

    pub(super) fn copy_heap_now(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        let device = &self.context.device;
        let samplers = {
            let heaps = self.heaps_read();
            copies.iter().any(|copy| {
                let dst = heaps.get(copy.dst.heap);
                dst.is_ok_and(|heap| heap.desc.kind.is_sampler())
            })
        };
        let (_submission, last, completed) = self.heap_write_point(samplers);
        let mut heaps = self.heaps_write();
        // Every copy is checked before the first applies; then they apply in
        // order, each reading what the earlier ones wrote.
        check_copies(&heaps, copies)?;
        let mut set = self.texture_set.as_ref().map(write_set);
        if let Some(set) = set.as_deref_mut() {
            // Scrub any slots already due at `completed` before reading
            // `record_slot`, so a dead T# whose view has already completed is
            // copied as unwritten instead of propagating a stale slot.
            set.due(device, completed);
        }
        let mut replaced = Vec::new();
        let mut written = Ok(());
        for copy in copies {
            let (src, dst) = (copy.src, copy.dst);
            let mut records = heaps.get(src.heap)?.records(src.first, src.count);
            // (RFC 0013 section 8.4) A T# the scrub no longer knows names a
            // slot that was released, and may name another view now: it is
            // copied as an unwritten record. The rest keep the slot they name.
            let mut named = Vec::with_capacity(records.len());
            for (at, record) in records.iter_mut().enumerate() {
                let slot = set
                    .as_deref()
                    .and_then(|set| set.record_slot(src.heap, src.first + at as u32));
                if slot.is_none()
                    && matches!(
                        record,
                        Some(Record {
                            names: Names::Texture(_),
                            ..
                        })
                    )
                {
                    *record = None;
                }
                named.push(slot);
            }
            // A copied S# keeps its source's slot, with one more use; the
            // source record still holds one, so the slot is live.
            for slot in records.iter().flatten().filter_map(Record::sampler_slot) {
                if let Some(set) = set.as_deref_mut() {
                    set.share_sampler(slot);
                }
            }
            let entry = heaps.get_mut(dst.heap)?;
            replaced.extend(entry.store(dst.first, records));
            written = written.and(write_slots(entry, dst.first, dst.count));
            if let Some(set) = set.as_deref_mut() {
                let memory = heap_memory(entry);
                for (at, slot) in named.into_iter().enumerate() {
                    set.note_record(dst.heap, dst.first + at as u32, slot, memory);
                }
            }
        }
        let uses = replaced.iter().filter_map(Record::sampler_slot);
        self.bump_range_epoch();
        if let Some(set) = set.as_deref_mut() {
            set.retire(device, uses.map(SetSlot::Record), last, completed);
            if set.has_retired() {
                self.note_other_retired(completed.saturating_add(1));
            }
        }
        written
    }

    /// RFC 0008 section 4's coherent case: a host write to a heap is already
    /// visible to the next submission, so this checks nothing and records
    /// nothing. It stays the one point a heap's writes become visible, where
    /// a heap in non-coherent or device-local memory would flush or upload.
    pub(super) fn heap_written_now(&self, _range: DescriptorRange) {}

    pub(super) fn set_table_now(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == CommandListKind::Copy {
            return Err(WRONG_KIND);
        }
        let mut used = Vec::new();
        let written = {
            let heaps = self.heaps_read();
            let mut textures_guard = None;
            entry.list.root.table(
                table,
                |heap| Ok(heaps.get(heap)?.desc.kind),
                |range| {
                    let (address, views) = heaps.get(range.heap)?.resolve(range)?;
                    // A T# written before its view was destroyed names a slot
                    // the view let go: refused, as `MockHost` refuses it.
                    if !views.is_empty() {
                        let textures = textures_guard.get_or_insert_with(|| self.textures_read());
                        for view in views {
                            textures.view_texture(view)?;
                        }
                    }
                    // The range, not the views it holds now: the shader reads
                    // the records when the list runs, so every later recording
                    // call, the end and the submission check them again.
                    used.push(Used::Range(*range));
                    Ok(address)
                },
            )?
        };
        // `table` succeeds only with a pipeline bound, and a bound pipeline
        // is live while the list is recording.
        let bound = entry
            .list
            .root
            .bound
            .as_ref()
            .ok_or(GpuError::InvalidArgument("root binding without a pipeline"))?;
        let roots = self.roots_read();
        let layout = roots.pipeline(bound.pipeline)?.payload.layout;
        let start = written.start;
        push(
            device,
            vk_list.cmd,
            layout,
            self.context.features.pipeline_stages(),
            start,
            &entry.list.root.shadow[written],
        );
        drop(roots);
        entry.list.uses(&used);
        entry.list.note_recorded_bytes(CMD_PUSH_BYTES);
        Ok(())
    }

    /// (RFC 0013 VH1) `set_descriptor_heaps`: the list rows (not recording,
    /// destroyed handles in it, a copy list), then `heap_pair`'s rows for the
    /// heaps in slice order. The pair replaces the previous one, each heap
    /// field of the bound signature is rewritten, and exactly those dwords
    /// are pushed, so the command buffer's block stays equal to the shadow.
    /// Each heap named is marked used (`Used::Heap`).
    pub(super) fn set_heaps_now(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == CommandListKind::Copy {
            return Err(WRONG_KIND);
        }
        let pair = {
            let registry = self.heaps_read();
            heap_pair(heaps, |id| {
                let heap = registry.get(id)?;
                Ok((
                    heap.desc.kind,
                    heap.desc.shader_visible,
                    heap.address,
                    heap.bytes_len(),
                ))
            })?
        };
        let written = entry.list.root.set_heaps(pair);
        if let Some(written) = written {
            // A span is written only through a bound pipeline, which is live
            // while the list is recording.
            let bound = entry
                .list
                .root
                .bound
                .as_ref()
                .ok_or(GpuError::InvalidArgument("root binding without a pipeline"))?;
            let roots = self.roots_read();
            let layout = roots.pipeline(bound.pipeline)?.payload.layout;
            let start = written.start;
            push(
                device,
                vk_list.cmd,
                layout,
                self.context.features.pipeline_stages(),
                start,
                &entry.list.root.shadow[written],
            );
            drop(roots);
            entry.list.note_recorded_bytes(CMD_PUSH_BYTES);
        }
        let used: Vec<Used> = heaps.iter().map(|&id| Used::Heap(id)).collect();
        entry.list.uses(&used);
        Ok(())
    }
}
