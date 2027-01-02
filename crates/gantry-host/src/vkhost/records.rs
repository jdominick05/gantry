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
use gantry_host_api::command::DescriptorTable;
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange, SamplerDescEx,
};
use gantry_host_api::resource::{
    Format, TextureAspect, TextureDesc, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{CommandListId, DescriptorHeapId, GpuError, GpuResult, TextureViewId};

use super::commands::{Used, WRONG_KIND};
use super::heaps::{
    check_buffer_view_mock, check_copies, check_descriptor_kind, check_heap, check_run_bounds,
    check_texture_extent, check_texture_view_mock, encode_checked_buffer_record,
    sampler_record_for, texture_record_shaped_formatted, Heap, Names, Record, SAMPLER_STRIDE,
    VIEW_STRIDE,
};
use super::pipelines::{push, TextureSet};
use super::pool_cache::CMD_PUSH_BYTES;
use super::roots::{check_sampler_for_device, heap_pair, SetSlot};
use super::scrub::HeapMemory;
use super::textures::{check_image_slot, check_storage_image_slot, TextureTable};
use super::{lock_list_live, write_set, Submission, VkHost, VkTexture, VkView};
use crate::resources::{Buffer, MemoryKind};

/// Precomputed immutable geometry and format-field metadata for a texture view
/// descriptor record (RFC 0005 / RFC 0008).
#[derive(Clone, Copy, Debug)]
pub(super) struct ViewRecordShape {
    pub(super) dimension: TextureViewDimension,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth_or_layers: u32,
    pub(super) format_field: u32,
}

impl ViewRecordShape {
    pub(super) fn from_descs(desc: &TextureViewDesc, texture: &TextureDesc) -> GpuResult<Self> {
        let (width, height, depth) = texture.mip_extent(desc.base_mip);
        check_texture_extent(width, height, depth)?;
        let depth_or_layers = match desc.dimension {
            TextureViewDimension::D3 => depth,
            TextureViewDimension::D1Array
            | TextureViewDimension::D2Array
            | TextureViewDimension::CubeArray => desc.layer_count,
            TextureViewDimension::D1 | TextureViewDimension::D2 | TextureViewDimension::Cube => 1,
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
        Ok(Self {
            dimension: desc.dimension,
            width,
            height,
            depth_or_layers,
            format_field,
        })
    }

    pub(super) fn words(
        self,
        view: TextureViewId,
        slots: (u32, u32),
        storage: bool,
        empty_high: u32,
    ) -> [u32; 8] {
        texture_slot_record(
            view,
            slots,
            self.dimension,
            self.format_field,
            (self.width, self.height, self.depth_or_layers),
            storage,
            empty_high,
        )
        .words
    }
}

/// The record of a T# in image slot `slot`, `slot64` being its 64-bit one.
/// `empty_high` is the address half that keeps a V# read of the record off
/// everything ([`VkHost::empty_high`]).
pub(super) fn texture_slot_record(
    view: TextureViewId,
    (slot, slot64): (u32, u32),
    dimension: TextureViewDimension,
    format_field: u32,
    (width, height, depth_or_layers): (u32, u32, u32),
    storage: bool,
    empty_high: u32,
) -> Record {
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
    record.words[1] |= empty_high;
    record.words[7] = slot64;
    record
}

/// A descriptor that passed every row, before its RFC 0005 slot is taken.
pub(super) enum Planned {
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
    // - the exclusive paths of `write_heap_now` and `copy_heap_now` hold
    //   `heaps_write()` and `texture_set` (when present), excluding both
    //   other heap writers and `Scrub::scrub`;
    // - the shared paths (`records_shared.rs`) hold `heaps_read()`, which
    //   excludes the exclusive ones, and the write locks of the record blocks
    //   over the range, which excludes each other. They hold `texture_set`
    //   as well wherever a slot of the range holds or gets a T#; the other
    //   slots are not indexed in `Scrub`, so `Scrub::scrub` leaves them alone.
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

/// Verify that a shader-visible heap's backing buffer is mapped and holds
/// `first..first + count`.
pub(super) fn check_heap_write_buffer(
    heap: &Heap<Buffer>,
    first: u32,
    count: u32,
) -> GpuResult<()> {
    let Some(buffer) = &heap.memory else {
        return Ok(());
    };
    if count == 0 {
        return Ok(());
    }
    if buffer.mapped().is_none() {
        return Err(GpuError::Unsupported("host-visible memory"));
    }
    let stride = u64::from(heap.stride());
    let offset = u64::from(first)
        .checked_mul(stride)
        .ok_or(GpuError::OutOfRange)?;
    let len = u64::from(count)
        .checked_mul(stride)
        .ok_or(GpuError::OutOfRange)?;
    let end = offset.checked_add(len);
    if end.is_none_or(|end| end > buffer.size) {
        return Err(GpuError::OutOfRange);
    }
    Ok(())
}

/// Write `records` directly into a mapped buffer slice `[base, base + size)`
/// at slot `first`, little-endian, without intermediate `Vec` allocations.
///
/// # Safety
///
/// `base` must point to `size` writable bytes with exclusive host access to
/// `[first * stride, (first + records.len()) * stride)` (or be ignored when
/// `records` is empty).
pub(super) unsafe fn write_records_to_ptr(
    base: *mut u8,
    size: u64,
    stride: u32,
    first: u32,
    records: &[Option<Record>],
) -> GpuResult<()> {
    if records.is_empty() {
        return Ok(());
    }
    debug_assert!(stride == VIEW_STRIDE || stride == SAMPLER_STRIDE);
    let stride_usize = stride as usize;
    let offset = u64::from(first)
        .checked_mul(u64::from(stride))
        .ok_or(GpuError::OutOfRange)?;
    let len = (records.len() as u64)
        .checked_mul(u64::from(stride))
        .ok_or(GpuError::OutOfRange)?;
    let end = offset.checked_add(len);
    if end.is_none_or(|end| end > size) {
        return Err(GpuError::OutOfRange);
    }
    let mut target = unsafe { base.add(offset as usize) };
    for record in records {
        match record {
            Some(record) => {
                #[cfg(target_endian = "little")]
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        record.words.as_ptr().cast::<u8>(),
                        target,
                        stride_usize,
                    );
                }
                #[cfg(not(target_endian = "little"))]
                {
                    let word_count = stride_usize / 4;
                    let mut p = target;
                    for &word in &record.words[..word_count] {
                        let le = word.to_le_bytes();
                        unsafe {
                            std::ptr::copy_nonoverlapping(le.as_ptr(), p, 4);
                            p = p.add(4);
                        }
                    }
                }
            }
            None => unsafe {
                std::ptr::write_bytes(target, 0, stride_usize);
            },
        }
        target = unsafe { target.add(stride_usize) };
    }
    Ok(())
}

/// Put `records`, which `heap` holds from slot `first`, directly into its
/// persistent mapping, if it has any. The caller excludes every other writer
/// of those slots ([`write_memory`]).
pub(super) fn write_records(
    heap: &Heap<Buffer>,
    first: u32,
    records: &[Option<Record>],
) -> GpuResult<()> {
    let Some(buffer) = &heap.memory else {
        return Ok(());
    };
    if records.is_empty() {
        return Ok(());
    }
    let base = buffer
        .mapped()
        .ok_or(GpuError::Unsupported("host-visible memory"))?;
    // SAFETY: same exclusivity contract as `write_memory`; `write_records_to_ptr`
    // validates `offset + len <= buffer.size` before writing.
    unsafe { write_records_to_ptr(base, buffer.size, heap.stride(), first, records) }
}

/// The mapping of a shader-visible heap, as the scrub writes it (RFC 0013
/// section 8.4); `None` for a staging heap.
pub(super) fn heap_memory(heap: &Heap<Buffer>) -> Option<HeapMemory> {
    let buffer = heap.memory.as_ref()?;
    let base = buffer.mapped()?;
    // SAFETY: the buffer is the heap's upload memory, persistently mapped and
    // at least `bytes_len` long (it was created with that size); the scrub
    // forgets the heap before the buffer is released (`destroy_heap_now`,
    // `VkHost::drop`) and writes under the texture set's lock.
    Some(unsafe { HeapMemory::new(base, heap.bytes_len().min(buffer.size), heap.stride()) })
}

/// Dispatch a non-buffer descriptor to `plan_texture` or `plan_sampler`.
/// Only texture descriptors require the texture table lock; sampler heaps
/// pass `textures = None` and must never fail with `InvalidHandle`.
#[cfg(test)]
pub(super) fn plan_non_buffer<T>(
    textures: Option<T>,
    descriptor: &Descriptor,
    plan_texture: impl FnOnce(T, TextureViewId, bool) -> GpuResult<Planned>,
    plan_sampler: impl FnOnce(SamplerDescEx) -> GpuResult<Planned>,
) -> GpuResult<Planned> {
    match descriptor {
        Descriptor::Texture(view) => {
            let textures = textures.ok_or(GpuError::InvalidHandle)?;
            plan_texture(textures, *view, false)
        }
        Descriptor::StorageTexture(view) => {
            let textures = textures.ok_or(GpuError::InvalidHandle)?;
            plan_texture(textures, *view, true)
        }
        Descriptor::Sampler(desc) => plan_sampler(SamplerDescEx::from_legacy(desc)),
        Descriptor::SamplerEx(desc) => plan_sampler(*desc),
        _ => Err(GpuError::InvalidArgument("descriptor kind mismatch")),
    }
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

    /// The high address half that every image record carries, where the device
    /// has an empty range (`empty_range.rs`), and 0 elsewhere.
    pub(super) fn empty_high(&self) -> u32 {
        self.empty_range.as_ref().map_or(0, |range| range.high())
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
        self.write_heap_runs_inner(heap, &[(first, descriptors)], true)
    }

    pub(super) fn write_heap_runs_now(
        &self,
        heap: DescriptorHeapId,
        runs: &[(u32, &[Descriptor])],
    ) -> GpuResult<()> {
        if runs.iter().all(|(_, descriptors)| descriptors.is_empty()) {
            return Ok(());
        }
        self.write_heap_runs_inner(heap, runs, false)
    }

    fn write_heap_runs_inner(
        &self,
        heap: DescriptorHeapId,
        runs: &[(u32, &[Descriptor])],
        check_empty: bool,
    ) -> GpuResult<()> {
        if let Some(done) = self.write_heap_runs_shared(heap, runs, check_empty) {
            return done;
        }
        // A sampler heap, or a view's first write.
        let device = &self.context.device;
        let samplers = self.heaps_read().get(heap)?.desc.kind.is_sampler();
        let (submission, last, completed) = self.heap_write_point(samplers);
        let mut heaps = self.heaps_write();
        let mut textures = (!samplers).then(|| self.textures_write());
        let entry = heaps.get(heap)?;
        // Single-pass validation and planning: each texture descriptor looks up
        // `textures.view(view)` and `textures.get(desc.texture)` at most once.
        // `MockHost` errors fail immediately in batch order; `VkHost`-specific
        // errors are deferred to `first_host_err` so every `MockHost` row still
        // takes precedence over later runs.
        let total: usize = runs
            .iter()
            .filter(|(_, descriptors)| check_empty || !descriptors.is_empty())
            .map(|(_, descriptors)| descriptors.len())
            .sum();
        let kind = entry.desc.kind;
        let mut plans = Vec::with_capacity(total);
        let mut run_spans = Vec::with_capacity(runs.len());
        let mut first_host_err: Option<GpuError> = None;
        for &(first, descriptors) in runs {
            if !check_empty && descriptors.is_empty() {
                continue;
            }
            check_run_bounds(entry, first, descriptors.len())?;
            if first_host_err.is_none() {
                if let Err(err) = check_heap_write_buffer(entry, first, descriptors.len() as u32) {
                    first_host_err = Some(err);
                }
            }
            let start = plans.len();
            for descriptor in descriptors {
                check_descriptor_kind(kind, descriptor)?;
                match descriptor {
                    Descriptor::Buffer(view) => {
                        check_buffer_view_mock(view, None, kind)?;
                        if first_host_err.is_none() {
                            match encode_checked_buffer_record(view, None) {
                                Ok(record) => plans.push(Planned::Ready(record)),
                                Err(err) => first_host_err = Some(err),
                            }
                        }
                    }
                    Descriptor::CountedBuffer {
                        view,
                        counter_address,
                    } => {
                        check_buffer_view_mock(view, Some(*counter_address), kind)?;
                        if first_host_err.is_none() {
                            match encode_checked_buffer_record(view, Some(*counter_address)) {
                                Ok(record) => plans.push(Planned::Ready(record)),
                                Err(err) => first_host_err = Some(err),
                            }
                        }
                    }
                    Descriptor::Texture(view) | Descriptor::StorageTexture(view) => {
                        let is_storage = matches!(descriptor, Descriptor::StorageTexture(_));
                        let table = textures.as_deref().ok_or(GpuError::InvalidHandle)?;
                        let (desc, payload) = table.view(*view)?;
                        let tex_desc = table.get(desc.texture)?.desc;
                        check_texture_view_mock(
                            kind,
                            is_storage,
                            tex_desc.usage,
                            desc.format,
                            desc.aspect,
                        )?;
                        if first_host_err.is_none() {
                            match self.plan_texture_fetched(
                                *view, &desc, payload, &tex_desc, kind, is_storage,
                            ) {
                                Ok(plan) => plans.push(plan),
                                Err(err) => first_host_err = Some(err),
                            }
                        }
                    }
                    Descriptor::Sampler(desc) => {
                        if first_host_err.is_none() {
                            match self.plan_sampler_checked(SamplerDescEx::from_legacy(desc)) {
                                Ok(plan) => plans.push(plan),
                                Err(err) => first_host_err = Some(err),
                            }
                        }
                    }
                    Descriptor::SamplerEx(desc) => {
                        if first_host_err.is_none() {
                            match self.plan_sampler_checked(*desc) {
                                Ok(plan) => plans.push(plan),
                                Err(err) => first_host_err = Some(err),
                            }
                        }
                    }
                    _ => return Err(GpuError::InvalidArgument("descriptor kind mismatch")),
                }
            }
            run_spans.push((first, start, plans.len()));
        }
        if let Some(err) = first_host_err {
            return Err(err);
        }
        // The slots: a view keeps its image slot (taken now if it has none),
        // and each S# takes one use of its description's sampler slot. A
        // refusal here gives back every use taken so far and leaves every
        // heap record untouched.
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
                    let textures = match textures.as_deref_mut() {
                        Some(textures) => textures,
                        None => return Err(GpuError::InvalidHandle),
                    };
                    let slots = self.acquire_view_slots(textures, set, view, storage, completed);
                    slots.map(|slots| {
                        texture_slot_record(
                            view,
                            slots,
                            dimension,
                            format_field,
                            (width, height, depth_or_layers),
                            storage,
                            self.empty_high(),
                        )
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
        let entry = heaps.get_mut(heap)?;
        let memory = heap_memory(entry);
        let mut replaced_samplers = Vec::new();
        let mut written = Ok(());
        if let Some(set) = set.as_deref_mut() {
            if !entry.desc.kind.is_sampler() {
                let mut batch = set.begin_heap_records(heap, memory);
                for (first, start, end) in run_spans {
                    let run_records = &records[start..end];
                    let run_named = &named[start..end];
                    written = written.and(write_records(entry, first, run_records));
                    // (RFC 0013 section 8.4) Each record now names the slot its T#
                    // holds, or none, so a release scrubs exactly what names it.
                    entry.store_with(first, run_records.iter().copied(), |slot, old| {
                        let old_tex = if let Some(old) = old {
                            if let Some(sampler) = old.sampler_slot() {
                                replaced_samplers.push(sampler);
                            }
                            matches!(old.names, Names::Texture(_))
                        } else {
                            false
                        };
                        let new_slot = run_named[(slot - first) as usize];
                        if old_tex || new_slot.is_some() {
                            batch.set(slot, new_slot);
                        }
                    });
                }
            } else {
                for (first, start, end) in run_spans {
                    let run_records = &records[start..end];
                    written = written.and(write_records(entry, first, run_records));
                    entry.store_with(first, run_records.iter().copied(), |_, old| {
                        if let Some(sampler) = old.and_then(|r| r.sampler_slot()) {
                            replaced_samplers.push(sampler);
                        }
                    });
                }
            }
            set.retire(
                device,
                replaced_samplers.into_iter().map(SetSlot::Record),
                last,
                completed,
            );
            if set.has_retired() {
                self.note_other_retired(completed.saturating_add(1));
            }
        } else {
            for (first, start, end) in run_spans {
                let run_records = &records[start..end];
                written = written.and(write_records(entry, first, run_records));
                entry.store_with(first, run_records.iter().copied(), |_, old| {
                    if let Some(sampler) = old.and_then(|r| r.sampler_slot()) {
                        replaced_samplers.push(sampler);
                    }
                });
            }
        }
        written
    }

    /// `VkHost`'s rows for a texture view whose `desc`, `payload`, and backing
    /// `texture` have already been looked up.
    pub(super) fn plan_texture_fetched(
        &self,
        view: TextureViewId,
        desc: &TextureViewDesc,
        payload: &VkView,
        texture: &TextureDesc,
        kind: DescriptorKind,
        is_storage: bool,
    ) -> GpuResult<Planned> {
        self.texture_set()?;
        let storage = is_storage || kind == DescriptorKind::UnorderedAccessView;
        if storage {
            let has_storage = payload.usage.contains(vk::ImageUsageFlags::STORAGE);
            let write_without_format = self.storage_write_without_format(texture, desc.format);
            check_storage_image_slot(desc, texture, has_storage, write_without_format)?;
        } else {
            let sampled = payload.usage.contains(vk::ImageUsageFlags::SAMPLED);
            let filterable = self.linear_filterable(texture, desc.format);
            check_image_slot(desc, texture, sampled, filterable)?;
        }
        let shape = ViewRecordShape::from_descs(desc, texture)?;
        Ok(Planned::Texture {
            view,
            dimension: shape.dimension,
            width: shape.width,
            height: shape.height,
            depth_or_layers: shape.depth_or_layers,
            storage,
            format_field: shape.format_field,
        })
    }

    /// `VkHost`'s rows for an S#, before it takes a sampler slot.
    pub(super) fn plan_sampler_checked(&self, desc: SamplerDescEx) -> GpuResult<Planned> {
        self.texture_set()?;
        // A legacy sampler is its `from_legacy` form: one check,
        // one key, one `VkSampler` (RFC 0012 section 15).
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
        Ok(Planned::Sampler(desc))
    }

    /// Ensure `view` holds its RFC 0005 image slot (or storage-image slot and
    /// optional 64-bit storage-image slot), returning `(slot, slot64)`. The
    /// caller holds `textures_write` and `texture_set`, in that order.
    pub(super) fn acquire_view_slots(
        &self,
        textures: &mut TextureTable<VkTexture, VkView>,
        set: &mut TextureSet,
        view: TextureViewId,
        storage: bool,
        completed: u64,
    ) -> GpuResult<(u32, u32)> {
        if storage {
            let slot = self.view_storage_slot(textures, set, view, completed)?;
            let slot64 = self.view_storage_slot_r64(textures, set, view, completed)?;
            Ok((slot, slot64))
        } else {
            self.view_slot(textures, set, view, completed)
                .map(|slot| (slot, 0))
        }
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
        let srv_words = textures.desc(desc.texture).ok().and_then(|tex_desc| {
            check_texture_view_mock(
                DescriptorKind::ShaderResourceView,
                false,
                tex_desc.usage,
                desc.format,
                desc.aspect,
            )
            .ok()?;
            let shape = ViewRecordShape::from_descs(&desc, &tex_desc).ok()?;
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
        let existing_r64 = payload.storage_slot_r64;
        let slot = set.write_storage_image(&self.context.device, payload.view, completed)?;
        self.cache_address_from_bound_slot(textures, set, desc, slot, true);
        let uav_words = textures.desc(desc.texture).ok().and_then(|tex_desc| {
            let wants_64 = self.needs_r64_storage_slot(&desc, &tex_desc);
            let slot64 = if wants_64 { existing_r64? } else { 0 };
            check_texture_view_mock(
                DescriptorKind::UnorderedAccessView,
                true,
                tex_desc.usage,
                desc.format,
                desc.aspect,
            )
            .ok()?;
            let shape = ViewRecordShape::from_descs(&desc, &tex_desc).ok()?;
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

    pub(super) fn needs_r64_storage_slot(
        &self,
        desc: &TextureViewDesc,
        texture_desc: &TextureDesc,
    ) -> bool {
        desc.format == Format::R32G32Uint
            && self.r64_storage_atomic_supported()
            && texture_desc.usage.unordered_access
            && !matches!(
                desc.dimension,
                TextureViewDimension::Cube | TextureViewDimension::CubeArray
            )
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
        let base_storage_slot = payload.storage_slot;
        let texture = textures.get(desc.texture)?;
        if !texture.desc.usage.unordered_access {
            return Ok(0);
        }
        let tex_desc = texture.desc;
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
        let uav_words = base_storage_slot.and_then(|base_slot| {
            check_texture_view_mock(
                DescriptorKind::UnorderedAccessView,
                true,
                tex_desc.usage,
                desc.format,
                desc.aspect,
            )
            .ok()?;
            let shape = ViewRecordShape::from_descs(&desc, &tex_desc).ok()?;
            Some(shape.words(view, (base_slot, slot), true, self.empty_high()))
        });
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
        if let Some(words) = uav_words {
            p.uav_words = Some(words);
        }
        self.allocator.ledger().record_image_views_created(1);
        Ok(slot)
    }

    pub(super) fn copy_heap_now(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        if let Some(done) = self.copy_heap_shared(copies) {
            return done;
        }
        // Into a sampler heap.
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
        let mut replaced_samplers = Vec::new();
        let mut written = Ok(());
        for copy in copies {
            let (src, dst) = (copy.src, copy.dst);
            let mut records = heaps.get(src.heap)?.records(src.first, src.count);
            // (RFC 0013 section 8.4) A T# the scrub no longer knows names a
            // slot that was released, and may name another view now: it is
            // copied as an unwritten record. The rest keep the slot they name.
            let mut named = Vec::with_capacity(records.len());
            if let Some(set) = set.as_deref() {
                let src_view = set.heap_records(src.heap);
                for (at, record) in records.iter_mut().enumerate() {
                    let slot = src_view.slot_of(src.first + at as u32);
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
            } else {
                for record in records.iter_mut() {
                    if matches!(
                        record,
                        Some(Record {
                            names: Names::Texture(_),
                            ..
                        })
                    ) {
                        *record = None;
                    }
                }
            }
            // A copied S# keeps its source's slot, with one more use; the
            // source record still holds one, so the slot is live.
            for slot in records.iter().flatten().filter_map(Record::sampler_slot) {
                if let Some(set) = set.as_deref_mut() {
                    set.share_sampler(slot);
                }
            }
            let entry = heaps.get_mut(dst.heap)?;
            written = written.and(write_records(entry, dst.first, &records));
            entry.store_with(dst.first, records, |_, old| {
                if let Some(slot) = old.and_then(|r| r.sampler_slot()) {
                    replaced_samplers.push(slot);
                }
            });
            if let Some(set) = set.as_deref_mut() {
                if !entry.desc.kind.is_sampler() {
                    let memory = heap_memory(entry);
                    let mut batch = set.begin_heap_records(dst.heap, memory);
                    for (at, slot) in named.into_iter().enumerate() {
                        batch.set(dst.first + at as u32, slot);
                    }
                }
            }
        }
        self.bump_range_epoch();
        if let Some(set) = set.as_deref_mut() {
            set.retire(
                device,
                replaced_samplers.into_iter().map(SetSlot::Record),
                last,
                completed,
            );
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
        if !entry.list.kind.allows_clears() {
            return Err(WRONG_KIND);
        }
        let side = entry.list.active_root_side();
        let was_pushed = entry.list.pushed_root == Some(side);
        const INLINE_RANGES: usize = 8;
        let mut inline_used =
            [Used::Range(DescriptorRange::new(DescriptorHeapId::new(0, 0), 0, 0)); INLINE_RANGES];
        let mut inline_len = 0usize;
        let mut overflow_used = Vec::new();
        let written = {
            let heaps = self.heaps_read();
            let mut textures_guard: Option<
                std::sync::RwLockReadGuard<'_, TextureTable<VkTexture, VkView>>,
            > = None;
            entry.list.root_for_mut(side).table(
                table,
                |heap| Ok(heaps.get(heap)?.desc.kind),
                |range| {
                    let heap = heaps.get(range.heap)?;
                    let mut need_textures = false;
                    let res = heap.resolve_with_checked(range, |query| match query {
                        None => {
                            if let Some(textures) = textures_guard.as_deref() {
                                return Ok(Some(textures.destroy_epoch()));
                            }
                            if let Ok(textures) = self.textures.try_read() {
                                let epoch = textures.destroy_epoch();
                                textures_guard = Some(textures);
                                return Ok(Some(epoch));
                            }
                            need_textures = true;
                            Ok(None)
                        }
                        Some(view) => {
                            // A T# written before its view was destroyed names a
                            // slot the view let go: refused, as `MockHost` refuses it.
                            if let Some(textures) = textures_guard.as_deref() {
                                textures.view_texture(view)?;
                                return Ok(None);
                            }
                            // Try non-blocking first while inside `RecordBlock`'s
                            // read lock to avoid writer-starvation deadlock with
                            // writers holding `textures_read()` before blocks.
                            if let Ok(textures) = self.textures.try_read() {
                                textures.view_texture(view)?;
                                textures_guard = Some(textures);
                                return Ok(None);
                            }
                            need_textures = true;
                            Ok(None)
                        }
                    });
                    let address = match res {
                        Ok(address) if !need_textures => address,
                        Err(err) if !need_textures => return Err(err),
                        _ => {
                            let textures =
                                textures_guard.get_or_insert_with(|| self.textures_read());
                            let epoch = textures.destroy_epoch();
                            heap.resolve_with_checked(range, |query| match query {
                                None => Ok(Some(epoch)),
                                Some(view) => {
                                    textures.view_texture(view)?;
                                    Ok(None)
                                }
                            })?
                        }
                    };
                    // The range, not the views it holds now: the shader reads
                    // the records when the list runs, so every later recording
                    // call, the end and the submission check them again.
                    if inline_len < INLINE_RANGES {
                        inline_used[inline_len] = Used::Range(*range);
                        inline_len += 1;
                    } else {
                        if overflow_used.is_empty() {
                            overflow_used.extend_from_slice(&inline_used);
                        }
                        overflow_used.push(Used::Range(*range));
                    }
                    Ok(address)
                },
            )?
        };
        // `table` succeeds only with a pipeline bound, and a bound pipeline
        // is live while the list is recording.
        let root = entry.list.root_for(side);
        let bound = root
            .bound
            .as_ref()
            .ok_or(GpuError::InvalidArgument("root binding without a pipeline"))?;
        let roots = self.roots_read();
        let layout = roots.pipeline(bound.pipeline)?.payload.layout;
        if was_pushed {
            let start = written.start;
            push(
                device,
                vk_list.cmd,
                layout,
                self.context.features.pipeline_stages(),
                start,
                &root.shadow[written],
            );
        } else {
            push(
                device,
                vk_list.cmd,
                layout,
                self.context.features.pipeline_stages(),
                0,
                &root.shadow,
            );
            entry.list.pushed_root = Some(side);
        }
        drop(roots);
        let used = if overflow_used.is_empty() {
            &inline_used[..inline_len]
        } else {
            &overflow_used[..]
        };
        entry.list.uses(used);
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
        if !entry.list.kind.allows_clears() {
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
        let gfx_written = entry.list.graphics_root.set_heaps(pair);
        let cmp_written = entry.list.compute_root.set_heaps(pair);
        let to_push = match entry.list.pushed_root {
            Some(super::roots::ActiveRoot::Graphics) => {
                gfx_written.map(|w| (super::roots::ActiveRoot::Graphics, w))
            }
            Some(super::roots::ActiveRoot::Compute) => {
                cmp_written.map(|w| (super::roots::ActiveRoot::Compute, w))
            }
            None => None,
        };
        if let Some((side, written)) = to_push {
            // A span is written only through a bound pipeline, which is live
            // while the list is recording.
            let root = entry.list.root_for(side);
            let bound = root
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
                &root.shadow[written],
            );
            drop(roots);
            entry.list.note_recorded_bytes(CMD_PUSH_BYTES);
        }
        let used: Vec<Used> = heaps.iter().map(|&id| Used::Heap(id)).collect();
        entry.list.uses(&used);
        Ok(())
    }
}
