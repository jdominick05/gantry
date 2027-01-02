//! Heap writes and copies that exclude nothing but the record blocks they
//! touch: they hold the heaps lock shared, so binds go on beside them, and so
//! do writes and copies of other blocks.
//!
//! This covers a resource heap whose new T#s name views that have their image
//! slots already, and (without taking `heaps_write` or discarding the batch)
//! acquires missing image/storage slots for a resource heap's views before
//! completing the store on the shared path. A sampler heap, whose records
//! take and let go sampler slots, goes the exclusive way (`records.rs`).
//!
//! Lock order: `heaps` shared, the texture table shared, record blocks
//! ([`super::heap_blocks`]), the texture set.

use std::cell::RefCell;
use std::collections::HashMap;

use gantry_host_api::descriptor::{Descriptor, DescriptorCopy, DescriptorKind, DescriptorRange};
use gantry_host_api::resource::{TextureDesc, TextureViewDesc, TextureViewDimension};
use gantry_host_api::{DescriptorHeapId, GpuError, GpuResult, TextureViewId};

use super::heap_blocks::Blocks;
use super::heaps::{
    check_buffer_view_mock, check_copies, check_descriptor_kind, check_run_bounds,
    check_texture_view_mock, encode_checked_buffer_record, Heap, Heaps, Names, Record,
};
use super::pipelines::TextureSet;
use super::records::{
    check_heap_write_buffer, heap_memory, texture_slot_record, write_records, Planned,
};
use super::roots::SetSlot;
use super::{write_set, TextureTable, VkHost, VkTexture, VkView};
use crate::resources::Buffer;

/// Upper bounds on capacities retained in thread-local scratch buffers so a
/// single bursty batch does not pin unbounded memory per thread.
pub(super) const SCRATCH_MAX_RECORDS: usize = 65_536;
pub(super) const SCRATCH_MAX_SPANS: usize = 4_096;

fn trim_vec<T>(vec: &mut Vec<T>, cap: usize) {
    vec.clear();
    if vec.capacity() > cap {
        vec.shrink_to(cap);
    }
}

/// The flat records, named image slots, `(first, start, end)` run spans, and
/// whether any non-buffer record was produced when preparing a batch of writes.
#[derive(Default)]
pub(super) struct PreparedBatch {
    pub(super) records: Vec<Option<Record>>,
    pub(super) named: Vec<Option<SetSlot>>,
    pub(super) spans: Vec<(u32, usize, usize)>,
    pub(super) has_non_buffer: bool,
}

impl PreparedBatch {
    pub(super) fn clear(&mut self) {
        self.records.clear();
        self.named.clear();
        self.spans.clear();
        self.has_non_buffer = false;
    }

    fn trim(&mut self, max_records: usize, max_spans: usize) {
        trim_vec(&mut self.records, max_records);
        trim_vec(&mut self.named, max_records);
        trim_vec(&mut self.spans, max_spans);
        self.has_non_buffer = false;
    }
}

/// A placeholder record whose texture view passed validation but lacked its
/// RFC 0005 image/storage/r64 slot during pass 1.
#[derive(Clone, Copy, Debug)]
pub(super) struct MissingEntry {
    pub(super) record_idx: usize,
    pub(super) unique_idx: usize,
    pub(super) view: TextureViewId,
    pub(super) dimension: TextureViewDimension,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth_or_layers: u32,
    pub(super) storage: bool,
    pub(super) format_field: u32,
}

/// Deduplicated missing `(view, storage)` slots discovered during pass 1.
/// Uses linear search for small batches (zero extra allocation) and upgrades
/// to a `HashMap` once more than 16 distinct missing keys are seen.
#[derive(Default)]
pub(super) struct MissingSlots {
    pub(super) unique: Vec<(TextureViewId, bool)>,
    index: Option<HashMap<(TextureViewId, bool), usize>>,
    pub(super) entries: Vec<MissingEntry>,
}

impl MissingSlots {
    pub(super) fn is_empty(&self) -> bool {
        self.unique.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.unique.clear();
        self.index = None;
        self.entries.clear();
    }

    fn trim(&mut self, max_entries: usize) {
        trim_vec(&mut self.unique, max_entries);
        self.index = None;
        trim_vec(&mut self.entries, max_entries);
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        record_idx: usize,
        view: TextureViewId,
        dimension: TextureViewDimension,
        width: u32,
        height: u32,
        depth_or_layers: u32,
        storage: bool,
        format_field: u32,
    ) {
        let key = (view, storage);
        let unique_idx = if let Some(map) = self.index.as_mut() {
            *map.entry(key).or_insert_with(|| {
                let idx = self.unique.len();
                self.unique.push(key);
                idx
            })
        } else if let Some(idx) = self.unique.iter().position(|&k| k == key) {
            idx
        } else {
            let idx = self.unique.len();
            self.unique.push(key);
            if self.unique.len() > 16 {
                let mut map = HashMap::with_capacity(self.unique.len() * 2);
                for (i, &k) in self.unique.iter().enumerate() {
                    map.insert(k, i);
                }
                self.index = Some(map);
            }
            idx
        };
        self.entries.push(MissingEntry {
            record_idx,
            unique_idx,
            view,
            dimension,
            width,
            height,
            depth_or_layers,
            storage,
            format_field,
        });
    }
}

/// Reusable scratch buffers for [`VkHost::write_heap_runs_shared`].
#[derive(Default)]
pub(super) struct SharedWriteScratch {
    pub(super) prepared: PreparedBatch,
    pub(super) missing: MissingSlots,
    pub(super) ranges: Vec<DescriptorRange>,
}

impl SharedWriteScratch {
    fn clear_and_trim(&mut self) {
        self.prepared.trim(SCRATCH_MAX_RECORDS, SCRATCH_MAX_SPANS);
        self.missing.trim(SCRATCH_MAX_RECORDS);
        trim_vec(&mut self.ranges, SCRATCH_MAX_SPANS);
    }
}

thread_local! {
    static SHARED_WRITE_SCRATCH: RefCell<Option<SharedWriteScratch>> = const { RefCell::new(None) };
}

/// Panic- and re-entrancy-safe guard that borrows a thread's
/// [`SharedWriteScratch`] without holding a `RefCell` borrow across calls.
pub(super) struct ScratchGuard {
    scratch: Option<SharedWriteScratch>,
}

impl ScratchGuard {
    pub(super) fn take() -> Self {
        let scratch = SHARED_WRITE_SCRATCH
            .try_with(|cell| cell.borrow_mut().take())
            .ok()
            .flatten()
            .unwrap_or_default();
        Self {
            scratch: Some(scratch),
        }
    }

    pub(super) fn get_mut(&mut self) -> &mut SharedWriteScratch {
        self.scratch.as_mut().expect("scratch present until drop")
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let Some(mut scratch) = self.scratch.take() else {
            return;
        };
        scratch.clear_and_trim();
        let _ = SHARED_WRITE_SCRATCH.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                if slot.is_none() {
                    *slot = Some(scratch);
                }
            }
        });
    }
}

/// Status returned by [`prepare_runs_fused_into`] when filling caller-owned
/// scratch buffers.
pub(super) enum PrepareStatus {
    /// Every descriptor passed validation and already holds its slot.
    Ready,
    /// Every descriptor passed validation, and only `missing.unique` texture
    /// view slots need to be acquired under `textures_write` + `texture_set`
    /// without taking `heaps_write`.
    NeedsSlots { tex_epoch: u64 },
    /// A sampler descriptor is present and requires the exclusive path.
    Exclusive,
}

/// Outcome of the single-pass fused validation and preparation on the shared path.
#[cfg(test)]
pub(super) enum PrepareOutcome {
    /// Every descriptor passed validation and already holds its slot.
    Ready(PreparedBatch),
    /// Every descriptor passed validation, and only `missing.unique` texture
    /// view slots need to be acquired under `textures_write` + `texture_set`
    /// without taking `heaps_write`.
    NeedsSlots {
        prepared: PreparedBatch,
        missing: MissingSlots,
        tex_epoch: u64,
    },
    /// A sampler descriptor is present and requires the exclusive path.
    Exclusive,
}

/// Maximum slots per single descriptor copy handled entirely on the stack.
pub(super) const SMALL_COPY_SLOTS: usize = 8;

/// Whether writing `record` into a shader-visible destination heap can
/// invalidate an existing `Used::Range`.
///
/// - `None` (unwritten or scrubbed-dead) can always invalidate a range.
/// - `Names::Texture(view)` can invalidate a range if `view` is dead, or if
///   `textures` could not be read without blocking (conservative fallback).
/// - `Names::Buffer` / `Names::Sampler` can never invalidate a range.
#[inline]
pub(super) fn record_may_invalidate<I, V>(
    record: Option<Record>,
    textures: Option<&TextureTable<I, V>>,
) -> bool {
    match record {
        None => true,
        Some(Record {
            names: Names::Texture(view),
            ..
        }) => match textures {
            Some(table) => table.view_texture(view).is_err(),
            None => true,
        },
        Some(_) => false,
    }
}

/// Apply one checked copy using caller-provided scratch slices (`records` and
/// `named`, both of length `copy.src.count`), returning `true` if the copy may
/// invalidate an existing `Used::Range`.
#[allow(clippy::too_many_arguments)]
fn apply_one_copy(
    copy: &DescriptorCopy,
    heaps: &Heaps<Buffer>,
    blocks: &mut Blocks<'_>,
    set: Option<&mut TextureSet>,
    textures: Option<&TextureTable<VkTexture, VkView>>,
    records: &mut [Option<Record>],
    named: &mut [Option<SetSlot>],
    may_invalidate: &mut bool,
) -> GpuResult<()> {
    let (src, dst) = (copy.src, copy.dst);
    if src.count == 0 {
        return Ok(());
    }
    blocks.copy_into(&src, records);
    // (RFC 0013 section 8.4) A T# the scrub no longer knows names a slot that
    // was released: it is copied as an unwritten record.
    if let Some(set) = set.as_deref() {
        let src_view = set.heap_records(src.heap);
        for (i, record) in records.iter_mut().enumerate() {
            let slot = src_view.slot_of(src.first + i as u32);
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
            named[i] = slot;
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
    let entry = heaps.get(dst.heap)?;
    if entry.desc.shader_visible && !*may_invalidate {
        *may_invalidate = records
            .iter()
            .copied()
            .any(|record| record_may_invalidate(record, textures));
    }
    blocks.store(dst.heap, dst.first, records);
    let written = write_records(entry, dst.first, records);
    if let Some(set) = set {
        let memory = heap_memory(entry);
        let mut batch = set.begin_heap_records(dst.heap, memory);
        for (i, &image) in named.iter().enumerate() {
            batch.set(dst.first + i as u32, image);
        }
    }
    written
}

#[cfg(test)]
pub(super) fn names_texture_set(records: &[Option<Record>]) -> bool {
    records
        .iter()
        .flatten()
        .any(|record| record.names != Names::Buffer)
}

/// Single-pass validation, planning, and existing-slot lookup into reusable
/// `prepared` and `missing` scratch buffers.
///
/// Each texture descriptor performs **at most one** `textures.view(view)` and
/// `textures.get(desc.texture)` lookup, with a one-entry MRU cache skipping
/// repeated lookups for consecutive identical already-slotted
/// `(TextureViewId, is_storage)` descriptors while `first_host_err.is_none()`.
/// `MockHost` errors (`OutOfRange`, `InvalidHandle`, `InvalidArgument`) return
/// immediately in exact batch order, while host-specific errors are deferred to
/// `first_host_err` so every `MockHost` row still takes precedence across all
/// runs.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_runs_fused_into<B, I, V>(
    entry: &Heap<B>,
    textures: Option<&TextureTable<I, V>>,
    runs: &[(u32, &[Descriptor])],
    check_empty: bool,
    empty_high: u32,
    prepared: &mut PreparedBatch,
    missing: &mut MissingSlots,
    check_backing: impl Fn(&Heap<B>, u32, u32) -> GpuResult<()>,
    mut cached_record: impl FnMut(TextureViewId, &V, bool) -> Option<(Record, SetSlot)>,
    mut plan_texture: impl FnMut(
        TextureViewId,
        &TextureViewDesc,
        &V,
        &TextureDesc,
        DescriptorKind,
        bool,
    ) -> GpuResult<Planned>,
    mut taken_slots: impl FnMut(&TextureViewDesc, &V, &TextureDesc, bool) -> Option<(u32, u32)>,
) -> GpuResult<PrepareStatus> {
    prepared.clear();
    missing.clear();
    let total: usize = runs
        .iter()
        .filter(|(_, descriptors)| check_empty || !descriptors.is_empty())
        .map(|(_, descriptors)| descriptors.len())
        .sum();
    let kind = entry.desc.kind;
    prepared.records.reserve(total);
    prepared.named.reserve(total);
    prepared.spans.reserve(runs.len());
    let mut first_host_err: Option<GpuError> = None;
    let mut saw_sampler = false;
    // One-entry MRU cache for already-valid, already-slotted texture views.
    // Never caches missing views, non-texture plans, or errors.
    let mut last_view: Option<(TextureViewId, bool, Record, SetSlot)> = None;

    for &(first, descriptors) in runs {
        if !check_empty && descriptors.is_empty() {
            continue;
        }
        check_run_bounds(entry, first, descriptors.len())?;
        if first_host_err.is_none() {
            if let Err(err) = check_backing(entry, first, descriptors.len() as u32) {
                first_host_err = Some(err);
            }
        }
        let start = prepared.records.len();
        for descriptor in descriptors {
            check_descriptor_kind(kind, descriptor)?;
            match descriptor {
                Descriptor::Buffer(view) => {
                    check_buffer_view_mock(view, None, kind)?;
                    if first_host_err.is_none() {
                        match encode_checked_buffer_record(view, None) {
                            Ok(record) => {
                                prepared.records.push(Some(record));
                                prepared.named.push(None);
                            }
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
                            Ok(record) => {
                                prepared.records.push(Some(record));
                                prepared.named.push(None);
                            }
                            Err(err) => first_host_err = Some(err),
                        }
                    }
                }
                Descriptor::Texture(view) | Descriptor::StorageTexture(view) => {
                    let is_storage = matches!(descriptor, Descriptor::StorageTexture(_));
                    let storage = is_storage || kind == DescriptorKind::UnorderedAccessView;
                    if first_host_err.is_none() {
                        if let Some((cached_view, cached_storage, record, set_slot)) = last_view {
                            if cached_view == *view && cached_storage == is_storage {
                                prepared.records.push(Some(record));
                                prepared.named.push(Some(set_slot));
                                prepared.has_non_buffer = true;
                                continue;
                            }
                        }
                    }
                    let table = textures.ok_or(GpuError::InvalidHandle)?;
                    // Single TextureTable lookup per texture descriptor.
                    // Already-slotted, pre-validated views hit `cached_record`
                    // directly without touching `table.get(desc.texture)`,
                    // format features, or descriptor word encoding.
                    let (desc, payload) = table.view_ref(*view)?;
                    if let Some((record, set_slot)) = cached_record(*view, payload, storage) {
                        if first_host_err.is_none() {
                            prepared.records.push(Some(record));
                            prepared.named.push(Some(set_slot));
                            prepared.has_non_buffer = true;
                            last_view = Some((*view, is_storage, record, set_slot));
                        }
                        continue;
                    }
                    let tex_desc = table.get(desc.texture)?.desc;
                    check_texture_view_mock(
                        kind,
                        is_storage,
                        tex_desc.usage,
                        desc.format,
                        desc.aspect,
                    )?;
                    if first_host_err.is_none() {
                        match plan_texture(*view, desc, payload, &tex_desc, kind, is_storage) {
                            Ok(Planned::Ready(record)) => {
                                if record.names != Names::Buffer {
                                    prepared.has_non_buffer = true;
                                }
                                prepared.records.push(Some(record));
                                prepared.named.push(None);
                            }
                            Ok(Planned::Texture {
                                view: planned_view,
                                dimension,
                                width,
                                height,
                                depth_or_layers,
                                storage,
                                format_field,
                            }) => {
                                if let Some((slot, slot64)) =
                                    taken_slots(desc, payload, &tex_desc, storage)
                                {
                                    let record = texture_slot_record(
                                        planned_view,
                                        (slot, slot64),
                                        dimension,
                                        format_field,
                                        (width, height, depth_or_layers),
                                        storage,
                                        empty_high,
                                    );
                                    let set_slot = if storage {
                                        SetSlot::StorageImage(slot)
                                    } else {
                                        SetSlot::Image(slot)
                                    };
                                    prepared.records.push(Some(record));
                                    prepared.named.push(Some(set_slot));
                                    prepared.has_non_buffer = true;
                                    last_view = Some((*view, is_storage, record, set_slot));
                                } else {
                                    let record_idx = prepared.records.len();
                                    prepared.records.push(None);
                                    prepared.named.push(None);
                                    missing.push(
                                        record_idx,
                                        planned_view,
                                        dimension,
                                        width,
                                        height,
                                        depth_or_layers,
                                        storage,
                                        format_field,
                                    );
                                }
                            }
                            Ok(Planned::Sampler(_)) => {
                                saw_sampler = true;
                            }
                            Err(err) => first_host_err = Some(err),
                        }
                    }
                }
                Descriptor::Sampler(_) | Descriptor::SamplerEx(_) => {
                    saw_sampler = true;
                }
                _ => return Err(GpuError::InvalidArgument("descriptor kind mismatch")),
            }
        }
        prepared.spans.push((first, start, prepared.records.len()));
    }

    if let Some(err) = first_host_err {
        return Err(err);
    }
    if saw_sampler {
        return Ok(PrepareStatus::Exclusive);
    }
    if missing.is_empty() {
        return Ok(PrepareStatus::Ready);
    }
    let tex_epoch = textures.map_or(0, TextureTable::destroy_epoch);
    Ok(PrepareStatus::NeedsSlots { tex_epoch })
}

/// Convenience wrapper around [`prepare_runs_fused_into`] that allocates and
/// returns an owned [`PrepareOutcome`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_runs_fused<B, I, V>(
    entry: &Heap<B>,
    textures: Option<&TextureTable<I, V>>,
    runs: &[(u32, &[Descriptor])],
    check_empty: bool,
    empty_high: u32,
    check_backing: impl Fn(&Heap<B>, u32, u32) -> GpuResult<()>,
    plan_texture: impl FnMut(
        TextureViewId,
        &TextureViewDesc,
        &V,
        &TextureDesc,
        DescriptorKind,
        bool,
    ) -> GpuResult<Planned>,
    taken_slots: impl FnMut(&TextureViewDesc, &V, &TextureDesc, bool) -> Option<(u32, u32)>,
) -> GpuResult<PrepareOutcome> {
    let mut prepared = PreparedBatch::default();
    let mut missing = MissingSlots::default();
    match prepare_runs_fused_into(
        entry,
        textures,
        runs,
        check_empty,
        empty_high,
        &mut prepared,
        &mut missing,
        check_backing,
        |_, _, _| None,
        plan_texture,
        taken_slots,
    )? {
        PrepareStatus::Ready => Ok(PrepareOutcome::Ready(prepared)),
        PrepareStatus::NeedsSlots { tex_epoch } => Ok(PrepareOutcome::NeedsSlots {
            prepared,
            missing,
            tex_epoch,
        }),
        PrepareStatus::Exclusive => Ok(PrepareOutcome::Exclusive),
    }
}

/// Fill only the previously-missing records using `minted`, verifying liveness
/// of all batch views in O(1) when `textures.destroy_epoch()` is unchanged
/// across the unlocked minting window (and re-verifying every view otherwise).
pub(super) fn fill_missing_records<I, V>(
    prepared: &mut PreparedBatch,
    missing: &MissingSlots,
    minted: &[(u32, u32)],
    saved_tex_epoch: u64,
    textures: &TextureTable<I, V>,
    empty_high: u32,
) -> GpuResult<()> {
    if textures.destroy_epoch() != saved_tex_epoch {
        for record in prepared.records.iter().flatten() {
            if let Names::Texture(view) = record.names {
                textures.view(view)?;
            }
        }
        for &(view, _) in &missing.unique {
            textures.view(view)?;
        }
    }
    if !missing.entries.is_empty() {
        prepared.has_non_buffer = true;
    }
    for entry in &missing.entries {
        let slots = minted[entry.unique_idx];
        prepared.records[entry.record_idx] = Some(texture_slot_record(
            entry.view,
            slots,
            entry.dimension,
            entry.format_field,
            (entry.width, entry.height, entry.depth_or_layers),
            entry.storage,
            empty_high,
        ));
        prepared.named[entry.record_idx] = Some(if entry.storage {
            SetSlot::StorageImage(slots.0)
        } else {
            SetSlot::Image(slots.0)
        });
    }
    Ok(())
}

impl VkHost {
    /// `None` where the write has to exclude everything instead.
    pub(super) fn write_heap_runs_shared(
        &self,
        heap: DescriptorHeapId,
        runs: &[(u32, &[Descriptor])],
        check_empty: bool,
    ) -> Option<GpuResult<()>> {
        let heaps = self.heaps_read();
        let entry = match heaps.get(heap) {
            Ok(entry) => entry,
            Err(error) => return Some(Err(error)),
        };
        if entry.desc.kind.is_sampler() {
            return None;
        }
        // Held to the end, so no view named here is destroyed meanwhile.
        // Taken directly in ascending lock order (`heaps` -> `textures`)
        // instead of scanning all descriptors upfront for `has_texture`.
        let textures = self.textures_read();
        let mut guard = ScratchGuard::take();
        let scratch = guard.get_mut();
        let status = match self.prepare_runs_into(
            entry,
            Some(&textures),
            runs,
            check_empty,
            &mut scratch.prepared,
            &mut scratch.missing,
        ) {
            Ok(status) => status,
            Err(error) => return Some(Err(error)),
        };
        let saved_tex_epoch = match status {
            PrepareStatus::Ready => {
                return Some(self.store_shared_runs(
                    &heaps,
                    heap,
                    &scratch.prepared,
                    &mut scratch.ranges,
                ));
            }
            PrepareStatus::NeedsSlots { tex_epoch } => tex_epoch,
            PrepareStatus::Exclusive => return None,
        };
        // Drop read locks in strict order before acquiring textures_write + texture_set.
        drop(textures);
        drop(heaps);

        // Mint ONLY the missing view slots without discarding the prepared
        // batch or acquiring `heaps_write`.
        let minted = match self.mint_missing_slots(&scratch.missing.unique) {
            Ok(minted) => minted,
            Err(error) => return Some(Err(error)),
        };

        // Re-acquire `heaps_read` -> `textures_read` in ascending lock order.
        let heaps = self.heaps_read();
        if let Err(error) = heaps.get(heap) {
            return Some(Err(error));
        }
        let textures = self.textures_read();
        if let Err(error) = fill_missing_records(
            &mut scratch.prepared,
            &scratch.missing,
            &minted,
            saved_tex_epoch,
            &textures,
            self.empty_high(),
        ) {
            return Some(Err(error));
        }
        Some(self.store_shared_runs(&heaps, heap, &scratch.prepared, &mut scratch.ranges))
    }

    fn prepare_runs_into(
        &self,
        entry: &Heap<Buffer>,
        textures: Option<&TextureTable<VkTexture, VkView>>,
        runs: &[(u32, &[Descriptor])],
        check_empty: bool,
        prepared: &mut PreparedBatch,
        missing: &mut MissingSlots,
    ) -> GpuResult<PrepareStatus> {
        prepare_runs_fused_into(
            entry,
            textures,
            runs,
            check_empty,
            self.empty_high(),
            prepared,
            missing,
            check_heap_write_buffer,
            |view, payload, storage| payload.cached_record(view, storage),
            |view, desc, payload, tex_desc, kind, is_storage| {
                self.plan_texture_fetched(view, desc, payload, tex_desc, kind, is_storage)
            },
            |desc, payload, tex_desc, storage| {
                self.taken_slots_fetched(desc, payload, tex_desc, storage)
            },
        )
    }

    /// Acquire only the missing texture-view slots under `textures_write` +
    /// `texture_set` (Levels 8 -> 9), without taking `heaps_write`.
    fn mint_missing_slots(&self, missing: &[(TextureViewId, bool)]) -> GpuResult<Vec<(u32, u32)>> {
        let Some(set_mutex) = self.texture_set.as_ref() else {
            return Err(GpuError::Unsupported("texture binding features"));
        };
        let completed = self.poll_timeline_completed();
        let mut textures = self.textures_write();
        let mut set = write_set(set_mutex);
        let mut minted = Vec::with_capacity(missing.len());
        for &(view, storage) in missing {
            match self.acquire_view_slots(&mut textures, &mut set, view, storage, completed) {
                Ok(slots) => minted.push(slots),
                Err(error) => {
                    if error == GpuError::DeviceLost {
                        drop(set);
                        drop(textures);
                        self.report_device_lost("write_descriptors");
                    }
                    return Err(error);
                }
            }
        }
        Ok(minted)
    }

    /// The already-assigned image slot of `view` and its 64-bit slot (0 where
    /// none is needed), using the view and texture metadata already looked up.
    fn taken_slots_fetched(
        &self,
        desc: &TextureViewDesc,
        payload: &VkView,
        texture_desc: &TextureDesc,
        storage: bool,
    ) -> Option<(u32, u32)> {
        if !storage {
            return payload.slot.map(|slot| (slot, 0));
        }
        let slot = payload.storage_slot?;
        let wants_64 = self.needs_r64_storage_slot(desc, texture_desc);
        if !wants_64 {
            return Some((slot, 0));
        }
        payload.storage_slot_r64.map(|slot64| (slot, slot64))
    }

    fn store_shared_runs(
        &self,
        heaps: &Heaps<Buffer>,
        heap: DescriptorHeapId,
        prepared: &PreparedBatch,
        ranges: &mut Vec<DescriptorRange>,
    ) -> GpuResult<()> {
        let entry = heaps.get(heap)?;
        ranges.clear();
        ranges.reserve(prepared.spans.len());
        ranges.extend(
            prepared
                .spans
                .iter()
                .filter(|&(_, start, end)| start < end)
                .map(|&(first, start, end)| {
                    DescriptorRange::new(heap, first, (end - start) as u32)
                }),
        );
        if ranges.is_empty() {
            return Ok(());
        }
        let mut blocks = heaps.blocks(&[], ranges)?;
        // (RFC 0013 section 8.4) The scrub writes, under the set's lock, the
        // slots that name a dead view: a slot that holds a T# or gets one is
        // written under that lock too.
        let indexed =
            prepared.has_non_buffer || ranges.iter().any(|range| blocks.has_non_buffer(range));
        let mut set = self.texture_set.as_ref().filter(|_| indexed).map(write_set);
        let memory = set.is_some().then(|| heap_memory(entry)).flatten();
        let mut batch = set
            .as_deref_mut()
            .map(|set| set.begin_heap_records(heap, memory));
        let mut written = Ok(());
        for &(first, start, end) in &prepared.spans {
            if start == end {
                continue;
            }
            let run_records = &prepared.records[start..end];
            let run_named = &prepared.named[start..end];
            written = written.and(write_records(entry, first, run_records));
            if let Some(batch) = batch.as_mut() {
                blocks.store_with(heap, first, run_records, |slot, old| {
                    let new_slot = run_named[(slot - first) as usize];
                    if new_slot.is_some()
                        || matches!(
                            old,
                            Some(Record {
                                names: Names::Texture(_),
                                ..
                            })
                        )
                    {
                        batch.set(slot, new_slot);
                    }
                });
            } else {
                blocks.store(heap, first, run_records);
            }
        }
        written
    }

    /// `None` where a destination is a sampler heap.
    pub(super) fn copy_heap_shared(&self, copies: &[DescriptorCopy]) -> Option<GpuResult<()>> {
        let heaps = self.heaps_read();
        let samplers = copies.iter().any(|copy| {
            heaps
                .get(copy.dst.heap)
                .is_ok_and(|heap| heap.desc.kind == DescriptorKind::Sampler)
        });
        if samplers {
            return None;
        }
        // Every copy is checked before the first applies.
        if let Err(error) = check_copies(&heaps, copies) {
            return Some(Err(error));
        }
        Some(self.apply_copies(&heaps, copies))
    }

    /// Apply checked copies in order, each reading what the earlier ones
    /// wrote, with every range's blocks held from the first to the last.
    fn apply_copies(&self, heaps: &Heaps<Buffer>, copies: &[DescriptorCopy]) -> GpuResult<()> {
        if copies.is_empty() {
            return Ok(());
        }
        // Fast path for single-copy batches: avoid allocating `reads`/`writes`
        // `Vec`s, and keep `records`/`named` on the stack for small copies.
        if copies.len() == 1 {
            let copy = copies[0];
            let (src, dst) = (copy.src, copy.dst);
            if src.count == 0 {
                return Ok(());
            }
            let dst_shader_visible = heaps.get(dst.heap)?.desc.shader_visible;
            let mut blocks =
                heaps.blocks(std::slice::from_ref(&src), std::slice::from_ref(&dst))?;
            let has_src_texture = blocks.has_texture(&src);
            let indexed =
                has_src_texture || blocks.has_non_buffer(&src) || blocks.has_non_buffer(&dst);
            // Use `try_read()` while holding record blocks to avoid any
            // writer-starvation deadlock with threads holding `textures_read()`
            // before blocks; on contention, `textures = None` conservatively
            // bumps `range_epoch` if a T# is copied to a shader-visible heap.
            let textures = (dst_shader_visible && has_src_texture)
                .then(|| self.textures.try_read().ok())
                .flatten();
            let mut set = self.texture_set.as_ref().filter(|_| indexed).map(write_set);
            if let Some(set) = set.as_deref_mut() {
                if set.has_retired() {
                    set.due(&self.context.device, self.poll_timeline_completed());
                }
            }
            let mut may_invalidate = false;
            let n = src.count as usize;
            let written = if n <= SMALL_COPY_SLOTS {
                let mut records = [None; SMALL_COPY_SLOTS];
                let mut named = [None; SMALL_COPY_SLOTS];
                apply_one_copy(
                    &copy,
                    heaps,
                    &mut blocks,
                    set.as_deref_mut(),
                    textures.as_deref(),
                    &mut records[..n],
                    &mut named[..n],
                    &mut may_invalidate,
                )
            } else {
                let mut records = vec![None; n];
                let mut named = vec![None; n];
                apply_one_copy(
                    &copy,
                    heaps,
                    &mut blocks,
                    set.as_deref_mut(),
                    textures.as_deref(),
                    &mut records,
                    &mut named,
                    &mut may_invalidate,
                )
            };
            if may_invalidate {
                self.bump_range_epoch();
            }
            return written;
        }
        let reads: Vec<DescriptorRange> = copies.iter().map(|copy| copy.src).collect();
        let writes: Vec<DescriptorRange> = copies.iter().map(|copy| copy.dst).collect();
        let has_shader_visible_dst = copies.iter().any(|copy| {
            copy.src.count > 0
                && heaps
                    .get(copy.dst.heap)
                    .is_ok_and(|heap| heap.desc.shader_visible)
        });
        let mut blocks = heaps.blocks(&reads, &writes)?;
        // A copy moves only records of these ranges, so a T# can come about
        // only where one of them holds one now.
        let has_src_texture = reads.iter().any(|range| blocks.has_texture(range));
        let indexed = has_src_texture
            || reads
                .iter()
                .chain(&writes)
                .any(|range| blocks.has_non_buffer(range));
        // Non-blocking `try_read()` keeps block acquisition deadlock-free while
        // skipping `textures` completely for buffer-only or staging copies.
        let textures = (has_shader_visible_dst && has_src_texture)
            .then(|| self.textures.try_read().ok())
            .flatten();
        let mut set = self.texture_set.as_ref().filter(|_| indexed).map(write_set);
        if let Some(set) = set.as_deref_mut() {
            // Scrub what is due before reading `record_slot`, so a dead T#
            // whose view has completed is copied as unwritten.
            if set.has_retired() {
                set.due(&self.context.device, self.poll_timeline_completed());
            }
        }
        let max_len = copies
            .iter()
            .map(|copy| copy.src.count as usize)
            .max()
            .unwrap_or(0);
        let mut records = Vec::with_capacity(max_len);
        let mut named = Vec::with_capacity(max_len);
        let mut may_invalidate = false;
        let mut written = Ok(());
        for copy in copies {
            let n = copy.src.count as usize;
            records.resize(n, None);
            named.resize(n, None);
            let res = apply_one_copy(
                copy,
                heaps,
                &mut blocks,
                set.as_deref_mut(),
                textures.as_deref(),
                &mut records[..n],
                &mut named[..n],
                &mut may_invalidate,
            );
            written = written.and(res);
        }
        if may_invalidate {
            self.bump_range_epoch();
        }
        written
    }
}
