//! Heap writes and copies that exclude nothing but the record blocks they
//! touch: they hold the heaps lock shared, so binds go on beside them, and so
//! do writes and copies of other blocks.
//!
//! This covers a resource heap whose new T#s name views that have their image
//! slots already. A sampler heap, whose records take and let go sampler slots,
//! and a view's first write, which takes its slot, go the exclusive way
//! (`records.rs`).
//!
//! Lock order: `heaps` shared, the texture table shared, record blocks
//! ([`super::heap_blocks`]), the texture set.

use gantry_host_api::descriptor::{Descriptor, DescriptorCopy, DescriptorKind, DescriptorRange};
use gantry_host_api::resource::{Format, TextureViewDimension};
use gantry_host_api::{DescriptorHeapId, GpuError, GpuResult, TextureViewId};

use super::heaps::{
    buffer_descriptor_record, check_copies, check_write_runs, Heap, Heaps, Names, Record,
};
use super::records::{
    check_heap_write_buffer, heap_memory, texture_slot_record, write_records, Planned,
};
use super::roots::SetSlot;
use super::{write_set, TextureTable, VkHost, VkTexture, VkView};
use crate::resources::Buffer;

/// The flat records, named image slots, and `(first, start, end)` run spans
/// produced by preparing a batch of writes.
struct PreparedBatch {
    records: Vec<Option<Record>>,
    named: Vec<Option<SetSlot>>,
    spans: Vec<(u32, usize, usize)>,
}

fn names_texture_set(records: &[Option<Record>]) -> bool {
    records
        .iter()
        .flatten()
        .any(|record| record.names != Names::Buffer)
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
        let has_non_buffer = runs
            .iter()
            .filter(|(_, descriptors)| check_empty || !descriptors.is_empty())
            .flat_map(|(_, descriptors)| descriptors.iter())
            .any(|descriptor| {
                !matches!(
                    descriptor,
                    Descriptor::Buffer(_) | Descriptor::CountedBuffer { .. }
                )
            });
        let textures = has_non_buffer.then(|| self.textures_read());
        match self.prepare_runs(entry, textures.as_deref(), runs, check_empty) {
            Ok(Some(prepared)) => Some(self.store_shared_runs(&heaps, heap, prepared)),
            Ok(None) => None,
            Err(error) => Some(Err(error)),
        }
    }

    /// The records of a batch of writes, with `MockHost`'s and `VkHost`'s rows
    /// run over all of them first; `None` where a view has no slot yet or a
    /// sampler plan is present. `textures` is there whenever a descriptor is
    /// not a buffer.
    fn prepare_runs(
        &self,
        entry: &Heap<Buffer>,
        textures: Option<&TextureTable<VkTexture, VkView>>,
        runs: &[(u32, &[Descriptor])],
        check_empty: bool,
    ) -> GpuResult<Option<PreparedBatch>> {
        check_write_runs(entry, runs, check_empty, |view| {
            let textures = textures.ok_or(GpuError::InvalidHandle)?;
            let (desc, _) = textures.view(view)?;
            Ok((textures.desc(desc.texture)?.usage, desc.format, desc.aspect))
        })?;
        let total: usize = runs
            .iter()
            .filter(|(_, descriptors)| check_empty || !descriptors.is_empty())
            .map(|(_, descriptors)| descriptors.len())
            .sum();
        let kind = entry.desc.kind;
        let mut records = Vec::with_capacity(total);
        let mut named = Vec::with_capacity(total);
        let mut spans = Vec::with_capacity(runs.len());
        let mut missing_slot = false;
        // Phase 1: validate every run and backing buffer range before deciding
        // whether a missing slot forces the exclusive path.
        for &(first, descriptors) in runs {
            if !check_empty && descriptors.is_empty() {
                continue;
            }
            check_heap_write_buffer(entry, first, descriptors.len() as u32)?;
            let start = records.len();
            for descriptor in descriptors {
                if let Some(record) = buffer_descriptor_record(descriptor, kind) {
                    records.push(Some(record?));
                    named.push(None);
                    continue;
                }
                let plan = self.plan_record(textures, kind, descriptor)?;
                match plan {
                    Planned::Ready(record) => {
                        records.push(Some(record));
                        named.push(None);
                    }
                    Planned::Texture {
                        view,
                        dimension,
                        width,
                        height,
                        depth_or_layers,
                        storage,
                        format_field,
                    } => {
                        if missing_slot {
                            continue;
                        }
                        let textures = textures.ok_or(GpuError::InvalidHandle)?;
                        let Some((slot, slot64)) = self.taken_slots(textures, view, storage)?
                        else {
                            missing_slot = true;
                            continue;
                        };
                        records.push(Some(texture_slot_record(
                            view,
                            (slot, slot64),
                            dimension,
                            format_field,
                            (width, height, depth_or_layers),
                            storage,
                            self.empty_high(),
                        )));
                        named.push(Some(if storage {
                            SetSlot::StorageImage(slot)
                        } else {
                            SetSlot::Image(slot)
                        }));
                    }
                    Planned::Sampler(_) => {
                        missing_slot = true;
                    }
                }
            }
            spans.push((first, start, records.len()));
        }
        if missing_slot {
            return Ok(None);
        }
        Ok(Some(PreparedBatch {
            records,
            named,
            spans,
        }))
    }

    /// The image slot of `view` and its 64-bit one (0 where it has none to
    /// have), if it holds them already.
    fn taken_slots(
        &self,
        textures: &TextureTable<VkTexture, VkView>,
        view: TextureViewId,
        storage: bool,
    ) -> GpuResult<Option<(u32, u32)>> {
        let (desc, payload) = textures.view(view)?;
        if !storage {
            return Ok(payload.slot.map(|slot| (slot, 0)));
        }
        let Some(slot) = payload.storage_slot else {
            return Ok(None);
        };
        let wants_64 = desc.format == Format::R32G32Uint
            && self.r64_storage_atomic_supported()
            && textures.get(desc.texture)?.desc.usage.unordered_access
            && !matches!(
                desc.dimension,
                TextureViewDimension::Cube | TextureViewDimension::CubeArray
            );
        if !wants_64 {
            return Ok(Some((slot, 0)));
        }
        Ok(payload.storage_slot_r64.map(|slot64| (slot, slot64)))
    }

    fn store_shared_runs(
        &self,
        heaps: &Heaps<Buffer>,
        heap: DescriptorHeapId,
        prepared: PreparedBatch,
    ) -> GpuResult<()> {
        let entry = heaps.get(heap)?;
        let ranges: Vec<DescriptorRange> = prepared
            .spans
            .iter()
            .filter(|&(_, start, end)| start < end)
            .map(|&(first, start, end)| DescriptorRange::new(heap, first, (end - start) as u32))
            .collect();
        if ranges.is_empty() {
            return Ok(());
        }
        let mut blocks = heaps.blocks(&[], &ranges)?;
        // (RFC 0013 section 8.4) The scrub writes, under the set's lock, the
        // slots that name a dead view: a slot that holds a T# or gets one is
        // written under that lock too.
        let indexed = names_texture_set(&prepared.records)
            || ranges.iter().any(|range| blocks.has_non_buffer(range));
        let mut set = self.texture_set.as_ref().filter(|_| indexed).map(write_set);
        let memory = set.is_some().then(|| heap_memory(entry)).flatten();
        let mut written = Ok(());
        for (first, start, end) in prepared.spans {
            if start == end {
                continue;
            }
            let run_records = &prepared.records[start..end];
            let run_named = &prepared.named[start..end];
            written = written.and(write_records(entry, first, run_records));
            if let Some(set) = set.as_deref_mut() {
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
                        set.note_record(heap, slot, new_slot, memory);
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
        let reads: Vec<DescriptorRange> = copies.iter().map(|copy| copy.src).collect();
        let writes: Vec<DescriptorRange> = copies.iter().map(|copy| copy.dst).collect();
        let mut blocks = heaps.blocks(&reads, &writes)?;
        // A copy moves only records of these ranges, so a T# can come about
        // only where one of them holds one now.
        let indexed = reads
            .iter()
            .chain(&writes)
            .any(|range| names_texture_set(&blocks.records(range)));
        let mut set = self.texture_set.as_ref().filter(|_| indexed).map(write_set);
        if let Some(set) = set.as_deref_mut() {
            // Scrub what is due before reading `record_slot`, so a dead T#
            // whose view has completed is copied as unwritten.
            set.due(&self.context.device, self.poll_timeline_completed());
        }
        let mut written = Ok(());
        for copy in copies {
            let (src, dst) = (copy.src, copy.dst);
            let mut records = blocks.records(&src);
            // (RFC 0013 section 8.4) A T# the scrub no longer knows names a
            // slot that was released: it is copied as an unwritten record.
            let mut named = Vec::with_capacity(records.len());
            for (at, record) in (src.first..).zip(&mut records) {
                let slot = set.as_deref().and_then(|set| set.record_slot(src.heap, at));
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
            let entry = heaps.get(dst.heap)?;
            blocks.store(dst.heap, dst.first, &records);
            written = written.and(write_records(entry, dst.first, &records));
            if let Some(set) = set.as_deref_mut() {
                let memory = heap_memory(entry);
                for (slot, image) in (dst.first..).zip(named) {
                    set.note_record(dst.heap, slot, image, memory);
                }
            }
        }
        self.bump_range_epoch();
        written
    }
}
