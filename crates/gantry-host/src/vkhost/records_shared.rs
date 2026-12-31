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
    buffer_descriptor_record, check_copies, check_write, Heap, Heaps, Names, Record,
};
use super::records::{heap_memory, texture_slot_record, write_records, Planned};
use super::roots::SetSlot;
use super::{write_set, TextureTable, VkHost, VkTexture, VkView};
use crate::resources::Buffer;

/// The records a write stores, and the image slot each T# names.
type Prepared = (Vec<Option<Record>>, Vec<Option<SetSlot>>);

fn names_texture_set(records: &[Option<Record>]) -> bool {
    records
        .iter()
        .flatten()
        .any(|record| record.names != Names::Buffer)
}

impl VkHost {
    /// `None` where the write has to exclude everything instead.
    pub(super) fn write_heap_shared(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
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
        let textures = descriptors
            .iter()
            .any(|descriptor| {
                !matches!(
                    descriptor,
                    Descriptor::Buffer(_) | Descriptor::CountedBuffer { .. }
                )
            })
            .then(|| self.textures_read());
        match self.prepare(entry, textures.as_deref(), first, descriptors) {
            Ok(Some(prepared)) => Some(self.store_shared(&heaps, heap, first, prepared)),
            Ok(None) => None,
            Err(error) => Some(Err(error)),
        }
    }

    /// The records of a write, with `MockHost`'s and `VkHost`'s rows run over
    /// all of them first; `None` where a view has no slot yet. `textures` is
    /// there whenever a descriptor is not a buffer.
    fn prepare(
        &self,
        entry: &Heap<Buffer>,
        textures: Option<&TextureTable<VkTexture, VkView>>,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<Option<Prepared>> {
        check_write(entry, first, descriptors, |view| {
            let textures = textures.ok_or(GpuError::InvalidHandle)?;
            let (desc, _) = textures.view(view)?;
            Ok((textures.desc(desc.texture)?.usage, desc.format, desc.aspect))
        })?;
        let kind = entry.desc.kind;
        let mut records = Vec::with_capacity(descriptors.len());
        let mut named = Vec::with_capacity(descriptors.len());
        let mut plans = Vec::with_capacity(descriptors.len());
        for descriptor in descriptors {
            plans.push(match buffer_descriptor_record(descriptor, kind) {
                Some(record) => Planned::Ready(record?),
                None => {
                    self.plan_record(textures.ok_or(GpuError::InvalidHandle)?, kind, descriptor)?
                }
            });
        }
        for plan in plans {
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
                    let textures = textures.ok_or(GpuError::InvalidHandle)?;
                    let Some((slot, slot64)) = self.taken_slots(textures, view, storage)? else {
                        return Ok(None);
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
                Planned::Sampler(_) => return Ok(None),
            }
        }
        Ok(Some((records, named)))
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

    fn store_shared(
        &self,
        heaps: &Heaps<Buffer>,
        heap: DescriptorHeapId,
        first: u32,
        (records, named): Prepared,
    ) -> GpuResult<()> {
        let entry = heaps.get(heap)?;
        let range = DescriptorRange::new(heap, first, records.len() as u32);
        let mut blocks = heaps.blocks(&[], &[range])?;
        // (RFC 0013 section 8.4) The scrub writes, under the set's lock, the
        // slots that name a dead view: a slot that holds a T# or gets one is
        // written under that lock too.
        let indexed = names_texture_set(&records) || names_texture_set(&blocks.records(&range));
        let mut set = self.texture_set.as_ref().filter(|_| indexed).map(write_set);
        blocks.store(heap, first, &records);
        let written = write_records(entry, first, &records);
        if let Some(set) = set.as_deref_mut() {
            let memory = heap_memory(entry);
            for (slot, image) in (first..).zip(named) {
                set.note_record(heap, slot, image, memory);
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
