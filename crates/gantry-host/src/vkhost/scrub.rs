//! VH2 (RFC 0013 section 8.4, #295): scrub on release, the rule that holds a
//! whole-heap index to "a shader never reads a freed or reused image slot".
//!
//! A heap root has no bound range for the host to check, so the check moves to
//! the one moment it can be made once: when an image slot is released. The
//! index keeps, for every heap record that holds a T#, which image or
//! storage-image slot its word 0 names; when the slot is released (the GPU has
//! finished with the view it described), every record that names it is
//! overwritten with zero, which a shader reads as slot 0, the null
//! descriptor (section 7.3). A record is indexed when `write_descriptors`
//! writes it or `copy_descriptors` copies it, and dropped when it is
//! overwritten or its heap is destroyed. Staging heaps are indexed too (they
//! have no memory to zero): a stale T# there must not be copied into a
//! shader-visible heap after its slot was released, so a copy asks
//! [`Scrub::slot_of`] and copies a record the index no longer knows as
//! unwritten.
//!
//! The invariant it holds: **once a slot is released, no shader-visible heap
//! record names it.** Between a view's destruction and the slot's release the
//! records still name the slot, which the GPU may be reading; that window is
//! D3D12's own (a descriptor of a destroyed resource is undefined to read) and
//! is why the scrub waits for the release rather than running at destruction.
//!
//! The index lives with [`TextureSet`](super::pipelines::TextureSet), under
//! the set's lock, because the slots are released there; it holds each
//! shader-visible heap's mapped base so the scrub needs no other lock. The
//! base is valid until the heap is destroyed, and the host removes the heap
//! from the index first ([`Scrub::forget_heap`]); every write that creates,
//! copies, or overwrites an indexed record runs under that one lock, so the
//! scrub never overlaps a host write (pure-buffer writes over buffer/empty
//! slots touch only records absent from the index).

use std::collections::{HashMap, HashSet};

use gantry_host_api::DescriptorHeapId;

use super::roots::SetSlot;

/// A shader-visible heap's records as the scrub writes them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeapMemory {
    base: *mut u8,
    len: u64,
    stride: u32,
}

// SAFETY: the pointer is a heap buffer's persistent mapping. It is
// dereferenced only inside `Scrub::scrub`, which runs under the texture set's
// lock, and only while its heap is in the index (a heap leaves the index
// before its buffer is released, see the module docs).
unsafe impl Send for HeapMemory {}

impl HeapMemory {
    /// # Safety
    ///
    /// `base` must point at `len` writable bytes that stay valid and unaliased
    /// by other writers while the heap is in a [`Scrub`].
    pub(crate) unsafe fn new(base: *mut u8, len: u64, stride: u32) -> Self {
        Self { base, len, stride }
    }
}

/// One record: a heap and a slot of it.
type RecordId = (DescriptorHeapId, u32);

/// Which heap records name which image slot.
#[derive(Default)]
pub(crate) struct Scrub {
    /// The slot each indexed record names.
    named: HashMap<RecordId, SetSlot>,
    /// The records that name a slot: the reverse of `named`.
    by_slot: HashMap<SetSlot, HashSet<RecordId>>,
    /// The memory of each shader-visible heap that has an indexed record.
    memory: HashMap<DescriptorHeapId, HeapMemory>,
}

impl Scrub {
    /// Record that `heap`'s record `record` now names `slot`, or names no
    /// image slot (`None`: a V#, an S#, a zero record), replacing what it
    /// named. `memory` is the heap's mapping, or `None` for a staging heap.
    /// Only an image or storage-image slot is indexed.
    pub(crate) fn set(
        &mut self,
        heap: DescriptorHeapId,
        record: u32,
        slot: Option<SetSlot>,
        memory: Option<HeapMemory>,
    ) {
        let id = (heap, record);
        if let Some(old) = self.named.remove(&id) {
            self.drop_reverse(old, id);
        }
        let Some(slot @ (SetSlot::Image(_) | SetSlot::StorageImage(_))) = slot else {
            return;
        };
        self.named.insert(id, slot);
        self.by_slot.entry(slot).or_default().insert(id);
        if let Some(memory) = memory {
            self.memory.insert(heap, memory);
        }
    }

    /// The slot `heap`'s record `record` names, if it is still indexed: a
    /// scrubbed record is not, and reads as unwritten.
    pub(crate) fn slot_of(&self, heap: DescriptorHeapId, record: u32) -> Option<SetSlot> {
        self.named.get(&(heap, record)).copied()
    }

    /// Drop every record of `heap`: it is being destroyed, and its memory may
    /// go before the next scrub.
    pub(crate) fn forget_heap(&mut self, heap: DescriptorHeapId) {
        self.memory.remove(&heap);
        let records: Vec<(RecordId, SetSlot)> = self
            .named
            .iter()
            .filter(|((owner, _), _)| *owner == heap)
            .map(|(&id, &slot)| (id, slot))
            .collect();
        for (id, slot) in records {
            self.named.remove(&id);
            self.drop_reverse(slot, id);
        }
    }

    /// Forget every heap, for the host's teardown before its memory goes.
    pub(crate) fn clear(&mut self) {
        self.named.clear();
        self.by_slot.clear();
        self.memory.clear();
    }

    /// Release `slots`: every record that names one is dropped from the index
    /// and zeroed in its heap's memory. Returns the records released, which
    /// a staging heap's (no memory) are part of. A slot no record names is
    /// ignored.
    pub(crate) fn scrub(&mut self, slots: impl IntoIterator<Item = SetSlot>) -> usize {
        let mut released = 0;
        for slot in slots {
            let Some(records) = self.by_slot.remove(&slot) else {
                continue;
            };
            for id in records {
                self.named.remove(&id);
                released += 1;
                if let Some(memory) = self.memory.get(&id.0) {
                    zero_record(memory, id.1);
                }
            }
        }
        released
    }

    fn drop_reverse(&mut self, slot: SetSlot, id: RecordId) {
        if let Some(records) = self.by_slot.get_mut(&slot) {
            records.remove(&id);
            if records.is_empty() {
                self.by_slot.remove(&slot);
            }
        }
    }
}

/// Zero record `record` of a heap's memory, when it lies inside it.
fn zero_record(memory: &HeapMemory, record: u32) {
    let offset = u64::from(record) * u64::from(memory.stride);
    if offset + u64::from(memory.stride) > memory.len {
        return;
    }
    // SAFETY: `HeapMemory::new`'s contract: `len` writable bytes at `base`,
    // and the range was checked against it above. The caller holds the
    // texture set's lock, which every host write touching an indexed T# slot
    // holds too (the pure-buffer fast path in `write_heap_now` only writes
    // slots not in the index), so no other host thread writes this record; a
    // submission reading the record while it is zeroed is the torn read
    // RFC 0013 R-4 accepts.
    unsafe { std::ptr::write_bytes(memory.base.add(offset as usize), 0, memory.stride as usize) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::handle::DescriptorHeapTag;

    type HeapId = gantry_host_api::handle::Id<DescriptorHeapTag>;

    fn heap(index: u32) -> HeapId {
        HeapId::new(index, 0)
    }

    /// 8 records of 32 bytes, each filled with its own record number + 1.
    fn memory() -> Vec<u8> {
        (0..8u8).flat_map(|record| [record + 1; 32]).collect()
    }

    fn mapped(bytes: &mut [u8]) -> HeapMemory {
        // SAFETY: the vector outlives the index in each test and nothing else
        // touches it while the index writes.
        unsafe { HeapMemory::new(bytes.as_mut_ptr(), bytes.len() as u64, 32) }
    }

    fn record(bytes: &[u8], record: usize) -> &[u8] {
        &bytes[record * 32..record * 32 + 32]
    }

    /// Releasing a slot zeroes exactly the records that name it, in every
    /// heap, and leaves every other record as it was.
    #[test]
    fn release_zeroes_every_record_that_names_the_slot_and_no_other() {
        let (mut a, mut b) = (memory(), memory());
        let mut scrub = Scrub::default();
        let (ma, mb) = (mapped(&mut a), mapped(&mut b));
        scrub.set(heap(0), 1, Some(SetSlot::Image(5)), Some(ma));
        scrub.set(heap(0), 4, Some(SetSlot::Image(6)), Some(ma));
        scrub.set(heap(1), 2, Some(SetSlot::Image(5)), Some(mb));
        // The same index in the storage array is another slot.
        scrub.set(heap(1), 3, Some(SetSlot::StorageImage(5)), Some(mb));

        assert_eq!(scrub.scrub([SetSlot::Image(5)]), 2);
        assert_eq!(record(&a, 1), [0; 32], "heap 0 record 1 named image 5");
        assert_eq!(record(&b, 2), [0; 32], "heap 1 record 2 named image 5");
        for (heap, bytes) in [(0, &a), (1, &b)] {
            for kept in (0..8).filter(|r| !matches!((heap, *r), (0, 1) | (1, 2))) {
                assert_eq!(
                    record(bytes, kept),
                    [kept as u8 + 1; 32],
                    "heap {heap} record {kept} does not name image 5"
                );
            }
        }
        assert_eq!(scrub.slot_of(heap(0), 1), None, "a scrubbed record is gone");
        assert_eq!(scrub.slot_of(heap(0), 4), Some(SetSlot::Image(6)));
        assert_eq!(scrub.slot_of(heap(1), 3), Some(SetSlot::StorageImage(5)));
        // Releasing it again, or a slot nothing names, writes nothing.
        assert_eq!(scrub.scrub([SetSlot::Image(5), SetSlot::Image(9)]), 0);
        assert_eq!(scrub.scrub([SetSlot::StorageImage(5)]), 1);
        assert_eq!(record(&b, 3), [0; 32]);
    }

    /// A record overwritten with another T#, a V# or a zero stops naming its
    /// old slot, so releasing the old slot leaves the new content alone.
    #[test]
    fn an_overwritten_record_is_no_longer_scrubbed_for_its_old_slot() {
        let mut bytes = memory();
        let mut scrub = Scrub::default();
        let memory = mapped(&mut bytes);
        scrub.set(heap(0), 0, Some(SetSlot::Image(3)), Some(memory));
        scrub.set(heap(0), 1, Some(SetSlot::Image(3)), Some(memory));
        scrub.set(heap(0), 2, Some(SetSlot::Image(3)), Some(memory));
        // Record 0 now holds another view's T#, record 1 a V#; 2 is unchanged.
        scrub.set(heap(0), 0, Some(SetSlot::Image(4)), Some(memory));
        scrub.set(heap(0), 1, None, Some(memory));

        assert_eq!(scrub.scrub([SetSlot::Image(3)]), 1);
        assert_eq!(record(&bytes, 0), [1; 32], "now names image 4");
        assert_eq!(record(&bytes, 1), [2; 32], "now a V#");
        assert_eq!(record(&bytes, 2), [0; 32], "still named image 3");
        assert_eq!(scrub.scrub([SetSlot::Image(4)]), 1);
        assert_eq!(record(&bytes, 0), [0; 32]);
    }

    /// A staging heap has no memory: its record is indexed (a copy of it must
    /// know the slot) and dropped at the release, with nothing to write.
    #[test]
    fn a_staging_record_is_indexed_and_released_without_memory() {
        let mut scrub = Scrub::default();
        scrub.set(heap(7), 3, Some(SetSlot::Image(2)), None);
        assert_eq!(scrub.slot_of(heap(7), 3), Some(SetSlot::Image(2)));
        assert_eq!(scrub.scrub([SetSlot::Image(2)]), 1);
        assert_eq!(scrub.slot_of(heap(7), 3), None);
    }

    /// A destroyed heap's records leave the index before its memory goes, so a
    /// later release never writes through its mapping.
    #[test]
    fn a_destroyed_heap_is_never_written_again() {
        let (mut dying, mut other) = (memory(), memory());
        let mut scrub = Scrub::default();
        let (md, mo) = (mapped(&mut dying), mapped(&mut other));
        scrub.set(heap(0), 1, Some(SetSlot::Image(5)), Some(md));
        scrub.set(heap(1), 1, Some(SetSlot::Image(5)), Some(mo));
        scrub.forget_heap(heap(0));
        assert_eq!(scrub.slot_of(heap(0), 1), None);
        assert_eq!(scrub.scrub([SetSlot::Image(5)]), 1);
        assert_eq!(
            record(&dying, 1),
            [2; 32],
            "the forgotten heap is untouched"
        );
        assert_eq!(record(&other, 1), [0; 32]);
        // The teardown forgets everything.
        scrub.set(heap(1), 4, Some(SetSlot::Image(8)), Some(mo));
        scrub.clear();
        assert_eq!(scrub.scrub([SetSlot::Image(8)]), 0);
        assert_eq!(record(&other, 4), [5; 32]);
    }

    /// Only image-array slots are indexed: a sampler slot or a record use is
    /// never a T#.
    #[test]
    fn only_image_slots_are_indexed() {
        let mut scrub = Scrub::default();
        scrub.set(heap(0), 0, Some(SetSlot::Sampler(1)), None);
        scrub.set(heap(0), 1, Some(SetSlot::Record(1)), None);
        assert_eq!(scrub.slot_of(heap(0), 0), None);
        assert_eq!(scrub.slot_of(heap(0), 1), None);
    }
}
