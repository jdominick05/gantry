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

use gantry_host_api::DescriptorHeapId;

use super::commands::{FastMap, FastSet};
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

/// Records per forward lookup page (256 records = 1 KiB per page).
const PAGE_SHIFT: u32 = 8;
const PAGE_SIZE: usize = 1 << PAGE_SHIFT;
const PAGE_MASK: usize = PAGE_SIZE - 1;
/// Maximum number of direct-indexed forward pages per heap
/// (16,384 * 256 = 4,194,304 records). Records at or above this fall back to
/// `overflow_records`.
const DIRECT_PAGE_CAP: usize = 1 << 14;
/// Maximum number of empty forward pages retained in a heap's freelist.
const MAX_FREE_PAGES: usize = 8;

/// Packed `Option<SetSlot>` representation inside a forward page:
/// - `0` = empty (`None`)
/// - `1..=0x7FFF_FFFF` = `SetSlot::Image(raw - 1)` (`0..=0x7FFF_FFFE`)
/// - `0x8000_0000..=0xFFFF_FFFE` = `SetSlot::StorageImage(raw & 0x7FFF_FFFF)`
///   (`0..=0x7FFF_FFFE`)
/// - `0xFFFF_FFFF` = overflow sentinel; exact slot lives in
///   `HeapScrubTable::overflow_named`.
const PACKED_EMPTY: u32 = 0;
const PACKED_STORAGE_BIT: u32 = 0x8000_0000;
const PACKED_OVERFLOW: u32 = u32::MAX;
const PACKED_MAX_DIRECT_SLOT: u32 = 0x7FFF_FFFE;

/// Reverse-index page size (256 slots per page) and direct-indexed slot cap
/// (1,048,576 image slots and 1,048,576 storage-image slots).
const REVERSE_PAGE_SHIFT: u32 = 8;
const REVERSE_PAGE_SIZE: usize = 1 << REVERSE_PAGE_SHIFT;
const REVERSE_PAGE_MASK: usize = REVERSE_PAGE_SIZE - 1;
const DIRECT_SLOT_CAP: usize = 1 << 20;
const MAX_FREE_REVERSE_PAGES: usize = 4;

/// Inline capacity and demotion threshold for [`SmallRecordSet`].
/// Demoting at `<= 2` avoids thrashing across the 4 <-> 5 boundary.
const INLINE_CAP: usize = 4;
const DEMOTE_THRESHOLD: usize = 2;

const EMPTY_RECORD: RecordId = (DescriptorHeapId::new(0, 0), 0);

#[inline]
fn normalize_slot(slot: Option<SetSlot>) -> Option<SetSlot> {
    match slot {
        Some(s @ (SetSlot::Image(_) | SetSlot::StorageImage(_))) => Some(s),
        _ => None,
    }
}

#[inline]
fn pack_slot(slot: SetSlot) -> u32 {
    match slot {
        SetSlot::Image(idx) if idx <= PACKED_MAX_DIRECT_SLOT => idx + 1,
        SetSlot::StorageImage(idx) if idx <= PACKED_MAX_DIRECT_SLOT => PACKED_STORAGE_BIT | idx,
        SetSlot::Image(_) | SetSlot::StorageImage(_) => PACKED_OVERFLOW,
        _ => unreachable!("only image and storage-image slots are packed"),
    }
}

#[inline]
fn unpack_slot(raw: u32) -> Option<SetSlot> {
    if raw == PACKED_EMPTY || raw == PACKED_OVERFLOW {
        None
    } else if raw & PACKED_STORAGE_BIT == 0 {
        Some(SetSlot::Image(raw - 1))
    } else {
        Some(SetSlot::StorageImage(raw & !PACKED_STORAGE_BIT))
    }
}

struct ScrubPage {
    slots: Box<[u32; PAGE_SIZE]>,
    occupied: u16,
}

impl ScrubPage {
    fn new() -> Self {
        Self {
            slots: Box::new([PACKED_EMPTY; PAGE_SIZE]),
            occupied: 0,
        }
    }
}

/// Per-heap direct-indexed paged map from record index to its named image or
/// storage-image slot, plus the heap's optional persistent mapping.
#[derive(Default)]
struct HeapScrubTable {
    memory: Option<HeapMemory>,
    pages: Vec<Option<ScrubPage>>,
    free_pages: Vec<Box<[u32; PAGE_SIZE]>>,
    /// Exact slot values for direct-indexed records whose slot index exceeds
    /// [`PACKED_MAX_DIRECT_SLOT`] (marked with [`PACKED_OVERFLOW`] in the page).
    overflow_named: FastMap<u32, SetSlot>,
    /// Records at or above `DIRECT_PAGE_CAP * PAGE_SIZE`.
    overflow_records: FastMap<u32, SetSlot>,
}

impl HeapScrubTable {
    #[inline]
    fn get(&self, record: u32) -> Option<SetSlot> {
        let page_idx = (record >> PAGE_SHIFT) as usize;
        if page_idx >= DIRECT_PAGE_CAP {
            return self.overflow_records.get(&record).copied();
        }
        let page = self.pages.get(page_idx)?.as_ref()?;
        let raw = page.slots[(record as usize) & PAGE_MASK];
        if raw == PACKED_EMPTY {
            None
        } else if raw == PACKED_OVERFLOW {
            self.overflow_named.get(&record).copied()
        } else {
            unpack_slot(raw)
        }
    }

    fn alloc_page(&mut self) -> ScrubPage {
        if let Some(slots) = self.free_pages.pop() {
            debug_assert!(slots.iter().all(|&raw| raw == PACKED_EMPTY));
            ScrubPage { slots, occupied: 0 }
        } else {
            ScrubPage::new()
        }
    }

    fn recycle_page(&mut self, slots: Box<[u32; PAGE_SIZE]>) {
        if self.free_pages.len() < MAX_FREE_PAGES {
            self.free_pages.push(slots);
        }
    }

    /// Replace `record`'s stored slot with `new_slot` (already normalized).
    /// Returns `None` if unchanged (no-op), or `Some(previous)` if changed.
    fn replace_if_changed(
        &mut self,
        record: u32,
        new_slot: Option<SetSlot>,
    ) -> Option<Option<SetSlot>> {
        let page_idx = (record >> PAGE_SHIFT) as usize;
        if page_idx >= DIRECT_PAGE_CAP {
            let old = self.overflow_records.get(&record).copied();
            if old == new_slot {
                return None;
            }
            match new_slot {
                Some(slot) => {
                    self.overflow_records.insert(record, slot);
                }
                None => {
                    self.overflow_records.remove(&record);
                }
            }
            return Some(old);
        }

        let slot_idx = (record as usize) & PAGE_MASK;
        let Some(new_slot) = new_slot else {
            let page = self.pages.get_mut(page_idx)?.as_mut()?;
            let raw = page.slots[slot_idx];
            if raw == PACKED_EMPTY {
                return None;
            }
            let old = if raw == PACKED_OVERFLOW {
                self.overflow_named.remove(&record)
            } else {
                unpack_slot(raw)
            };
            page.slots[slot_idx] = PACKED_EMPTY;
            page.occupied -= 1;
            if page.occupied == 0 {
                if let Some(empty) = self.pages[page_idx].take() {
                    self.recycle_page(empty.slots);
                }
            }
            return Some(old);
        };

        let new_raw = pack_slot(new_slot);
        if page_idx >= self.pages.len() {
            self.pages.resize_with(page_idx + 1, || None);
        }
        if self.pages[page_idx].is_none() {
            let mut page = self.alloc_page();
            page.slots[slot_idx] = new_raw;
            page.occupied = 1;
            self.pages[page_idx] = Some(page);
            if new_raw == PACKED_OVERFLOW {
                self.overflow_named.insert(record, new_slot);
            }
            return Some(None);
        }

        let page = self.pages[page_idx].as_mut().expect("page initialized");
        let old_raw = page.slots[slot_idx];
        if old_raw == new_raw && new_raw != PACKED_OVERFLOW {
            return None;
        }
        let old = if old_raw == PACKED_EMPTY {
            page.occupied += 1;
            None
        } else if old_raw == PACKED_OVERFLOW {
            let prev = self.overflow_named.get(&record).copied();
            if prev == Some(new_slot) {
                return None;
            }
            if new_raw != PACKED_OVERFLOW {
                self.overflow_named.remove(&record);
            }
            prev
        } else {
            unpack_slot(old_raw)
        };
        page.slots[slot_idx] = new_raw;
        if new_raw == PACKED_OVERFLOW {
            self.overflow_named.insert(record, new_slot);
        }
        Some(old)
    }

    /// Remove `record` directly during a scrub. Returns `true` if present.
    fn remove_raw(&mut self, record: u32) -> bool {
        let page_idx = (record >> PAGE_SHIFT) as usize;
        if page_idx >= DIRECT_PAGE_CAP {
            return self.overflow_records.remove(&record).is_some();
        }
        let Some(page) = self.pages.get_mut(page_idx).and_then(Option::as_mut) else {
            return false;
        };
        let slot_idx = (record as usize) & PAGE_MASK;
        let raw = page.slots[slot_idx];
        if raw == PACKED_EMPTY {
            return false;
        }
        if raw == PACKED_OVERFLOW {
            self.overflow_named.remove(&record);
        }
        page.slots[slot_idx] = PACKED_EMPTY;
        page.occupied -= 1;
        if page.occupied == 0 {
            if let Some(empty) = self.pages[page_idx].take() {
                self.recycle_page(empty.slots);
            }
        }
        true
    }

    /// Visit every occupied `(record, slot)` entry belonging to this heap.
    fn for_each_occupied(&self, mut f: impl FnMut(u32, SetSlot)) {
        for (page_idx, page) in self.pages.iter().enumerate() {
            let Some(page) = page.as_ref() else {
                continue;
            };
            let base = (page_idx as u32) << PAGE_SHIFT;
            let mut seen = 0u16;
            for (slot_idx, &raw) in page.slots.iter().enumerate() {
                if raw == PACKED_EMPTY {
                    continue;
                }
                let record = base | (slot_idx as u32);
                let slot = if raw == PACKED_OVERFLOW {
                    self.overflow_named.get(&record).copied()
                } else {
                    unpack_slot(raw)
                };
                if let Some(slot) = slot {
                    f(record, slot);
                }
                seen += 1;
                if seen == page.occupied {
                    break;
                }
            }
        }
        for (&record, &slot) in &self.overflow_records {
            f(record, slot);
        }
    }
}

/// Small-buffer record set storing up to [`INLINE_CAP`] records inline before
/// spilling to a [`FastSet`], with hysteresis demotion at [`DEMOTE_THRESHOLD`].
#[derive(Default)]
enum SmallRecordSet {
    #[default]
    Empty,
    Inline {
        len: u8,
        items: [RecordId; INLINE_CAP],
    },
    Many(Box<FastSet<RecordId>>),
}

impl SmallRecordSet {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    fn insert(&mut self, id: RecordId) -> bool {
        match self {
            Self::Empty => {
                *self = Self::Inline {
                    len: 1,
                    items: [id, EMPTY_RECORD, EMPTY_RECORD, EMPTY_RECORD],
                };
                true
            }
            Self::Inline { len, items } => {
                let count = *len as usize;
                if items[..count].contains(&id) {
                    return false;
                }
                if count < INLINE_CAP {
                    items[count] = id;
                    *len += 1;
                    return true;
                }
                let mut set = FastSet::with_capacity_and_hasher(INLINE_CAP + 4, Default::default());
                for &existing in &items[..INLINE_CAP] {
                    set.insert(existing);
                }
                set.insert(id);
                *self = Self::Many(Box::new(set));
                true
            }
            Self::Many(set) => set.insert(id),
        }
    }

    fn remove(&mut self, id: RecordId) -> bool {
        match self {
            Self::Empty => false,
            Self::Inline { len, items } => {
                let count = *len as usize;
                let Some(pos) = items[..count].iter().position(|&item| item == id) else {
                    return false;
                };
                let last = count - 1;
                items[pos] = items[last];
                if last == 0 {
                    *self = Self::Empty;
                } else {
                    *len = last as u8;
                }
                true
            }
            Self::Many(set) => {
                if !set.remove(&id) {
                    return false;
                }
                let remaining = set.len();
                if remaining == 0 {
                    *self = Self::Empty;
                } else if remaining <= DEMOTE_THRESHOLD {
                    let mut items = [EMPTY_RECORD; INLINE_CAP];
                    for (dst, &item) in items.iter_mut().zip(set.iter()) {
                        *dst = item;
                    }
                    *self = Self::Inline {
                        len: remaining as u8,
                        items,
                    };
                }
                true
            }
        }
    }

    fn for_each(self, mut f: impl FnMut(RecordId)) {
        match self {
            Self::Empty => {}
            Self::Inline { len, items } => {
                for &id in &items[..len as usize] {
                    f(id);
                }
            }
            Self::Many(set) => {
                for id in *set {
                    f(id);
                }
            }
        }
    }
}

struct ReversePage {
    slots: Box<[SmallRecordSet; REVERSE_PAGE_SIZE]>,
    occupied: u16,
}

impl ReversePage {
    fn new() -> Self {
        let mut v = Vec::with_capacity(REVERSE_PAGE_SIZE);
        v.resize_with(REVERSE_PAGE_SIZE, SmallRecordSet::default);
        let slots: Box<[SmallRecordSet; REVERSE_PAGE_SIZE]> = v
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("reverse page length matches REVERSE_PAGE_SIZE");
        Self { slots, occupied: 0 }
    }
}

/// Paged direct-indexed reverse map from image/storage-image slot to the
/// [`RecordId`]s naming it, with an overflow map for synthetic high indices.
#[derive(Default)]
struct ReverseIndex {
    image_pages: Vec<Option<ReversePage>>,
    storage_pages: Vec<Option<ReversePage>>,
    free_pages: Vec<Box<[SmallRecordSet; REVERSE_PAGE_SIZE]>>,
    overflow: FastMap<SetSlot, SmallRecordSet>,
}

impl ReverseIndex {
    fn alloc_page(&mut self) -> ReversePage {
        if let Some(slots) = self.free_pages.pop() {
            ReversePage { slots, occupied: 0 }
        } else {
            ReversePage::new()
        }
    }

    fn recycle_page(&mut self, slots: Box<[SmallRecordSet; REVERSE_PAGE_SIZE]>) {
        if self.free_pages.len() < MAX_FREE_REVERSE_PAGES {
            self.free_pages.push(slots);
        }
    }

    fn insert(&mut self, slot: SetSlot, id: RecordId) {
        let (is_storage, idx) = match slot {
            SetSlot::Image(idx) if (idx as usize) < DIRECT_SLOT_CAP => (false, idx as usize),
            SetSlot::StorageImage(idx) if (idx as usize) < DIRECT_SLOT_CAP => (true, idx as usize),
            _ => {
                self.overflow.entry(slot).or_default().insert(id);
                return;
            }
        };
        let page_idx = idx >> REVERSE_PAGE_SHIFT;
        let slot_idx = idx & REVERSE_PAGE_MASK;
        let needs_alloc = {
            let pages = if is_storage {
                &self.storage_pages
            } else {
                &self.image_pages
            };
            pages.get(page_idx).is_none_or(Option::is_none)
        };
        let new_page = needs_alloc.then(|| self.alloc_page());
        let pages = if is_storage {
            &mut self.storage_pages
        } else {
            &mut self.image_pages
        };
        if page_idx >= pages.len() {
            pages.resize_with(page_idx + 1, || None);
        }
        if let Some(mut page) = new_page {
            page.slots[slot_idx].insert(id);
            page.occupied = 1;
            pages[page_idx] = Some(page);
            return;
        }
        let page = pages[page_idx].as_mut().expect("page initialized");
        let entry = &mut page.slots[slot_idx];
        let was_empty = entry.is_empty();
        if entry.insert(id) && was_empty {
            page.occupied += 1;
        }
    }

    fn remove(&mut self, slot: SetSlot, id: RecordId) {
        let (is_storage, idx) = match slot {
            SetSlot::Image(idx) if (idx as usize) < DIRECT_SLOT_CAP => (false, idx as usize),
            SetSlot::StorageImage(idx) if (idx as usize) < DIRECT_SLOT_CAP => (true, idx as usize),
            _ => {
                if let Some(set) = self.overflow.get_mut(&slot) {
                    set.remove(id);
                    if set.is_empty() {
                        self.overflow.remove(&slot);
                    }
                }
                return;
            }
        };
        let page_idx = idx >> REVERSE_PAGE_SHIFT;
        let slot_idx = idx & REVERSE_PAGE_MASK;
        let recycled = {
            let pages = if is_storage {
                &mut self.storage_pages
            } else {
                &mut self.image_pages
            };
            let Some(page) = pages.get_mut(page_idx).and_then(Option::as_mut) else {
                return;
            };
            let entry = &mut page.slots[slot_idx];
            if !entry.remove(id) || !entry.is_empty() {
                return;
            }
            page.occupied -= 1;
            if page.occupied == 0 {
                pages[page_idx].take().map(|empty| empty.slots)
            } else {
                None
            }
        };
        if let Some(slots) = recycled {
            self.recycle_page(slots);
        }
    }

    fn take(&mut self, slot: SetSlot) -> Option<SmallRecordSet> {
        let (is_storage, idx) = match slot {
            SetSlot::Image(idx) if (idx as usize) < DIRECT_SLOT_CAP => (false, idx as usize),
            SetSlot::StorageImage(idx) if (idx as usize) < DIRECT_SLOT_CAP => (true, idx as usize),
            _ => return self.overflow.remove(&slot),
        };
        let page_idx = idx >> REVERSE_PAGE_SHIFT;
        let slot_idx = idx & REVERSE_PAGE_MASK;
        let (taken, recycled) = {
            let pages = if is_storage {
                &mut self.storage_pages
            } else {
                &mut self.image_pages
            };
            let page = pages.get_mut(page_idx)?.as_mut()?;
            let entry = &mut page.slots[slot_idx];
            if entry.is_empty() {
                return None;
            }
            let taken = std::mem::take(entry);
            page.occupied -= 1;
            let recycled = if page.occupied == 0 {
                pages[page_idx].take().map(|empty| empty.slots)
            } else {
                None
            };
            (taken, recycled)
        };
        if let Some(slots) = recycled {
            self.recycle_page(slots);
        }
        Some(taken)
    }

    fn clear(&mut self) {
        self.image_pages.clear();
        self.storage_pages.clear();
        self.free_pages.clear();
        self.overflow.clear();
    }
}

/// Borrowed per-heap read view for repeated `slot_of` queries without rehashing
/// the heap id on every record.
pub(crate) struct HeapScrubView<'a> {
    table: Option<&'a HeapScrubTable>,
}

impl HeapScrubView<'_> {
    /// The slot `record` names in this heap, if still indexed.
    #[inline]
    pub(crate) fn slot_of(&self, record: u32) -> Option<SetSlot> {
        self.table?.get(record)
    }
}

/// Borrowed per-heap writer that hashes the heap id and updates its
/// [`HeapMemory`] once for an entire batch of record updates.
pub(crate) struct ScrubBatch<'a> {
    heap: DescriptorHeapId,
    table: &'a mut HeapScrubTable,
    reverse: &'a mut ReverseIndex,
}

impl ScrubBatch<'_> {
    /// Record that `record` in this batch's heap now names `slot` (or no image
    /// slot when `None` / non-image). Immediately returns when unchanged.
    #[inline]
    pub(crate) fn set(&mut self, record: u32, slot: Option<SetSlot>) {
        let new_slot = normalize_slot(slot);
        let Some(old_slot) = self.table.replace_if_changed(record, new_slot) else {
            return;
        };
        let id = (self.heap, record);
        if let Some(old_slot) = old_slot {
            self.reverse.remove(old_slot, id);
        }
        if let Some(new_slot) = new_slot {
            self.reverse.insert(new_slot, id);
        }
    }
}

/// Which heap records name which image slot.
#[derive(Default)]
pub(crate) struct Scrub {
    /// Per-heap forward lookup tables and mapped memory pointers.
    heaps: FastMap<DescriptorHeapId, HeapScrubTable>,
    /// The records that name each image or storage-image slot.
    reverse: ReverseIndex,
}

impl Scrub {
    /// Begin a batch of record updates for `heap`, registering `memory` once
    /// (when `Some`). Existing memory is preserved if `memory` is `None`.
    pub(crate) fn begin_heap(
        &mut self,
        heap: DescriptorHeapId,
        memory: Option<HeapMemory>,
    ) -> ScrubBatch<'_> {
        let table = self.heaps.entry(heap).or_default();
        if let Some(memory) = memory {
            table.memory = Some(memory);
        }
        ScrubBatch {
            heap,
            table,
            reverse: &mut self.reverse,
        }
    }

    /// Borrow a read-only view of `heap`'s indexed records.
    pub(crate) fn heap_view(&self, heap: DescriptorHeapId) -> HeapScrubView<'_> {
        HeapScrubView {
            table: self.heaps.get(&heap),
        }
    }

    /// Record that `heap`'s record `record` now names `slot`, or names no
    /// image slot (`None`: a V#, an S#, a zero record), replacing what it
    /// named. `memory` is the heap's mapping, or `None` for a staging heap.
    /// Only an image or storage-image slot is indexed.
    #[cfg(test)]
    pub(crate) fn set(
        &mut self,
        heap: DescriptorHeapId,
        record: u32,
        slot: Option<SetSlot>,
        memory: Option<HeapMemory>,
    ) {
        let new_slot = normalize_slot(slot);
        if new_slot.is_none() {
            if let Some(table) = self.heaps.get_mut(&heap) {
                if let Some(Some(old_slot)) = table.replace_if_changed(record, None) {
                    self.reverse.remove(old_slot, (heap, record));
                }
            }
            return;
        }
        self.begin_heap(heap, memory).set(record, new_slot);
    }

    /// The slot `heap`'s record `record` names, if it is still indexed: a
    /// scrubbed record is not, and reads as unwritten.
    #[cfg(test)]
    pub(crate) fn slot_of(&self, heap: DescriptorHeapId, record: u32) -> Option<SetSlot> {
        self.heap_view(heap).slot_of(record)
    }

    /// Drop every record of `heap`: it is being destroyed, and its memory may
    /// go before the next scrub.
    pub(crate) fn forget_heap(&mut self, heap: DescriptorHeapId) {
        let Some(table) = self.heaps.remove(&heap) else {
            return;
        };
        table.for_each_occupied(|record, slot| {
            self.reverse.remove(slot, (heap, record));
        });
    }

    /// Forget every heap, for the host's teardown before its memory goes.
    pub(crate) fn clear(&mut self) {
        self.heaps.clear();
        self.reverse.clear();
    }

    /// Release `slots`: every record that names one is dropped from the index
    /// and zeroed in its heap's memory. Returns the records released, which
    /// a staging heap's (no memory) are part of. A slot no record names is
    /// ignored.
    pub(crate) fn scrub(&mut self, slots: impl IntoIterator<Item = SetSlot>) -> usize {
        let mut released = 0;
        for slot in slots {
            let Some(records) = self.reverse.take(slot) else {
                continue;
            };
            records.for_each(|id| {
                if let Some(table) = self.heaps.get_mut(&id.0) {
                    if table.remove_raw(id.1) {
                        released += 1;
                        if let Some(memory) = table.memory.as_ref() {
                            zero_record(memory, id.1);
                        }
                    }
                }
            });
        }
        released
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

    #[test]
    fn noop_rewrites_do_not_duplicate_reverse_entries() {
        let mut bytes = memory();
        let mut scrub = Scrub::default();
        let mem = mapped(&mut bytes);
        for _ in 0..8 {
            scrub.set(heap(0), 2, Some(SetSlot::Image(5)), Some(mem));
        }
        assert_eq!(scrub.slot_of(heap(0), 2), Some(SetSlot::Image(5)));
        let entry = scrub.reverse.image_pages[0]
            .as_ref()
            .expect("page allocated")
            .slots[5]
            .is_empty();
        assert!(!entry);
        assert!(matches!(
            scrub.reverse.image_pages[0].as_ref().unwrap().slots[5],
            SmallRecordSet::Inline { len: 1, .. }
        ));
        assert_eq!(scrub.scrub([SetSlot::Image(5)]), 1);
        assert_eq!(record(&bytes, 2), [0; 32]);
        assert_eq!(scrub.scrub([SetSlot::Image(5)]), 0);

        // No-op rewrite on overflow slot indices and empty slots.
        let high = SetSlot::Image(u32::MAX);
        for _ in 0..8 {
            scrub.set(heap(0), 3, Some(high), Some(mem));
        }
        assert!(matches!(
            scrub.reverse.overflow.get(&high),
            Some(SmallRecordSet::Inline { len: 1, .. })
        ));
        scrub.set(heap(0), 4, None, Some(mem));
        scrub.set(heap(0), 4, Some(SetSlot::Sampler(9)), Some(mem));
        assert_eq!(scrub.scrub([high]), 1);
        assert_eq!(record(&bytes, 3), [0; 32]);
    }

    #[test]
    fn overwrite_chain_image_to_storage_to_none() {
        let mut bytes = memory();
        let mut scrub = Scrub::default();
        let mem = mapped(&mut bytes);

        scrub.set(heap(0), 5, Some(SetSlot::Image(10)), Some(mem));
        assert_eq!(scrub.slot_of(heap(0), 5), Some(SetSlot::Image(10)));

        scrub.set(heap(0), 5, Some(SetSlot::Image(11)), Some(mem));
        assert_eq!(scrub.slot_of(heap(0), 5), Some(SetSlot::Image(11)));
        assert_eq!(scrub.scrub([SetSlot::Image(10)]), 0);
        assert_eq!(record(&bytes, 5), [6; 32]);

        scrub.set(heap(0), 5, Some(SetSlot::StorageImage(11)), Some(mem));
        assert_eq!(scrub.slot_of(heap(0), 5), Some(SetSlot::StorageImage(11)));
        assert_eq!(scrub.scrub([SetSlot::Image(11)]), 0);
        assert_eq!(record(&bytes, 5), [6; 32]);

        scrub.set(heap(0), 5, None, Some(mem));
        assert_eq!(scrub.slot_of(heap(0), 5), None);
        assert_eq!(scrub.scrub([SetSlot::StorageImage(11)]), 0);
        assert_eq!(record(&bytes, 5), [6; 32]);

        // Re-registering and scrubbing the storage slot zeroes record 5.
        scrub.set(heap(0), 5, Some(SetSlot::StorageImage(11)), Some(mem));
        assert_eq!(scrub.scrub([SetSlot::StorageImage(11)]), 1);
        assert_eq!(record(&bytes, 5), [0; 32]);
    }

    #[test]
    fn small_record_set_promotes_demotes_with_hysteresis_and_scrubs_many() {
        let (mut a, mut b) = (memory(), memory());
        let mut scrub = Scrub::default();
        let (ma, mb) = (mapped(&mut a), mapped(&mut b));
        let slot = SetSlot::Image(7);

        let refs = [
            (heap(0), 0, ma),
            (heap(0), 1, ma),
            (heap(0), 2, ma),
            (heap(0), 3, ma),
            (heap(1), 4, mb),
            (heap(1), 5, mb),
        ];

        for &(h, r, m) in &refs[..4] {
            scrub.set(h, r, Some(slot), Some(m));
        }
        assert!(matches!(
            scrub.reverse.image_pages[0].as_ref().unwrap().slots[7],
            SmallRecordSet::Inline { len: 4, .. }
        ));

        // 5th record promotes to Many.
        scrub.set(refs[4].0, refs[4].1, Some(slot), Some(refs[4].2));
        scrub.set(refs[5].0, refs[5].1, Some(slot), Some(refs[5].2));
        assert!(matches!(
            scrub.reverse.image_pages[0].as_ref().unwrap().slots[7],
            SmallRecordSet::Many(_)
        ));

        // Removing down to 4 and 3 stays Many due to hysteresis (demote at <= 2).
        scrub.set(refs[5].0, refs[5].1, None, Some(refs[5].2));
        scrub.set(refs[4].0, refs[4].1, None, Some(refs[4].2));
        scrub.set(refs[3].0, refs[3].1, None, Some(refs[3].2));
        assert!(matches!(
            scrub.reverse.image_pages[0].as_ref().unwrap().slots[7],
            SmallRecordSet::Many(_)
        ));

        // Removing down to 2 demotes back to Inline.
        scrub.set(refs[2].0, refs[2].1, None, Some(refs[2].2));
        assert!(matches!(
            scrub.reverse.image_pages[0].as_ref().unwrap().slots[7],
            SmallRecordSet::Inline { len: 2, .. }
        ));

        // Removing remaining entries empties and recycles the reverse page.
        scrub.set(refs[1].0, refs[1].1, None, Some(refs[1].2));
        scrub.set(refs[0].0, refs[0].1, None, Some(refs[0].2));
        assert!(scrub.reverse.image_pages[0].is_none());

        // Scrubbing directly from Many zeroes all 6 records across both heaps.
        for &(h, r, m) in &refs {
            scrub.set(h, r, Some(slot), Some(m));
        }
        assert_eq!(scrub.scrub([slot]), 6);
        for r in 0..4 {
            assert_eq!(record(&a, r), [0; 32]);
        }
        for r in 4..6 {
            assert_eq!(record(&b, r), [0; 32]);
        }
    }

    #[test]
    fn high_slot_and_record_indices_use_overflow_and_preserve_other_heaps() {
        let (mut a, mut b) = (memory(), memory());
        let mut scrub = Scrub::default();
        let (ma, mb) = (mapped(&mut a), mapped(&mut b));

        let edge_slots = [
            SetSlot::Image(PACKED_MAX_DIRECT_SLOT),
            SetSlot::Image(PACKED_MAX_DIRECT_SLOT + 1),
            SetSlot::Image(u32::MAX - 1),
            SetSlot::Image(u32::MAX),
            SetSlot::StorageImage(PACKED_MAX_DIRECT_SLOT),
            SetSlot::StorageImage(PACKED_MAX_DIRECT_SLOT + 1),
            SetSlot::StorageImage(u32::MAX),
        ];

        for (i, &slot) in edge_slots.iter().enumerate() {
            scrub.set(heap(0), i as u32, Some(slot), Some(ma));
            assert_eq!(scrub.slot_of(heap(0), i as u32), Some(slot));
        }
        // Transition overflow -> direct -> overflow -> None.
        scrub.set(heap(0), 3, Some(SetSlot::Image(12)), Some(ma));
        assert_eq!(scrub.slot_of(heap(0), 3), Some(SetSlot::Image(12)));
        scrub.set(heap(0), 3, Some(SetSlot::StorageImage(u32::MAX)), Some(ma));
        assert_eq!(
            scrub.slot_of(heap(0), 3),
            Some(SetSlot::StorageImage(u32::MAX))
        );

        // High record index beyond DIRECT_PAGE_CAP * PAGE_SIZE.
        let high_rec = (DIRECT_PAGE_CAP * PAGE_SIZE) as u32 + 7;
        scrub.set(heap(0), high_rec, Some(SetSlot::Image(u32::MAX)), None);
        scrub.set(heap(1), 0, Some(SetSlot::Image(u32::MAX)), Some(mb));
        assert_eq!(
            scrub.slot_of(heap(0), high_rec),
            Some(SetSlot::Image(u32::MAX))
        );

        // forget_heap(0) removes all direct + overflow entries of heap 0, keeping heap 1.
        scrub.forget_heap(heap(0));
        scrub.forget_heap(heap(99)); // unknown heap no-op
        assert_eq!(scrub.slot_of(heap(0), high_rec), None);
        assert_eq!(scrub.slot_of(heap(0), 3), None);
        assert_eq!(scrub.slot_of(heap(1), 0), Some(SetSlot::Image(u32::MAX)));
        assert_eq!(scrub.scrub([SetSlot::Image(u32::MAX)]), 1);
        assert_eq!(record(&b, 0), [0; 32]);
        assert_eq!(record(&a, 3), [4; 32]);
    }

    #[test]
    fn batch_registration_updates_memory_once_and_preserves_on_none() {
        let mut bytes = memory();
        let mut scrub = Scrub::default();
        let mem = mapped(&mut bytes);

        {
            let mut batch = scrub.begin_heap(heap(2), Some(mem));
            batch.set(1, Some(SetSlot::Image(4)));
            batch.set(2, Some(SetSlot::StorageImage(4)));
            batch.set(2, Some(SetSlot::StorageImage(4))); // no-op
            batch.set(3, Some(SetSlot::Sampler(0))); // ignored
        }
        // Re-opening batch with memory = None must not erase registered mapping.
        {
            let mut batch = scrub.begin_heap(heap(2), None);
            batch.set(5, Some(SetSlot::Image(4)));
        }
        let view = scrub.heap_view(heap(2));
        assert_eq!(view.slot_of(1), Some(SetSlot::Image(4)));
        assert_eq!(view.slot_of(2), Some(SetSlot::StorageImage(4)));
        assert_eq!(view.slot_of(3), None);
        assert_eq!(view.slot_of(5), Some(SetSlot::Image(4)));

        assert_eq!(scrub.scrub([SetSlot::Image(4)]), 2);
        assert_eq!(record(&bytes, 1), [0; 32]);
        assert_eq!(record(&bytes, 5), [0; 32]);
        assert_eq!(record(&bytes, 2), [3; 32]);

        scrub.clear();
        assert_eq!(scrub.scrub([SetSlot::StorageImage(4)]), 0);
    }
}
