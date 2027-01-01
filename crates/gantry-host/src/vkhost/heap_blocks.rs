//! The record blocks a heap call holds when it does not exclude the others.
//!
//! A write or a copy under the heaps lock shared holds the blocks its ranges
//! lie in, written ranges for writing and read ranges for reading, all of them
//! until it has stored its records and put their bytes in memory. They are
//! taken in ascending (heap, block) order, so two calls never wait for each
//! other. Every other reader of a record takes one block's lock at a time and
//! holds nothing that a holder of blocks waits for, apart from the texture
//! table shared, which a heap call takes before any block.

use std::collections::BTreeMap;
use std::sync::{RwLockReadGuard, RwLockWriteGuard};

use gantry_host_api::descriptor::DescriptorRange;
use gantry_host_api::{DescriptorHeapId, GpuResult};

use super::heaps::{Heaps, Names, Record, RECORD_BLOCK};

enum Block<'a> {
    Read(RwLockReadGuard<'a, Box<[Option<Record>]>>),
    Write(RwLockWriteGuard<'a, Box<[Option<Record>]>>),
}

impl Block<'_> {
    fn records(&self) -> &[Option<Record>] {
        match self {
            Self::Read(held) => held,
            Self::Write(held) => held,
        }
    }
}

/// The blocks one call holds.
pub(crate) struct Blocks<'a> {
    held: BTreeMap<(u32, usize), Block<'a>>,
}

/// The blocks of `range`, and each one's part of it: the block, the first slot
/// inside the block and the slots.
fn parts(range: &DescriptorRange) -> impl Iterator<Item = (usize, usize, usize)> {
    let (mut slot, end) = (range.first as usize, range.end() as usize);
    std::iter::from_fn(move || {
        (slot < end).then(|| {
            let block = slot / RECORD_BLOCK;
            let next = ((block + 1) * RECORD_BLOCK).min(end);
            let part = (block, slot % RECORD_BLOCK, next - slot);
            slot = next;
            part
        })
    })
}

impl<B> Heaps<B> {
    /// Hold the blocks of `writes` for writing and those of `reads` for
    /// reading; a block in both is held for writing. The caller has checked
    /// that every range lies inside its heap.
    pub(crate) fn blocks(
        &self,
        reads: &[DescriptorRange],
        writes: &[DescriptorRange],
    ) -> GpuResult<Blocks<'_>> {
        let mut wanted: BTreeMap<(u32, usize), (DescriptorHeapId, bool)> = BTreeMap::new();
        for (ranges, write) in [(reads, false), (writes, true)] {
            for range in ranges {
                for (block, ..) in parts(range) {
                    wanted
                        .entry((range.heap.index(), block))
                        .or_insert((range.heap, false))
                        .1 |= write;
                }
            }
        }
        let mut held = BTreeMap::new();
        for ((index, block), (heap, write)) in wanted {
            let lock = self.get(heap)?.record_block(block);
            let taken = if write {
                Block::Write(lock.write().unwrap_or_else(|p| p.into_inner()))
            } else {
                Block::Read(lock.read().unwrap_or_else(|p| p.into_inner()))
            };
            held.insert((index, block), taken);
        }
        Ok(Blocks { held })
    }
}

impl Blocks<'_> {
    /// The records of `range`, whose blocks are held.
    pub(crate) fn records(&self, range: &DescriptorRange) -> Vec<Option<Record>> {
        let mut records = Vec::with_capacity(range.count as usize);
        for (block, first, count) in parts(range) {
            let held = self.held.get(&(range.heap.index(), block));
            let held = held.expect("the range's blocks are held");
            records.extend_from_slice(&held.records()[first..][..count]);
        }
        records
    }

    /// Whether any slot of `range` (whose blocks are held) currently holds a
    /// non-buffer record (a T# or an S#). Allocates nothing.
    pub(crate) fn has_non_buffer(&self, range: &DescriptorRange) -> bool {
        parts(range).any(|(block, first, count)| {
            let held = self
                .held
                .get(&(range.heap.index(), block))
                .expect("the range's blocks are held");
            held.records()[first..][..count]
                .iter()
                .flatten()
                .any(|record| record.names != Names::Buffer)
        })
    }

    /// Store `records` from slot `first` of `heap`, whose blocks are held for
    /// writing.
    pub(crate) fn store(&mut self, heap: DescriptorHeapId, first: u32, records: &[Option<Record>]) {
        let range = DescriptorRange::new(heap, first, records.len() as u32);
        let mut rest = records;
        for (block, first, count) in parts(&range) {
            let Some(Block::Write(held)) = self.held.get_mut(&(heap.index(), block)) else {
                panic!("the range's blocks are held for writing");
            };
            let (part, after) = rest.split_at(count);
            held[first..][..count].copy_from_slice(part);
            rest = after;
        }
    }

    /// Store `records` from slot `first` of `heap`, whose blocks are held for
    /// writing, invoking `on_slot(slot, old)` for each overwritten slot.
    pub(crate) fn store_with(
        &mut self,
        heap: DescriptorHeapId,
        first: u32,
        records: &[Option<Record>],
        mut on_slot: impl FnMut(u32, Option<Record>),
    ) {
        let range = DescriptorRange::new(heap, first, records.len() as u32);
        let mut rest = records;
        let mut slot = first;
        for (block, in_block, count) in parts(&range) {
            let Some(Block::Write(held)) = self.held.get_mut(&(heap.index(), block)) else {
                panic!("the range's blocks are held for writing");
            };
            let (part, after) = rest.split_at(count);
            for (dst, &src) in held[in_block..][..count].iter_mut().zip(part) {
                let old = std::mem::replace(dst, src);
                on_slot(slot, old);
                slot += 1;
            }
            rest = after;
        }
    }
}
