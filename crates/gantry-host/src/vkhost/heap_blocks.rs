//! The record blocks a heap call holds when it does not exclude the others.
//!
//! A write or a copy under the heaps lock shared holds the blocks its ranges
//! lie in, written ranges for writing and read ranges for reading, all of them
//! until it has stored its records and put their bytes in memory. They are
//! taken in ascending (heap, block) order, so two calls never wait for each
//! other. Every other reader of a record takes one block's lock at a time and
//! holds nothing that a holder of blocks waits for, apart from the texture
//! table shared, which a heap call takes before any block.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{RwLockReadGuard, RwLockWriteGuard};

use gantry_host_api::descriptor::DescriptorRange;
use gantry_host_api::{DescriptorHeapId, GpuResult};

use super::heaps::{BlockData, Heaps, Names, Record, RECORD_BLOCK};

/// Up to this many held blocks are searched linearly before binary search.
const LINEAR_SEARCH_LIMIT: usize = 4;

enum Block<'a> {
    Read(RwLockReadGuard<'a, BlockData>),
    Write {
        data: RwLockWriteGuard<'a, BlockData>,
        validated_tex_epoch: &'a AtomicU64,
    },
}

impl Block<'_> {
    fn data(&self) -> &BlockData {
        match self {
            Self::Read(held) => held,
            Self::Write { data, .. } => data,
        }
    }

    fn records(&self) -> &[Option<Record>] {
        &self.data().records
    }
}

enum HeldBlocks<'a> {
    Empty,
    One((u32, usize), Block<'a>),
    /// Sorted ascending by `(heap_index, block)`.
    Two(((u32, usize), Block<'a>), ((u32, usize), Block<'a>)),
    /// Sorted ascending by `(heap_index, block)`.
    Many(Vec<((u32, usize), Block<'a>)>),
}

impl<'a> HeldBlocks<'a> {
    fn get(&self, key: (u32, usize)) -> Option<&Block<'a>> {
        match self {
            Self::Empty => None,
            Self::One(only, block) => (*only == key).then_some(block),
            Self::Two(a, b) => {
                if a.0 == key {
                    Some(&a.1)
                } else if b.0 == key {
                    Some(&b.1)
                } else {
                    None
                }
            }
            Self::Many(blocks) => find_sorted(blocks, key).map(|pos| &blocks[pos].1),
        }
    }

    fn get_mut(&mut self, key: (u32, usize)) -> Option<&mut Block<'a>> {
        match self {
            Self::Empty => None,
            Self::One(only, block) => (*only == key).then_some(block),
            Self::Two(a, b) => {
                if a.0 == key {
                    Some(&mut a.1)
                } else if b.0 == key {
                    Some(&mut b.1)
                } else {
                    None
                }
            }
            Self::Many(blocks) => find_sorted(blocks, key).map(|pos| &mut blocks[pos].1),
        }
    }
}

fn find_sorted<T>(entries: &[((u32, usize), T)], key: (u32, usize)) -> Option<usize> {
    if entries.len() <= LINEAR_SEARCH_LIMIT {
        entries.iter().position(|(k, _)| *k == key)
    } else {
        entries.binary_search_by_key(&key, |(k, _)| *k).ok()
    }
}

/// The blocks one call holds.
pub(crate) struct Blocks<'a> {
    held: HeldBlocks<'a>,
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
        // Fast-path empty, single-block, and two-block calls with zero heap allocations.
        let mut first: Option<((u32, usize), DescriptorHeapId, bool)> = None;
        let mut second: Option<((u32, usize), DescriptorHeapId, bool)> = None;
        let mut wanted: Vec<((u32, usize), DescriptorHeapId, bool)> = Vec::new();
        for (ranges, write) in [(reads, false), (writes, true)] {
            for range in ranges {
                let heap_index = range.heap.index();
                for (block, ..) in parts(range) {
                    let key = (heap_index, block);
                    if !wanted.is_empty() {
                        wanted.push((key, range.heap, write));
                        continue;
                    }
                    match (first, second) {
                        (None, _) => first = Some((key, range.heap, write)),
                        (Some((k0, h0, w0)), _) if k0 == key => {
                            first = Some((k0, h0, w0 | write));
                        }
                        (Some(_), None) => second = Some((key, range.heap, write)),
                        (Some(_), Some((k1, h1, w1))) if k1 == key => {
                            second = Some((k1, h1, w1 | write));
                        }
                        (Some(e0), Some(e1)) => {
                            wanted.push(e0);
                            wanted.push(e1);
                            wanted.push((key, range.heap, write));
                            first = None;
                            second = None;
                        }
                    }
                }
            }
        }
        let acquire = |key: (u32, usize), heap: DescriptorHeapId, write: bool| -> GpuResult<_> {
            let block = self.get(heap)?.record_block(key.1);
            let taken = if write {
                Block::Write {
                    data: block.data.write().unwrap_or_else(|p| p.into_inner()),
                    validated_tex_epoch: &block.validated_tex_epoch,
                }
            } else {
                Block::Read(block.read_data())
            };
            Ok((key, taken))
        };
        if let (Some(mut e0), Some(mut e1)) = (first, second) {
            if e0.0 > e1.0 {
                std::mem::swap(&mut e0, &mut e1);
            }
            let a = acquire(e0.0, e0.1, e0.2)?;
            let b = acquire(e1.0, e1.1, e1.2)?;
            return Ok(Blocks {
                held: HeldBlocks::Two(a, b),
            });
        }
        if let Some((key, heap, write)) = first {
            let (key, taken) = acquire(key, heap, write)?;
            return Ok(Blocks {
                held: HeldBlocks::One(key, taken),
            });
        }
        if wanted.is_empty() {
            return Ok(Blocks {
                held: HeldBlocks::Empty,
            });
        }
        // Ascending `(heap_index, block)` order avoids lock-order deadlocks.
        wanted.sort_unstable_by_key(|&(key, ..)| key);
        let mut out = 0usize;
        for i in 1..wanted.len() {
            if wanted[i].0 == wanted[out].0 {
                wanted[out].2 |= wanted[i].2;
            } else {
                out += 1;
                wanted[out] = wanted[i];
            }
        }
        wanted.truncate(out + 1);
        let mut held = Vec::with_capacity(wanted.len());
        for (key, heap, write) in wanted {
            held.push(acquire(key, heap, write)?);
        }
        Ok(Blocks {
            held: HeldBlocks::Many(held),
        })
    }
}

impl Blocks<'_> {
    /// The records of `range`, whose blocks are held.
    #[cfg(test)]
    pub(crate) fn records(&self, range: &DescriptorRange) -> Vec<Option<Record>> {
        let mut records = vec![None; range.count as usize];
        self.copy_into(range, &mut records);
        records
    }

    /// Copy the records of `range` (whose blocks are held) into `out`.
    /// `out.len()` must equal `range.count as usize`.
    pub(crate) fn copy_into(&self, range: &DescriptorRange, out: &mut [Option<Record>]) {
        debug_assert_eq!(out.len(), range.count as usize);
        let mut rest = out;
        for (block, first, count) in parts(range) {
            let held = self
                .held
                .get((range.heap.index(), block))
                .expect("the range's blocks are held");
            let (part, after) = rest.split_at_mut(count);
            part.copy_from_slice(&held.records()[first..][..count]);
            rest = after;
        }
    }

    /// Whether any slot of `range` (whose blocks are held) currently holds a
    /// texture record (T#). Allocates nothing.
    pub(crate) fn has_texture(&self, range: &DescriptorRange) -> bool {
        parts(range).any(|(block, first, count)| {
            let held = self
                .held
                .get((range.heap.index(), block))
                .expect("the range's blocks are held");
            let data = held.data();
            if data.non_buffer_count == 0 {
                return false;
            }
            data.records[first..][..count]
                .iter()
                .flatten()
                .any(|record| matches!(record.names, Names::Texture(_)))
        })
    }

    /// Whether any slot of `range` (whose blocks are held) currently holds a
    /// non-buffer record (a T# or an S#). Allocates nothing.
    pub(crate) fn has_non_buffer(&self, range: &DescriptorRange) -> bool {
        parts(range).any(|(block, first, count)| {
            let held = self
                .held
                .get((range.heap.index(), block))
                .expect("the range's blocks are held");
            let data = held.data();
            if data.non_buffer_count == 0 {
                return false;
            }
            if first == 0 && count == data.records.len() {
                return true;
            }
            data.records[first..][..count]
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
        for (block, in_block, count) in parts(&range) {
            let Some(Block::Write {
                data,
                validated_tex_epoch,
            }) = self.held.get_mut((heap.index(), block))
            else {
                panic!("the range's blocks are held for writing");
            };
            validated_tex_epoch.store(0, Ordering::Release);
            let (part, after) = rest.split_at(count);
            for (offset, &src) in part.iter().enumerate() {
                data.replace_slot(in_block + offset, src);
            }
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
            let Some(Block::Write {
                data,
                validated_tex_epoch,
            }) = self.held.get_mut((heap.index(), block))
            else {
                panic!("the range's blocks are held for writing");
            };
            validated_tex_epoch.store(0, Ordering::Release);
            let (part, after) = rest.split_at(count);
            for (offset, &src) in part.iter().enumerate() {
                let old = data.replace_slot(in_block + offset, src);
                on_slot(slot, old);
                slot += 1;
            }
            rest = after;
        }
    }
}
