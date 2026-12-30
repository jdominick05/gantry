//! The device address ranges of buffers released lately, so that the report on a lost device can
//! say whether a fault address points into a buffer that is gone. The same for the memory blocks
//! those buffers sit in: a block's range is a buffer's address less its offset, and a block
//! reaches beyond the buffers it has held.
//!
//! Kept always: a release costs one lock and one entry of a ring.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Releases remembered.
const KEPT: usize = 16 * 1024;

/// Freed blocks remembered.
const BLOCKS_KEPT: usize = 4 * 1024;

/// The device address range of one memory object that buffers are bound in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub(crate) base: u64,
    pub(crate) size: u64,
    /// A heap of the caller's, not a block of the host's own.
    pub(crate) heap: bool,
    /// The newest submission made before it was freed, once it is.
    pub(crate) freed_after: Option<u64>,
}

#[derive(Default)]
struct Blocks {
    /// By the memory object's handle.
    live: HashMap<u64, Block>,
    freed: VecDeque<Block>,
}

/// What kind of memory a released buffer had.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetiredKind {
    /// The host's own memory, not mapped.
    Device,
    /// The host's own memory, mapped for the CPU.
    Mapped,
    /// Memory of the caller's, imported.
    Imported,
    /// A buffer placed in a heap of the caller's.
    Placed,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Retired {
    pub(crate) address: u64,
    pub(crate) size: u64,
    pub(crate) kind: RetiredKind,
    /// The newest submission made before the release.
    pub(crate) after_submission: u64,
    pub(crate) when: Instant,
}

/// What the ring holds about one address.
pub(crate) struct Found {
    /// The newest releases whose range holds the address.
    pub(crate) holding: Vec<Retired>,
    /// Releases in the ring, and whether older ones have fallen out of it.
    pub(crate) kept: usize,
    pub(crate) wrapped: bool,
}

#[derive(Default)]
pub(crate) struct RetiredRanges {
    ring: Mutex<(VecDeque<Retired>, bool)>,
    blocks: Mutex<Blocks>,
    submitted: AtomicU64,
}

impl RetiredRanges {
    /// Releases from now on come after submission `value`.
    pub(crate) fn note_submitted(&self, value: u64) {
        self.submitted.fetch_max(value, Ordering::Relaxed);
    }

    pub(crate) fn note(&self, address: u64, size: u64, kind: RetiredKind) {
        if address == 0 || size == 0 {
            return;
        }
        let entry = Retired {
            address,
            size,
            kind,
            after_submission: self.submitted.load(Ordering::Relaxed),
            when: Instant::now(),
        };
        let mut ring = self
            .ring
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if ring.0.len() == KEPT {
            ring.0.pop_front();
            ring.1 = true;
        }
        ring.0.push_back(entry);
    }

    fn blocks(&self) -> std::sync::MutexGuard<'_, Blocks> {
        self.blocks
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// A buffer is bound in `memory`, which begins at device address `base`. `size` is asked
    /// only for a memory object not seen before.
    pub(crate) fn note_block(
        &self,
        memory: u64,
        base: u64,
        heap: bool,
        size: impl FnOnce() -> Option<u64>,
    ) {
        if base == 0 || self.blocks().live.contains_key(&memory) {
            return;
        }
        // Not under the lock: the caller's own lock may be taken to answer.
        let Some(size) = size() else {
            return;
        };
        let block = Block {
            base,
            size,
            heap,
            freed_after: None,
        };
        self.blocks().live.insert(memory, block);
    }

    /// `memory` is freed. One that never held an addressed buffer is not known here.
    pub(crate) fn free_block(&self, memory: u64) {
        let submitted = self.submitted.load(Ordering::Relaxed);
        let mut blocks = self.blocks();
        let Some(mut block) = blocks.live.remove(&memory) else {
            return;
        };
        block.freed_after = Some(submitted);
        if blocks.freed.len() == BLOCKS_KEPT {
            blocks.freed.pop_front();
        }
        blocks.freed.push_back(block);
    }

    /// The report's lines on the blocks, live and freed, that hold `address`.
    pub(crate) fn block_lines(&self, index: usize, address: u64) -> Vec<String> {
        let blocks = self.blocks();
        let holds = |b: &&Block| address >= b.base && address - b.base < b.size;
        let line = |b: &Block| {
            let what = if b.heap { "heap" } else { "block" };
            let state = b.freed_after.map_or_else(
                || "in a live".to_owned(),
                |after| format!("in a {what} freed after submission {after}:"),
            );
            let kind = if b.freed_after.is_none() {
                what
            } else {
                "range"
            };
            format!(
                "[vk-fault]   addr[{index}] {state} {kind} base={:#018x} size={:#x} (INSIDE +{:#x})",
                b.base,
                b.size,
                address - b.base
            )
        };
        let mut lines: Vec<String> = blocks.live.values().filter(holds).map(line).collect();
        lines.extend(blocks.freed.iter().rev().filter(holds).take(4).map(line));
        if lines.is_empty() {
            lines.push(format!(
                "[vk-fault]   addr[{index}] in no buffer block ({} live, {} freed kept)",
                blocks.live.len(),
                blocks.freed.len()
            ));
        }
        lines
    }

    /// The newest `limit` releases whose range holds `address`.
    pub(crate) fn find(&self, address: u64, limit: usize) -> Found {
        let ring = self
            .ring
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        Found {
            holding: ring
                .0
                .iter()
                .rev()
                .filter(|r| address >= r.address && address - r.address < r.size)
                .take(limit)
                .copied()
                .collect(),
            kept: ring.0.len(),
            wrapped: ring.1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_released_range_is_found_by_an_address_inside_it_newest_first() {
        let ranges = RetiredRanges::default();
        ranges.note_submitted(3);
        ranges.note(0x1000, 0x100, RetiredKind::Device);
        ranges.note_submitted(9);
        ranges.note(0x1000, 0x200, RetiredKind::Imported);
        ranges.note(0x2000, 0x100, RetiredKind::Placed);
        ranges.note(0, 0x100, RetiredKind::Device);

        let found = ranges.find(0x1080, 4);
        assert_eq!(found.kept, 3, "an address of 0 is not a range");
        assert!(!found.wrapped);
        let seen: Vec<_> = found
            .holding
            .iter()
            .map(|r| (r.size, r.kind, r.after_submission))
            .collect();
        assert_eq!(
            seen,
            [
                (0x200, RetiredKind::Imported, 9),
                (0x100, RetiredKind::Device, 3)
            ]
        );
        assert_eq!(
            ranges.find(0x1100, 4).holding.len(),
            1,
            "past the first end"
        );
        assert!(ranges.find(0x1200, 4).holding.is_empty());
        assert_eq!(ranges.find(0x1000, 1).holding.len(), 1);
    }

    #[test]
    fn a_block_is_found_by_an_address_beyond_its_buffers_before_and_after_it_is_freed() {
        let ranges = RetiredRanges::default();
        ranges.note_block(7, 0x10_0000, false, || Some(0x4000));
        ranges.note_block(7, 0x10_0000, false, || panic!("asked once"));
        ranges.note_block(8, 0x20_0000, true, || Some(0x1000));
        ranges.note_block(9, 0, false, || panic!("no address"));
        let live = ranges.block_lines(0, 0x10_3000);
        assert_eq!(live.len(), 1, "{live:?}");
        assert!(
            live[0]
                .contains("in a live block base=0x0000000000100000 size=0x4000 (INSIDE +0x3000)"),
            "{live:?}"
        );
        assert!(ranges.block_lines(0, 0x20_0800)[0].contains("in a live heap"));
        ranges.note_submitted(5);
        ranges.free_block(7);
        ranges.free_block(1234);
        let freed = ranges.block_lines(1, 0x10_3000);
        assert!(
            freed[0].contains("addr[1] in a block freed after submission 5:"),
            "{freed:?}"
        );
        assert_eq!(
            ranges.block_lines(1, 0x10_4000),
            ["[vk-fault]   addr[1] in no buffer block (1 live, 1 freed kept)"]
        );
    }

    #[test]
    fn the_ring_says_when_older_releases_have_left_it() {
        let ranges = RetiredRanges::default();
        for index in 0..=KEPT as u64 {
            ranges.note(0x1000 + index * 16, 16, RetiredKind::Device);
        }
        let found = ranges.find(0x1000, 4);
        assert_eq!((found.kept, found.wrapped), (KEPT, true));
        assert!(found.holding.is_empty());
    }
}
