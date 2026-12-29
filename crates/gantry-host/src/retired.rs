//! The device address ranges of buffers released lately, so that the report on a lost device can
//! say whether a fault address points into a buffer that is gone.
//!
//! Kept always: a release costs one lock and one entry of a ring.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Releases remembered.
const KEPT: usize = 16 * 1024;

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
