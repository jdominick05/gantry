//! Live GPU buffer virtual address registry for [`crate::resources::Allocator`]
//! and [`crate::vkhost::VkHost`].
//!
//! Tracks every buffer that has a GPU device address — caller buffers, placed
//! buffers, imported host buffers, and host-internal buffers such as
//! shader-visible descriptor heaps, static sampler tables, staging buffers, and
//! descriptor-buffer sets — from the moment its device address is queried until
//! `vkDestroyBuffer` actually runs.
//!
//! Lock ordering: pure leaf lock. Never acquires any other host or allocator
//! lock while held, and [`BufferAddressRegistry::generation`] is a single
//! atomic load.

use std::collections::btree_map::Entry;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use gantry_host_api::loss::{BufferAddressRange, BufferAddressRanges};

#[derive(Default)]
struct State {
    generation: u64,
    /// Reference-counted `(base, size)` pairs so aliased placed buffers
    /// sharing a base address (with equal or different sizes) coexist without
    /// overwriting each other.
    entries: BTreeMap<(u64, u64), usize>,
}

/// Thread-safe registry of live GPU buffer address ranges with a lock-free
/// monotonic generation counter.
#[derive(Default)]
pub(crate) struct BufferAddressRegistry {
    /// Published generation for lock-free [`Self::generation`] reads.
    ///
    /// Always written with [`Ordering::Release`] while holding `state` and
    /// strictly after `state.entries` is updated, so:
    /// - concurrent mutators never publish generations out of order;
    /// - any reader observing `g` via [`Ordering::Acquire`] and then calling
    ///   [`Self::snapshot`] sees a snapshot at generation `>= g`;
    /// - any reader observing `snap.generation` via [`Self::snapshot`] and then
    ///   calling [`Self::generation`] sees `>= snap.generation`.
    generation: AtomicU64,
    state: Mutex<State>,
}

impl BufferAddressRegistry {
    /// Register a live buffer range `(base, size)`.
    ///
    /// Ignores a zero base address or zero size.
    pub(crate) fn register(&self, base: u64, size: u64) {
        if base == 0 || size == 0 {
            return;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        *state.entries.entry((base, size)).or_insert(0) += 1;
        state.generation = state.generation.wrapping_add(1);
        self.generation.store(state.generation, Ordering::Release);
    }

    /// Unregister one live buffer range `(base, size)` when its `VkBuffer` is
    /// destroyed.
    ///
    /// Returns `true` if a matching entry was present (decrementing its count
    /// or removing it and advancing the generation), or `false` if absent.
    pub(crate) fn unregister(&self, base: u64, size: u64) -> bool {
        if base == 0 || size == 0 {
            return false;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match state.entries.entry((base, size)) {
            Entry::Occupied(mut occupied) => {
                if *occupied.get() > 1 {
                    *occupied.get_mut() -= 1;
                } else {
                    occupied.remove();
                }
                state.generation = state.generation.wrapping_add(1);
                self.generation.store(state.generation, Ordering::Release);
                true
            }
            Entry::Vacant(_) => false,
        }
    }

    /// Current generation counter, read with a single atomic load.
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Consistent snapshot of the current generation and every live buffer
    /// range.
    pub(crate) fn snapshot(&self) -> BufferAddressRanges {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let ranges = state
            .entries
            .keys()
            .map(|&(base, size)| BufferAddressRange { base, size })
            .collect();
        BufferAddressRanges {
            generation: state.generation,
            ranges,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::thread;

    use super::*;

    fn range(base: u64, size: u64) -> BufferAddressRange {
        BufferAddressRange { base, size }
    }

    #[test]
    fn create_and_destroy_update_ranges_and_generation() {
        let reg = BufferAddressRegistry::default();
        assert_eq!(reg.generation(), 0);
        assert_eq!(reg.snapshot(), BufferAddressRanges::default());

        // Zero base or zero size is ignored and leaves generation unchanged.
        reg.register(0, 0x100);
        reg.register(0x1000, 0);
        assert_eq!(reg.generation(), 0);
        assert!(reg.snapshot().ranges.is_empty());
        assert!(!reg.unregister(0x1000, 0x100));
        assert_eq!(reg.generation(), 0);

        reg.register(0x1000, 0x100);
        assert_eq!(reg.generation(), 1);
        assert_eq!(
            reg.snapshot(),
            BufferAddressRanges {
                generation: 1,
                ranges: vec![range(0x1000, 0x100)],
            }
        );

        reg.register(0x2000, 0x200);
        assert_eq!(reg.generation(), 2);
        assert_eq!(
            reg.snapshot(),
            BufferAddressRanges {
                generation: 2,
                ranges: vec![range(0x1000, 0x100), range(0x2000, 0x200)],
            }
        );

        assert!(reg.unregister(0x1000, 0x100));
        assert_eq!(reg.generation(), 3);
        assert_eq!(
            reg.snapshot(),
            BufferAddressRanges {
                generation: 3,
                ranges: vec![range(0x2000, 0x200)],
            }
        );

        // Removing an already-removed entry is a no-op.
        assert!(!reg.unregister(0x1000, 0x100));
        assert_eq!(reg.generation(), 3);

        assert!(reg.unregister(0x2000, 0x200));
        assert_eq!(reg.generation(), 4);
        assert_eq!(
            reg.snapshot(),
            BufferAddressRanges {
                generation: 4,
                ranges: Vec::new(),
            }
        );
    }

    #[test]
    fn alias_with_same_base_and_same_size_counts_entries() {
        let reg = BufferAddressRegistry::default();
        reg.register(0x4000, 0x1000);
        reg.register(0x4000, 0x1000);
        assert_eq!(reg.generation(), 2);
        assert_eq!(
            reg.snapshot(),
            BufferAddressRanges {
                generation: 2,
                ranges: vec![range(0x4000, 0x1000)],
            }
        );

        // First destroy leaves the second alias live.
        assert!(reg.unregister(0x4000, 0x1000));
        assert_eq!(reg.generation(), 3);
        assert_eq!(
            reg.snapshot(),
            BufferAddressRanges {
                generation: 3,
                ranges: vec![range(0x4000, 0x1000)],
            }
        );

        // Second destroy removes the range.
        assert!(reg.unregister(0x4000, 0x1000));
        assert_eq!(reg.generation(), 4);
        assert!(reg.snapshot().ranges.is_empty());
        assert!(!reg.unregister(0x4000, 0x1000));
        assert_eq!(reg.generation(), 4);
    }

    #[test]
    fn alias_with_same_base_and_different_sizes_keeps_both() {
        let reg = BufferAddressRegistry::default();
        reg.register(0x8000, 0x1000);
        reg.register(0x8000, 0x4000);
        assert_eq!(reg.generation(), 2);
        assert_eq!(
            reg.snapshot(),
            BufferAddressRanges {
                generation: 2,
                ranges: vec![range(0x8000, 0x1000), range(0x8000, 0x4000)],
            }
        );

        // Removing the larger alias keeps the smaller one.
        assert!(reg.unregister(0x8000, 0x4000));
        assert_eq!(reg.generation(), 3);
        assert_eq!(
            reg.snapshot(),
            BufferAddressRanges {
                generation: 3,
                ranges: vec![range(0x8000, 0x1000)],
            }
        );

        // Re-adding the larger alias and removing the smaller keeps the larger.
        reg.register(0x8000, 0x4000);
        assert!(reg.unregister(0x8000, 0x1000));
        assert_eq!(reg.generation(), 5);
        assert_eq!(
            reg.snapshot(),
            BufferAddressRanges {
                generation: 5,
                ranges: vec![range(0x8000, 0x4000)],
            }
        );

        assert!(reg.unregister(0x8000, 0x4000));
        assert_eq!(reg.generation(), 6);
        assert!(reg.snapshot().ranges.is_empty());
    }

    #[test]
    fn reads_do_not_change_generation() {
        let reg = BufferAddressRegistry::default();
        reg.register(0x1_0000, 0x200);
        let before = reg.generation();
        assert_eq!(before, 1);

        for _ in 0..8 {
            let snap = reg.snapshot();
            assert_eq!(snap.generation, before);
            assert_eq!(snap.ranges, vec![range(0x1_0000, 0x200)]);
            assert_eq!(reg.generation(), before);
        }
    }

    #[test]
    fn concurrent_changes_keep_generation_and_snapshot_ordered() {
        const WRITERS: usize = 4;
        const ITERS: u64 = 250;

        let reg = Arc::new(BufferAddressRegistry::default());
        let done = Arc::new(AtomicBool::new(false));

        let reader_reg = Arc::clone(&reg);
        let reader_done = Arc::clone(&done);
        let reader = thread::spawn(move || {
            let mut prev = 0u64;
            while !reader_done.load(Ordering::Acquire) {
                let g1 = reader_reg.generation();
                let snap = reader_reg.snapshot();
                let g2 = reader_reg.generation();
                assert!(
                    g1 <= snap.generation,
                    "generation {g1} was ahead of snapshot generation {}",
                    snap.generation
                );
                assert!(
                    snap.generation <= g2,
                    "snapshot generation {} was ahead of later generation {g2}",
                    snap.generation
                );
                assert!(
                    prev <= snap.generation,
                    "snapshot generation regressed from {prev} to {}",
                    snap.generation
                );
                prev = snap.generation;
            }
        });

        let mut handles = Vec::with_capacity(WRITERS);
        for tid in 0..WRITERS {
            let reg = Arc::clone(&reg);
            handles.push(thread::spawn(move || {
                let base = 0x10_0000 + (tid as u64) * 0x1_0000;
                let shared_base = 0x200_0000;
                for step in 0..ITERS {
                    let size = 0x100 + (step % 4) * 0x100;
                    reg.register(base, size);
                    let after_reg = reg.generation();
                    let snap = reg.snapshot();
                    assert!(snap.generation >= after_reg);
                    assert!(snap.ranges.contains(&range(base, size)));

                    // Also exercise concurrent aliasing on one shared base.
                    reg.register(shared_base, 0x1000);
                    assert!(reg.unregister(shared_base, 0x1000));
                    assert!(reg.unregister(base, size));
                }
            }));
        }

        for handle in handles {
            handle.join().unwrap();
        }
        done.store(true, Ordering::Release);
        reader.join().unwrap();

        // Each writer performed 2 register + 2 unregister operations per iter.
        let expected_gen = (WRITERS as u64) * ITERS * 4;
        assert_eq!(reg.generation(), expected_gen);
        let final_snap = reg.snapshot();
        assert_eq!(final_snap.generation, expected_gen);
        assert!(final_snap.ranges.is_empty());
    }
}
