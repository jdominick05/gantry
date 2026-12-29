//! Bounded, device-free command pool reuse cache for [`VkHost`](super::VkHost).
//!
//! Each `VkHost` command list owns a dedicated `VkCommandPool` and one primary
//! `VkCommandBuffer`. Creating and destroying a `VkCommandPool` per short-lived
//! list is expensive on many Vulkan drivers, so completed pools are reset
//! outside all locks and kept here by `(queue_family, CommandListKind)` (plus a
//! small internal bucket for host-generated transition lists).
//!
//! Because Vulkan exposes no query for a command pool's internal memory
//! footprint, each list tracks a deterministic byte proxy of commands recorded
//! into it (`peak_bytes`). Small pools are reset without `RELEASE_RESOURCES`
//! and cached up to per-bucket, global count, and estimated-memory limits
//! derived from device-reported memory properties and host parallelism (never
//! vendor IDs). Medium pools are reset with `RELEASE_RESOURCES` and trimmed via
//! `vkTrimCommandPool` before reuse, and very large pools are destroyed
//! outright so a single huge recording is never retained indefinitely.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use gantry_host_api::command::CommandListKind;
use gantry_host_api::device::HostMemoryStats;

/// Memory assumed per cached `VkCommandPool`.
///
/// Vulkan does not report what a pool holds. A desktop driver was measured to
/// take 2 MiB of device memory at the first `vkBeginCommandBuffer`, even for an
/// empty list, and to keep it over a reset without `RELEASE_RESOURCES`. Drivers
/// that take less are bounded more tightly than they need to be.
pub(crate) const POOL_BASE_BYTES: u64 = 2 * 1024 * 1024;

/// Recorded-stream watermark at or above which a pool is reset with
/// `VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT` and trimmed with
/// `vkTrimCommandPool` before reuse. Below it a pool is assumed to live in its
/// first chunk, and trimming that would only make the next recording allocate it
/// again (about 0.5 ms instead of 2 us on the measured driver).
pub(crate) const POOL_TRIM_BYTES: u64 = POOL_BASE_BYTES;

/// Recorded-stream watermark at or above which a pool is destroyed instead of
/// kept in the cache, guaranteeing large recordings release memory even on
/// drivers where `vkTrimCommandPool` is a no-op.
pub(crate) const POOL_DISCARD_BYTES: u64 = 4 * POOL_BASE_BYTES;

/// Estimated command-stream bytes per recorded command for memory bounding.
pub(crate) const CMD_BASE_BYTES: u64 = 256;
pub(crate) const CMD_BARRIER_BYTES: u64 = 128;
pub(crate) const CMD_RENDER_PASS_BYTES: u64 = 512;
pub(crate) const CMD_PUSH_BYTES: u64 = 128;

/// Bucket key for reusable command pools.
///
/// User command lists only reuse pools created for the same Vulkan queue
/// family and [`CommandListKind`]; host-internal transition lists use their
/// own small bucket per queue family so they never evict or collide with user
/// list buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PoolKey {
    List { family: u32, kind: CommandListKind },
    Internal { family: u32 },
}

/// Count and estimated-memory bounds for [`CommandPoolCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolCacheLimits {
    /// Maximum cached ready pools per `(family, kind)` user bucket.
    pub(crate) max_per_bucket: usize,
    /// Maximum cached ready pools per host-internal transition bucket.
    pub(crate) max_internal: usize,
    /// Maximum total cached ready pools across all buckets.
    pub(crate) max_total_pools: usize,
    /// Maximum total estimated bytes across all cached ready pools.
    pub(crate) max_total_bytes: u64,
    /// Recorded-byte watermark at or above which a pool is trimmed on reset.
    pub(crate) trim_bytes: u64,
    /// Recorded-byte watermark at or above which a pool is destroyed instead
    /// of cached.
    pub(crate) discard_bytes: u64,
}

impl PoolCacheLimits {
    /// Derive conservative, portable bounds from what the Vulkan device and OS
    /// report, without branching on vendor IDs.
    pub(crate) fn from_device(
        memory: &vk::PhysicalDeviceMemoryProperties,
        unified_memory: bool,
        threads: usize,
    ) -> Self {
        let heap_count = (memory.memory_heap_count as usize).min(memory.memory_heaps.len());
        let mut device_local_bytes = 0u64;
        let mut all_heap_bytes = 0u64;
        for heap in &memory.memory_heaps[..heap_count] {
            all_heap_bytes = all_heap_bytes.saturating_add(heap.size);
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                device_local_bytes = device_local_bytes.saturating_add(heap.size);
            }
        }
        let reported_bytes = if device_local_bytes > 0 {
            device_local_bytes
        } else {
            all_heap_bytes
        };
        Self::from_reported(reported_bytes, unified_memory, threads)
    }

    /// Pure device-free sizing helper for [`Self::from_device`] and tests.
    pub(crate) fn from_reported(reported_bytes: u64, unified_memory: bool, threads: usize) -> Self {
        let threads = threads.clamp(1, 16);
        let max_total_bytes = if reported_bytes == 0 {
            2 * POOL_BASE_BYTES
        } else if unified_memory {
            // Unified-memory devices (integrated GPUs, ARM64 SoCs, software
            // rasterizers) share system RAM with the GPU, so budget tightly.
            (reported_bytes / 512).clamp(4 * POOL_BASE_BYTES, 16 * POOL_BASE_BYTES)
        } else {
            (reported_bytes / 256).clamp(8 * POOL_BASE_BYTES, 64 * POOL_BASE_BYTES)
        };
        let byte_pool_cap = usize::try_from(max_total_bytes / POOL_BASE_BYTES)
            .unwrap_or(usize::MAX)
            .max(1);
        let desired_per_bucket = (threads * 4).clamp(8, 32);
        let max_total_pools = (desired_per_bucket * 2).clamp(16, 64).min(byte_pool_cap);
        let max_per_bucket = desired_per_bucket.min(max_total_pools);
        let max_internal = 4usize.min(max_total_pools);
        Self {
            max_per_bucket,
            max_internal,
            max_total_pools,
            max_total_bytes,
            trim_bytes: POOL_TRIM_BYTES,
            discard_bytes: POOL_DISCARD_BYTES,
        }
    }
}

/// Running totals of what happened to the command pools of a host.
#[derive(Debug, Default)]
pub(crate) struct PoolCounters {
    created: AtomicU64,
    destroyed: AtomicU64,
    reused: AtomicU64,
}

impl PoolCounters {
    pub(crate) fn note_created(&self) {
        self.created.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn note_destroyed(&self) {
        self.destroyed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn note_reused(&self) {
        self.reused.fetch_add(1, Ordering::Relaxed);
    }

    /// Fill the command pool fields of `stats`.
    /// `held` is the number of command lists that exist, one pool each.
    pub(crate) fn report<P>(
        &self,
        cache: &CommandPoolCache<P>,
        held: u64,
        stats: &mut HostMemoryStats,
    ) {
        // Destroyed first: a pool made and destroyed in between must not make
        // the difference negative.
        let destroyed = self.destroyed.load(Ordering::Acquire);
        let created = self.created.load(Ordering::Acquire);
        stats.live_command_pools = created.saturating_sub(destroyed);
        stats.command_pools_held = held;
        stats.command_pools_in_flight = cache.in_flight.len() as u64;
        stats.command_pools_cached = cache.total_ready_pools as u64;
        stats.command_pools_created = created;
        stats.command_pools_reused = self.reused.load(Ordering::Relaxed);
    }
}

/// Decision made before resetting a finished pool outside locks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecycleAction {
    /// Reset with empty flags (fast path retaining small backing memory).
    Reset,
    /// Reset with `RELEASE_RESOURCES` and call `vkTrimCommandPool`.
    ResetAndTrim,
    /// Destroy the pool outright (oversized or bucket already at capacity).
    Destroy,
}

struct ReadyPool<P> {
    pool: P,
    estimated_bytes: u64,
    /// Monotonic insertion sequence for oldest-first cross-bucket eviction.
    seq: u64,
}

/// Reusable ready pools and retired in-flight pools, with no Vulkan calls in
/// it so every rule is unit-tested without a device.
pub(crate) struct CommandPoolCache<P> {
    limits: PoolCacheLimits,
    ready: HashMap<PoolKey, VecDeque<ReadyPool<P>>>,
    in_flight: Vec<(u64, PoolKey, P)>,
    total_ready_pools: usize,
    total_ready_bytes: u64,
    next_seq: u64,
    min_in_flight: u64,
}

impl<P> CommandPoolCache<P> {
    pub(crate) fn new(limits: PoolCacheLimits) -> Self {
        Self {
            limits,
            ready: HashMap::new(),
            in_flight: Vec::new(),
            total_ready_pools: 0,
            total_ready_bytes: 0,
            next_seq: 0,
            min_in_flight: u64::MAX,
        }
    }

    #[cfg(test)]
    pub(crate) fn limits(&self) -> PoolCacheLimits {
        self.limits
    }

    #[cfg(test)]
    pub(crate) fn set_limits(&mut self, limits: PoolCacheLimits) {
        self.limits = limits;
    }

    #[cfg(test)]
    pub(crate) fn ready_count(&self) -> usize {
        self.total_ready_pools
    }

    #[cfg(test)]
    pub(crate) fn ready_count_for(&self, key: PoolKey) -> usize {
        self.ready.get(&key).map_or(0, VecDeque::len)
    }

    #[cfg(test)]
    pub(crate) fn ready_bytes(&self) -> u64 {
        self.total_ready_bytes
    }

    #[cfg(test)]
    pub(crate) fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub(crate) fn min_in_flight(&self) -> u64 {
        self.min_in_flight
    }

    pub(crate) fn bucket_limit(&self, key: PoolKey) -> usize {
        let limit = match key {
            PoolKey::List { .. } => self.limits.max_per_bucket,
            PoolKey::Internal { .. } => self.limits.max_internal,
        };
        limit.min(self.limits.max_total_pools)
    }

    pub(crate) fn estimated_bytes(&self, peak_bytes: u64) -> u64 {
        POOL_BASE_BYTES.max(peak_bytes)
    }

    /// Decide whether a finished pool should be reset, reset-and-trimmed, or
    /// destroyed before performing any Vulkan reset outside locks.
    pub(crate) fn plan_recycle(&self, key: PoolKey, peak_bytes: u64) -> RecycleAction {
        if peak_bytes >= self.limits.discard_bytes {
            return RecycleAction::Destroy;
        }
        let bucket_cap = self.bucket_limit(key);
        if bucket_cap == 0 || self.limits.max_total_pools == 0 {
            return RecycleAction::Destroy;
        }
        let same_len = self.ready.get(&key).map_or(0, VecDeque::len);
        if same_len >= bucket_cap {
            return RecycleAction::Destroy;
        }
        let after_reset_peak = if peak_bytes >= self.limits.trim_bytes {
            0
        } else {
            peak_bytes
        };
        let est = self.estimated_bytes(after_reset_peak);
        let same_bytes: u64 = self
            .ready
            .get(&key)
            .map_or(0, |q| q.iter().map(|entry| entry.estimated_bytes).sum());
        if same_bytes.saturating_add(est) > self.limits.max_total_bytes {
            return RecycleAction::Destroy;
        }
        if peak_bytes >= self.limits.trim_bytes {
            RecycleAction::ResetAndTrim
        } else {
            RecycleAction::Reset
        }
    }

    /// Insert an already-reset pool into the ready cache for `key`, enforcing
    /// per-bucket, global count, and estimated-memory limits. Returns any
    /// rejected or evicted pools that the caller must destroy outside locks.
    pub(crate) fn put_ready(&mut self, key: PoolKey, pool: P, peak_bytes: u64) -> Vec<P> {
        let mut to_destroy = Vec::new();
        let bucket_cap = self.bucket_limit(key);
        let est = self.estimated_bytes(peak_bytes);
        if peak_bytes >= self.limits.discard_bytes
            || bucket_cap == 0
            || self.limits.max_total_pools == 0
            || est > self.limits.max_total_bytes
        {
            to_destroy.push(pool);
            return to_destroy;
        }
        let same_len = self.ready.get(&key).map_or(0, VecDeque::len);
        let same_bytes: u64 = self
            .ready
            .get(&key)
            .map_or(0, |q| q.iter().map(|entry| entry.estimated_bytes).sum());
        if same_len >= bucket_cap
            || same_len >= self.limits.max_total_pools
            || same_bytes.saturating_add(est) > self.limits.max_total_bytes
        {
            to_destroy.push(pool);
            return to_destroy;
        }
        while self.total_ready_pools >= self.limits.max_total_pools
            || self.total_ready_bytes.saturating_add(est) > self.limits.max_total_bytes
        {
            let victim_key = self
                .ready
                .iter()
                .filter(|(&candidate, q)| candidate != key && !q.is_empty())
                .min_by_key(|(_, q)| q.front().map_or(u64::MAX, |entry| entry.seq))
                .map(|(&candidate, _)| candidate);
            let Some(victim_key) = victim_key else {
                to_destroy.push(pool);
                return to_destroy;
            };
            if let Some(victim) = self
                .ready
                .get_mut(&victim_key)
                .and_then(VecDeque::pop_front)
            {
                self.total_ready_pools -= 1;
                self.total_ready_bytes -= victim.estimated_bytes;
                to_destroy.push(victim.pool);
            }
        }
        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        self.ready.entry(key).or_default().push_back(ReadyPool {
            pool,
            estimated_bytes: est,
            seq,
        });
        self.total_ready_pools += 1;
        self.total_ready_bytes += est;
        to_destroy
    }

    /// Take the most recently recycled ready pool for `key` (LIFO for locality).
    pub(crate) fn pop_ready(&mut self, key: PoolKey) -> Option<P> {
        let entry = self.ready.get_mut(&key)?.pop_back()?;
        self.total_ready_pools -= 1;
        self.total_ready_bytes -= entry.estimated_bytes;
        Some(entry.pool)
    }

    /// Record a retired pool whose last GPU submission `value` is still in flight.
    pub(crate) fn retire_in_flight(&mut self, value: u64, key: PoolKey, pool: P) {
        self.in_flight.push((value, key, pool));
        if value < self.min_in_flight {
            self.min_in_flight = value;
        }
    }

    /// Whether any in-flight retired pool belongs to `key`.
    pub(crate) fn has_in_flight_for(&self, key: PoolKey) -> bool {
        self.in_flight.iter().any(|&(_, k, _)| k == key)
    }

    /// Take one completed in-flight pool matching `key` (`value <= completed`),
    /// leaving other in-flight entries untouched so a creating thread only
    /// resets the single pool it needs.
    pub(crate) fn take_one_due_for(&mut self, key: PoolKey, completed: u64) -> Option<P> {
        if completed < self.min_in_flight {
            return None;
        }
        let pos = self
            .in_flight
            .iter()
            .position(|&(value, k, _)| k == key && value <= completed)?;
        let (_, _, pool) = self.in_flight.swap_remove(pos);
        self.recompute_min_in_flight();
        Some(pool)
    }

    /// Take every in-flight pool whose submission has completed (`value <= completed`).
    pub(crate) fn take_due(&mut self, completed: u64) -> Vec<P> {
        if completed < self.min_in_flight {
            return Vec::new();
        }
        let mut due = Vec::new();
        let mut keep = Vec::new();
        let mut new_min = u64::MAX;
        for (value, key, pool) in self.in_flight.drain(..) {
            if value <= completed {
                due.push(pool);
            } else {
                if value < new_min {
                    new_min = value;
                }
                keep.push((value, key, pool));
            }
        }
        self.in_flight = keep;
        self.min_in_flight = new_min;
        due
    }

    /// Drain all idle ready pools (used on device loss), leaving in-flight
    /// pools until host teardown waits for the device to go idle.
    pub(crate) fn drain_ready(&mut self) -> Vec<P> {
        self.total_ready_pools = 0;
        self.total_ready_bytes = 0;
        self.ready
            .drain()
            .flat_map(|(_, queue)| queue.into_iter().map(|entry| entry.pool))
            .collect()
    }

    /// Drain both ready and in-flight pools during host teardown once the
    /// device is idle.
    pub(crate) fn drain_all(&mut self) -> Vec<P> {
        let mut all = self.drain_ready();
        self.min_in_flight = u64::MAX;
        all.extend(self.in_flight.drain(..).map(|(_, _, pool)| pool));
        all
    }

    fn recompute_min_in_flight(&mut self) {
        self.min_in_flight = self
            .in_flight
            .iter()
            .map(|&(value, _, _)| value)
            .min()
            .unwrap_or(u64::MAX);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tight_limits() -> PoolCacheLimits {
        PoolCacheLimits {
            max_per_bucket: 2,
            max_internal: 1,
            max_total_pools: 3,
            max_total_bytes: 3 * POOL_BASE_BYTES,
            trim_bytes: 2 * POOL_BASE_BYTES,
            discard_bytes: 4 * POOL_BASE_BYTES,
        }
    }

    #[test]
    fn pool_cache_reuses_same_family_and_kind_only_after_completion() {
        let mut cache = CommandPoolCache::new(tight_limits());
        let copy0 = PoolKey::List {
            family: 0,
            kind: CommandListKind::Copy,
        };
        let gfx0 = PoolKey::List {
            family: 0,
            kind: CommandListKind::Graphics,
        };
        let copy1 = PoolKey::List {
            family: 1,
            kind: CommandListKind::Copy,
        };

        cache.retire_in_flight(5, copy0, "p1");
        assert_eq!(cache.min_in_flight(), 5);
        assert!(cache.has_in_flight_for(copy0));
        assert!(!cache.has_in_flight_for(gfx0));
        assert!(!cache.has_in_flight_for(copy1));

        // Never available before completion.
        assert_eq!(cache.pop_ready(copy0), None);
        assert_eq!(cache.take_one_due_for(copy0, 4), None);
        assert!(cache.take_due(4).is_empty());

        // Available once submission 5 completes, and only for the matching key.
        assert_eq!(cache.take_one_due_for(gfx0, 5), None);
        assert_eq!(cache.take_one_due_for(copy1, 5), None);
        assert_eq!(cache.take_one_due_for(copy0, 5), Some("p1"));
        assert_eq!(cache.min_in_flight(), u64::MAX);

        // Once reset and returned to ready, only the same `(family, kind)` pops it.
        assert!(cache.put_ready(copy0, "p1", 1024).is_empty());
        assert_eq!(cache.pop_ready(gfx0), None);
        assert_eq!(cache.pop_ready(copy1), None);
        assert_eq!(cache.pop_ready(copy0), Some("p1"));
        assert_eq!(cache.ready_count(), 0);
        assert_eq!(cache.ready_bytes(), 0);
    }

    #[test]
    fn pool_cache_enforces_per_bucket_global_count_and_memory_bounds() {
        let limits = tight_limits();
        let mut cache = CommandPoolCache::new(limits);
        let copy = PoolKey::List {
            family: 0,
            kind: CommandListKind::Copy,
        };
        let gfx = PoolKey::List {
            family: 0,
            kind: CommandListKind::Graphics,
        };
        let compute = PoolKey::List {
            family: 0,
            kind: CommandListKind::Compute,
        };

        // Per-bucket cap (2).
        assert_eq!(cache.plan_recycle(copy, 512), RecycleAction::Reset);
        assert!(cache.put_ready(copy, "c1", 512).is_empty());
        assert!(cache.put_ready(copy, "c2", 512).is_empty());
        assert_eq!(cache.plan_recycle(copy, 512), RecycleAction::Destroy);
        assert_eq!(cache.put_ready(copy, "c3", 512), vec!["c3"]);
        assert_eq!(cache.ready_count_for(copy), 2);

        // Global count cap (3): filling a second bucket fits 1, then evicts
        // oldest from the other bucket ("c1") so a workload shift still caches.
        assert!(cache.put_ready(gfx, "g1", 512).is_empty());
        assert_eq!(cache.ready_count(), 3);
        assert_eq!(cache.put_ready(gfx, "g2", 512), vec!["c1"]);
        assert_eq!(cache.ready_count(), 3);
        assert_eq!(cache.ready_count_for(copy), 1);
        assert_eq!(cache.ready_count_for(gfx), 2);

        // Third bucket evicts oldest remaining ("c2"), keeping total <= 3.
        assert_eq!(cache.put_ready(compute, "k1", 512), vec!["c2"]);
        assert_eq!(cache.ready_count(), 3);
        assert!(cache.ready_bytes() <= limits.max_total_bytes);

        // Trim vs discard thresholds.
        assert_eq!(
            cache.plan_recycle(copy, limits.trim_bytes),
            RecycleAction::ResetAndTrim
        );
        assert_eq!(
            cache.plan_recycle(copy, limits.discard_bytes),
            RecycleAction::Destroy
        );
        assert_eq!(
            cache.put_ready(copy, "huge", limits.discard_bytes),
            vec!["huge"]
        );

        // Byte budget check: a single pool exceeding max_total_bytes is never kept.
        let mut byte_tight = CommandPoolCache::new(PoolCacheLimits {
            max_per_bucket: 4,
            max_internal: 1,
            max_total_pools: 4,
            max_total_bytes: 2 * POOL_BASE_BYTES,
            trim_bytes: 3 * POOL_BASE_BYTES,
            discard_bytes: 4 * POOL_BASE_BYTES,
        });
        assert!(byte_tight
            .put_ready(copy, "a", POOL_BASE_BYTES + 1024)
            .is_empty());
        // Second pool of same size would exceed `2 * POOL_BASE_BYTES`.
        assert_eq!(
            byte_tight.plan_recycle(copy, POOL_BASE_BYTES + 1024),
            RecycleAction::Destroy
        );
        assert_eq!(
            byte_tight.put_ready(copy, "b", POOL_BASE_BYTES + 1024),
            vec!["b"]
        );
        assert!(byte_tight.ready_bytes() <= 2 * POOL_BASE_BYTES);
    }

    #[test]
    fn pool_counters_report_live_waiting_and_kept_pools() {
        let mut cache = CommandPoolCache::new(tight_limits());
        let key = PoolKey::Internal { family: 0 };
        let counters = PoolCounters::default();
        for _ in 0..5 {
            counters.note_created();
        }
        counters.note_destroyed();
        counters.note_reused();
        cache.retire_in_flight(3, key, "a");
        cache.retire_in_flight(4, key, "b");
        assert!(cache.put_ready(key, "c", 0).is_empty());

        let mut stats = HostMemoryStats {
            live_samplers: 7,
            ..HostMemoryStats::default()
        };
        counters.report(&cache, 1, &mut stats);
        let expected = HostMemoryStats {
            live_samplers: 7,
            live_command_pools: 4,
            command_pools_held: 1,
            command_pools_in_flight: 2,
            command_pools_cached: 1,
            command_pools_created: 5,
            command_pools_reused: 1,
            ..HostMemoryStats::default()
        };
        assert_eq!(stats, expected);
    }

    #[test]
    fn pool_cache_drain_ready_preserves_in_flight_until_drain_all() {
        let mut cache = CommandPoolCache::new(tight_limits());
        let copy = PoolKey::List {
            family: 0,
            kind: CommandListKind::Copy,
        };
        assert!(cache.put_ready(copy, "idle1", 256).is_empty());
        assert!(cache.put_ready(copy, "idle2", 256).is_empty());
        cache.retire_in_flight(10, copy, "busy1");

        let ready = cache.drain_ready();
        assert_eq!(ready, vec!["idle1", "idle2"]);
        assert_eq!(cache.ready_count(), 0);
        assert_eq!(cache.ready_bytes(), 0);
        assert_eq!(cache.in_flight_count(), 1);
        assert_eq!(cache.min_in_flight(), 10);

        let all = cache.drain_all();
        assert_eq!(all, vec!["busy1"]);
        assert_eq!(cache.in_flight_count(), 0);
        assert_eq!(cache.min_in_flight(), u64::MAX);
    }

    #[test]
    fn pool_cache_limits_scale_conservatively_from_reported_memory_and_cores() {
        let gib = 1024 * 1024 * 1024;
        let tiny_arm = PoolCacheLimits::from_reported(gib / 4, true, 1);
        assert_eq!(tiny_arm.max_total_bytes, 4 * POOL_BASE_BYTES);
        assert_eq!(tiny_arm.max_total_pools, 4);
        assert_eq!(tiny_arm.max_per_bucket, 4);
        assert!(tiny_arm.trim_bytes < tiny_arm.discard_bytes);

        let mid_unified = PoolCacheLimits::from_reported(4 * gib, true, 4);
        assert_eq!(mid_unified.max_total_bytes, 4 * POOL_BASE_BYTES);
        let large_unified = PoolCacheLimits::from_reported(64 * gib, true, 16);
        assert_eq!(large_unified.max_total_bytes, 16 * POOL_BASE_BYTES);
        assert_eq!(large_unified.max_total_pools, 16);

        // A device with 12 GiB keeps at most 48 MiB, one with 24 GiB 96 MiB.
        let discrete = PoolCacheLimits::from_reported(12 * gib, false, 16);
        assert_eq!(discrete.max_total_bytes, 24 * POOL_BASE_BYTES);
        assert_eq!(discrete.max_total_pools, 24);
        assert_eq!(discrete.max_per_bucket, 24);
        let large = PoolCacheLimits::from_reported(24 * gib, false, 16);
        assert_eq!(large.max_total_pools, 48);
        assert_eq!(large.max_per_bucket, 32);

        let zero_mem = PoolCacheLimits::from_reported(0, true, 0);
        assert!(zero_mem.max_per_bucket >= 1);
        assert!(zero_mem.max_total_bytes >= POOL_BASE_BYTES);
    }
}
