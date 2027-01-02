//! Recycled transient `DEVICE_LOCAL` staging and indirect-clamp buffers for
//! [`VkHost`](super::VkHost).
//!
//! The pool has no Vulkan call of its own: buffer creation, sizing, and
//! destruction sit behind [`StagingDevice`], so every bucketing, timeline-gate,
//! cap-eviction, oversized-bypass, and teardown rule is unit tested without a
//! GPU.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use ash::vk;

/// Smallest power-of-two bucket size (bytes).
pub(crate) const MIN_BUCKET_BYTES: u64 = 256;

/// Largest power-of-two bucket size (bytes). Requests strictly larger than this
/// bypass the pool and are destroyed directly once their submission completes.
pub(crate) const MAX_BUCKET_BYTES: u64 = 4 * 1024 * 1024;

/// Number of power-of-two buckets from [`MIN_BUCKET_BYTES`] through
/// [`MAX_BUCKET_BYTES`] inclusive.
pub(crate) const BUCKET_COUNT: usize =
    (MAX_BUCKET_BYTES.trailing_zeros() - MIN_BUCKET_BYTES.trailing_zeros() + 1) as usize;

/// Default cap on total idle pooled bytes kept across all buckets.
pub(crate) const DEFAULT_MAX_TOTAL_BYTES: u64 = 32 * 1024 * 1024;

/// Default cap on idle pooled buffers kept in any single size bucket.
pub(crate) const DEFAULT_MAX_PER_BUCKET: usize = 32;

/// Unified buffer usage flags for pooled `DEVICE_LOCAL` transient buffers,
/// covering both cross-path `copy_texture` staging and `dispatch_indirect_ex`
/// clamp scratch. (`Allocator::create_staging_buffer` ORs in
/// `SHADER_DEVICE_ADDRESS`.)
pub(crate) const STAGING_POOL_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// Bounds on idle buffers retained by [`StagingBufferPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagingPoolLimits {
    pub(crate) max_total_bytes: u64,
    pub(crate) max_per_bucket: usize,
}

impl Default for StagingPoolLimits {
    fn default() -> Self {
        Self {
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_per_bucket: DEFAULT_MAX_PER_BUCKET,
        }
    }
}

/// Device calls [`StagingBufferPool`] makes outside its own lock.
pub(crate) trait StagingDevice {
    type Buffer;
    type Error;

    fn create_staging(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self::Buffer, Self::Error>;
    fn buffer_size(&self, buffer: &Self::Buffer) -> u64;
    fn destroy_staging(&self, buffer: Self::Buffer);
}

/// Map a requested size to `(bucket_index, bucket_size)`, or `None` when
/// `min_bytes` exceeds [`MAX_BUCKET_BYTES`] and must bypass the pool.
pub(crate) fn bucket_for(min_bytes: u64) -> Option<(usize, u64)> {
    if min_bytes > MAX_BUCKET_BYTES {
        return None;
    }
    let rounded = min_bytes.max(MIN_BUCKET_BYTES).next_power_of_two();
    let idx = (rounded.trailing_zeros() - MIN_BUCKET_BYTES.trailing_zeros()) as usize;
    Some((idx, rounded))
}

/// Map an existing buffer's exact size to its bucket index, or `None` if it is
/// oversized or not an exact bucket size.
fn exact_bucket(size: u64) -> Option<usize> {
    if (MIN_BUCKET_BYTES..=MAX_BUCKET_BYTES).contains(&size) && size.is_power_of_two() {
        Some((size.trailing_zeros() - MIN_BUCKET_BYTES.trailing_zeros()) as usize)
    } else {
        None
    }
}

struct Bucket<B> {
    free: Vec<B>,
    retired: VecDeque<(u64, B)>,
}

impl<B> Default for Bucket<B> {
    fn default() -> Self {
        Self {
            free: Vec::new(),
            retired: VecDeque::new(),
        }
    }
}

struct Inner<B> {
    limits: StagingPoolLimits,
    buckets: [Bucket<B>; BUCKET_COUNT],
    oversized_retired: VecDeque<(u64, B)>,
    free_bytes: u64,
    retired_bytes: u64,
}

/// Snapshot of pool residency for diagnostics and unit tests.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagingPoolStats {
    pub(crate) free_bytes: u64,
    pub(crate) retired_bytes: u64,
    pub(crate) free_count: usize,
    pub(crate) retired_count: usize,
    pub(crate) oversized_retired_count: usize,
}

/// Drain every entry with `timeline_value <= completed` from `retired`,
/// handling both sorted and out-of-order entries.
fn drain_ready<B>(retired: &mut VecDeque<(u64, B)>, completed: u64, mut on_ready: impl FnMut(B)) {
    let mut i = 0;
    while i < retired.len() {
        if retired[i].0 <= completed {
            let (_, buf) = retired.remove(i).expect("index in bounds");
            on_ready(buf);
        } else {
            i += 1;
        }
    }
}

/// Size-bucketed, timeline-gated pool of transient `DEVICE_LOCAL` staging
/// buffers. Its mutex is a Level 9 leaf lock and is never held across driver
/// creation, semaphore queries, or destruction.
pub(crate) struct StagingBufferPool<B> {
    inner: Mutex<Inner<B>>,
    /// Lower bound on timeline values across all retired pooled and oversized
    /// buffers, or `u64::MAX` when no retired buffer is waiting.
    min_retired: AtomicU64,
}

impl<B> StagingBufferPool<B> {
    pub(crate) fn new(limits: StagingPoolLimits) -> Self {
        Self {
            inner: Mutex::new(Inner {
                limits,
                buckets: std::array::from_fn(|_| Bucket::default()),
                oversized_retired: VecDeque::new(),
                free_bytes: 0,
                retired_bytes: 0,
            }),
            min_retired: AtomicU64::new(u64::MAX),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner<B>> {
        self.inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn recompute_min_retired(&self, inner: &Inner<B>) {
        let mut min = u64::MAX;
        for bucket in &inner.buckets {
            for &(value, _) in &bucket.retired {
                min = min.min(value);
            }
        }
        for &(value, _) in &inner.oversized_retired {
            min = min.min(value);
        }
        self.min_retired.store(min, Ordering::Release);
    }

    /// Whether at least one retired (pooled or oversized) buffer has reached
    /// `completed` and can be reclaimed or destroyed.
    pub(crate) fn has_due_retired(&self, completed: u64) -> bool {
        completed >= self.min_retired.load(Ordering::Acquire)
    }

    fn push_free_or_evict(
        inner: &mut Inner<B>,
        idx: usize,
        bucket_size: u64,
        buf: B,
        evict: &mut Vec<B>,
    ) {
        if inner.buckets[idx].free.len() < inner.limits.max_per_bucket
            && inner.free_bytes.saturating_add(bucket_size) <= inner.limits.max_total_bytes
        {
            inner.buckets[idx].free.push(buf);
            inner.free_bytes += bucket_size;
        } else {
            evict.push(buf);
        }
    }

    /// Pop a ready buffer from bucket `idx`, returning `(taken, evict)`. Checks
    /// `free` first in O(1); if empty, promotes any `retired` entries with
    /// `value <= completed`, returning the first directly and caching or
    /// evicting any extras.
    fn take_from_bucket(
        inner: &mut Inner<B>,
        idx: usize,
        bucket_size: u64,
        completed: u64,
    ) -> (Option<B>, Vec<B>, bool) {
        if let Some(buf) = inner.buckets[idx].free.pop() {
            inner.free_bytes -= bucket_size;
            return (Some(buf), Vec::new(), false);
        }
        let mut ready = Vec::new();
        drain_ready(&mut inner.buckets[idx].retired, completed, |buf| {
            ready.push(buf);
        });
        if ready.is_empty() {
            return (None, Vec::new(), false);
        }
        inner.retired_bytes -= bucket_size * (ready.len() as u64);
        let mut iter = ready.into_iter();
        let taken = iter.next();
        let mut evict = Vec::new();
        for buf in iter {
            Self::push_free_or_evict(inner, idx, bucket_size, buf, &mut evict);
        }
        (taken, evict, true)
    }

    /// Acquire a `DEVICE_LOCAL` buffer of at least `min_bytes`.
    ///
    /// Checks the bucket's free list and any retired entries covered by
    /// `cached_completed` first (zero semaphore query on hit). Only invokes
    /// `completed_now` (outside the pool lock) when the bucket has no ready
    /// buffer yet still holds retired entries. Requests above
    /// [`MAX_BUCKET_BYTES`] bypass the pool entirely.
    pub(crate) fn acquire_with<D, F>(
        &self,
        device: &D,
        min_bytes: u64,
        cached_completed: u64,
        mut completed_now: F,
    ) -> Result<B, D::Error>
    where
        D: StagingDevice<Buffer = B>,
        F: FnMut() -> u64,
    {
        let Some((idx, bucket_size)) = bucket_for(min_bytes) else {
            return device.create_staging(min_bytes, STAGING_POOL_USAGE);
        };
        let (hit, evict, need_query) = {
            let mut inner = self.lock();
            let (hit, evict, drained) =
                Self::take_from_bucket(&mut inner, idx, bucket_size, cached_completed);
            if drained {
                self.recompute_min_retired(&inner);
            }
            if hit.is_some() {
                (hit, evict, false)
            } else {
                let need_query = !inner.buckets[idx].retired.is_empty();
                (None, evict, need_query)
            }
        };
        for buf in evict {
            device.destroy_staging(buf);
        }
        if let Some(buf) = hit {
            return Ok(buf);
        }
        if need_query {
            // Query GPU completion outside `self.inner`.
            let completed = completed_now();
            let (hit, evict) = {
                let mut inner = self.lock();
                let (hit, evict, drained) =
                    Self::take_from_bucket(&mut inner, idx, bucket_size, completed);
                if drained {
                    self.recompute_min_retired(&inner);
                }
                (hit, evict)
            };
            for buf in evict {
                device.destroy_staging(buf);
            }
            if let Some(buf) = hit {
                return Ok(buf);
            }
        }
        device.create_staging(bucket_size, STAGING_POOL_USAGE)
    }

    /// Retire buffers from a submitted command list against host-timeline
    /// `value` (`value > 0`). Never destroys a buffer while held (the GPU may
    /// still read or write it until `value` completes).
    pub(crate) fn retire_submitted<D: StagingDevice<Buffer = B>>(
        &self,
        device: &D,
        value: u64,
        buffers: impl IntoIterator<Item = B>,
    ) {
        debug_assert!(value > 0, "submitted staging must have timeline value > 0");
        let mut inner = self.lock();
        let mut added = false;
        for buf in buffers {
            let size = device.buffer_size(&buf);
            inner.retired_bytes = inner.retired_bytes.saturating_add(size);
            if let Some(idx) = exact_bucket(size) {
                inner.buckets[idx].retired.push_back((value, buf));
            } else {
                inner.oversized_retired.push_back((value, buf));
            }
            added = true;
        }
        if added {
            self.min_retired.fetch_min(value, Ordering::Release);
        }
    }

    /// Immediately recycle buffers that were never submitted to the GPU
    /// (equivalent to `timeline_value == 0`). Buffers exceeding pool caps or
    /// oversized buffers are destroyed outside the pool lock.
    pub(crate) fn recycle_unsubmitted<D: StagingDevice<Buffer = B>>(
        &self,
        device: &D,
        buffers: impl IntoIterator<Item = B>,
    ) {
        let evict = {
            let mut inner = self.lock();
            let mut evict = Vec::new();
            for buf in buffers {
                let size = device.buffer_size(&buf);
                if let Some(idx) = exact_bucket(size) {
                    let bucket_size = MIN_BUCKET_BYTES << idx;
                    Self::push_free_or_evict(&mut inner, idx, bucket_size, buf, &mut evict);
                } else {
                    evict.push(buf);
                }
            }
            evict
        };
        for buf in evict {
            device.destroy_staging(buf);
        }
    }

    /// Move completed retired pooled buffers back into free buckets (evicting
    /// anything past per-bucket or total byte caps) and destroy completed
    /// oversized buffers, all outside the pool lock.
    pub(crate) fn reclaim<D: StagingDevice<Buffer = B>>(&self, device: &D, completed: u64) {
        if !self.has_due_retired(completed) {
            return;
        }
        let evict = {
            let mut inner = self.lock();
            let mut evict = Vec::new();
            for idx in 0..BUCKET_COUNT {
                let bucket_size = MIN_BUCKET_BYTES << idx;
                let mut ready = Vec::new();
                drain_ready(&mut inner.buckets[idx].retired, completed, |buf| {
                    ready.push(buf);
                });
                if !ready.is_empty() {
                    inner.retired_bytes -= bucket_size * (ready.len() as u64);
                    for buf in ready {
                        Self::push_free_or_evict(&mut inner, idx, bucket_size, buf, &mut evict);
                    }
                }
            }
            let mut ready_oversized = Vec::new();
            drain_ready(&mut inner.oversized_retired, completed, |buf| {
                ready_oversized.push(buf);
            });
            for buf in ready_oversized {
                inner.retired_bytes -= device.buffer_size(&buf);
                evict.push(buf);
            }
            self.recompute_min_retired(&inner);
            evict
        };
        for buf in evict {
            device.destroy_staging(buf);
        }
    }

    /// Destroy every free, retired, and oversized buffer during teardown of an
    /// idle host.
    pub(crate) fn destroy_all<D: StagingDevice<Buffer = B>>(&self, device: &D) {
        let all = {
            let mut inner = self.lock();
            let mut all = Vec::new();
            for bucket in &mut inner.buckets {
                all.extend(bucket.free.drain(..));
                all.extend(bucket.retired.drain(..).map(|(_, buf)| buf));
            }
            all.extend(inner.oversized_retired.drain(..).map(|(_, buf)| buf));
            inner.free_bytes = 0;
            inner.retired_bytes = 0;
            self.min_retired.store(u64::MAX, Ordering::Release);
            all
        };
        for buf in all {
            device.destroy_staging(buf);
        }
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> StagingPoolStats {
        let inner = self.lock();
        StagingPoolStats {
            free_bytes: inner.free_bytes,
            retired_bytes: inner.retired_bytes,
            free_count: inner.buckets.iter().map(|b| b.free.len()).sum(),
            retired_count: inner.buckets.iter().map(|b| b.retired.len()).sum(),
            oversized_retired_count: inner.oversized_retired.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct FakeBuf {
        id: u64,
        size: u64,
    }

    struct FakeDevice {
        next_id: RefCell<u64>,
        created: RefCell<Vec<(u64, u64, vk::BufferUsageFlags)>>,
        destroyed: RefCell<Vec<(u64, u64)>>,
        live_bytes: RefCell<u64>,
    }

    impl FakeDevice {
        fn new() -> Self {
            Self {
                next_id: RefCell::new(1),
                created: RefCell::new(Vec::new()),
                destroyed: RefCell::new(Vec::new()),
                live_bytes: RefCell::new(0),
            }
        }

        fn live_bytes(&self) -> u64 {
            *self.live_bytes.borrow()
        }

        fn live_count(&self) -> usize {
            self.created.borrow().len() - self.destroyed.borrow().len()
        }
    }

    impl StagingDevice for FakeDevice {
        type Buffer = FakeBuf;
        type Error = &'static str;

        fn create_staging(
            &self,
            size: u64,
            usage: vk::BufferUsageFlags,
        ) -> Result<Self::Buffer, Self::Error> {
            let mut next = self.next_id.borrow_mut();
            let id = *next;
            *next += 1;
            self.created.borrow_mut().push((id, size, usage));
            *self.live_bytes.borrow_mut() += size;
            Ok(FakeBuf { id, size })
        }

        fn buffer_size(&self, buffer: &Self::Buffer) -> u64 {
            buffer.size
        }

        fn destroy_staging(&self, buffer: Self::Buffer) {
            self.destroyed.borrow_mut().push((buffer.id, buffer.size));
            *self.live_bytes.borrow_mut() -= buffer.size;
        }
    }

    #[test]
    fn bucket_sizing_rounds_up_powers_of_two_and_bypasses_above_max() {
        assert_eq!(bucket_for(0), Some((0, 256)));
        assert_eq!(bucket_for(1), Some((0, 256)));
        assert_eq!(bucket_for(256), Some((0, 256)));
        assert_eq!(bucket_for(257), Some((1, 512)));
        assert_eq!(bucket_for(1024), Some((2, 1024)));
        assert_eq!(
            bucket_for(MAX_BUCKET_BYTES),
            Some((BUCKET_COUNT - 1, MAX_BUCKET_BYTES))
        );
        assert_eq!(bucket_for(MAX_BUCKET_BYTES + 1), None);
        assert_eq!(exact_bucket(256), Some(0));
        assert_eq!(exact_bucket(300), None);
        assert_eq!(exact_bucket(MAX_BUCKET_BYTES), Some(BUCKET_COUNT - 1));
        assert_eq!(exact_bucket(MAX_BUCKET_BYTES * 2), None);
    }

    #[test]
    fn unified_usage_covers_copy_and_indirect_clamp() {
        assert!(STAGING_POOL_USAGE.contains(vk::BufferUsageFlags::STORAGE_BUFFER));
        assert!(STAGING_POOL_USAGE.contains(vk::BufferUsageFlags::INDIRECT_BUFFER));
        assert!(STAGING_POOL_USAGE.contains(vk::BufferUsageFlags::TRANSFER_SRC));
        assert!(STAGING_POOL_USAGE.contains(vk::BufferUsageFlags::TRANSFER_DST));
    }

    #[test]
    fn acquire_reuses_completed_without_driver_query_and_respects_timeline() {
        let dev = FakeDevice::new();
        let pool = StagingBufferPool::new(StagingPoolLimits::default());

        let mut queries = 0usize;
        let b1 = pool
            .acquire_with(&dev, 300, 0, || {
                queries += 1;
                0
            })
            .unwrap();
        assert_eq!(b1.size, 512);
        assert_eq!(queries, 0);
        assert_eq!(dev.created.borrow().len(), 1);
        assert_eq!(dev.created.borrow()[0].2, STAGING_POOL_USAGE);

        // Retire at timeline 5.
        pool.retire_submitted(&dev, 5, [b1]);
        assert!(pool.has_due_retired(5));
        assert!(!pool.has_due_retired(4));
        assert_eq!(pool.stats().retired_bytes, 512);

        // While completed < 5, b1 must NOT be reused.
        let b2 = pool
            .acquire_with(&dev, 300, 4, || {
                queries += 1;
                4
            })
            .unwrap();
        assert_ne!(b2.id, b1.id);
        assert_eq!(queries, 1);
        assert_eq!(dev.created.borrow().len(), 2);

        // Once cached_completed >= 5, b1 is reused with ZERO completed_now query.
        let b3 = pool
            .acquire_with(&dev, 400, 5, || {
                queries += 1;
                5
            })
            .unwrap();
        assert_eq!(b3.id, b1.id);
        assert_eq!(queries, 1);
        assert_eq!(dev.created.borrow().len(), 2);
        assert_eq!(pool.stats().retired_bytes, 0);
        assert_eq!(pool.stats().free_bytes, 0);

        // If cached_completed is stale (< 5), completed_now is queried outside
        // the lock and lets b2 be reused when GPU has reached 6.
        pool.retire_submitted(&dev, 6, [b2]);
        let b4 = pool
            .acquire_with(&dev, 512, 5, || {
                queries += 1;
                6
            })
            .unwrap();
        assert_eq!(b4.id, b2.id);
        assert_eq!(queries, 2);
        assert_eq!(dev.created.borrow().len(), 2);

        pool.recycle_unsubmitted(&dev, [b3, b4]);
        assert_eq!(pool.stats().free_count, 2);
        assert_eq!(pool.stats().free_bytes, 1024);

        pool.destroy_all(&dev);
        assert_eq!(dev.live_count(), 0);
        assert_eq!(dev.live_bytes(), 0);
        assert_eq!(pool.stats().free_count, 0);
        assert_eq!(pool.stats().retired_count, 0);
    }

    #[test]
    fn unsubmitted_recycle_is_immediately_reusable_without_query() {
        let dev = FakeDevice::new();
        let pool = StagingBufferPool::new(StagingPoolLimits::default());

        let b1 = pool
            .acquire_with(&dev, 100, 0, || panic!("unexpected query"))
            .unwrap();
        assert_eq!(b1.size, 256);
        pool.recycle_unsubmitted(&dev, [b1]);
        assert_eq!(dev.destroyed.borrow().len(), 0);
        assert_eq!(pool.stats().free_bytes, 256);

        let b2 = pool
            .acquire_with(&dev, 128, 0, || panic!("unexpected query"))
            .unwrap();
        assert_eq!(b2.id, b1.id);
        assert_eq!(dev.created.borrow().len(), 1);

        pool.recycle_unsubmitted(&dev, [b2]);
        pool.destroy_all(&dev);
        assert_eq!(dev.live_bytes(), 0);
    }

    #[test]
    fn oversized_buffers_bypass_pool_and_destroy_when_completed() {
        let dev = FakeDevice::new();
        let pool = StagingBufferPool::new(StagingPoolLimits::default());

        let big_size = MAX_BUCKET_BYTES + 4096;
        let big = pool
            .acquire_with(&dev, big_size, 0, || panic!("unexpected query"))
            .unwrap();
        assert_eq!(big.size, big_size);

        pool.retire_submitted(&dev, 10, [big]);
        assert_eq!(pool.stats().oversized_retired_count, 1);
        assert_eq!(pool.stats().retired_bytes, big_size);

        // Not completed yet: stays alive.
        pool.reclaim(&dev, 9);
        assert_eq!(dev.destroyed.borrow().len(), 0);
        assert_eq!(pool.stats().oversized_retired_count, 1);

        // Completed: destroyed outside the lock, never pooled.
        pool.reclaim(&dev, 10);
        assert_eq!(dev.destroyed.borrow().len(), 1);
        assert_eq!(pool.stats().oversized_retired_count, 0);
        assert_eq!(pool.stats().free_bytes, 0);
        assert_eq!(pool.stats().retired_bytes, 0);
        assert_eq!(dev.live_bytes(), 0);

        // Unsubmitted oversized buffer is destroyed immediately.
        let big2 = pool
            .acquire_with(&dev, big_size, 10, || panic!("unexpected query"))
            .unwrap();
        pool.recycle_unsubmitted(&dev, [big2]);
        assert_eq!(dev.destroyed.borrow().len(), 2);
        assert_eq!(dev.live_bytes(), 0);
    }

    #[test]
    fn byte_and_per_bucket_caps_evict_excess_on_recycle_and_reclaim() {
        let dev = FakeDevice::new();
        let pool = StagingBufferPool::new(StagingPoolLimits {
            max_total_bytes: 2048,
            max_per_bucket: 2,
        });

        let a = pool.acquire_with(&dev, 1024, 0, || 0).unwrap();
        let b = pool.acquire_with(&dev, 1024, 0, || 0).unwrap();
        let c = pool.acquire_with(&dev, 1024, 0, || 0).unwrap();
        let d = pool.acquire_with(&dev, 512, 0, || 0).unwrap();

        // Fill 1024B bucket to both per-bucket cap (2) and total byte cap (2048).
        pool.recycle_unsubmitted(&dev, [a, b, c, d]);
        assert_eq!(pool.stats().free_count, 2);
        assert_eq!(pool.stats().free_bytes, 2048);
        assert_eq!(dev.destroyed.borrow().len(), 2);
        assert_eq!(dev.live_count(), 2);
        assert_eq!(dev.live_bytes(), 2048);

        // Submitted excess waits until timeline completes, then evicts on reclaim.
        let e = pool.acquire_with(&dev, 1024, 0, || 0).unwrap();
        let f = pool.acquire_with(&dev, 1024, 0, || 0).unwrap();
        let g = pool.acquire_with(&dev, 1024, 0, || 0).unwrap();
        pool.retire_submitted(&dev, 3, [e, f, g]);
        assert_eq!(pool.stats().retired_count, 3);
        pool.reclaim(&dev, 2);
        assert_eq!(pool.stats().retired_count, 3);
        pool.reclaim(&dev, 3);
        assert_eq!(pool.stats().retired_count, 0);
        assert_eq!(pool.stats().free_count, 2);
        assert_eq!(pool.stats().free_bytes, 2048);
        assert_eq!(dev.live_bytes(), 2048);

        pool.destroy_all(&dev);
        assert_eq!(dev.live_count(), 0);
        assert_eq!(dev.live_bytes(), 0);
    }

    #[test]
    fn ledger_counts_do_not_churn_across_reuse() {
        let dev = FakeDevice::new();
        let pool = StagingBufferPool::new(StagingPoolLimits::default());

        let first = pool.acquire_with(&dev, 2048, 0, || 0).unwrap();
        assert_eq!(dev.created.borrow().len(), 1);
        assert_eq!(dev.destroyed.borrow().len(), 0);

        for frame in 1u64..=10 {
            pool.retire_submitted(&dev, frame, [first]);
            let reused = pool
                .acquire_with(&dev, 1500, frame, || panic!("unexpected query"))
                .unwrap();
            assert_eq!(reused.id, first.id);
        }
        assert_eq!(dev.created.borrow().len(), 1);
        assert_eq!(dev.destroyed.borrow().len(), 0);
        assert_eq!(dev.live_bytes(), 2048);

        pool.retire_submitted(&dev, 11, [first]);
        pool.destroy_all(&dev);
        assert_eq!(dev.created.borrow().len(), 1);
        assert_eq!(dev.destroyed.borrow().len(), 1);
        assert_eq!(dev.live_bytes(), 0);
    }
}
