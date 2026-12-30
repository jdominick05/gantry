//! Shared command pools for [`VkHost`](super::VkHost), with no Vulkan call of
//! its own: the device is behind [`PoolDevice`], so every rule is tested
//! without one.
//!
//! A command list takes a pool when it begins, records into one primary buffer
//! of it and gives the pool back when it ends: while a list records, the pool
//! is its alone. The buffer stays the list's until a submission runs it, or the
//! list is reset or destroyed. Then it is only marked finished, with the
//! host-timeline value it may be freed at, and the pool's next owner frees it.
//! A host so needs about as many pools as lists it records at once, however
//! many lists it keeps; that matters where a driver holds megabytes for each
//! pool.
//!
//! What Vulkan asks for this (specification, chapter "Command Buffers"):
//!
//! - "Command Buffer Allocation and Management": allocating, beginning,
//!   recording, ending and freeing a buffer need its pool externally
//!   synchronised. A pool has one owner at a time here, and the lock of
//!   [`SharedPools`] passes it from one thread to the next.
//! - `vkFreeCommandBuffers` in the same section: the buffers being freed must
//!   not be pending; others of the pool may be. `vkResetCommandPool` needs
//!   that of all of them, and is used only when none is left.
//! - "Command Buffer Submission": `vkQueueSubmit2` needs the queue and the
//!   fence externally synchronised, not the pools of the buffers, so a list may
//!   record into a pool while another buffer of it is submitted.
//!
//! What a pool holds is not something Vulkan reports, and freeing a buffer need
//! not give its memory back to the system. So a pool that a very long list grew,
//! or that has taken very much since it was last empty, is handed out no more
//! and destroyed once nothing of it is left; and one that empties after as much
//! as a very long list over several lists is reset with `RELEASE_RESOURCES`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use ash::vk;
use gantry_host_api::command::CommandListKind;
use gantry_host_api::device::HostMemoryStats;

/// Memory assumed per idle `VkCommandPool`.
///
/// A desktop driver was measured to take 2 MiB of device memory at the first
/// `vkBeginCommandBuffer`, even for an empty list, and to keep it over a reset
/// without `RELEASE_RESOURCES`. Drivers that take less are bounded more tightly
/// than they need to be.
pub(crate) const POOL_BASE_BYTES: u64 = 2 * 1024 * 1024;

/// Recorded-stream estimate of one list at which its pool is handed out no
/// more.
pub(crate) const POOL_DISCARD_BYTES: u64 = 4 * POOL_BASE_BYTES;

/// The same for all the lists a pool has taken since it was last empty.
pub(crate) const POOL_RETIRE_BYTES: u64 = 8 * POOL_DISCARD_BYTES;

/// Estimated command-stream bytes per recorded command for memory bounding.
pub(crate) const CMD_BASE_BYTES: u64 = 256;
pub(crate) const CMD_BARRIER_BYTES: u64 = 128;
pub(crate) const CMD_RENDER_PASS_BYTES: u64 = 512;
pub(crate) const CMD_PUSH_BYTES: u64 = 128;

/// Which lists may share a pool.
///
/// User command lists share pools of the same Vulkan queue family and
/// [`CommandListKind`]; host-internal transition lists use their own small set
/// per queue family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PoolKey {
    List { family: u32, kind: CommandListKind },
    Internal { family: u32 },
}

impl PoolKey {
    pub(crate) fn family(self) -> u32 {
        match self {
            Self::List { family, .. } | Self::Internal { family } => family,
        }
    }
}

/// How many idle pools are kept, and when one is handed out no more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolCacheLimits {
    /// Maximum idle pools per `(family, kind)`.
    pub(crate) max_per_bucket: usize,
    /// Maximum idle pools for host-internal transition lists.
    pub(crate) max_internal: usize,
    /// Maximum idle pools altogether.
    pub(crate) max_total_pools: usize,
    /// [`POOL_DISCARD_BYTES`].
    pub(crate) discard_bytes: u64,
    /// [`POOL_RETIRE_BYTES`].
    pub(crate) retire_bytes: u64,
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
        let idle_bytes = if reported_bytes == 0 {
            2 * POOL_BASE_BYTES
        } else if unified_memory {
            // Unified-memory devices (integrated GPUs, ARM64 SoCs, software
            // rasterizers) share system RAM with the GPU, so budget tightly.
            (reported_bytes / 512).clamp(4 * POOL_BASE_BYTES, 16 * POOL_BASE_BYTES)
        } else {
            (reported_bytes / 256).clamp(8 * POOL_BASE_BYTES, 64 * POOL_BASE_BYTES)
        };
        let byte_pool_cap = usize::try_from(idle_bytes / POOL_BASE_BYTES)
            .unwrap_or(usize::MAX)
            .max(1);
        // A pool is held while a list records, which lasts from its begin to
        // its end, so a caller can have more lists open than threads. Few idle
        // pools are worth their memory.
        let desired_per_bucket = (threads * 2).clamp(8, 24);
        let max_total_pools = (desired_per_bucket + 8).min(byte_pool_cap);
        Self {
            max_per_bucket: desired_per_bucket.min(max_total_pools),
            max_internal: 4usize.min(max_total_pools),
            max_total_pools,
            discard_bytes: POOL_DISCARD_BYTES,
            retire_bytes: POOL_RETIRE_BYTES,
        }
    }
}

/// The calls [`SharedPools`] makes on a device. Each is made with no lock of
/// the pools held, by the one that owns the pool it names.
pub(crate) trait PoolDevice {
    type Pool: Copy;
    type Buffer: Copy;
    type Error;

    fn create_pool(&self, family: u32) -> Result<Self::Pool, Self::Error>;
    /// One primary command buffer of `pool`.
    fn allocate(&self, pool: Self::Pool) -> Result<Self::Buffer, Self::Error>;
    /// Free buffers of `pool`, none of which is pending.
    fn free(&self, pool: Self::Pool, buffers: &[Self::Buffer]);
    /// Reset `pool`, which has no buffer left, and give its memory back if
    /// `release`.
    fn reset(&self, pool: Self::Pool, release: bool) -> Result<(), Self::Error>;
    /// Destroy `pool` and with it every buffer of it, none of which is pending.
    fn destroy_pool(&self, pool: Self::Pool);
}

/// Names a pool; never used twice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct PoolId(u64);

/// A pool that is the caller's until [`SharedPools::give_back`], and one new
/// buffer of it that is the caller's until [`SharedPools::finish`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lease<P, B> {
    pub(crate) id: PoolId,
    pub(crate) pool: P,
    pub(crate) buffer: B,
}

struct Pool<P, B> {
    raw: P,
    key: PoolKey,
    /// Buffers allocated from it and not freed.
    buffers: usize,
    /// Those of them that nobody records or submits again, each with the
    /// host-timeline value it may be freed at.
    finished: Vec<(u64, B)>,
    held: bool,
    /// Recorded-stream estimate of every list since the pool was last empty.
    recorded: u64,
}

impl<P, B> Pool<P, B> {
    /// Whether no buffer is left that a list still has or the GPU may run.
    fn is_done(&self, completed: u64) -> bool {
        !self.held
            && self.finished.len() == self.buffers
            && self.finished.iter().all(|&(value, _)| value <= completed)
    }
}

/// What the next owner of an idle pool does with it first.
struct Taken<P, B> {
    id: PoolId,
    raw: P,
    free: Vec<B>,
    /// Set when no buffer is left: whether the reset gives the memory back.
    reset: Option<bool>,
}

struct Set<P, B> {
    limits: PoolCacheLimits,
    pools: HashMap<PoolId, Pool<P, B>>,
    /// Pools nobody records into, last given back first out.
    idle: HashMap<PoolKey, Vec<PoolId>>,
    /// Pools that are handed out no more and wait for their last buffer.
    retired: Vec<PoolId>,
    last_id: u64,
    lost: bool,
    held: usize,
    buffers: usize,
    recording_lists: usize,
    peak_pools: usize,
    peak_buffers: usize,
    peak_recording_lists: usize,
    created: u64,
    reused: u64,
}

impl<P: Copy, B: Copy> Set<P, B> {
    fn note_taken(&mut self, key: PoolKey) {
        self.held += 1;
        self.buffers += 1;
        self.peak_buffers = self.peak_buffers.max(self.buffers);
        if matches!(key, PoolKey::List { .. }) {
            self.recording_lists += 1;
            self.peak_recording_lists = self.peak_recording_lists.max(self.recording_lists);
        }
    }

    /// Take the idle pool of `key` given back last, with the finished buffers
    /// that have completed by `completed`.
    fn take(&mut self, key: PoolKey, completed: u64) -> Option<Taken<P, B>> {
        if self.lost {
            return None;
        }
        let id = self.idle.get_mut(&key)?.pop()?;
        let pool = self.pools.get_mut(&id).expect("an idle pool is in the set");
        let mut free = Vec::new();
        pool.finished.retain(|&(value, buffer)| {
            let done = value <= completed;
            if done {
                free.push(buffer);
            }
            !done
        });
        pool.buffers -= free.len();
        let reset = (pool.buffers == 0)
            .then(|| std::mem::take(&mut pool.recorded) >= self.limits.discard_bytes);
        pool.buffers += 1;
        pool.held = true;
        let raw = pool.raw;
        self.buffers -= free.len();
        self.reused += 1;
        self.note_taken(key);
        Some(Taken {
            id,
            raw,
            free,
            reset,
        })
    }

    fn add(&mut self, key: PoolKey, raw: P) -> PoolId {
        self.last_id += 1;
        let id = PoolId(self.last_id);
        let pool = Pool {
            raw,
            key,
            buffers: 1,
            finished: Vec::new(),
            held: true,
            recorded: 0,
        };
        self.pools.insert(id, pool);
        self.created += 1;
        self.peak_pools = self.peak_pools.max(self.pools.len());
        self.note_taken(key);
        id
    }

    /// The owner of `id` records no more. It goes to the idle pools unless
    /// `retire`, or a bound says it should not be kept.
    fn give_back(&mut self, id: PoolId, recorded: u64, retire: bool) {
        let limits = self.limits;
        let idle_total: usize = self.idle.values().map(Vec::len).sum();
        let Some(pool) = self.pools.get_mut(&id) else {
            return;
        };
        debug_assert!(pool.held);
        pool.held = false;
        pool.recorded = pool.recorded.saturating_add(recorded);
        let (key, grown) = (
            pool.key,
            recorded >= limits.discard_bytes || pool.recorded >= limits.retire_bytes,
        );
        self.held -= 1;
        if matches!(key, PoolKey::List { .. }) {
            self.recording_lists -= 1;
        }
        let cap = match key {
            PoolKey::List { .. } => limits.max_per_bucket,
            PoolKey::Internal { .. } => limits.max_internal,
        };
        let idle = self.idle.entry(key).or_default();
        if retire || self.lost || grown || idle.len() >= cap || idle_total >= limits.max_total_pools
        {
            self.retired.push(id);
        } else {
            idle.push(id);
        }
    }

    fn remove(&mut self, id: PoolId) -> Option<P> {
        let pool = self.pools.remove(&id)?;
        self.buffers -= pool.buffers;
        Some(pool.raw)
    }
}

/// Every command pool of one host.
pub(crate) struct SharedPools<P, B> {
    /// A leaf lock; no device call is made while it is held.
    set: Mutex<Set<P, B>>,
    /// The length of `Set::retired`, so that a submission with none to destroy
    /// takes no lock.
    retired: AtomicUsize,
}

impl<P: Copy, B: Copy> SharedPools<P, B> {
    pub(crate) fn new(limits: PoolCacheLimits) -> Self {
        Self {
            set: Mutex::new(Set {
                limits,
                pools: HashMap::new(),
                idle: HashMap::new(),
                retired: Vec::new(),
                last_id: 0,
                lost: false,
                held: 0,
                buffers: 0,
                recording_lists: 0,
                peak_pools: 0,
                peak_buffers: 0,
                peak_recording_lists: 0,
                created: 0,
                reused: 0,
            }),
            retired: AtomicUsize::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Set<P, B>> {
        self.set.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    fn publish_retired(&self, set: &Set<P, B>) {
        self.retired.store(set.retired.len(), Ordering::Release);
    }

    /// An idle pool of `key`, or a new one, and a new buffer of it. `completed`
    /// is a host-timeline value the GPU has reached.
    pub(crate) fn acquire<D>(
        &self,
        device: &D,
        key: PoolKey,
        completed: u64,
    ) -> Result<Lease<P, B>, D::Error>
    where
        D: PoolDevice<Pool = P, Buffer = B>,
    {
        let taken = self.lock().take(key, completed);
        let (id, pool, ready) = match taken {
            Some(taken) => {
                if !taken.free.is_empty() {
                    device.free(taken.raw, &taken.free);
                }
                let ready = taken
                    .reset
                    .map_or(Ok(()), |release| device.reset(taken.raw, release));
                (taken.id, taken.raw, ready)
            }
            None => {
                let pool = device.create_pool(key.family())?;
                (self.lock().add(key, pool), pool, Ok(()))
            }
        };
        match ready.and_then(|()| device.allocate(pool)) {
            Ok(buffer) => Ok(Lease { id, pool, buffer }),
            Err(error) => {
                // The buffer counted for the caller was never made.
                let mut set = self.lock();
                if let Some(entry) = set.pools.get_mut(&id) {
                    entry.buffers -= 1;
                    set.buffers -= 1;
                }
                set.give_back(id, 0, true);
                self.publish_retired(&set);
                Err(error)
            }
        }
    }

    /// The caller records into the pool no more. `recorded` estimates the
    /// bytes of the list it recorded.
    pub(crate) fn give_back(&self, id: PoolId, recorded: u64) {
        let mut set = self.lock();
        set.give_back(id, recorded, false);
        self.publish_retired(&set);
    }

    /// Nobody records or submits `buffer` again. It is freed once the GPU has
    /// reached `value`; 0 for one that was never submitted.
    pub(crate) fn finish(&self, id: PoolId, buffer: B, value: u64) {
        if let Some(pool) = self.lock().pools.get_mut(&id) {
            pool.finished.push((value, buffer));
        }
    }

    /// Destroy the retired pools with nothing left that `completed` does not
    /// cover.
    pub(crate) fn reclaim<D>(&self, device: &D, completed: u64)
    where
        D: PoolDevice<Pool = P, Buffer = B>,
    {
        if self.retired.load(Ordering::Acquire) == 0 {
            return;
        }
        let done: Vec<P> = {
            let mut set = self.lock();
            let retired = std::mem::take(&mut set.retired);
            let (done, waiting): (Vec<_>, Vec<_>) = retired
                .into_iter()
                .partition(|id| set.pools[id].is_done(completed));
            set.retired = waiting;
            self.publish_retired(&set);
            done.into_iter().filter_map(|id| set.remove(id)).collect()
        };
        for pool in done {
            device.destroy_pool(pool);
        }
    }

    /// The device is lost: hand no pool out again, and destroy those no list
    /// has a buffer of and `completed` covers. The rest go by
    /// [`Self::reclaim`] or [`Self::destroy_all`].
    pub(crate) fn lose<D>(&self, device: &D, completed: u64)
    where
        D: PoolDevice<Pool = P, Buffer = B>,
    {
        let done: Vec<P> = {
            let mut set = self.lock();
            set.lost = true;
            let idle: Vec<PoolId> = set.idle.drain().flat_map(|(_, ids)| ids).collect();
            set.retired.extend(idle);
            let retired = std::mem::take(&mut set.retired);
            let (done, waiting): (Vec<_>, Vec<_>) = retired
                .into_iter()
                .partition(|id| set.pools[id].is_done(completed));
            set.retired = waiting;
            self.publish_retired(&set);
            done.into_iter().filter_map(|id| set.remove(id)).collect()
        };
        for pool in done {
            device.destroy_pool(pool);
        }
    }

    /// Destroy every pool: for the teardown of an idle device.
    pub(crate) fn destroy_all<D>(&self, device: &D)
    where
        D: PoolDevice<Pool = P, Buffer = B>,
    {
        let all: Vec<P> = {
            let mut set = self.lock();
            set.idle.clear();
            set.retired.clear();
            set.held = 0;
            set.recording_lists = 0;
            set.buffers = 0;
            self.publish_retired(&set);
            set.pools.drain().map(|(_, pool)| pool.raw).collect()
        };
        for pool in all {
            device.destroy_pool(pool);
        }
    }

    /// Fill the command pool fields of `stats`.
    pub(crate) fn report(&self, stats: &mut HostMemoryStats) {
        let set = self.lock();
        stats.live_command_pools = set.pools.len() as u64;
        stats.command_pools_held = set.held as u64;
        stats.command_pools_in_flight = set.retired.len() as u64;
        stats.command_pools_cached = set.idle.values().map(|ids| ids.len() as u64).sum();
        stats.command_pools_created = set.created;
        stats.command_pools_reused = set.reused;
        stats.command_pools_peak = set.peak_pools as u64;
        stats.command_buffers_live = set.buffers as u64;
        stats.command_buffers_peak = set.peak_buffers as u64;
        stats.command_lists_recording_peak = set.peak_recording_lists as u64;
    }

    #[cfg(test)]
    pub(crate) fn limits(&self) -> PoolCacheLimits {
        self.lock().limits
    }

    #[cfg(test)]
    pub(crate) fn set_limits(&self, limits: PoolCacheLimits) {
        self.lock().limits = limits;
    }
}

#[cfg(test)]
mod tests;
