//! Shared command pools for [`VkHost`](super::VkHost), with no Vulkan call of
//! its own: the device is behind [`PoolDevice`], so every rule is tested
//! without one.
//!
//! A command list takes a pool when it begins, records into one primary buffer
//! of it and gives the pool back when it ends: while a list records, the pool
//! is its alone. The buffer stays the list's until a submission runs it, or the
//! list is reset or destroyed. Then it is only marked finished, with the
//! host-timeline value it may be reset at; once all buffers of the pool are
//! finished and completed, its next owner resets the pool and reuses them as
//! spares without allocating again. A host so needs about as many pools as
//! lists it records at once, however many lists it keeps; that matters where a
//! driver holds megabytes for each pool.
//!
//! What Vulkan asks for this (specification, chapter "Command Buffers"):
//!
//! - "Command Buffer Allocation and Management": allocating, beginning,
//!   recording, ending and resetting a buffer or pool need its pool externally
//!   synchronised. A pool has one owner at a time here, and the lock of
//!   [`SharedPools`] passes it from one thread to the next.
//! - `vkResetCommandPool` in the same section: none of the pool's buffers may
//!   be pending or recording when it runs, and it returns every buffer of the
//!   pool to the initial state so they can be begun again without
//!   `vkAllocateCommandBuffers`.
//! - "Command Buffer Submission": `vkQueueSubmit2` needs the queue and the
//!   fence externally synchronised, not the pools of the buffers, so a list may
//!   record into a pool while another buffer of it is submitted.
//!
//! What a pool holds is not something Vulkan reports, so a reset is what bounds
//! a pool. A pool that lists take one after the other need never be ready to
//! reset: the last one's buffer is still to run when the next one begins. So a
//! pool that has charged [`POOL_DRAIN_BYTES`] since its last reset (with at
//! least [`POOL_MIN_LIST_BYTES`] per list so tiny or empty lists are bounded
//! too) drains: no list takes it until the GPU has finished all of it, and then
//! it is reset and used again. A pool that a very long list grew is destroyed
//! once nothing of it is left, and one that resets after an oversized list
//! (`> discard_bytes / 2`) pushed cumulative volume past `discard_bytes`, or
//! after cumulative volume alone reaches `release_bytes`, is reset with
//! `RELEASE_RESOURCES`. Normal small-list pools reset without
//! `RELEASE_RESOURCES` and also reset once [`POOL_RESET_FINISHED_BUFFERS`]
//! completed buffers accumulate, keeping each pool's working set compact
//! without forcing kernel GPU-VA frees.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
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

/// The same for all the lists a pool has taken since it was last reset at which
/// it takes no more until all of its buffers are done.
pub(crate) const POOL_DRAIN_BYTES: u64 = 2 * POOL_BASE_BYTES;

/// Cumulative recorded-stream estimate across lists since the last reset at
/// which a reset passes `RELEASE_RESOURCES` even if no single list was
/// oversized. Kept well above [`POOL_DISCARD_BYTES`] so steady-state small
/// lists reset without triggering driver GPU-VA unmaps.
pub(crate) const POOL_RELEASE_BYTES: u64 = 4 * POOL_DISCARD_BYTES;

/// Completed finished-buffer count at which an idle pool resets (without
/// `RELEASE_RESOURCES` for normal lists) even if a spare remains, bounding
/// per-pool command buffer accumulation.
pub(crate) const POOL_RESET_FINISHED_BUFFERS: usize = 16;

/// Minimum bytes charged per list for drain/reset accounting so a pool holding
/// many tiny or empty lists still reaches [`POOL_DRAIN_BYTES`] and resets.
pub(crate) const POOL_MIN_LIST_BYTES: u64 = 16 * 1024;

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
    /// [`POOL_RELEASE_BYTES`].
    pub(crate) release_bytes: u64,
    /// [`POOL_DRAIN_BYTES`].
    pub(crate) drain_bytes: u64,
    /// [`POOL_MIN_LIST_BYTES`].
    pub(crate) min_list_bytes: u64,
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
            release_bytes: POOL_RELEASE_BYTES,
            drain_bytes: POOL_DRAIN_BYTES,
            min_list_bytes: POOL_MIN_LIST_BYTES,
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
    /// Reset `pool`, which has no pending or owned buffer left, returning its
    /// buffers to the initial state, and give its memory back if `release`.
    fn reset(&self, pool: Self::Pool, release: bool) -> Result<(), Self::Error>;
    /// Destroy `pool` and with it every buffer of it, none of which is pending.
    fn destroy_pool(&self, pool: Self::Pool);
}

/// Names a pool; never used twice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct PoolId(u64);

/// A pool that is the caller's until [`SharedPools::give_back`], and one buffer
/// of it (reused from a reset spare or newly allocated) in the initial state
/// that is the caller's until [`SharedPools::finish`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lease<P, B> {
    pub(crate) id: PoolId,
    pub(crate) pool: P,
    pub(crate) buffer: B,
}

struct Pool<P, B> {
    raw: P,
    key: PoolKey,
    /// Buffers allocated from it: each is either owned by a list, in
    /// `finished`, or in `spares`.
    buffers: usize,
    /// Those of them that nobody records or submits again, each with the
    /// host-timeline value it may be reset at.
    finished: Vec<(u64, B)>,
    /// Buffers already reset to Vulkan's initial state and ready to reuse
    /// without calling `allocate`.
    spares: Vec<B>,
    held: bool,
    /// Whether this pool currently sits in `Set::retired` or `Set::draining`.
    waiting: bool,
    /// Recorded-stream estimate charged across lists since the last reset.
    recorded: u64,
    /// Largest single list `recorded` estimate seen since the last reset.
    max_list_recorded: u64,
}

impl<P, B> Pool<P, B> {
    /// Whether no buffer is left that a list still has or the GPU may run.
    fn is_done(&self, completed: u64) -> bool {
        !self.held
            && self.spares.len() + self.finished.len() == self.buffers
            && self.finished.iter().all(|&(value, _)| value <= completed)
    }

    /// Minimum `completed` value at which [`Self::is_done`] becomes true, or
    /// `None` if a buffer is still held or unsubmitted.
    fn ready_at(&self) -> Option<u64> {
        if self.held || self.spares.len() + self.finished.len() != self.buffers {
            return None;
        }
        Some(
            self.finished
                .iter()
                .map(|&(value, _)| value)
                .max()
                .unwrap_or(0),
        )
    }

    /// Whether this pool already holds a reset spare buffer below both the
    /// drain and discard thresholds, so it can be reused without querying GPU
    /// completion, resetting, or allocating.
    fn has_ready_spare(&self, limits: &PoolCacheLimits) -> bool {
        !self.spares.is_empty()
            && self.recorded < limits.drain_bytes
            && self.recorded < limits.discard_bytes
    }
}

/// Result of attempting to acquire a pool using only a cached completion value.
enum TakeAttempt<P, B> {
    Taken(Taken<P, B>),
    /// Device is lost, or no idle pool exists and no draining pool for this key
    /// can settle.
    CreateNew,
    /// A fresh completion query (run outside the lock) may settle a draining
    /// pool or let an idle pool reset.
    NeedCompleted,
}

/// What the next owner of an idle pool does with it first.
struct Taken<P, B> {
    id: PoolId,
    raw: P,
    /// A spare buffer already in initial state (after `reset`, if any).
    reused: Option<B>,
    /// Set when the pool is reset first: whether the reset gives memory back.
    reset: Option<bool>,
}

struct Set<P, B> {
    limits: PoolCacheLimits,
    pools: HashMap<PoolId, Pool<P, B>>,
    /// Pools nobody records into, last given back first out.
    idle: HashMap<PoolKey, Vec<PoolId>>,
    /// Pools that are handed out no more and wait for their last buffer.
    retired: Vec<PoolId>,
    /// Pools that are handed out again once nothing of them is left to run.
    draining: Vec<PoolId>,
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
        if matches!(key, PoolKey::List { .. }) {
            self.recording_lists += 1;
            self.peak_recording_lists = self.peak_recording_lists.max(self.recording_lists);
        }
    }

    /// Choose an idle pool index from `ids`: keep LIFO locality when the top
    /// pool already holds a ready spare; otherwise prefer any pool with a ready
    /// spare (most recently returned first), then any pool that is already
    /// resettable at `completed`, falling back to LIFO.
    fn pick_idle_index(&self, ids: &[PoolId], completed: u64) -> Option<usize> {
        let last = ids.len().checked_sub(1)?;
        if self.pools[&ids[last]].has_ready_spare(&self.limits) {
            return Some(last);
        }
        if let Some(index) = ids[..last]
            .iter()
            .rposition(|id| self.pools[id].has_ready_spare(&self.limits))
        {
            return Some(index);
        }
        if let Some(index) = ids.iter().rposition(|id| {
            let pool = &self.pools[id];
            !pool.finished.is_empty() && pool.is_done(completed)
        }) {
            return Some(index);
        }
        Some(last)
    }

    fn finish_take(&mut self, id: PoolId, key: PoolKey, completed: u64) -> Taken<P, B> {
        let pool = self.pools.get_mut(&id).expect("an idle pool is in the set");
        // The host takes its own pools while it holds locks, so their reset
        // gives nothing back; they record barriers only.
        let own = matches!(key, PoolKey::Internal { .. });
        let should_reset = pool.is_done(completed)
            && !pool.finished.is_empty()
            && (pool.spares.is_empty()
                || pool.finished.len() >= POOL_RESET_FINISHED_BUFFERS
                || pool.recorded >= self.limits.drain_bytes
                || pool.recorded >= self.limits.discard_bytes);
        let reset = if should_reset {
            let recorded = std::mem::take(&mut pool.recorded);
            let max_list = std::mem::take(&mut pool.max_list_recorded);
            let release = !own
                && ((max_list > self.limits.discard_bytes / 2
                    && recorded >= self.limits.discard_bytes)
                    || recorded >= self.limits.release_bytes);
            pool.spares
                .extend(pool.finished.drain(..).map(|(_, buffer)| buffer));
            Some(release)
        } else {
            None
        };
        let reused = pool.spares.pop();
        if reused.is_none() {
            pool.buffers += 1;
            self.buffers += 1;
            self.peak_buffers = self.peak_buffers.max(self.buffers);
        }
        pool.held = true;
        let raw = pool.raw;
        self.reused += 1;
        self.note_taken(key);
        Taken {
            id,
            raw,
            reused,
            reset,
        }
    }

    /// Try to acquire a pool for `key` using only `cached_completed` (no driver
    /// query). Prefers any idle pool with a ready spare below drain/discard
    /// thresholds even if pools are draining, and requests a fresh completion
    /// query only when it could settle a draining pool for `key` or allow an
    /// idle pool for `key` to reset.
    fn try_take_fast(&mut self, key: PoolKey, cached_completed: u64) -> TakeAttempt<P, B> {
        if self.lost {
            return TakeAttempt::CreateNew;
        }
        self.settle_drained(cached_completed);
        let ready_idx = self.idle.get(&key).and_then(|ids| {
            let last = ids.len().checked_sub(1)?;
            if self.pools[&ids[last]].has_ready_spare(&self.limits) {
                Some(last)
            } else {
                ids[..last]
                    .iter()
                    .rposition(|id| self.pools[id].has_ready_spare(&self.limits))
            }
        });
        if let Some(index) = ready_idx {
            let id = self
                .idle
                .get_mut(&key)
                .expect("idle bucket exists")
                .remove(index);
            return TakeAttempt::Taken(self.finish_take(id, key, cached_completed));
        }
        if self.draining.iter().any(|id| self.pools[id].key == key) {
            return TakeAttempt::NeedCompleted;
        }
        let Some(ids) = self.idle.get(&key).filter(|ids| !ids.is_empty()) else {
            return TakeAttempt::CreateNew;
        };
        if let Some(index) = ids.iter().rposition(|id| {
            let pool = &self.pools[id];
            !pool.finished.is_empty() && pool.is_done(cached_completed)
        }) {
            let id = self
                .idle
                .get_mut(&key)
                .expect("idle bucket exists")
                .remove(index);
            return TakeAttempt::Taken(self.finish_take(id, key, cached_completed));
        }
        let could_reset = ids.iter().any(|id| {
            let pool = &self.pools[id];
            !pool.finished.is_empty() && pool.spares.len() + pool.finished.len() == pool.buffers
        });
        if could_reset {
            return TakeAttempt::NeedCompleted;
        }
        let id = self
            .idle
            .get_mut(&key)
            .expect("idle bucket exists")
            .pop()
            .expect("idle bucket non-empty");
        TakeAttempt::Taken(self.finish_take(id, key, cached_completed))
    }

    /// Take an idle pool of `key`, preferring ready spares and resettable
    /// pools, resetting when all of its buffers are complete and either no
    /// spare is left or its cumulative charge reached the drain/discard
    /// threshold.
    fn take(&mut self, key: PoolKey, completed: u64) -> Option<Taken<P, B>> {
        if self.lost {
            return None;
        }
        self.settle_drained(completed);
        let index = self.pick_idle_index(self.idle.get(&key)?, completed)?;
        let id = self.idle.get_mut(&key)?.remove(index);
        Some(self.finish_take(id, key, completed))
    }

    fn add(&mut self, key: PoolKey, raw: P) -> PoolId {
        self.last_id += 1;
        let id = PoolId(self.last_id);
        let pool = Pool {
            raw,
            key,
            buffers: 1,
            finished: Vec::new(),
            spares: Vec::new(),
            held: true,
            waiting: false,
            recorded: 0,
            max_list_recorded: 0,
        };
        self.pools.insert(id, pool);
        self.buffers += 1;
        self.peak_buffers = self.peak_buffers.max(self.buffers);
        self.created += 1;
        self.peak_pools = self.peak_pools.max(self.pools.len());
        self.note_taken(key);
        id
    }

    /// The owner of `id` records no more. It goes to the idle pools, or drains
    /// first, unless `retire`, a very long list or a lost device says it is not
    /// to be used again.
    fn give_back(&mut self, id: PoolId, recorded: u64, retire: bool) {
        let limits = self.limits;
        let Some(pool) = self.pools.get_mut(&id) else {
            return;
        };
        debug_assert!(pool.held);
        pool.held = false;
        let charge = recorded.max(limits.min_list_bytes);
        pool.recorded = pool.recorded.saturating_add(charge);
        pool.max_list_recorded = pool.max_list_recorded.max(recorded);
        let (key, drains) = (pool.key, pool.recorded >= limits.drain_bytes);
        self.held -= 1;
        if matches!(key, PoolKey::List { .. }) {
            self.recording_lists -= 1;
        }
        if retire || self.lost || recorded >= limits.discard_bytes {
            pool.waiting = true;
            self.retired.push(id);
        } else if drains {
            pool.waiting = true;
            self.draining.push(id);
        } else {
            self.keep_idle(id, key);
        }
    }

    /// Keep `id` for the next list of its kind, within the bounds. Where all
    /// the room is taken by other kinds, the one that has the most gives up its
    /// oldest, so that a burst of one kind does not keep the others out.
    fn keep_idle(&mut self, id: PoolId, key: PoolKey) {
        let cap = match key {
            PoolKey::List { .. } => self.limits.max_per_bucket,
            PoolKey::Internal { .. } => self.limits.max_internal,
        };
        if self.idle.get(&key).map_or(0, Vec::len) >= cap {
            self.pools
                .get_mut(&id)
                .expect("kept pool is in the set")
                .waiting = true;
            self.retired.push(id);
            return;
        }
        let total: usize = self.idle.values().map(Vec::len).sum();
        if total >= self.limits.max_total_pools {
            let most = self
                .idle
                .iter_mut()
                .filter(|(&other, ids)| other != key && !ids.is_empty())
                .max_by_key(|(_, ids)| ids.len());
            let Some((_, ids)) = most else {
                self.pools
                    .get_mut(&id)
                    .expect("kept pool is in the set")
                    .waiting = true;
                self.retired.push(id);
                return;
            };
            let evicted = ids.remove(0);
            self.pools
                .get_mut(&evicted)
                .expect("evicted pool is in the set")
                .waiting = true;
            self.retired.push(evicted);
        }
        self.pools
            .get_mut(&id)
            .expect("kept pool is in the set")
            .waiting = false;
        self.idle.entry(key).or_default().push(id);
    }

    /// Hand the drained pools that are done by `completed` out again.
    fn settle_drained(&mut self, completed: u64) {
        if self.draining.is_empty() {
            return;
        }
        let pools = &self.pools;
        let (done, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut self.draining)
            .into_iter()
            .partition(|id| pools[id].is_done(completed));
        self.draining = waiting;
        for id in done {
            let key = self.pools[&id].key;
            self.keep_idle(id, key);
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
    /// How many pools are retired or draining, so that a submission with none
    /// to look at takes no lock.
    waiting: AtomicUsize,
    /// How many pools are retired (waiting to be destroyed), so list resets
    /// and destroys skip completion polls when pools are only draining.
    retired: AtomicUsize,
    /// Lower bound on the host-timeline completion value at which any waiting
    /// (`retired` or `draining`) pool can become ready; `u64::MAX` when no
    /// waiting pool has all buffers finished.
    min_waiting_value: AtomicU64,
}

impl<P: Copy, B: Copy> SharedPools<P, B> {
    pub(crate) fn new(limits: PoolCacheLimits) -> Self {
        Self {
            set: Mutex::new(Set {
                limits,
                pools: HashMap::new(),
                idle: HashMap::new(),
                retired: Vec::new(),
                draining: Vec::new(),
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
            waiting: AtomicUsize::new(0),
            retired: AtomicUsize::new(0),
            min_waiting_value: AtomicU64::new(u64::MAX),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Set<P, B>> {
        self.set.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    fn publish_waiting(&self, set: &Set<P, B>) {
        let retired = set.retired.len();
        let waiting = retired + set.draining.len();
        let min_value = if waiting == 0 {
            u64::MAX
        } else {
            set.retired
                .iter()
                .chain(set.draining.iter())
                .filter_map(|id| {
                    let pool = &set.pools[id];
                    debug_assert!(pool.waiting);
                    pool.ready_at()
                })
                .min()
                .unwrap_or(u64::MAX)
        };
        // Store `min_waiting_value` before `retired`/`waiting` (Release) so a
        // reader that loads `retired`/`waiting` first (Acquire) always observes
        // a bound <= every waiting pool's true `ready_at()`.
        self.min_waiting_value.store(min_value, Ordering::Release);
        self.retired.store(retired, Ordering::Release);
        self.waiting.store(waiting, Ordering::Release);
    }

    /// An idle pool of `key`, or a new one, and a buffer of it (reused or newly
    /// allocated) in the initial state. `cached_completed` is the last known
    /// completed host-timeline value; `completed_now` is invoked only outside
    /// the pool lock when a fresh value could settle a draining pool for `key`
    /// or let an idle pool for `key` reset.
    pub(crate) fn acquire_with<D, F>(
        &self,
        device: &D,
        key: PoolKey,
        cached_completed: u64,
        mut completed_now: F,
    ) -> Result<Lease<P, B>, D::Error>
    where
        D: PoolDevice<Pool = P, Buffer = B>,
        F: FnMut() -> u64,
    {
        let attempt = {
            let mut set = self.lock();
            let attempt = set.try_take_fast(key, cached_completed);
            self.publish_waiting(&set);
            attempt
        };
        let taken = match attempt {
            TakeAttempt::Taken(taken) => Some(taken),
            TakeAttempt::CreateNew => None,
            TakeAttempt::NeedCompleted => {
                // Always query completion outside `self.set`.
                let completed = completed_now();
                let mut set = self.lock();
                let taken = set.take(key, completed);
                self.publish_waiting(&set);
                taken
            }
        };
        let (id, pool, ready, reused) = match taken {
            Some(taken) => {
                let ready = taken
                    .reset
                    .map_or(Ok(()), |release| device.reset(taken.raw, release));
                (taken.id, taken.raw, ready, taken.reused)
            }
            None => {
                let pool = device.create_pool(key.family())?;
                (self.lock().add(key, pool), pool, Ok(()), None)
            }
        };
        let buffer = match ready {
            Ok(()) => match reused {
                Some(buffer) => Ok(buffer),
                None => device.allocate(pool),
            },
            Err(error) => Err(error),
        };
        match buffer {
            Ok(buffer) => Ok(Lease { id, pool, buffer }),
            Err(error) => {
                let mut set = self.lock();
                if let Some(entry) = set.pools.get_mut(&id) {
                    if let Some(buffer) = reused {
                        // Reset failed: keep the completed spare accounted for
                        // in `finished` so `is_done` stays true and `reclaim`
                        // destroys the retired pool.
                        entry.finished.push((0, buffer));
                    } else {
                        // The fresh buffer counted for the caller was never made.
                        entry.buffers -= 1;
                        set.buffers -= 1;
                    }
                }
                set.give_back(id, 0, true);
                self.publish_waiting(&set);
                Err(error)
            }
        }
    }

    /// An idle pool of `key`, or a new one, and a buffer of it (reused or newly
    /// allocated) in the initial state. `completed` is a host-timeline value
    /// the GPU has reached.
    #[cfg(test)]
    pub(crate) fn acquire<D>(
        &self,
        device: &D,
        key: PoolKey,
        completed: u64,
    ) -> Result<Lease<P, B>, D::Error>
    where
        D: PoolDevice<Pool = P, Buffer = B>,
    {
        self.acquire_with(device, key, completed, || completed)
    }

    /// The caller records into the pool no more. `recorded` estimates the
    /// bytes of the list it recorded.
    pub(crate) fn give_back(&self, id: PoolId, recorded: u64) {
        let mut set = self.lock();
        set.give_back(id, recorded, false);
        self.publish_waiting(&set);
    }

    /// Nobody records or submits `buffer` again. It may be reset and reused
    /// once the GPU has reached `value`; 0 for one that was never submitted.
    pub(crate) fn finish(&self, id: PoolId, buffer: B, value: u64) {
        let mut set = self.lock();
        let ready = {
            let Some(pool) = set.pools.get_mut(&id) else {
                return;
            };
            pool.finished.push((value, buffer));
            pool.waiting.then(|| pool.ready_at()).flatten()
        };
        if let Some(ready) = ready {
            // A waiting pool just finished its last buffer; lower the lock-free
            // bound while holding `self.set` so no `reclaim` can miss it.
            self.min_waiting_value.fetch_min(ready, Ordering::Release);
        }
    }

    /// Whether a pool waits to be destroyed or to be handed out again.
    pub(crate) fn has_waiting(&self) -> bool {
        self.waiting.load(Ordering::Acquire) != 0
    }

    /// Whether a pool waits to be destroyed.
    pub(crate) fn has_retired(&self) -> bool {
        self.retired.load(Ordering::Acquire) != 0
    }

    /// Lower bound on the completion value at which any waiting pool can
    /// become ready (`u64::MAX` if none has all buffers finished).
    pub(crate) fn min_waiting_value(&self) -> u64 {
        self.min_waiting_value.load(Ordering::Acquire)
    }

    /// Destroy the retired pools with nothing left that `completed` does not
    /// cover, and hand the drained ones out again.
    pub(crate) fn reclaim<D>(&self, device: &D, completed: u64)
    where
        D: PoolDevice<Pool = P, Buffer = B>,
    {
        if !self.has_waiting() || completed < self.min_waiting_value.load(Ordering::Acquire) {
            return;
        }
        let done: Vec<P> = {
            let mut set = self.lock();
            set.settle_drained(completed);
            let retired = std::mem::take(&mut set.retired);
            let (done, waiting): (Vec<_>, Vec<_>) = retired
                .into_iter()
                .partition(|id| set.pools[id].is_done(completed));
            set.retired = waiting;
            self.publish_waiting(&set);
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
            for &id in &idle {
                if let Some(pool) = set.pools.get_mut(&id) {
                    pool.waiting = true;
                }
            }
            set.retired.extend(idle);
            let draining = std::mem::take(&mut set.draining);
            set.retired.extend(draining);
            let retired = std::mem::take(&mut set.retired);
            let (done, waiting): (Vec<_>, Vec<_>) = retired
                .into_iter()
                .partition(|id| set.pools[id].is_done(completed));
            set.retired = waiting;
            self.publish_waiting(&set);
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
            set.draining.clear();
            set.held = 0;
            set.recording_lists = 0;
            set.buffers = 0;
            self.publish_waiting(&set);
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
        stats.command_pools_in_flight = (set.retired.len() + set.draining.len()) as u64;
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
