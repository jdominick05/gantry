//! The rules of the shared pools, on a device that only checks them: it panics
//! where Vulkan's own rules would be broken.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;

use super::*;

#[derive(Default)]
struct FakeBuffer {
    /// Some list still records or may submit it.
    owned: bool,
    recording: bool,
    /// Set when recording ends or the buffer is submitted/abandoned; cleared
    /// only when the whole pool is reset.
    needs_reset: bool,
    /// The host-timeline value of the submission that ran it; 0 for none.
    pending_until: u64,
}

/// The buffers of each live pool.
type FakePools = HashMap<u32, HashMap<u32, FakeBuffer>>;

#[derive(Default)]
struct Fake {
    pools: Mutex<FakePools>,
    last_name: AtomicU32,
    issued: AtomicU64,
    completed: AtomicU64,
    fail_allocate: AtomicBool,
    fail_reset: AtomicBool,
    allocates: AtomicU32,
    resets: AtomicU32,
    released: AtomicU32,
}

type TestLease = Lease<u32, u32>;

impl Fake {
    fn pools(&self) -> MutexGuard<'_, FakePools> {
        self.pools
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn name(&self) -> u32 {
        self.last_name.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Acquire a lease and claim ownership of a reused spare in the fake
    /// device (freshly allocated buffers are already marked owned by `allocate`).
    fn acquire(
        &self,
        shared: &SharedPools<u32, u32>,
        key: PoolKey,
        completed: u64,
    ) -> Result<TestLease, &'static str> {
        let lease = shared.acquire(self, key, completed)?;
        let mut pools = self.pools();
        let buffer = pools
            .get_mut(&lease.pool)
            .expect("a live pool")
            .get_mut(&lease.buffer)
            .expect("a live buffer");
        if !buffer.owned {
            assert!(!buffer.recording, "reused a recording buffer");
            assert!(buffer.pending_until <= completed, "reused a pending buffer");
            assert!(
                !buffer.needs_reset,
                "reused a buffer without resetting its pool"
            );
            buffer.owned = true;
        }
        Ok(lease)
    }

    /// The pool has one owner: while it records, no other buffer of it does.
    fn record(&self, lease: &TestLease) {
        let mut pools = self.pools();
        let buffers = pools.get_mut(&lease.pool).expect("a live pool");
        let others = buffers
            .iter()
            .any(|(&name, buffer)| name != lease.buffer && buffer.recording);
        assert!(!others, "two lists record into one pool");
        let buffer = buffers.get_mut(&lease.buffer).expect("a live buffer");
        assert!(buffer.owned);
        assert!(
            !buffer.needs_reset,
            "recorded into a buffer without resetting its pool"
        );
        buffer.recording = true;
    }

    fn end(&self, lease: &TestLease) {
        let mut pools = self.pools();
        let buffer = pools
            .get_mut(&lease.pool)
            .unwrap()
            .get_mut(&lease.buffer)
            .unwrap();
        assert!(buffer.owned);
        buffer.recording = false;
        buffer.needs_reset = true;
    }

    /// Submit and give the buffer up, as the host does.
    fn submit(&self, shared: &SharedPools<u32, u32>, lease: &TestLease) -> u64 {
        let value = self.issued.fetch_add(1, Ordering::SeqCst) + 1;
        {
            let mut pools = self.pools();
            let buffer = pools
                .get_mut(&lease.pool)
                .unwrap()
                .get_mut(&lease.buffer)
                .unwrap();
            assert!(buffer.owned);
            assert!(!buffer.recording);
            buffer.pending_until = value;
            buffer.owned = false;
            buffer.needs_reset = true;
        }
        shared.finish(lease.id, lease.buffer, value);
        value
    }

    /// Give up a buffer that was never submitted.
    fn abandon(&self, shared: &SharedPools<u32, u32>, lease: &TestLease) {
        {
            let mut pools = self.pools();
            let buffer = pools
                .get_mut(&lease.pool)
                .unwrap()
                .get_mut(&lease.buffer)
                .unwrap();
            assert!(buffer.owned);
            buffer.owned = false;
            buffer.recording = false;
            buffer.needs_reset = true;
        }
        shared.finish(lease.id, lease.buffer, 0);
    }

    fn complete(&self, value: u64) {
        self.completed.fetch_max(value, Ordering::SeqCst);
    }

    fn completed(&self) -> u64 {
        self.completed.load(Ordering::SeqCst)
    }

    fn buffers_of(&self, pool: u32) -> usize {
        self.pools()[&pool].len()
    }

    fn pool_count(&self) -> usize {
        self.pools().len()
    }

    fn allocates(&self) -> u32 {
        self.allocates.load(Ordering::Relaxed)
    }

    fn resets(&self) -> u32 {
        self.resets.load(Ordering::Relaxed)
    }

    fn released(&self) -> u32 {
        self.released.load(Ordering::Relaxed)
    }
}

impl PoolDevice for Fake {
    type Pool = u32;
    type Buffer = u32;
    type Error = &'static str;

    fn create_pool(&self, _family: u32) -> Result<u32, &'static str> {
        let name = self.name();
        self.pools().insert(name, HashMap::new());
        Ok(name)
    }

    fn allocate(&self, pool: u32) -> Result<u32, &'static str> {
        if self.fail_allocate.swap(false, Ordering::SeqCst) {
            return Err("out of memory");
        }
        let name = self.name();
        let mut pools = self.pools();
        let buffers = pools.get_mut(&pool).expect("a live pool");
        assert!(buffers.values().all(|buffer| !buffer.recording));
        buffers.insert(
            name,
            FakeBuffer {
                owned: true,
                ..FakeBuffer::default()
            },
        );
        self.allocates.fetch_add(1, Ordering::Relaxed);
        Ok(name)
    }

    fn reset(&self, pool: u32, release: bool) -> Result<(), &'static str> {
        if self.fail_reset.swap(false, Ordering::SeqCst) {
            return Err("reset failed");
        }
        let completed = self.completed();
        let mut pools = self.pools();
        let buffers = pools.get_mut(&pool).expect("a live pool");
        for buffer in buffers.values_mut() {
            assert!(!buffer.owned, "reset a pool under a list");
            assert!(!buffer.recording, "reset a pool while recording");
            assert!(
                buffer.pending_until <= completed,
                "reset a pool with a pending buffer"
            );
            buffer.needs_reset = false;
            buffer.pending_until = 0;
        }
        self.resets.fetch_add(1, Ordering::Relaxed);
        self.released
            .fetch_add(u32::from(release), Ordering::Relaxed);
        Ok(())
    }

    fn destroy_pool(&self, pool: u32) {
        let buffers = self.pools().remove(&pool).expect("destroyed once");
        let completed = self.completed();
        for buffer in buffers.values() {
            assert!(!buffer.owned, "destroyed a pool under a list");
            assert!(
                buffer.pending_until <= completed,
                "destroyed a pending buffer"
            );
        }
    }
}

const COPY: PoolKey = PoolKey::List {
    family: 0,
    kind: CommandListKind::Copy,
};
const COMPUTE: PoolKey = PoolKey::List {
    family: 0,
    kind: CommandListKind::Compute,
};

fn limits() -> PoolCacheLimits {
    PoolCacheLimits::from_reported(16 << 30, false, 16)
}

fn shared() -> (Fake, SharedPools<u32, u32>) {
    (Fake::default(), SharedPools::new(limits()))
}

fn stats(shared: &SharedPools<u32, u32>) -> HostMemoryStats {
    let mut stats = HostMemoryStats::default();
    shared.report(&mut stats);
    assert_eq!(
        stats.live_command_pools,
        stats.command_pools_held + stats.command_pools_in_flight + stats.command_pools_cached
    );
    stats
}

/// Begin, record and end one list.
fn recorded(fake: &Fake, shared: &SharedPools<u32, u32>, key: PoolKey, bytes: u64) -> TestLease {
    let lease = fake.acquire(shared, key, fake.completed()).unwrap();
    fake.record(&lease);
    fake.end(&lease);
    shared.give_back(lease.id, bytes);
    lease
}

#[test]
fn one_pool_serves_the_lists_recorded_one_after_another() {
    let (fake, shared) = shared();
    for _ in 0..100 {
        let lease = recorded(&fake, &shared, COPY, 1024);
        fake.submit(&shared, &lease);
    }
    assert_eq!(fake.pool_count(), 1);
    assert_eq!(fake.allocates(), 100);
    fake.complete(100);
    let last = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(fake.buffers_of(last.pool), 100);
    assert_eq!(fake.allocates(), 100);
    assert_eq!(fake.resets(), 1);
    assert_eq!(fake.released(), 0);
    let stats = stats(&shared);
    assert_eq!(stats.command_pools_created, 1);
    assert_eq!(stats.command_pools_reused, 100);
    assert_eq!(stats.command_pools_peak, 1);
    assert_eq!(stats.command_buffers_live, 100);
    assert_eq!(stats.command_buffers_peak, 100);
    assert_eq!(stats.command_lists_recording_peak, 1);
}

#[test]
fn existing_buffers_are_reused_after_a_reset_without_allocating_or_releasing() {
    let (fake, shared) = shared();
    let first = recorded(&fake, &shared, COPY, 1024);
    let v1 = fake.submit(&shared, &first);
    let second = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(second.pool, first.pool);
    assert_ne!(second.buffer, first.buffer);
    let v2 = fake.submit(&shared, &second);
    assert_eq!(fake.allocates(), 2);
    assert_eq!(fake.resets(), 0);

    fake.complete(v2.max(v1));
    let expected: HashSet<u32> = [first.buffer, second.buffer].into_iter().collect();

    // First take resets the pool once and reuses one buffer; the other waits
    // in `spares`.
    let third = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(third.pool, first.pool);
    assert!(expected.contains(&third.buffer));
    assert_eq!(fake.allocates(), 2);
    assert_eq!(fake.resets(), 1);
    assert_eq!(fake.released(), 0);

    // Second take pulls the remaining spare without resetting or allocating.
    let fourth = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(fourth.pool, first.pool);
    assert!(expected.contains(&fourth.buffer));
    assert_ne!(fourth.buffer, third.buffer);
    assert_eq!(fake.allocates(), 2);
    assert_eq!(fake.resets(), 1);
    assert_eq!(fake.released(), 0);

    let stats = stats(&shared);
    assert_eq!(stats.command_buffers_live, 2);
    assert_eq!(stats.command_buffers_peak, 2);
}

#[test]
fn lists_that_record_at_once_have_a_pool_each_and_other_kinds_their_own() {
    let (fake, shared) = shared();
    let first = fake.acquire(&shared, COPY, 0).unwrap();
    let second = fake.acquire(&shared, COPY, 0).unwrap();
    let third = fake.acquire(&shared, COMPUTE, 0).unwrap();
    assert_ne!(first.pool, second.pool);
    assert_ne!(third.pool, first.pool);
    assert_ne!(third.pool, second.pool);
    assert_eq!(stats(&shared).command_pools_held, 3);
    for lease in [first, second, third] {
        shared.give_back(lease.id, 0);
    }
    let stats = stats(&shared);
    assert_eq!(stats.command_pools_cached, 3);
    assert_eq!(stats.command_lists_recording_peak, 3);
}

#[test]
fn pending_and_owned_buffers_prevent_reset_until_all_complete() {
    let (fake, shared) = shared();
    let first = recorded(&fake, &shared, COPY, 1024);
    let value = fake.submit(&shared, &first);
    let second = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(second.pool, first.pool);
    assert_eq!(fake.buffers_of(first.pool), 2);
    assert_eq!(fake.resets(), 0);

    fake.complete(value);
    // `second` is still owned, so the pool cannot reset or reuse `first`.
    let third = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(third.pool, first.pool);
    assert_ne!(third.buffer, first.buffer);
    assert_ne!(third.buffer, second.buffer);
    assert_eq!(fake.buffers_of(first.pool), 3);
    assert_eq!(fake.allocates(), 3);
    assert_eq!(fake.resets(), 0);

    fake.abandon(&shared, &second);
    fake.abandon(&shared, &third);
    let owned: HashSet<u32> = [first.buffer, second.buffer, third.buffer]
        .into_iter()
        .collect();
    let fourth = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(fourth.pool, first.pool);
    assert!(owned.contains(&fourth.buffer));
    assert_eq!(fake.buffers_of(fourth.pool), 3);
    assert_eq!(fake.allocates(), 3);
    assert_eq!(fake.resets(), 1);
    assert_eq!(fake.released(), 0);
}

#[test]
fn a_list_begun_on_one_thread_is_ended_on_another() {
    let (fake, shared) = shared();
    let (send, receive) = mpsc::channel::<TestLease>();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let lease = fake.acquire(&shared, COPY, 0).unwrap();
            fake.record(&lease);
            send.send(lease).unwrap();
        });
        let (on, pools) = (&fake, &shared);
        scope
            .spawn(move || {
                let lease = receive.recv().unwrap();
                on.record(&lease);
                on.end(&lease);
                pools.give_back(lease.id, 1024);
            })
            .join()
            .unwrap();
        scope.spawn(|| {
            // The pool moves on while the first list is still to be submitted.
            let next = recorded(&fake, &shared, COPY, 1024);
            assert_eq!(fake.buffers_of(next.pool), 2);
        });
    });
    assert_eq!(fake.pool_count(), 1);
}

#[test]
fn many_threads_record_submit_and_drop_lists_at_once() {
    const THREADS: u64 = 8;
    let (fake, shared) = shared();
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            let (fake, shared) = (&fake, &shared);
            scope.spawn(move || {
                let mut random = 0x9E37_79B9_7F4A_7C15u64 ^ thread;
                let mut kept: Vec<TestLease> = Vec::new();
                for _ in 0..400 {
                    random ^= random << 13;
                    random ^= random >> 7;
                    random ^= random << 17;
                    let key = if random & 1 == 0 { COPY } else { COMPUTE };
                    let lease = fake.acquire(shared, key, fake.completed()).unwrap();
                    fake.record(&lease);
                    std::thread::yield_now();
                    fake.record(&lease);
                    fake.end(&lease);
                    let long = random.is_multiple_of(61);
                    shared.give_back(lease.id, if long { POOL_DISCARD_BYTES } else { 1024 });
                    // Some are submitted or dropped later, or not at once.
                    kept.push(lease);
                    while kept.len() > (random >> 8) as usize % 4 {
                        let lease = kept.swap_remove((random >> 16) as usize % kept.len());
                        if random & 2 == 0 {
                            fake.submit(shared, &lease);
                        } else {
                            fake.abandon(shared, &lease);
                        }
                    }
                    if random.is_multiple_of(5) {
                        fake.complete(fake.issued.load(Ordering::SeqCst));
                    }
                    if random.is_multiple_of(7) {
                        shared.reclaim(fake, fake.completed());
                    }
                }
                for lease in kept {
                    fake.submit(shared, &lease);
                }
            });
        }
    });
    fake.complete(fake.issued.load(Ordering::SeqCst));
    shared.reclaim(&fake, fake.completed());
    let stats = stats(&shared);
    assert_eq!(stats.command_pools_held, 0);
    assert_eq!(stats.command_pools_in_flight, 0);
    assert_eq!(stats.live_command_pools, fake.pool_count() as u64);
    assert!(stats.command_lists_recording_peak <= THREADS);
    let buffers: usize = fake.pools().values().map(HashMap::len).sum();
    assert_eq!(stats.command_buffers_live, buffers as u64);
    shared.destroy_all(&fake);
    assert_eq!(fake.pool_count(), 0);
}

#[test]
fn a_long_list_retires_its_pool_which_goes_once_nothing_is_left_of_it() {
    let (fake, shared) = shared();
    let short = recorded(&fake, &shared, COPY, 1024);
    let long = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES);
    assert_eq!(long.pool, short.pool);
    let next = recorded(&fake, &shared, COPY, 1024);
    assert_ne!(next.pool, long.pool);
    assert_eq!(stats(&shared).command_pools_in_flight, 1);

    let value = fake.submit(&shared, &long);
    fake.complete(value);
    // The short list still has its buffer.
    shared.reclaim(&fake, fake.completed());
    assert_eq!(fake.pool_count(), 2);
    let value = fake.submit(&shared, &short);
    shared.reclaim(&fake, fake.completed());
    assert_eq!(fake.pool_count(), 2);
    fake.complete(value);
    shared.reclaim(&fake, fake.completed());
    assert_eq!(fake.pool_count(), 1);
    assert_eq!(stats(&shared).command_pools_in_flight, 0);
}

#[test]
fn a_pool_that_never_empties_drains_and_is_reset_once_the_gpu_is_done() {
    let (fake, shared) = shared();
    // Each list begins while the one before it is still to run, as with
    // frames in flight.
    let first = recorded(&fake, &shared, COPY, POOL_DRAIN_BYTES / 2);
    let value = fake.submit(&shared, &first);
    let second = recorded(&fake, &shared, COPY, POOL_DRAIN_BYTES / 2);
    assert_eq!(second.pool, first.pool);
    // It has recorded enough: the next list takes another pool.
    let third = recorded(&fake, &shared, COPY, 1024);
    assert_ne!(third.pool, first.pool);
    assert_eq!(stats(&shared).command_pools_in_flight, 1);

    fake.complete(value);
    shared.reclaim(&fake, fake.completed());
    assert_eq!(stats(&shared).command_pools_in_flight, 1);
    let value = fake.submit(&shared, &second);
    fake.complete(value);
    let next = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(next.pool, first.pool);
    assert_eq!(fake.buffers_of(first.pool), 2);
    assert_eq!(fake.resets(), 1);
    assert_eq!(fake.released(), 0);
    let stats = stats(&shared);
    assert_eq!(stats.command_pools_in_flight, 0);
    assert_eq!(stats.command_pools_created, 2);
}

#[test]
fn tiny_or_empty_lists_are_bounded_by_min_list_bytes() {
    let (fake, shared) = shared();
    let max_per_pool = (POOL_DRAIN_BYTES / POOL_MIN_LIST_BYTES) as usize;
    let first = recorded(&fake, &shared, COPY, 0);
    fake.submit(&shared, &first);
    for _ in 1..max_per_pool {
        let lease = recorded(&fake, &shared, COPY, 0);
        assert_eq!(lease.pool, first.pool);
        fake.submit(&shared, &lease);
    }
    assert_eq!(stats(&shared).command_pools_in_flight, 1);
    let next = recorded(&fake, &shared, COPY, 0);
    assert_ne!(next.pool, first.pool);
    assert_eq!(fake.buffers_of(first.pool), max_per_pool);
}

#[test]
fn a_pool_with_leftover_spares_still_resets_at_drain_or_discard_bytes() {
    // Drain threshold: resets `recorded` to 0 even though a spare remains.
    {
        let (fake, shared) = shared();
        let first = recorded(&fake, &shared, COPY, 1024);
        let second = recorded(&fake, &shared, COPY, 1024);
        fake.abandon(&shared, &first);
        fake.abandon(&shared, &second);

        // One reset hands back one buffer and keeps the other as a leftover spare.
        let third = recorded(&fake, &shared, COPY, POOL_DRAIN_BYTES);
        assert_eq!(third.pool, first.pool);
        assert_eq!(fake.resets(), 1);
        fake.abandon(&shared, &third);
        assert_eq!(stats(&shared).command_pools_in_flight, 1);

        // Taking it again must reset (clearing `recorded` and reclaiming `third`)
        // even though a spare is still available.
        let fourth = recorded(&fake, &shared, COPY, 1024);
        assert_eq!(fourth.pool, first.pool);
        assert_eq!(fake.resets(), 2);
        assert_eq!(fake.released(), 0);
        assert_eq!(stats(&shared).command_pools_in_flight, 0);
    }

    // Discard threshold: resets with RELEASE_RESOURCES even with a spare left
    // and `drain_bytes` set higher than `discard_bytes` when an oversized list
    // (`> discard_bytes / 2`) drove the pool past `discard_bytes`.
    {
        let (fake, shared) = shared();
        shared.set_limits(PoolCacheLimits {
            drain_bytes: POOL_DISCARD_BYTES * 2,
            ..limits()
        });
        let initial: Vec<_> = (0..4)
            .map(|_| recorded(&fake, &shared, COPY, 1024))
            .collect();
        for lease in &initial {
            fake.abandon(&shared, lease);
        }

        // First reset keeps 3 spares in the pool.
        let e = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES / 2 + 1);
        assert_eq!(e.pool, initial[0].pool);
        assert_eq!(fake.resets(), 1);
        assert_eq!(fake.released(), 0);
        fake.abandon(&shared, &e);

        // Below both drain and discard: reuses a spare without resetting.
        let f = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES / 2);
        assert_eq!(f.pool, initial[0].pool);
        assert_eq!(fake.resets(), 1);
        assert_eq!(fake.released(), 0);
        fake.abandon(&shared, &f);

        // Spares still remain and `recorded < drain_bytes`, but
        // `recorded >= discard_bytes` with an oversized list forces a reset
        // with RELEASE_RESOURCES.
        let g = recorded(&fake, &shared, COPY, 1024);
        assert_eq!(g.pool, initial[0].pool);
        assert_eq!(fake.resets(), 2);
        assert_eq!(fake.released(), 1);
    }
}

#[test]
fn a_steady_load_with_frames_in_flight_keeps_to_a_few_pools() {
    let (fake, shared) = shared();
    let mut values = Vec::new();
    for frame in 0..200usize {
        for _ in 0..100 {
            let lease = recorded(&fake, &shared, COPY, 32 * 1024);
            values.push(fake.submit(&shared, &lease));
            shared.reclaim(&fake, fake.completed());
        }
        // The GPU is three frames behind.
        if frame >= 3 {
            fake.complete(values[(frame - 2) * 100 - 1]);
        }
    }
    let stats = stats(&shared);
    assert!(stats.command_pools_peak <= 8, "{stats:?}");
    assert_eq!(stats.command_pools_created, stats.command_pools_peak);
}

#[test]
fn a_burst_of_one_kind_does_not_keep_the_others_out() {
    let (fake, shared) = shared();
    shared.set_limits(PoolCacheLimits {
        max_per_bucket: 3,
        max_total_pools: 3,
        ..limits()
    });
    let burst: Vec<_> = (0..3)
        .map(|_| fake.acquire(&shared, COPY, 0).unwrap())
        .collect();
    for lease in &burst {
        shared.give_back(lease.id, 0);
        fake.abandon(&shared, lease);
    }
    assert_eq!(stats(&shared).command_pools_cached, 3);
    for _ in 0..5 {
        let lease = recorded(&fake, &shared, COMPUTE, 1024);
        fake.abandon(&shared, &lease);
        shared.reclaim(&fake, 0);
    }
    let stats = stats(&shared);
    assert_eq!(stats.command_pools_created, 4);
    assert_eq!(stats.command_pools_cached, 3);
}

#[test]
fn the_hosts_own_pool_gives_no_memory_back_when_it_is_reset() {
    let (fake, shared) = shared();
    let own = PoolKey::Internal { family: 0 };
    let small = recorded(&fake, &shared, own, 1024);
    let large = recorded(&fake, &shared, own, POOL_DISCARD_BYTES - 1);
    fake.abandon(&shared, &small);
    fake.abandon(&shared, &large);
    let after = recorded(&fake, &shared, own, 1024);
    assert_eq!(after.pool, small.pool);
    assert_eq!(fake.released(), 0);
    assert_eq!(fake.resets(), 1);
}

#[test]
fn a_pool_that_empties_starts_its_count_again() {
    let (fake, shared) = shared();
    let first = recorded(&fake, &shared, COPY, 1024);
    fake.abandon(&shared, &first);
    for _ in 0..40 {
        let lease = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES - 1);
        assert_eq!(lease.pool, first.pool);
        fake.abandon(&shared, &lease);
    }
    assert_eq!(fake.allocates(), 1);
    assert_eq!(fake.released(), 0);
}

#[test]
fn a_pool_that_empties_after_very_much_gives_its_memory_back() {
    let (fake, shared) = shared();
    let small = recorded(&fake, &shared, COPY, 1024);
    let large = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES - 1);
    assert_eq!(large.pool, small.pool);
    assert_eq!(fake.released(), 0);
    fake.abandon(&shared, &small);
    fake.abandon(&shared, &large);
    let after = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(after.pool, small.pool);
    assert_eq!(fake.released(), 1);
}

#[test]
fn no_more_idle_pools_are_kept_than_the_limit() {
    let (fake, shared) = shared();
    shared.set_limits(PoolCacheLimits {
        max_per_bucket: 2,
        ..limits()
    });
    let leases: Vec<_> = (0..5)
        .map(|_| fake.acquire(&shared, COPY, 0).unwrap())
        .collect();
    for lease in &leases {
        shared.give_back(lease.id, 0);
    }
    assert_eq!(stats(&shared).command_pools_cached, 2);
    for lease in &leases {
        fake.abandon(&shared, lease);
    }
    shared.reclaim(&fake, 0);
    assert_eq!(fake.pool_count(), 2);
}

#[test]
fn a_lost_device_hands_no_pool_out_again_and_keeps_what_lists_still_have() {
    let (fake, shared) = shared();
    let ready = recorded(&fake, &shared, COPY, 0);
    let spare = recorded(&fake, &shared, COMPUTE, 0);
    fake.submit(&shared, &spare);
    fake.complete(u64::MAX);
    shared.lose(&fake, fake.completed());
    assert_eq!(fake.pool_count(), 1);
    let next = fake.acquire(&shared, COPY, 0).unwrap();
    assert_ne!(next.pool, ready.pool);
    shared.give_back(next.id, 0);
    assert_eq!(stats(&shared).command_pools_cached, 0);
    fake.abandon(&shared, &ready);
    fake.abandon(&shared, &next);
    shared.destroy_all(&fake);
    assert_eq!(stats(&shared).live_command_pools, 0);
    assert_eq!(stats(&shared).command_buffers_live, 0);
}

#[test]
fn a_failed_allocation_leaves_the_counts_right() {
    let (fake, shared) = shared();
    let ready = recorded(&fake, &shared, COPY, 0);
    fake.fail_allocate.store(true, Ordering::SeqCst);
    assert_eq!(fake.acquire(&shared, COPY, 0).unwrap_err(), "out of memory");
    let after = stats(&shared);
    assert_eq!(after.command_pools_held, 0);
    assert_eq!(after.command_buffers_live, 1);
    fake.abandon(&shared, &ready);
    shared.reclaim(&fake, 0);
    assert_eq!(fake.pool_count(), 0);
    assert_eq!(stats(&shared).command_buffers_live, 0);
}

#[test]
fn a_failed_reset_retires_the_pool_with_accurate_counts() {
    // Failure when resetting to reuse a buffer (no leftover spare).
    {
        let (fake, shared) = shared();
        let first = recorded(&fake, &shared, COPY, 1024);
        fake.abandon(&shared, &first);
        fake.fail_reset.store(true, Ordering::SeqCst);
        assert_eq!(fake.acquire(&shared, COPY, 0).unwrap_err(), "reset failed");
        let after = stats(&shared);
        assert_eq!(after.command_pools_held, 0);
        assert_eq!(after.command_pools_in_flight, 1);
        assert_eq!(after.command_buffers_live, 1);
        shared.reclaim(&fake, 0);
        assert_eq!(fake.pool_count(), 0);
        assert_eq!(stats(&shared).command_buffers_live, 0);
    }

    // Failure when resetting with a leftover spare already in the pool.
    {
        let (fake, shared) = shared();
        let a = recorded(&fake, &shared, COPY, 1024);
        let b = recorded(&fake, &shared, COPY, 1024);
        fake.abandon(&shared, &a);
        fake.abandon(&shared, &b);
        let c = recorded(&fake, &shared, COPY, POOL_DRAIN_BYTES);
        fake.abandon(&shared, &c);
        fake.fail_reset.store(true, Ordering::SeqCst);
        assert_eq!(fake.acquire(&shared, COPY, 0).unwrap_err(), "reset failed");
        let after = stats(&shared);
        assert_eq!(after.command_pools_held, 0);
        assert_eq!(after.command_pools_in_flight, 1);
        assert_eq!(after.command_buffers_live, 2);
        shared.reclaim(&fake, 0);
        assert_eq!(fake.pool_count(), 0);
        assert_eq!(stats(&shared).command_buffers_live, 0);
    }
}

#[test]
fn the_bounds_follow_what_the_device_reports() {
    let large = PoolCacheLimits::from_reported(24 << 30, false, 32);
    assert!(large.max_total_pools <= 32 && large.max_per_bucket <= large.max_total_pools);
    let small = PoolCacheLimits::from_reported(2 << 30, true, 8);
    assert!(small.max_total_pools as u64 * POOL_BASE_BYTES <= 16 * POOL_BASE_BYTES);
    let unknown = PoolCacheLimits::from_reported(0, false, 1);
    assert_eq!(unknown.max_total_pools, 2);
}

fn acquire_tracked(
    fake: &Fake,
    shared: &SharedPools<u32, u32>,
    key: PoolKey,
    cached_completed: u64,
    queries: &AtomicU32,
) -> Result<TestLease, &'static str> {
    let lease = shared.acquire_with(fake, key, cached_completed, || {
        assert!(
            shared.set.try_lock().is_ok(),
            "completed_now called while SharedPools::set lock is held"
        );
        queries.fetch_add(1, Ordering::Relaxed);
        fake.completed()
    })?;
    let mut pools = fake.pools();
    let buffer = pools
        .get_mut(&lease.pool)
        .expect("a live pool")
        .get_mut(&lease.buffer)
        .expect("a live buffer");
    if !buffer.owned {
        assert!(!buffer.recording, "reused a recording buffer");
        assert!(
            buffer.pending_until <= fake.completed(),
            "reused a pending buffer"
        );
        assert!(
            !buffer.needs_reset,
            "reused a buffer without resetting its pool"
        );
        buffer.owned = true;
    }
    Ok(lease)
}

#[test]
fn spare_take_avoids_completed_query_reset_and_allocate() {
    let (fake, shared) = shared();
    let a = recorded(&fake, &shared, COPY, 1024);
    let b = recorded(&fake, &shared, COPY, 1024);
    fake.abandon(&shared, &a);
    fake.abandon(&shared, &b);

    // Reset once to populate one leftover spare in `pool a`, and hold it while
    // creating a second pool to drain so both coexist under the same key.
    let c = fake.acquire(&shared, COPY, fake.completed()).unwrap();
    assert_eq!(c.pool, a.pool);
    let draining = fake.acquire(&shared, COPY, fake.completed()).unwrap();
    assert_ne!(draining.pool, a.pool);

    fake.record(&c);
    fake.end(&c);
    fake.submit(&shared, &c);
    shared.give_back(c.id, 1024);

    fake.record(&draining);
    fake.end(&draining);
    let drain_val = fake.submit(&shared, &draining);
    shared.give_back(draining.id, POOL_DRAIN_BYTES);
    assert!(stats(&shared).command_pools_in_flight >= 1);
    assert!(drain_val > 0);

    let resets_before = fake.resets();
    let allocates_before = fake.allocates();
    let created_before = stats(&shared).command_pools_created;

    let queries = AtomicU32::new(0);
    let reused = acquire_tracked(&fake, &shared, COPY, 0, &queries).unwrap();
    assert_eq!(reused.pool, a.pool);
    assert_ne!(reused.buffer, c.buffer);
    assert_eq!(queries.load(Ordering::Relaxed), 0);
    assert_eq!(fake.resets(), resets_before);
    assert_eq!(fake.allocates(), allocates_before);
    assert_eq!(stats(&shared).command_pools_created, created_before);
    fake.end(&reused);
    shared.give_back(reused.id, 1024);
    fake.abandon(&shared, &reused);
}

#[test]
fn spare_take_prefers_idle_pool_with_ready_spare_over_empty_top() {
    let (fake, shared) = shared();
    // Pool 1: reset with 2 buffers so 1 leftover spare remains.
    let a = recorded(&fake, &shared, COPY, 1024);
    let b = recorded(&fake, &shared, COPY, 1024);
    fake.abandon(&shared, &a);
    fake.abandon(&shared, &b);
    let c = fake.acquire(&shared, COPY, fake.completed()).unwrap();
    assert_eq!(c.pool, a.pool);
    // Pool 2: no spares, pending finished buffer.
    let d = fake.acquire(&shared, COPY, fake.completed()).unwrap();
    assert_ne!(d.pool, a.pool);
    fake.record(&c);
    fake.end(&c);
    fake.record(&d);
    fake.end(&d);
    let _v = fake.submit(&shared, &d);
    fake.abandon(&shared, &c);
    // Return pool 1 first (deeper), then pool 2 last (top of LIFO stack).
    shared.give_back(c.id, 1024);
    shared.give_back(d.id, 1024);

    let resets_before = fake.resets();
    let allocates_before = fake.allocates();
    let created_before = stats(&shared).command_pools_created;
    let queries = AtomicU32::new(0);
    let picked = acquire_tracked(&fake, &shared, COPY, 0, &queries).unwrap();
    assert_eq!(picked.pool, a.pool);
    assert_eq!(queries.load(Ordering::Relaxed), 0);
    assert_eq!(fake.resets(), resets_before);
    assert_eq!(fake.allocates(), allocates_before);
    assert_eq!(stats(&shared).command_pools_created, created_before);
    fake.end(&picked);
    shared.give_back(picked.id, 1024);
    fake.abandon(&shared, &picked);
}

#[test]
fn exhausted_spares_and_draining_pools_query_completed_outside_lock() {
    // Subcase A: idle pool has no spares and a pending buffer past `cached_completed`.
    {
        let (fake, shared) = shared();
        let first = recorded(&fake, &shared, COPY, 1024);
        let value = fake.submit(&shared, &first);
        fake.complete(value);
        let queries = AtomicU32::new(0);
        let reused = acquire_tracked(&fake, &shared, COPY, 0, &queries).unwrap();
        assert_eq!(reused.pool, first.pool);
        assert_eq!(reused.buffer, first.buffer);
        assert_eq!(queries.load(Ordering::Relaxed), 1);
        assert_eq!(fake.resets(), 1);
        assert_eq!(fake.allocates(), 1);
        fake.end(&reused);
        shared.give_back(reused.id, 1024);
        fake.abandon(&shared, &reused);
    }

    // Subcase B: draining pool settles when `completed_now` advances past it.
    {
        let (fake, shared) = shared();
        let first = recorded(&fake, &shared, COPY, POOL_DRAIN_BYTES);
        let value = fake.submit(&shared, &first);
        assert_eq!(stats(&shared).command_pools_cached, 0);
        assert_eq!(stats(&shared).command_pools_in_flight, 1);
        fake.complete(value);
        let queries = AtomicU32::new(0);
        let reused = acquire_tracked(&fake, &shared, COPY, 0, &queries).unwrap();
        assert_eq!(reused.pool, first.pool);
        assert_eq!(reused.buffer, first.buffer);
        assert_eq!(queries.load(Ordering::Relaxed), 1);
        assert_eq!(fake.resets(), 1);
        assert_eq!(stats(&shared).command_pools_in_flight, 0);
        assert_eq!(stats(&shared).command_pools_created, 1);
        fake.end(&reused);
        shared.give_back(reused.id, 1024);
        fake.abandon(&shared, &reused);
    }

    // Subcase C: leftover spare at `discard_bytes` (with `drain_bytes > discard_bytes`)
    // is NOT treated as a ready spare and still resets with RELEASE_RESOURCES.
    {
        let (fake, shared) = shared();
        shared.set_limits(PoolCacheLimits {
            drain_bytes: POOL_DISCARD_BYTES * 2,
            ..limits()
        });
        let a = recorded(&fake, &shared, COPY, 1024);
        let b = recorded(&fake, &shared, COPY, 1024);
        let c = recorded(&fake, &shared, COPY, 1024);
        fake.abandon(&shared, &a);
        fake.abandon(&shared, &b);
        fake.abandon(&shared, &c);
        // Reset leaves 2 spares.
        let d = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES - 1);
        let v = fake.submit(&shared, &d);
        fake.complete(v);
        // Take 1 spare below discard (no query, no reset).
        let queries = AtomicU32::new(0);
        let e = acquire_tracked(&fake, &shared, COPY, 0, &queries).unwrap();
        assert_eq!(queries.load(Ordering::Relaxed), 0);
        assert_eq!(fake.resets(), 1);
        fake.end(&e);
        shared.give_back(e.id, 1024);
        let v2 = fake.submit(&shared, &e);
        fake.complete(v2);
        // Now `recorded >= discard_bytes` while 1 spare remains: must query & reset with RELEASE_RESOURCES.
        let f = acquire_tracked(&fake, &shared, COPY, 0, &queries).unwrap();
        assert_eq!(f.pool, a.pool);
        assert_eq!(queries.load(Ordering::Relaxed), 1);
        assert_eq!(fake.resets(), 2);
        assert_eq!(fake.released(), 1);
        fake.end(&f);
        shared.give_back(f.id, 1024);
        fake.abandon(&shared, &f);
    }
}

#[test]
fn fast_path_skips_completed_query_for_lost_done_and_empty_buckets() {
    // Empty idle bucket with only another key draining -> creates without querying.
    {
        let (fake, shared) = shared();
        let copy = recorded(&fake, &shared, COPY, POOL_DRAIN_BYTES);
        fake.submit(&shared, &copy);
        let queries = AtomicU32::new(0);
        let compute = acquire_tracked(&fake, &shared, COMPUTE, 0, &queries).unwrap();
        assert_ne!(compute.pool, copy.pool);
        assert_eq!(queries.load(Ordering::Relaxed), 0);
        fake.end(&compute);
        shared.give_back(compute.id, 1024);
        fake.abandon(&shared, &compute);
    }

    // Idle pool with no spares that is already done at `cached_completed` resets without querying.
    {
        let (fake, shared) = shared();
        let first = recorded(&fake, &shared, COPY, 1024);
        let value = fake.submit(&shared, &first);
        fake.complete(value);
        let queries = AtomicU32::new(0);
        let reused = acquire_tracked(&fake, &shared, COPY, value, &queries).unwrap();
        assert_eq!(reused.pool, first.pool);
        assert_eq!(queries.load(Ordering::Relaxed), 0);
        assert_eq!(fake.resets(), 1);
        fake.end(&reused);
        shared.give_back(reused.id, 1024);
        fake.abandon(&shared, &reused);
    }

    // Lost device skips `completed_now` and creates a fresh pool.
    {
        let (fake, shared) = shared();
        let first = recorded(&fake, &shared, COPY, 0);
        shared.lose(&fake, 0);
        let queries = AtomicU32::new(0);
        let fresh = acquire_tracked(&fake, &shared, COPY, 0, &queries).unwrap();
        assert_ne!(fresh.pool, first.pool);
        assert_eq!(queries.load(Ordering::Relaxed), 0);
        shared.give_back(fresh.id, 0);
        assert_eq!(stats(&shared).command_pools_cached, 0);
        fake.abandon(&shared, &first);
        fake.abandon(&shared, &fresh);
        shared.destroy_all(&fake);
    }
}

#[test]
fn small_lists_reaching_discard_bytes_reset_without_release_resources() {
    // Many small lists totaling `discard_bytes` (each well below `discard_bytes / 2`)
    // must reset without `RELEASE_RESOURCES`.
    {
        let (fake, shared) = shared();
        shared.set_limits(PoolCacheLimits {
            drain_bytes: POOL_DISCARD_BYTES * 2,
            ..limits()
        });
        let initial: Vec<_> = (0..10)
            .map(|_| recorded(&fake, &shared, COPY, 1024))
            .collect();
        let pool = initial[0].pool;
        for lease in &initial {
            assert_eq!(lease.pool, pool);
            fake.abandon(&shared, lease);
        }

        // First reset populates 9 spares.
        let step = POOL_DISCARD_BYTES / 8;
        let first = recorded(&fake, &shared, COPY, step);
        assert_eq!(first.pool, pool);
        assert_eq!(fake.resets(), 1);
        assert_eq!(fake.released(), 0);
        fake.abandon(&shared, &first);

        // Repeat using spares until cumulative `recorded >= discard_bytes`,
        // while every individual list stays at `discard_bytes / 8`.
        for _ in 1..8 {
            let lease = recorded(&fake, &shared, COPY, step);
            assert_eq!(lease.pool, pool);
            assert_eq!(fake.resets(), 1);
            fake.abandon(&shared, &lease);
        }
        // Pool must reset at `discard_bytes`, WITHOUT `RELEASE_RESOURCES`.
        let after = recorded(&fake, &shared, COPY, 1024);
        assert_eq!(after.pool, pool);
        assert_eq!(fake.resets(), 2);
        assert_eq!(fake.released(), 0);
    }

    // Cumulative volume reaching `release_bytes` still passes `RELEASE_RESOURCES`.
    {
        let (fake, shared) = shared();
        shared.set_limits(PoolCacheLimits {
            drain_bytes: POOL_DISCARD_BYTES * 2,
            release_bytes: POOL_DISCARD_BYTES,
            ..limits()
        });
        let initial: Vec<_> = (0..10)
            .map(|_| recorded(&fake, &shared, COPY, 1024))
            .collect();
        let pool = initial[0].pool;
        for lease in &initial {
            assert_eq!(lease.pool, pool);
            fake.abandon(&shared, lease);
        }
        let step = POOL_DISCARD_BYTES / 8;
        for _ in 0..8 {
            let lease = recorded(&fake, &shared, COPY, step);
            assert_eq!(lease.pool, pool);
            fake.abandon(&shared, &lease);
        }
        let after = recorded(&fake, &shared, COPY, 1024);
        assert_eq!(after.pool, pool);
        assert_eq!(fake.resets(), 2);
        assert_eq!(fake.released(), 1);
    }
}

#[test]
fn pool_with_many_finished_buffers_resets_even_with_leftover_spare() {
    let (fake, shared) = shared();
    // Create POOL_RESET_FINISHED_BUFFERS + 2 buffers so after resetting once
    // and consuming POOL_RESET_FINISHED_BUFFERS buffers, spares still remain.
    let total = POOL_RESET_FINISHED_BUFFERS + 2;
    let initial: Vec<_> = (0..total)
        .map(|_| recorded(&fake, &shared, COPY, 1024))
        .collect();
    let pool = initial[0].pool;
    for lease in &initial {
        assert_eq!(lease.pool, pool);
        fake.abandon(&shared, lease);
    }
    // First take resets all `total` buffers into spares and pops 1.
    let batch: Vec<_> = (0..POOL_RESET_FINISHED_BUFFERS)
        .map(|_| recorded(&fake, &shared, COPY, 1024))
        .collect();
    assert_eq!(fake.resets(), 1);
    assert_eq!(fake.released(), 0);
    for lease in &batch {
        assert_eq!(lease.pool, pool);
        fake.abandon(&shared, lease);
    }
    // Now 2 spares remain and `POOL_RESET_FINISHED_BUFFERS` finished buffers
    // are complete: the next acquire must reset (without RELEASE_RESOURCES)
    // to keep the pool compact.
    let next = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(next.pool, pool);
    assert_eq!(fake.resets(), 2);
    assert_eq!(fake.released(), 0);
    assert_eq!(fake.buffers_of(pool), total);
}

#[test]
fn has_retired_distinguishes_draining_from_retired_pools() {
    let (fake, shared) = shared();
    assert!(!shared.has_waiting());
    assert!(!shared.has_retired());
    assert_eq!(shared.min_waiting_value(), u64::MAX);

    // Draining-only pool sets `has_waiting()` but NOT `has_retired()`.
    let draining = recorded(&fake, &shared, COPY, POOL_DRAIN_BYTES);
    let drain_val = fake.submit(&shared, &draining);
    assert!(shared.has_waiting());
    assert!(!shared.has_retired());
    assert_eq!(shared.min_waiting_value(), drain_val);

    // `reclaim` below `drain_val` short-circuits lock-free without dropping the pool.
    shared.reclaim(&fake, drain_val - 1);
    assert!(shared.has_waiting());
    assert!(!shared.has_retired());
    assert_eq!(stats(&shared).command_pools_in_flight, 1);

    // Retiring a pool sets `has_retired()` and keeps `min_waiting_value` accurate.
    let retired = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES);
    assert!(shared.has_retired());
    assert_eq!(shared.min_waiting_value(), drain_val);

    let retired_val = fake.submit(&shared, &retired);
    assert!(retired_val > drain_val);
    assert_eq!(shared.min_waiting_value(), drain_val);

    // Once `completed` covers `drain_val`, the draining pool settles and
    // `min_waiting_value` advances to `retired_val`.
    fake.complete(drain_val);
    shared.reclaim(&fake, drain_val);
    assert!(shared.has_retired());
    assert_eq!(shared.min_waiting_value(), retired_val);
    assert_eq!(fake.pool_count(), 2);

    // `reclaim` below `retired_val` leaves the retired pool intact.
    shared.reclaim(&fake, retired_val - 1);
    assert!(shared.has_retired());
    assert_eq!(fake.pool_count(), 2);

    // Once `completed` reaches `retired_val`, the retired pool destroys immediately.
    fake.complete(retired_val);
    shared.reclaim(&fake, retired_val);
    assert!(!shared.has_retired());
    assert!(!shared.has_waiting());
    assert_eq!(shared.min_waiting_value(), u64::MAX);
    assert_eq!(fake.pool_count(), 1);
}

#[test]
fn retired_pool_reclaims_immediately_when_last_buffer_finishes() {
    let (fake, shared) = shared();
    let first = recorded(&fake, &shared, COPY, 1024);
    let second = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES);
    assert_eq!(first.pool, second.pool);
    assert!(shared.has_retired());
    // Neither buffer has finished yet, so `min_waiting_value` is `u64::MAX`.
    assert_eq!(shared.min_waiting_value(), u64::MAX);

    let v1 = fake.submit(&shared, &first);
    // `second` is still held/unsubmitted, so the pool is still not ready.
    assert_eq!(shared.min_waiting_value(), u64::MAX);

    // Finishing the last buffer updates `min_waiting_value` to `max(v1, v2)`.
    let v2 = fake.submit(&shared, &second);
    let expected = v1.max(v2);
    assert_eq!(shared.min_waiting_value(), expected);
    assert!(shared.has_retired());

    shared.reclaim(&fake, expected - 1);
    assert_eq!(fake.pool_count(), 1);

    fake.complete(expected);
    shared.reclaim(&fake, expected);
    assert_eq!(fake.pool_count(), 0);
    assert!(!shared.has_retired());
    assert!(!shared.has_waiting());
    assert_eq!(shared.min_waiting_value(), u64::MAX);
}

#[test]
fn retired_pool_with_unsubmitted_buffers_has_min_value_zero() {
    let (fake, shared) = shared();
    let long = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES);
    assert!(shared.has_retired());
    assert_eq!(shared.min_waiting_value(), u64::MAX);

    fake.abandon(&shared, &long);
    assert_eq!(shared.min_waiting_value(), 0);

    shared.reclaim(&fake, 0);
    assert_eq!(fake.pool_count(), 0);
    assert!(!shared.has_retired());
    assert!(!shared.has_waiting());
}

#[test]
fn reclaim_skips_lock_when_completed_below_min_waiting_value() {
    let (fake, shared) = shared();
    let first = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES);
    let v1 = fake.submit(&shared, &first);
    assert_eq!(shared.min_waiting_value(), v1);

    // Holding `shared.set` proves `reclaim` returns before touching the mutex.
    let guard = shared.lock();
    shared.reclaim(&fake, v1 - 1);
    drop(guard);
    assert_eq!(fake.pool_count(), 1);

    fake.complete(v1);
    shared.reclaim(&fake, v1);
    assert_eq!(fake.pool_count(), 0);
}
