//! The rules of the shared pools, on a device that only checks them: it panics
//! where Vulkan's own rules would be broken.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;

use super::*;

#[derive(Default)]
struct FakeBuffer {
    /// Some list still records or may submit it.
    owned: bool,
    recording: bool,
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
        buffer.recording = true;
    }

    fn end(&self, lease: &TestLease) {
        let mut pools = self.pools();
        pools
            .get_mut(&lease.pool)
            .unwrap()
            .get_mut(&lease.buffer)
            .unwrap()
            .recording = false;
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
            assert!(!buffer.recording);
            buffer.pending_until = value;
            buffer.owned = false;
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
            buffer.owned = false;
            buffer.recording = false;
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
        Ok(name)
    }

    fn free(&self, pool: u32, freed: &[u32]) {
        let completed = self.completed();
        let mut pools = self.pools();
        let buffers = pools.get_mut(&pool).expect("a live pool");
        assert!(buffers.values().all(|buffer| !buffer.recording));
        for name in freed {
            let buffer = buffers.remove(name).expect("freed once");
            assert!(!buffer.owned, "freed a buffer its list still has");
            assert!(buffer.pending_until <= completed, "freed a pending buffer");
        }
    }

    fn reset(&self, pool: u32, release: bool) -> Result<(), &'static str> {
        assert_eq!(self.buffers_of(pool), 0, "reset under a buffer");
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
    let lease = shared.acquire(fake, key, fake.completed()).unwrap();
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
    fake.complete(100);
    let last = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(fake.buffers_of(last.pool), 1);
    let stats = stats(&shared);
    assert_eq!(stats.command_pools_created, 1);
    assert_eq!(stats.command_pools_reused, 100);
    assert_eq!(stats.command_pools_peak, 1);
    assert_eq!(stats.command_buffers_live, 1);
    assert_eq!(stats.command_buffers_peak, 100);
    assert_eq!(stats.command_lists_recording_peak, 1);
}

#[test]
fn lists_that_record_at_once_have_a_pool_each_and_other_kinds_their_own() {
    let (fake, shared) = shared();
    let first = shared.acquire(&fake, COPY, 0).unwrap();
    let second = shared.acquire(&fake, COPY, 0).unwrap();
    let third = shared.acquire(&fake, COMPUTE, 0).unwrap();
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
fn a_buffer_is_freed_by_the_pools_next_owner_and_only_once_it_completed() {
    let (fake, shared) = shared();
    let first = recorded(&fake, &shared, COPY, 1024);
    let value = fake.submit(&shared, &first);
    let second = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(second.pool, first.pool);
    assert_eq!(fake.buffers_of(first.pool), 2);
    fake.complete(value);
    let third = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(third.pool, first.pool);
    // The first is gone; the second's list still has it.
    assert_eq!(fake.buffers_of(first.pool), 2);
    fake.abandon(&shared, &second);
    fake.abandon(&shared, &third);
    let fourth = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(fake.buffers_of(fourth.pool), 1);
}

#[test]
fn a_list_begun_on_one_thread_is_ended_on_another() {
    let (fake, shared) = shared();
    let (send, receive) = mpsc::channel::<TestLease>();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let lease = shared.acquire(&fake, COPY, 0).unwrap();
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
                    let lease = shared.acquire(fake, key, fake.completed()).unwrap();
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
    assert_eq!(fake.buffers_of(first.pool), 1);
    let stats = stats(&shared);
    assert_eq!(stats.command_pools_in_flight, 0);
    assert_eq!(stats.command_pools_created, 2);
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
        .map(|_| shared.acquire(&fake, COPY, 0).unwrap())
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
    assert_eq!(fake.released.load(Ordering::Relaxed), 0);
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
}

#[test]
fn a_pool_that_empties_after_very_much_gives_its_memory_back() {
    let (fake, shared) = shared();
    let released = || fake.released.load(Ordering::Relaxed);
    let small = recorded(&fake, &shared, COPY, 1024);
    let large = recorded(&fake, &shared, COPY, POOL_DISCARD_BYTES - 1);
    assert_eq!(large.pool, small.pool);
    assert_eq!(released(), 0);
    fake.abandon(&shared, &small);
    fake.abandon(&shared, &large);
    let after = recorded(&fake, &shared, COPY, 1024);
    assert_eq!(after.pool, small.pool);
    assert_eq!(released(), 1);
}

#[test]
fn no_more_idle_pools_are_kept_than_the_limit() {
    let (fake, shared) = shared();
    shared.set_limits(PoolCacheLimits {
        max_per_bucket: 2,
        ..limits()
    });
    let leases: Vec<_> = (0..5)
        .map(|_| shared.acquire(&fake, COPY, 0).unwrap())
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
    let next = shared.acquire(&fake, COPY, 0).unwrap();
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
    assert_eq!(shared.acquire(&fake, COPY, 0).unwrap_err(), "out of memory");
    let after = stats(&shared);
    assert_eq!(after.command_pools_held, 0);
    assert_eq!(after.command_buffers_live, 1);
    fake.abandon(&shared, &ready);
    shared.reclaim(&fake, 0);
    assert_eq!(fake.pool_count(), 0);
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
