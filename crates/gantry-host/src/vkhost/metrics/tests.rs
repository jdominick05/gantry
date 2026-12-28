use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use gantry_host_api::pipeline::RenderTargetState;
use gantry_host_api::resource::Format;

use super::super::shaders::Module;
use super::lru::hash_spirv_words;
use super::pipeline::vk_create_duration_bucket;
use super::shader_module_cache::{AcquiredModule, RawShaderModuleCache};
use super::*;

/// Build a minimal valid SPIR-V 1.3 module whose `OpCapability` is `cap`
/// (plus `pad` trailing `OpNop` words so tests can vary module size).
fn minimal_module(cap: u32, pad: usize) -> Vec<u32> {
    let mut words = vec![
        0x0723_0203, // MAGIC
        0x0001_0300, // SPIR-V 1.3
        0,           // generator
        2,           // bound
        0,           // schema
        (2 << 16) | 17,
        cap,
    ];
    words.extend(std::iter::repeat_n(1 << 16, pad)); // OpNop = 0
    words
}

#[test]
fn cache_hit_returns_identical_module_and_tracks_metrics() {
    let cache = ModuleScanCache::new();
    let metrics = PipelineMetrics::new();
    let module_words = minimal_module(5379, 0); // DemoteToHelperInvocation

    let first = cache
        .scan_with_metrics(MetricStage::Fragment, &module_words, &metrics)
        .expect("first scan ok");
    let second = cache
        .scan_with_metrics(MetricStage::Fragment, &module_words, &metrics)
        .expect("second scan ok");

    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(*first, *second);
    assert!(first.uses_demote);
    assert_eq!(cache.entry_count(), 1);

    let snap = metrics.snapshot();
    assert_eq!(snap.module_scan_calls_fragment, 2);
    assert_eq!(snap.module_scan_cache_hits_fragment, 1);
    assert_eq!(snap.module_scan_calls_total(), 2);
    assert_eq!(snap.module_scan_cache_hits_total(), 1);
}

#[test]
fn cache_keys_distinct_content_separately() {
    let cache = ModuleScanCache::new();
    // Same length, different content: must never share an entry.
    let m_demote = minimal_module(5379, 0); // uses_demote = true
    let m_bary = minimal_module(5284, 0); // uses_fragment_barycentric = true
    assert_eq!(m_demote.len(), m_bary.len());

    let (a, hit) = cache.scan(&m_demote).unwrap();
    assert!(!hit);
    let (b, hit) = cache.scan(&m_bary).unwrap();
    assert!(!hit);

    assert!(!Arc::ptr_eq(&a, &b));
    assert!(a.uses_demote && !a.uses_fragment_barycentric);
    assert!(b.uses_fragment_barycentric && !b.uses_demote);
    assert_eq!(cache.entry_count(), 2);

    let (hit_a, hit) = cache.scan(&m_demote).unwrap();
    assert!(hit);
    assert!(Arc::ptr_eq(&hit_a, &a));
    let (hit_b, hit) = cache.scan(&m_bary).unwrap();
    assert!(hit);
    assert!(Arc::ptr_eq(&hit_b, &b));
}

#[test]
fn cache_evicts_lru_on_entry_cap() {
    let cache = ModuleScanCache::with_limits(2, 256);
    let m1 = minimal_module(5379, 0);
    let m2 = minimal_module(5284, 0);
    let m3 = minimal_module(45, 0);

    let (a1, hit) = cache.scan(&m1).unwrap();
    assert!(!hit);
    let (_, hit) = cache.scan(&m2).unwrap();
    assert!(!hit);
    assert_eq!(cache.entry_count(), 2);

    // Touch m1 so m2 becomes least recently used.
    let (a2, hit) = cache.scan(&m1).unwrap();
    assert!(hit);
    assert!(Arc::ptr_eq(&a1, &a2));

    // Inserting m3 must evict m2, leaving m1 and m3.
    let (_, hit) = cache.scan(&m3).unwrap();
    assert!(!hit);
    assert_eq!(cache.entry_count(), 2);
    assert!(cache.scan(&m1).unwrap().1, "m1 should remain cached");
    assert!(cache.scan(&m3).unwrap().1, "m3 should remain cached");
    assert!(!cache.scan(&m2).unwrap().1, "m2 should have been evicted");
}

#[test]
fn cache_eviction_follows_exact_global_recency_order() {
    const CAP: usize = 4;
    let cache = ModuleScanCache::with_limits(CAP, 256);
    let mods: Vec<Vec<u32>> = (0..10).map(|i| minimal_module(1000 + i, 0)).collect();

    for m in &mods[..CAP] {
        assert!(!cache.scan(m).unwrap().1);
    }
    // Recency (oldest -> newest): 0 1 2 3. Touch 0 then 2: 1 3 0 2.
    assert!(cache.scan(&mods[0]).unwrap().1);
    assert!(cache.scan(&mods[2]).unwrap().1);

    // Two inserts evict exactly 1 then 3.
    assert!(!cache.scan(&mods[4]).unwrap().1);
    assert!(!cache.scan(&mods[5]).unwrap().1);
    assert_eq!(cache.entry_count(), CAP);
    // Probe the survivors first (hits only reorder, never evict).
    for i in [0, 2, 4, 5] {
        assert!(cache.scan(&mods[i]).unwrap().1, "module {i} should survive");
    }
    assert_eq!(cache.entry_count(), CAP);
    // Evicted entries miss (and re-insertion evicts, so check last).
    assert!(!cache.scan(&mods[1]).unwrap().1);
    assert!(!cache.scan(&mods[3]).unwrap().1);
    assert_eq!(cache.entry_count(), CAP);
}

#[test]
fn cache_slab_reuses_slots_and_stays_within_cap_under_churn() {
    let cache = ModuleScanCache::with_limits(8, 256);
    for i in 0..500u32 {
        let m = minimal_module(2000 + i, 0);
        assert!(!cache.scan(&m).unwrap().1);
        assert!(cache.entry_count() <= 8);
    }
    assert_eq!(cache.entry_count(), 8);
    let inner = cache.inner.lock().unwrap();
    assert_eq!(inner.lru.nodes.len(), 8, "slab must recycle freed slots");
}

#[test]
fn cache_holds_thousands_of_modules_without_eviction() {
    const N: u32 = 6_000;
    assert!(DEFAULT_MODULE_CACHE_MAX_ENTRIES >= 16_384);
    assert!(DEFAULT_SHADER_MODULE_CACHE_MAX_ENTRIES >= 8_192);
    let cache = ModuleScanCache::new();
    let mods: Vec<Vec<u32>> = (0..N).map(|i| minimal_module(3000 + i, 0)).collect();
    let first: Vec<Arc<Module>> = mods
        .iter()
        .map(|m| {
            let (module, hit) = cache.scan(m).unwrap();
            assert!(!hit);
            module
        })
        .collect();
    assert_eq!(cache.entry_count(), N as usize);
    for (m, expected) in mods.iter().zip(&first) {
        let (module, hit) = cache.scan(m).unwrap();
        assert!(hit, "no module may be evicted below the entry cap");
        assert!(Arc::ptr_eq(&module, expected));
    }
    assert_eq!(cache.entry_count(), N as usize);
}

#[test]
fn cache_concurrent_lookup_and_insert_contention() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 400;
    const CAP: usize = 16;
    let cache = Arc::new(ModuleScanCache::with_limits(CAP, 256));
    // More distinct modules than the cap so eviction races with hits.
    let mods: Arc<Vec<Vec<u32>>> = Arc::new((0..48).map(|i| minimal_module(4000 + i, 0)).collect());
    let expected: Arc<Vec<Module>> =
        Arc::new(mods.iter().map(|m| Module::scan(m).unwrap()).collect());
    let barrier = Arc::new(std::sync::Barrier::new(THREADS));

    let handles: Vec<_> = (0..THREADS)
        .map(|t| {
            let cache = Arc::clone(&cache);
            let mods = Arc::clone(&mods);
            let expected = Arc::clone(&expected);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                for r in 0..ROUNDS {
                    let i = (t * 7 + r * 13) % mods.len();
                    let (module, _) = cache.scan(&mods[i]).unwrap();
                    assert_eq!(*module, expected[i], "wrong module returned for {i}");
                    assert!(cache.entry_count() <= CAP);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert!(cache.entry_count() <= CAP);
    assert!(cache.entry_count() > 0);
}

#[test]
fn oversized_and_malformed_modules_never_enter_cache() {
    let cache = ModuleScanCache::with_limits(16, 8);
    let oversized = minimal_module(5379, 5); // 12 words > max_module_words (8)
    let (_, hit1) = cache.scan(&oversized).unwrap();
    let (_, hit2) = cache.scan(&oversized).unwrap();
    assert!(!hit1);
    assert!(!hit2);
    assert_eq!(cache.entry_count(), 0);

    let bad_short = [0x0723_0203u32, 0x0001_0300];
    let bad_magic = [0x1234_5678u32, 0x0001_0300, 0, 1, 0];
    for bad in [&bad_short[..], &bad_magic[..]] {
        assert!(cache.scan(bad).is_err());
        assert!(cache.scan(bad).is_err());
    }
    assert_eq!(cache.entry_count(), 0);
}

#[test]
fn pipeline_metrics_records_all_counters() {
    let metrics = PipelineMetrics::new();
    metrics.record_logical_graphics(true, 1_000);
    metrics.record_logical_graphics(false, 500);
    metrics.record_logical_compute(true, 2_000);
    metrics.record_logical_compute(false, 400);
    metrics.record_logical_mesh(true, 800);
    metrics.record_render_targets(&[Some(RenderTargetState::new(Format::A8Unorm))], 2);
    metrics.record_render_targets(&[Some(RenderTargetState::new(Format::R8G8B8A8Unorm))], 1);
    metrics.record_vk_graphics_pipeline(false, true, 300);
    metrics.record_vk_graphics_pipeline(false, false, 100);
    metrics.record_vk_compute_pipeline(true, 600);
    metrics.record_shader_module_create(MetricStage::Vertex, 50);
    metrics.record_shader_module_create(MetricStage::Fragment, 60);
    metrics.record_shader_module_create(MetricStage::FragmentA8Wrapper, 70);
    metrics.record_shader_module_create(MetricStage::Compute, 80);
    metrics.record_shader_module_create(MetricStage::Internal, 90);
    metrics.record_shader_module_cache_hit();
    metrics.record_shader_module_cache_hit();
    metrics.record_shader_module_cache_miss(0);
    metrics.record_shader_module_cache_miss(3);
    metrics.record_module_scan(MetricStage::Vertex, false, 110);
    metrics.record_module_scan(MetricStage::Vertex, true, 10);
    metrics.record_module_scan(MetricStage::Compute, false, 200);
    metrics.record_a8_export_wrapper(150);
    metrics.record_pipeline_layout_create(40);

    let s = metrics.snapshot();
    assert_eq!(s.logical_graphics_ok, 1);
    assert_eq!(s.logical_graphics_err, 1);
    assert_eq!(s.logical_compute_ok, 1);
    assert_eq!(s.logical_compute_err, 1);
    assert_eq!(s.logical_mesh_ok, 1);
    assert_eq!(s.a8_eligible_graphics, 1);
    assert_eq!(s.a8_variant_hist[1], 1);
    assert_eq!(s.a8_variant_hist[2], 1);
    assert_eq!(s.physical_graphics_ok, 1);
    assert_eq!(s.physical_graphics_err, 1);
    assert_eq!(s.physical_compute_ok, 1);
    assert_eq!(s.shader_modules_total, 5);
    assert_eq!(s.shader_modules_vertex, 1);
    assert_eq!(s.shader_modules_fragment, 1);
    assert_eq!(s.shader_modules_fragment_a8_wrapper, 1);
    assert_eq!(s.shader_modules_compute, 1);
    assert_eq!(s.shader_modules_internal, 1);
    assert_eq!(s.shader_module_cache_hits, 2);
    assert_eq!(s.shader_module_cache_misses, 2);
    assert_eq!(s.shader_module_cache_evictions, 3);
    assert_eq!(s.module_scan_calls_total(), 3);
    assert_eq!(s.module_scan_cache_hits_total(), 1);
    assert_eq!(s.module_scan_ns_total(), 320);
    assert_eq!(s.a8_export_wrapper_calls, 1);
    assert_eq!(s.a8_export_wrapper_ns, 150);
    assert_eq!(s.shader_module_create_ns_total, 350);
    assert_eq!(s.shader_module_create_ns_a8_wrapper, 70);
    assert_eq!(s.pipeline_layout_create_ns, 40);
    assert_eq!(s.create_graphics_wall_ns, 1_500);
    assert_eq!(s.create_compute_wall_ns, 2_400);
    assert_eq!(s.create_mesh_wall_ns, 800);
}

#[test]
fn hash_distinguishes_trailing_remainder_words() {
    let mut keys = std::collections::HashSet::new();
    for pad in 0..8 {
        let m = minimal_module(5379, pad);
        assert!(keys.insert(hash_spirv_words(&m)));
    }
    let mut mutated = minimal_module(5379, 3);
    *mutated.last_mut().unwrap() = (2 << 16) | 17;
    assert!(keys.insert(hash_spirv_words(&mutated)));
}

#[test]
fn hash_is_stable_across_chunk_boundaries_and_content_sensitive() {
    // Lengths straddling the internal 1024-word hashing chunk.
    let mut keys = std::collections::HashSet::new();
    for len in [1023usize, 1024, 1025, 2047, 2048, 2049] {
        let words: Vec<u32> = (0..len as u32).collect();
        let key = hash_spirv_words(&words);
        assert_eq!(key, hash_spirv_words(&words));
        assert_eq!(key.len_words, len);
        assert!(keys.insert(key));
        let mut flipped = words.clone();
        flipped[len - 1] ^= 1;
        assert!(keys.insert(hash_spirv_words(&flipped)));
    }
    // Matches a one-shot BLAKE3 over the documented byte layout.
    let words: Vec<u32> = (0..3000u32).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
    let mut bytes = (words.len() as u64).to_le_bytes().to_vec();
    bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    assert_eq!(
        hash_spirv_words(&words).digest,
        *blake3::hash(&bytes).as_bytes()
    );
}

#[derive(Default)]
struct FakeDevice {
    next_handle: AtomicU64,
    creates: AtomicU64,
    destroys: AtomicU64,
    live: Mutex<std::collections::HashSet<u64>>,
}

impl FakeDevice {
    fn create(&self) -> u64 {
        let h = self.next_handle.fetch_add(1, Ordering::Relaxed) + 1;
        self.creates.fetch_add(1, Ordering::Relaxed);
        let inserted = self.live.lock().unwrap().insert(h);
        assert!(inserted, "duplicate fake handle {h}");
        h
    }

    fn destroy(&self, h: u64) {
        self.destroys.fetch_add(1, Ordering::Relaxed);
        let removed = self.live.lock().unwrap().remove(&h);
        assert!(removed, "double-destroy or unknown fake handle {h}");
    }

    fn live_count(&self) -> usize {
        self.live.lock().unwrap().len()
    }
}

fn handle_of(acq: &AcquiredModule<u64>) -> u64 {
    match *acq {
        AcquiredModule::Cached { handle, .. } | AcquiredModule::Owned(handle) => handle,
    }
}

fn release(cache: &RawShaderModuleCache<u64>, dev: &FakeDevice, acq: AcquiredModule<u64>) {
    match acq {
        AcquiredModule::Cached { key, id, .. } => cache.release_lease(key, id),
        AcquiredModule::Owned(handle) => dev.destroy(handle),
    }
}

#[test]
fn shader_cache_keys_distinct_content_separately() {
    let cache = RawShaderModuleCache::with_limits(8, 256);
    let dev = FakeDevice::default();
    let m_a = minimal_module(5379, 0);
    let m_b = minimal_module(5284, 0);
    assert_eq!(m_a.len(), m_b.len());

    let (acq_a1, hit, _) = cache
        .acquire_with(&m_a, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
        .unwrap();
    assert!(!hit);
    let (acq_b1, hit, _) = cache
        .acquire_with(&m_b, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
        .unwrap();
    assert!(!hit);
    let ha = handle_of(&acq_a1);
    let hb = handle_of(&acq_b1);
    assert_ne!(ha, hb);
    assert_eq!(cache.entry_count(), 2);

    let (acq_a2, hit, _) = cache
        .acquire_with(
            &m_a,
            |_| -> Result<u64, ()> { panic!("must hit for m_a") },
            |h| dev.destroy(h),
        )
        .unwrap();
    assert!(hit);
    assert_eq!(handle_of(&acq_a2), ha);

    let (acq_b2, hit, _) = cache
        .acquire_with(
            &m_b,
            |_| -> Result<u64, ()> { panic!("must hit for m_b") },
            |h| dev.destroy(h),
        )
        .unwrap();
    assert!(hit);
    assert_eq!(handle_of(&acq_b2), hb);

    release(&cache, &dev, acq_a1);
    release(&cache, &dev, acq_a2);
    release(&cache, &dev, acq_b1);
    release(&cache, &dev, acq_b2);
    cache.drain_with(|h| dev.destroy(h));
    assert_eq!(dev.live_count(), 0);
    assert_eq!(dev.creates.load(Ordering::Relaxed), 2);
    assert_eq!(dev.destroys.load(Ordering::Relaxed), 2);
}

#[test]
fn shader_cache_lru_eviction_skips_leased_entries() {
    let cache = RawShaderModuleCache::with_limits(2, 256);
    let dev = FakeDevice::default();
    let m1 = minimal_module(5379, 0);
    let m2 = minimal_module(5284, 0);
    let m3 = minimal_module(45, 0);
    let m4 = minimal_module(44, 0);

    // m1 is older (LRU), but kept leased. m2 is newer, but unleased.
    let (a1, hit, _) = cache
        .acquire_with(&m1, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
        .unwrap();
    assert!(!hit);
    let (a2, hit, _) = cache
        .acquire_with(&m2, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
        .unwrap();
    assert!(!hit);
    release(&cache, &dev, a2);
    assert_eq!(cache.leased_count(), 1);

    // Inserting m3 must skip leased m1 and evict unleased m2.
    let (a3, hit, evicted) = cache
        .acquire_with(&m3, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
        .unwrap();
    assert!(!hit);
    assert_eq!(evicted, 1);
    assert_eq!(cache.entry_count(), 2);

    // m1 must still be live and hit.
    let (a1_hit, hit, _) = cache
        .acquire_with(
            &m1,
            |_| -> Result<u64, ()> { panic!("leased m1 must never be evicted") },
            |h| dev.destroy(h),
        )
        .unwrap();
    assert!(hit);
    assert_eq!(handle_of(&a1_hit), handle_of(&a1));

    // Now pin both m1 and m3. Inserting m4 must NOT evict either; m4 stays Owned.
    let (a4, hit, evicted) = cache
        .acquire_with(&m4, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
        .unwrap();
    assert!(!hit);
    assert_eq!(evicted, 0);
    assert!(matches!(a4, AcquiredModule::Owned(_)));
    assert_eq!(cache.entry_count(), 2);

    // Dropping Owned m4 destroys it immediately; m1 and m3 stay cached.
    release(&cache, &dev, a4);
    assert_eq!(dev.live_count(), 2);

    release(&cache, &dev, a1);
    release(&cache, &dev, a1_hit);
    release(&cache, &dev, a3);
    assert_eq!(cache.leased_count(), 0);
    cache.drain_with(|h| dev.destroy(h));
    assert_eq!(cache.entry_count(), 0);
    assert_eq!(dev.live_count(), 0);
    assert_eq!(dev.creates.load(Ordering::Relaxed), 4);
    assert_eq!(dev.destroys.load(Ordering::Relaxed), 4);
}

#[test]
fn shader_cache_eviction_walks_past_leased_tail_in_lru_order() {
    let cache = RawShaderModuleCache::with_limits(4, 256);
    let dev = FakeDevice::default();
    let mods: Vec<Vec<u32>> = (0..8).map(|i| minimal_module(100 + i, 0)).collect();
    let acquire = |i: usize| {
        cache
            .acquire_with(&mods[i], |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
            .unwrap()
    };

    // Recency oldest -> newest: 0 1 2 3. Lease 0 and 2; release 1 and 3.
    let a0 = acquire(0).0;
    let a1 = acquire(1).0;
    let a2 = acquire(2).0;
    let a3 = acquire(3).0;
    let h1 = handle_of(&a1);
    let h3 = handle_of(&a3);
    release(&cache, &dev, a1);
    release(&cache, &dev, a3);
    assert_eq!(cache.leased_count(), 2);

    // Tail (0) is leased, so the walk must evict 1, then 3 -- not 2.
    let (a4, _, evicted) = acquire(4);
    assert_eq!(evicted, 1);
    assert!(dev.live.lock().unwrap().contains(&h3));
    assert!(!dev.live.lock().unwrap().contains(&h1));
    let (a5, _, evicted) = acquire(5);
    assert_eq!(evicted, 1);
    assert!(!dev.live.lock().unwrap().contains(&h3));

    // 0 and 2 (leased) plus 4 and 5 (leased) fill the cache: all pinned.
    assert_eq!(cache.leased_count(), 4);
    let (a6, hit, evicted) = acquire(6);
    assert!(!hit);
    assert_eq!(evicted, 0);
    assert!(matches!(a6, AcquiredModule::Owned(_)));
    assert_eq!(cache.entry_count(), 4);

    for acq in [a0, a2, a4, a5, a6] {
        release(&cache, &dev, acq);
    }
    assert_eq!(cache.leased_count(), 0);
    cache.drain_with(|h| dev.destroy(h));
    assert_eq!(dev.live_count(), 0);
    assert_eq!(
        dev.creates.load(Ordering::Relaxed),
        dev.destroys.load(Ordering::Relaxed)
    );
}

#[test]
fn shader_cache_oversized_and_failed_creates_never_enter_cache() {
    let cache = RawShaderModuleCache::with_limits(8, 8);
    let dev = FakeDevice::default();
    let oversized = minimal_module(5379, 5); // 12 words > max_module_words (8)

    let (o1, hit, _) = cache
        .acquire_with(
            &oversized,
            |_| Ok::<_, ()>(dev.create()),
            |h| dev.destroy(h),
        )
        .unwrap();
    assert!(!hit);
    assert!(matches!(o1, AcquiredModule::Owned(_)));
    release(&cache, &dev, o1);

    let (o2, hit, _) = cache
        .acquire_with(
            &oversized,
            |_| Ok::<_, ()>(dev.create()),
            |h| dev.destroy(h),
        )
        .unwrap();
    assert!(!hit);
    assert!(matches!(o2, AcquiredModule::Owned(_)));
    release(&cache, &dev, o2);

    assert_eq!(cache.entry_count(), 0);
    assert_eq!(dev.live_count(), 0);
    assert_eq!(dev.creates.load(Ordering::Relaxed), 2);
    assert_eq!(dev.destroys.load(Ordering::Relaxed), 2);

    let ok_mod = minimal_module(5379, 0);
    let failed: Result<(AcquiredModule<u64>, bool, u64), &'static str> =
        cache.acquire_with(&ok_mod, |_| Err("vk error"), |h| dev.destroy(h));
    assert!(failed.is_err());
    assert_eq!(cache.entry_count(), 0);
    assert_eq!(cache.leased_count(), 0);
    assert_eq!(dev.destroys.load(Ordering::Relaxed), 2);
}

#[test]
fn shader_cache_concurrent_race_deduplicates_and_destroys_loser() {
    let cache = Arc::new(RawShaderModuleCache::with_limits(8, 256));
    let dev = Arc::new(FakeDevice::default());
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let words = Arc::new(minimal_module(5379, 0));

    let spawn_one = || {
        let cache = Arc::clone(&cache);
        let dev = Arc::clone(&dev);
        let barrier = Arc::clone(&barrier);
        let words = Arc::clone(&words);
        std::thread::spawn(move || {
            cache
                .acquire_with(
                    &words,
                    |_| {
                        // Ensure both threads miss before either inserts.
                        barrier.wait();
                        Ok::<_, ()>(dev.create())
                    },
                    |h| dev.destroy(h),
                )
                .unwrap()
        })
    };

    let t1 = spawn_one();
    let t2 = spawn_one();
    let (acq1, hit1, _) = t1.join().unwrap();
    let (acq2, hit2, _) = t2.join().unwrap();

    assert!(!hit1 && !hit2, "both threads missed lookup before create");
    assert_eq!(handle_of(&acq1), handle_of(&acq2));
    assert_eq!(cache.entry_count(), 1);
    assert_eq!(dev.creates.load(Ordering::Relaxed), 2);
    assert_eq!(dev.destroys.load(Ordering::Relaxed), 1);
    assert_eq!(dev.live_count(), 1);

    if let AcquiredModule::Cached { key, id, .. } = acq1 {
        assert_eq!(cache.in_use_count(key, id), Some(2));
    } else {
        panic!("expected cached lease");
    }
    assert_eq!(cache.leased_count(), 1);

    release(&cache, &dev, acq1);
    release(&cache, &dev, acq2);
    assert_eq!(cache.leased_count(), 0);
    cache.drain_with(|h| dev.destroy(h));
    assert_eq!(cache.entry_count(), 0);
    assert_eq!(dev.live_count(), 0);
    assert_eq!(dev.destroys.load(Ordering::Relaxed), 2);
}

#[test]
fn shader_cache_holds_thousands_of_modules_without_eviction() {
    const N: u32 = 6_000;
    let cache = RawShaderModuleCache::with_limits(
        DEFAULT_SHADER_MODULE_CACHE_MAX_ENTRIES,
        DEFAULT_SHADER_MODULE_CACHE_MAX_MODULE_WORDS,
    );
    let dev = FakeDevice::default();
    let mods: Vec<Vec<u32>> = (0..N).map(|i| minimal_module(3000 + i, 0)).collect();
    let mut handles = Vec::new();
    for m in &mods {
        let (acq, hit, evicted) = cache
            .acquire_with(m, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
            .unwrap();
        assert!(!hit);
        assert_eq!(evicted, 0);
        handles.push(handle_of(&acq));
        release(&cache, &dev, acq);
    }
    assert_eq!(cache.entry_count(), N as usize);
    for (m, expected) in mods.iter().zip(&handles) {
        let (acq, hit, evicted) = cache
            .acquire_with(
                m,
                |_| -> Result<u64, ()> { panic!("must hit below the entry cap") },
                |h| dev.destroy(h),
            )
            .unwrap();
        assert!(hit);
        assert_eq!(evicted, 0);
        assert_eq!(handle_of(&acq), *expected);
        release(&cache, &dev, acq);
    }
    assert_eq!(dev.destroys.load(Ordering::Relaxed), 0);
    cache.drain_with(|h| dev.destroy(h));
    assert_eq!(dev.live_count(), 0);
}

#[test]
fn shader_cache_concurrent_lookup_and_insert_contention() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 400;
    const CAP: usize = 16;
    let cache = Arc::new(RawShaderModuleCache::with_limits(CAP, 256));
    let dev = Arc::new(FakeDevice::default());
    // More distinct modules than the cap so eviction races with hits.
    let mods: Arc<Vec<Vec<u32>>> = Arc::new((0..48).map(|i| minimal_module(4000 + i, 0)).collect());
    let barrier = Arc::new(std::sync::Barrier::new(THREADS));

    let handles: Vec<_> = (0..THREADS)
        .map(|t| {
            let cache = Arc::clone(&cache);
            let dev = Arc::clone(&dev);
            let mods = Arc::clone(&mods);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                for r in 0..ROUNDS {
                    let i = (t * 7 + r * 13) % mods.len();
                    let (acq, _, _) = cache
                        .acquire_with(&mods[i], |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
                        .unwrap();
                    assert!(cache.entry_count() <= CAP);
                    match acq {
                        AcquiredModule::Cached { key, id, .. } => {
                            assert!(cache.in_use_count(key, id).unwrap() >= 1);
                            cache.release_lease(key, id);
                        }
                        AcquiredModule::Owned(handle) => dev.destroy(handle),
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert!(cache.entry_count() <= CAP);
    assert_eq!(cache.leased_count(), 0);
    cache.drain_with(|h| dev.destroy(h));
    assert_eq!(cache.entry_count(), 0);
    assert_eq!(dev.live_count(), 0, "every handle must be destroyed once");
    assert_eq!(
        dev.creates.load(Ordering::Relaxed),
        dev.destroys.load(Ordering::Relaxed)
    );
}

fn fb(flags: vk::PipelineCreationFeedbackFlags, duration: u64) -> vk::PipelineCreationFeedback {
    vk::PipelineCreationFeedback { flags, duration }
}

const VALID: vk::PipelineCreationFeedbackFlags = vk::PipelineCreationFeedbackFlags::VALID;
const HIT: vk::PipelineCreationFeedbackFlags =
    vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT;
const BASE: vk::PipelineCreationFeedbackFlags =
    vk::PipelineCreationFeedbackFlags::BASE_PIPELINE_ACCELERATION;

#[test]
fn feedback_valid_hit_counts_hit_and_keeps_cache_clean() {
    let metrics = PipelineMetrics::new();
    metrics.record_pipeline_feedback(PipelineKind::Graphics, &fb(VALID | HIT, 70));
    let s = metrics.snapshot();
    assert_eq!(s.feedback_valid_graphics, 1);
    assert_eq!(s.feedback_cache_hit_graphics, 1);
    assert_eq!(s.feedback_cache_miss_graphics, 0);
    assert_eq!(s.feedback_duration_ns_graphics, 70);
    assert_eq!(metrics.cache_dirty_generation(), 0);
}

#[test]
fn feedback_valid_miss_counts_miss_and_dirties_cache() {
    let metrics = PipelineMetrics::new();
    metrics.record_pipeline_feedback(PipelineKind::Compute, &fb(VALID, 500));
    let s = metrics.snapshot();
    assert_eq!(s.feedback_valid_compute, 1);
    assert_eq!(s.feedback_cache_hit_compute, 0);
    assert_eq!(s.feedback_cache_miss_compute, 1);
    assert_eq!(s.feedback_duration_ns_compute, 500);
    assert_eq!(metrics.cache_dirty_generation(), 1);
}

#[test]
fn feedback_without_valid_bit_is_ignored_but_dirties_cache() {
    let metrics = PipelineMetrics::new();
    // Flags other than VALID are meaningless without VALID.
    metrics.record_pipeline_feedback(PipelineKind::Mesh, &fb(HIT | BASE, 999));
    metrics.record_pipeline_feedback(
        PipelineKind::Graphics,
        &vk::PipelineCreationFeedback::default(),
    );
    let s = metrics.snapshot();
    assert_eq!(
        PipelineMetricsSnapshot {
            a8_variant_hist: s.a8_variant_hist,
            ..PipelineMetricsSnapshot::default()
        },
        s
    );
    assert_eq!(metrics.cache_dirty_generation(), 2);
}

#[test]
fn feedback_base_acceleration_is_counted_only_when_valid() {
    let metrics = PipelineMetrics::new();
    metrics.record_pipeline_feedback(PipelineKind::Graphics, &fb(VALID | HIT | BASE, 1));
    metrics.record_pipeline_feedback(PipelineKind::Compute, &fb(VALID | BASE, 1));
    metrics.record_pipeline_feedback(PipelineKind::Compute, &fb(BASE, 1));
    assert_eq!(metrics.snapshot().feedback_base_accel_count, 2);
}

#[test]
fn feedback_base_acceleration_dirties_cache_even_on_a_hit() {
    let metrics = PipelineMetrics::new();
    metrics.record_pipeline_feedback(PipelineKind::Graphics, &fb(VALID | HIT, 1));
    assert!(!metrics.cache_dirty());
    metrics.record_pipeline_feedback(PipelineKind::Graphics, &fb(VALID | HIT | BASE, 1));
    assert_eq!(metrics.cache_dirty_generation(), 1);
    assert!(metrics.cache_dirty());
    // A base-accelerated miss bumps the epoch once, not twice.
    metrics.record_pipeline_feedback(PipelineKind::Compute, &fb(VALID | BASE, 1));
    assert_eq!(metrics.cache_dirty_generation(), 2);
    let s = metrics.snapshot();
    assert_eq!(s.feedback_cache_hit_graphics, 2);
    assert_eq!(s.feedback_cache_miss_compute, 1);
}

#[test]
fn feedback_kinds_are_separated() {
    let metrics = PipelineMetrics::new();
    metrics.record_pipeline_feedback(PipelineKind::Graphics, &fb(VALID | HIT, 10));
    metrics.record_pipeline_feedback(PipelineKind::Mesh, &fb(VALID, 20));
    metrics.record_pipeline_feedback(PipelineKind::Mesh, &fb(VALID, 25));
    metrics.record_pipeline_feedback(PipelineKind::Compute, &fb(VALID | HIT, 30));
    metrics.record_vk_graphics_pipeline(false, true, 100);
    metrics.record_vk_graphics_pipeline(true, true, 200);
    metrics.record_vk_graphics_pipeline(true, false, 50);
    let s = metrics.snapshot();
    assert_eq!(
        (
            s.feedback_valid_graphics,
            s.feedback_valid_mesh,
            s.feedback_valid_compute
        ),
        (1, 2, 1)
    );
    assert_eq!(
        (
            s.feedback_cache_hit_graphics,
            s.feedback_cache_hit_mesh,
            s.feedback_cache_hit_compute
        ),
        (1, 0, 1)
    );
    assert_eq!(
        (
            s.feedback_cache_miss_graphics,
            s.feedback_cache_miss_mesh,
            s.feedback_cache_miss_compute
        ),
        (0, 2, 0)
    );
    assert_eq!(
        (
            s.feedback_duration_ns_graphics,
            s.feedback_duration_ns_mesh,
            s.feedback_duration_ns_compute
        ),
        (10, 45, 30)
    );
    assert_eq!((s.physical_graphics_ok, s.physical_graphics_err), (1, 0));
    assert_eq!((s.physical_mesh_ok, s.physical_mesh_err), (1, 1));
    assert_eq!(s.vk_create_graphics_pipelines_ns, 100);
    assert_eq!(s.vk_create_mesh_pipelines_ns, 250);
}

#[test]
fn cache_dirty_tracks_fetch_epochs() {
    let metrics = PipelineMetrics::new();
    assert!(!metrics.cache_dirty());
    metrics.record_pipeline_feedback(PipelineKind::Graphics, &fb(VALID, 1));
    assert!(metrics.cache_dirty());
    let generation = metrics.begin_cache_fetch();
    metrics.finish_cache_fetch(generation);
    assert!(!metrics.cache_dirty());
    // Hits and non-dirtying feedback leave it clean.
    metrics.record_pipeline_feedback(PipelineKind::Compute, &fb(VALID | HIT, 1));
    assert!(!metrics.cache_dirty());
    // A compile that lands while a fetch is in flight stays dirty.
    let generation = metrics.begin_cache_fetch();
    metrics.record_pipeline_feedback(PipelineKind::Mesh, &fb(VALID, 1));
    metrics.finish_cache_fetch(generation);
    assert!(metrics.cache_dirty());
    // An unknown (VALID clear) compile fails safe to dirty.
    let generation = metrics.begin_cache_fetch();
    metrics.finish_cache_fetch(generation);
    assert!(!metrics.cache_dirty());
    metrics.record_pipeline_feedback(
        PipelineKind::Compute,
        &vk::PipelineCreationFeedback::default(),
    );
    assert!(metrics.cache_dirty());
    // A stale, older fetch finishing late must not regress the epoch.
    let late = generation;
    let newest = metrics.begin_cache_fetch();
    metrics.finish_cache_fetch(newest);
    metrics.finish_cache_fetch(late);
    assert!(!metrics.cache_dirty());
}

#[test]
fn cache_dirty_generation_is_an_epoch_not_a_lifetime_flag() {
    let metrics = PipelineMetrics::new();
    let saved = metrics.cache_dirty_generation();
    assert_eq!(saved, metrics.cache_dirty_generation());
    metrics.record_pipeline_feedback(PipelineKind::Graphics, &fb(VALID, 1));
    assert_ne!(saved, metrics.cache_dirty_generation());
    // Capturing the generation again (a completed cache fetch) is clean
    // until the next dirtying compile, even though miss counters stay > 0.
    let saved = metrics.cache_dirty_generation();
    metrics.record_pipeline_feedback(PipelineKind::Compute, &fb(VALID | HIT, 1));
    assert_eq!(saved, metrics.cache_dirty_generation());
    assert_eq!(metrics.snapshot().feedback_cache_miss_graphics, 1);
    metrics.record_pipeline_feedback(PipelineKind::Compute, &fb(VALID | HIT, 1));
    metrics.record_pipeline_feedback(
        PipelineKind::Compute,
        &vk::PipelineCreationFeedback::default(),
    );
    assert_ne!(saved, metrics.cache_dirty_generation());
}

#[test]
fn vk_create_guard_normal_and_error_return() {
    let metrics = PipelineMetrics::new();

    // Graphics success.
    let g = metrics.begin_vk_create(PipelineKind::Graphics);
    let mid = metrics.snapshot();
    assert_eq!(mid.vk_create_in_flight_graphics, 1);
    assert_eq!(mid.vk_create_in_flight_total, 1);
    assert_eq!(mid.vk_create_peak_in_flight_graphics, 1);
    assert_eq!(mid.vk_create_peak_in_flight_total, 1);
    assert_eq!(mid.vk_create_overlapping_calls_graphics, 0);
    assert_eq!(mid.vk_create_overlapping_calls_total, 0);
    g.finish(true);

    // Mesh error.
    let m = metrics.begin_vk_create(PipelineKind::Mesh);
    let mid = metrics.snapshot();
    assert_eq!(mid.vk_create_in_flight_mesh, 1);
    assert_eq!(mid.vk_create_in_flight_total, 1);
    assert_eq!(mid.vk_create_peak_in_flight_mesh, 1);
    assert_eq!(mid.vk_create_peak_in_flight_total, 1);
    assert_eq!(mid.vk_create_overlapping_calls_mesh, 0);
    assert_eq!(mid.vk_create_overlapping_calls_total, 0);
    m.finish(false);

    // Compute success.
    let c = metrics.begin_vk_create(PipelineKind::Compute);
    let mid = metrics.snapshot();
    assert_eq!(mid.vk_create_in_flight_compute, 1);
    assert_eq!(mid.vk_create_in_flight_total, 1);
    assert_eq!(mid.vk_create_peak_in_flight_compute, 1);
    assert_eq!(mid.vk_create_peak_in_flight_total, 1);
    assert_eq!(mid.vk_create_overlapping_calls_compute, 0);
    assert_eq!(mid.vk_create_overlapping_calls_total, 0);
    c.finish(true);

    let s = metrics.snapshot();
    assert_eq!(s.vk_create_in_flight_graphics, 0);
    assert_eq!(s.vk_create_in_flight_mesh, 0);
    assert_eq!(s.vk_create_in_flight_compute, 0);
    assert_eq!(s.vk_create_in_flight_total, 0);
    // Peaks are monotonic and never reset.
    assert_eq!(s.vk_create_peak_in_flight_graphics, 1);
    assert_eq!(s.vk_create_peak_in_flight_mesh, 1);
    assert_eq!(s.vk_create_peak_in_flight_compute, 1);
    assert_eq!(s.vk_create_peak_in_flight_total, 1);
    // Sequential calls never increment overlapping counters.
    assert_eq!(s.vk_create_overlapping_calls_graphics, 0);
    assert_eq!(s.vk_create_overlapping_calls_mesh, 0);
    assert_eq!(s.vk_create_overlapping_calls_compute, 0);
    assert_eq!(s.vk_create_overlapping_calls_total, 0);
    // Existing physical ok/err counters are recorded once per finished guard.
    assert_eq!((s.physical_graphics_ok, s.physical_graphics_err), (1, 0));
    assert_eq!((s.physical_mesh_ok, s.physical_mesh_err), (0, 1));
    assert_eq!((s.physical_compute_ok, s.physical_compute_err), (1, 0));
    assert_eq!(s.vk_create_duration_hist_graphics.iter().sum::<u64>(), 1);
    assert_eq!(s.vk_create_duration_hist_mesh.iter().sum::<u64>(), 1);
    assert_eq!(s.vk_create_duration_hist_compute.iter().sum::<u64>(), 1);
}

#[test]
fn vk_create_guard_panic_unwind_decrements_in_flight() {
    for kind in [
        PipelineKind::Graphics,
        PipelineKind::Mesh,
        PipelineKind::Compute,
    ] {
        let metrics = PipelineMetrics::new();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = metrics.begin_vk_create(kind);
            let mid = metrics.snapshot();
            assert_eq!(mid.vk_create_in_flight_total, 1);
            panic!("simulated driver panic");
        }));
        assert!(caught.is_err());

        let s = metrics.snapshot();
        assert_eq!(s.vk_create_in_flight_graphics, 0);
        assert_eq!(s.vk_create_in_flight_mesh, 0);
        assert_eq!(s.vk_create_in_flight_compute, 0);
        assert_eq!(s.vk_create_in_flight_total, 0);
        assert_eq!(s.vk_create_peak_in_flight_total, 1);
        assert_eq!(s.vk_create_overlapping_calls_total, 0);
        // Unwind records no synthetic ok/err outcome, but still records the duration bucket.
        assert_eq!(s.physical_graphics_ok + s.physical_graphics_err, 0);
        assert_eq!(s.physical_mesh_ok + s.physical_mesh_err, 0);
        assert_eq!(s.physical_compute_ok + s.physical_compute_err, 0);
        let hist_total: u64 = s.vk_create_duration_hist_graphics.iter().sum::<u64>()
            + s.vk_create_duration_hist_mesh.iter().sum::<u64>()
            + s.vk_create_duration_hist_compute.iter().sum::<u64>();
        assert_eq!(hist_total, 1);
    }
}

#[test]
fn vk_create_guard_concurrent_same_kind_overlap_barrier() {
    let metrics = Arc::new(PipelineMetrics::new());
    let entered = Arc::new(std::sync::Barrier::new(3));
    let release = Arc::new(std::sync::Barrier::new(3));

    let mut handles = Vec::new();
    for _ in 0..2 {
        let metrics = Arc::clone(&metrics);
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        handles.push(std::thread::spawn(move || {
            let guard = metrics.begin_vk_create(PipelineKind::Compute);
            entered.wait();
            release.wait();
            guard.finish(true);
        }));
    }

    entered.wait();
    let during = metrics.snapshot();
    assert_eq!(during.vk_create_in_flight_compute, 2);
    assert_eq!(during.vk_create_in_flight_total, 2);
    assert!(during.vk_create_peak_in_flight_compute >= 2);
    assert!(during.vk_create_peak_in_flight_total >= 2);
    assert!(during.vk_create_overlapping_calls_compute >= 1);
    assert!(during.vk_create_overlapping_calls_total >= 1);
    release.wait();

    for h in handles {
        h.join().unwrap();
    }

    let after = metrics.snapshot();
    assert_eq!(after.vk_create_in_flight_compute, 0);
    assert_eq!(after.vk_create_in_flight_total, 0);
    assert_eq!(after.vk_create_peak_in_flight_compute, 2);
    assert_eq!(after.vk_create_peak_in_flight_total, 2);
    assert_eq!(after.vk_create_overlapping_calls_compute, 1);
    assert_eq!(after.vk_create_overlapping_calls_total, 1);
    assert_eq!(after.physical_compute_ok, 2);
    assert_eq!(after.physical_compute_err, 0);
    assert_eq!(after.vk_create_duration_hist_compute.iter().sum::<u64>(), 2);
}

#[test]
fn vk_create_guard_concurrent_cross_kind_overlap_barrier() {
    let metrics = Arc::new(PipelineMetrics::new());
    let entered = Arc::new(std::sync::Barrier::new(3));
    let release = Arc::new(std::sync::Barrier::new(3));

    let mut handles = Vec::new();
    for kind in [PipelineKind::Graphics, PipelineKind::Mesh] {
        let metrics = Arc::clone(&metrics);
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        handles.push(std::thread::spawn(move || {
            let guard = metrics.begin_vk_create(kind);
            entered.wait();
            release.wait();
            guard.finish(true);
        }));
    }

    entered.wait();
    let during = metrics.snapshot();
    assert_eq!(during.vk_create_in_flight_graphics, 1);
    assert_eq!(during.vk_create_in_flight_mesh, 1);
    assert_eq!(during.vk_create_in_flight_total, 2);
    assert_eq!(during.vk_create_peak_in_flight_graphics, 1);
    assert_eq!(during.vk_create_peak_in_flight_mesh, 1);
    assert_eq!(during.vk_create_peak_in_flight_total, 2);
    assert_eq!(during.vk_create_overlapping_calls_graphics, 0);
    assert_eq!(during.vk_create_overlapping_calls_mesh, 0);
    assert_eq!(during.vk_create_overlapping_calls_total, 1);
    release.wait();

    for h in handles {
        h.join().unwrap();
    }

    let after = metrics.snapshot();
    assert_eq!(after.vk_create_in_flight_total, 0);
    assert_eq!(after.vk_create_peak_in_flight_graphics, 1);
    assert_eq!(after.vk_create_peak_in_flight_mesh, 1);
    assert_eq!(after.vk_create_peak_in_flight_total, 2);
    assert_eq!(after.vk_create_overlapping_calls_total, 1);
    assert_eq!(after.physical_graphics_ok, 1);
    assert_eq!(after.physical_mesh_ok, 1);
}

#[test]
fn vk_create_guard_duration_histogram_and_max_ns() {
    let cases = [
        (0u64, 0usize),
        (999_999, 0),
        (1_000_000, 1),
        (9_999_999, 1),
        (10_000_000, 2),
        (99_999_999, 2),
        (100_000_000, 3),
        (999_999_999, 3),
        (1_000_000_000, 4),
        (4_999_999_999, 4),
        (5_000_000_000, 5),
        (19_999_999_999, 5),
        (20_000_000_000, 6),
        (u64::MAX, 6),
    ];
    for (ns, expected_bucket) in cases {
        assert_eq!(
            vk_create_duration_bucket(ns),
            expected_bucket,
            "unexpected bucket for {ns} ns"
        );
    }

    let metrics = PipelineMetrics::new();
    // Graphics: one sample per bucket, plus verify max_ns does not shrink.
    let samples = [
        500_000u64,
        2_000_000,
        50_000_000,
        250_000_000,
        2_000_000_000,
        10_000_000_000,
        25_000_000_000,
        100_000,
    ];
    for ns in samples {
        metrics
            .begin_vk_create(PipelineKind::Graphics)
            .finish_with_elapsed_for_test(true, ns);
    }
    metrics
        .begin_vk_create(PipelineKind::Mesh)
        .finish_with_elapsed_for_test(true, 12_000_000);
    metrics
        .begin_vk_create(PipelineKind::Mesh)
        .finish_with_elapsed_for_test(false, 4_000_000);
    metrics
        .begin_vk_create(PipelineKind::Compute)
        .finish_with_elapsed_for_test(true, 6_000_000_000);

    let s = metrics.snapshot();
    assert_eq!(s.vk_create_duration_hist_graphics, [2, 1, 1, 1, 1, 1, 1]);
    assert_eq!(s.vk_create_max_ns_graphics, 25_000_000_000);
    assert_eq!(
        s.vk_create_graphics_pipelines_ns,
        samples.iter().sum::<u64>()
    );
    assert_eq!(s.physical_graphics_ok, samples.len() as u64);

    assert_eq!(s.vk_create_duration_hist_mesh, [0, 1, 1, 0, 0, 0, 0]);
    assert_eq!(s.vk_create_max_ns_mesh, 12_000_000);
    assert_eq!(s.vk_create_mesh_pipelines_ns, 16_000_000);
    assert_eq!((s.physical_mesh_ok, s.physical_mesh_err), (1, 1));

    assert_eq!(s.vk_create_duration_hist_compute, [0, 0, 0, 0, 0, 1, 0]);
    assert_eq!(s.vk_create_max_ns_compute, 6_000_000_000);
    assert_eq!(s.vk_create_compute_pipelines_ns, 6_000_000_000);
    assert_eq!(s.physical_compute_ok, 1);
}

#[test]
fn shader_cache_stats_track_spirv_bytes_across_hits_failures_evictions_and_drain() {
    let cache = RawShaderModuleCache::with_limits(2, 64);
    let dev = FakeDevice::default();
    assert_eq!(cache.stats(), (0, 0));

    let m_small = minimal_module(5379, 0);
    let m_medium = minimal_module(5284, 3);
    let m_large = minimal_module(5379, 7);
    let m_oversized = minimal_module(5284, 80);
    let b_small = (m_small.len() as u64) * 4;
    let b_medium = (m_medium.len() as u64) * 4;
    let b_large = (m_large.len() as u64) * 4;

    // Failed creation leaves cache count and SPIR-V byte totals at zero.
    let err: Result<_, &str> =
        cache.acquire_with(&m_small, |_| Err("driver error"), |h| dev.destroy(h));
    assert!(err.is_err());
    assert_eq!(cache.stats(), (0, 0));

    // Oversized module bypasses cache and does not affect cached totals.
    let (acq_over, hit, _) = cache
        .acquire_with(
            &m_oversized,
            |_| Ok::<_, ()>(dev.create()),
            |h| dev.destroy(h),
        )
        .unwrap();
    assert!(!hit);
    assert_eq!(cache.stats(), (0, 0));
    release(&cache, &dev, acq_over);

    // Insert two distinct modules -> exact count and SPIR-V byte sum.
    let (acq1, hit, _) = cache
        .acquire_with(&m_small, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
        .unwrap();
    assert!(!hit);
    assert_eq!(cache.stats(), (1, b_small));
    release(&cache, &dev, acq1);

    let (acq2, hit, _) = cache
        .acquire_with(&m_medium, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
        .unwrap();
    assert!(!hit);
    assert_eq!(cache.stats(), (2, b_small + b_medium));

    // Cache hit does not double-count.
    let (acq2_hit, hit, _) = cache
        .acquire_with(
            &m_medium,
            |_| -> Result<u64, ()> { panic!("expected cache hit") },
            |h| dev.destroy(h),
        )
        .unwrap();
    assert!(hit);
    assert_eq!(cache.stats(), (2, b_small + b_medium));
    release(&cache, &dev, acq2_hit);
    release(&cache, &dev, acq2);

    // Inserting a third module evicts `m_small` (LRU) and replaces its byte total.
    let (acq3, hit, evicted) = cache
        .acquire_with(&m_large, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
        .unwrap();
    assert!(!hit);
    assert_eq!(evicted, 1);
    assert_eq!(cache.stats(), (2, b_medium + b_large));
    release(&cache, &dev, acq3);

    // Draining returns both counts to zero.
    cache.drain_with(|h| dev.destroy(h));
    assert_eq!(cache.stats(), (0, 0));
    assert_eq!(dev.live_count(), 0);
}
