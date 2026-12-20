//! Lightweight pipeline-creation metrics and bounded immutable `Module::scan`
//! caching for [`VkHost`](super::VkHost).
//!
//! - [`PipelineMetrics`] records counts and cumulative CPU durations with
//!   relaxed atomics so reads are lock-free and collection stays cheap even
//!   when never read.
//! - [`ModuleScanCache`] caches parsed [`Module`] metadata keyed by content
//!   hash and exact word equality (100% collision-safe, zero new
//!   dependencies), bounded by entry count, total retained words, and per-entry
//!   word size so giant single-use shaders neither thrash nor bloat memory.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gantry_host_api::pipeline::RenderTargetState;
use gantry_host_api::resource::Format;
use gantry_host_api::GpuResult;

use super::shaders::Module;

/// Default cap on cached SPIR-V module entries.
pub(crate) const DEFAULT_MODULE_CACHE_MAX_ENTRIES: usize = 2_048;
/// Default cap on total retained SPIR-V words across cached entries (`16 MiB`).
pub(crate) const DEFAULT_MODULE_CACHE_MAX_TOTAL_WORDS: usize = 4 * 1024 * 1024;
/// Default cap on a single cacheable SPIR-V module (`256 KiB`), avoiding
/// hashing and evicting hot graphics modules for giant single-use compute kernels.
pub(crate) const DEFAULT_MODULE_CACHE_MAX_MODULE_WORDS: usize = 65_536;

/// Stage label for `Module::scan` and `vkCreateShaderModule` counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetricStage {
    Vertex,
    Mesh,
    Fragment,
    FragmentA8Wrapper,
    Compute,
    Internal,
}

/// Snapshot of lock-free pipeline-creation counters and cumulative CPU durations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineMetricsSnapshot {
    pub logical_graphics_ok: u64,
    pub logical_graphics_err: u64,
    pub logical_compute_ok: u64,
    pub logical_compute_err: u64,
    pub logical_mesh_ok: u64,
    pub logical_mesh_err: u64,
    pub a8_eligible_graphics: u64,
    pub a8_variant_hist: [u64; 9],
    pub physical_graphics_ok: u64,
    pub physical_graphics_err: u64,
    pub physical_compute_ok: u64,
    pub physical_compute_err: u64,
    pub shader_modules_total: u64,
    pub shader_modules_vertex: u64,
    pub shader_modules_mesh: u64,
    pub shader_modules_fragment: u64,
    pub shader_modules_fragment_a8_wrapper: u64,
    pub shader_modules_compute: u64,
    pub shader_modules_internal: u64,
    pub module_scan_calls_vertex: u64,
    pub module_scan_calls_mesh: u64,
    pub module_scan_calls_fragment: u64,
    pub module_scan_calls_fragment_a8_wrapper: u64,
    pub module_scan_calls_compute: u64,
    pub module_scan_cache_hits_vertex: u64,
    pub module_scan_cache_hits_mesh: u64,
    pub module_scan_cache_hits_fragment: u64,
    pub module_scan_cache_hits_compute: u64,
    pub module_scan_ns_vertex: u64,
    pub module_scan_ns_mesh: u64,
    pub module_scan_ns_fragment: u64,
    pub module_scan_ns_fragment_a8_wrapper: u64,
    pub module_scan_ns_compute: u64,
    pub a8_export_wrapper_calls: u64,
    pub a8_export_wrapper_ns: u64,
    pub shader_module_create_ns_total: u64,
    pub shader_module_create_ns_a8_wrapper: u64,
    pub pipeline_layout_create_ns: u64,
    pub vk_create_graphics_pipelines_ns: u64,
    pub vk_create_compute_pipelines_ns: u64,
    pub create_graphics_wall_ns: u64,
    pub create_compute_wall_ns: u64,
    pub create_mesh_wall_ns: u64,
}

impl PipelineMetricsSnapshot {
    /// Total `Module::scan` calls across all stages.
    pub fn module_scan_calls_total(&self) -> u64 {
        self.module_scan_calls_vertex
            + self.module_scan_calls_mesh
            + self.module_scan_calls_fragment
            + self.module_scan_calls_fragment_a8_wrapper
            + self.module_scan_calls_compute
    }

    /// Total `Module::scan` cache hits across cacheable stages.
    pub fn module_scan_cache_hits_total(&self) -> u64 {
        self.module_scan_cache_hits_vertex
            + self.module_scan_cache_hits_mesh
            + self.module_scan_cache_hits_fragment
            + self.module_scan_cache_hits_compute
    }

    /// Total cumulative time spent in `Module::scan` (including cache lookup on hits).
    pub fn module_scan_ns_total(&self) -> u64 {
        self.module_scan_ns_vertex
            + self.module_scan_ns_mesh
            + self.module_scan_ns_fragment
            + self.module_scan_ns_fragment_a8_wrapper
            + self.module_scan_ns_compute
    }
}

/// Lock-free atomic counters owned by a [`VkHost`](super::VkHost).
#[derive(Default)]
pub(crate) struct PipelineMetrics {
    logical_graphics_ok: AtomicU64,
    logical_graphics_err: AtomicU64,
    logical_compute_ok: AtomicU64,
    logical_compute_err: AtomicU64,
    logical_mesh_ok: AtomicU64,
    logical_mesh_err: AtomicU64,
    a8_eligible_graphics: AtomicU64,
    a8_variant_hist: [AtomicU64; 9],
    physical_graphics_ok: AtomicU64,
    physical_graphics_err: AtomicU64,
    physical_compute_ok: AtomicU64,
    physical_compute_err: AtomicU64,
    shader_modules_total: AtomicU64,
    shader_modules_vertex: AtomicU64,
    shader_modules_mesh: AtomicU64,
    shader_modules_fragment: AtomicU64,
    shader_modules_fragment_a8_wrapper: AtomicU64,
    shader_modules_compute: AtomicU64,
    shader_modules_internal: AtomicU64,
    module_scan_calls_vertex: AtomicU64,
    module_scan_calls_mesh: AtomicU64,
    module_scan_calls_fragment: AtomicU64,
    module_scan_calls_fragment_a8_wrapper: AtomicU64,
    module_scan_calls_compute: AtomicU64,
    module_scan_cache_hits_vertex: AtomicU64,
    module_scan_cache_hits_mesh: AtomicU64,
    module_scan_cache_hits_fragment: AtomicU64,
    module_scan_cache_hits_compute: AtomicU64,
    module_scan_ns_vertex: AtomicU64,
    module_scan_ns_mesh: AtomicU64,
    module_scan_ns_fragment: AtomicU64,
    module_scan_ns_fragment_a8_wrapper: AtomicU64,
    module_scan_ns_compute: AtomicU64,
    a8_export_wrapper_calls: AtomicU64,
    a8_export_wrapper_ns: AtomicU64,
    shader_module_create_ns_total: AtomicU64,
    shader_module_create_ns_a8_wrapper: AtomicU64,
    pipeline_layout_create_ns: AtomicU64,
    vk_create_graphics_pipelines_ns: AtomicU64,
    vk_create_compute_pipelines_ns: AtomicU64,
    create_graphics_wall_ns: AtomicU64,
    create_compute_wall_ns: AtomicU64,
    create_mesh_wall_ns: AtomicU64,
}

impl PipelineMetrics {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn snapshot(&self) -> PipelineMetricsSnapshot {
        let mut a8_variant_hist = [0u64; 9];
        for (i, slot) in self.a8_variant_hist.iter().enumerate() {
            a8_variant_hist[i] = slot.load(Ordering::Relaxed);
        }
        PipelineMetricsSnapshot {
            logical_graphics_ok: self.logical_graphics_ok.load(Ordering::Relaxed),
            logical_graphics_err: self.logical_graphics_err.load(Ordering::Relaxed),
            logical_compute_ok: self.logical_compute_ok.load(Ordering::Relaxed),
            logical_compute_err: self.logical_compute_err.load(Ordering::Relaxed),
            logical_mesh_ok: self.logical_mesh_ok.load(Ordering::Relaxed),
            logical_mesh_err: self.logical_mesh_err.load(Ordering::Relaxed),
            a8_eligible_graphics: self.a8_eligible_graphics.load(Ordering::Relaxed),
            a8_variant_hist,
            physical_graphics_ok: self.physical_graphics_ok.load(Ordering::Relaxed),
            physical_graphics_err: self.physical_graphics_err.load(Ordering::Relaxed),
            physical_compute_ok: self.physical_compute_ok.load(Ordering::Relaxed),
            physical_compute_err: self.physical_compute_err.load(Ordering::Relaxed),
            shader_modules_total: self.shader_modules_total.load(Ordering::Relaxed),
            shader_modules_vertex: self.shader_modules_vertex.load(Ordering::Relaxed),
            shader_modules_mesh: self.shader_modules_mesh.load(Ordering::Relaxed),
            shader_modules_fragment: self.shader_modules_fragment.load(Ordering::Relaxed),
            shader_modules_fragment_a8_wrapper: self
                .shader_modules_fragment_a8_wrapper
                .load(Ordering::Relaxed),
            shader_modules_compute: self.shader_modules_compute.load(Ordering::Relaxed),
            shader_modules_internal: self.shader_modules_internal.load(Ordering::Relaxed),
            module_scan_calls_vertex: self.module_scan_calls_vertex.load(Ordering::Relaxed),
            module_scan_calls_mesh: self.module_scan_calls_mesh.load(Ordering::Relaxed),
            module_scan_calls_fragment: self.module_scan_calls_fragment.load(Ordering::Relaxed),
            module_scan_calls_fragment_a8_wrapper: self
                .module_scan_calls_fragment_a8_wrapper
                .load(Ordering::Relaxed),
            module_scan_calls_compute: self.module_scan_calls_compute.load(Ordering::Relaxed),
            module_scan_cache_hits_vertex: self
                .module_scan_cache_hits_vertex
                .load(Ordering::Relaxed),
            module_scan_cache_hits_mesh: self.module_scan_cache_hits_mesh.load(Ordering::Relaxed),
            module_scan_cache_hits_fragment: self
                .module_scan_cache_hits_fragment
                .load(Ordering::Relaxed),
            module_scan_cache_hits_compute: self
                .module_scan_cache_hits_compute
                .load(Ordering::Relaxed),
            module_scan_ns_vertex: self.module_scan_ns_vertex.load(Ordering::Relaxed),
            module_scan_ns_mesh: self.module_scan_ns_mesh.load(Ordering::Relaxed),
            module_scan_ns_fragment: self.module_scan_ns_fragment.load(Ordering::Relaxed),
            module_scan_ns_fragment_a8_wrapper: self
                .module_scan_ns_fragment_a8_wrapper
                .load(Ordering::Relaxed),
            module_scan_ns_compute: self.module_scan_ns_compute.load(Ordering::Relaxed),
            a8_export_wrapper_calls: self.a8_export_wrapper_calls.load(Ordering::Relaxed),
            a8_export_wrapper_ns: self.a8_export_wrapper_ns.load(Ordering::Relaxed),
            shader_module_create_ns_total: self
                .shader_module_create_ns_total
                .load(Ordering::Relaxed),
            shader_module_create_ns_a8_wrapper: self
                .shader_module_create_ns_a8_wrapper
                .load(Ordering::Relaxed),
            pipeline_layout_create_ns: self.pipeline_layout_create_ns.load(Ordering::Relaxed),
            vk_create_graphics_pipelines_ns: self
                .vk_create_graphics_pipelines_ns
                .load(Ordering::Relaxed),
            vk_create_compute_pipelines_ns: self
                .vk_create_compute_pipelines_ns
                .load(Ordering::Relaxed),
            create_graphics_wall_ns: self.create_graphics_wall_ns.load(Ordering::Relaxed),
            create_compute_wall_ns: self.create_compute_wall_ns.load(Ordering::Relaxed),
            create_mesh_wall_ns: self.create_mesh_wall_ns.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn start_timer(&self) -> Instant {
        Instant::now()
    }

    pub(crate) fn record_logical_graphics(&self, ok: bool, wall_ns: u64) {
        self.create_graphics_wall_ns
            .fetch_add(wall_ns, Ordering::Relaxed);
        if ok {
            self.logical_graphics_ok.fetch_add(1, Ordering::Relaxed);
        } else {
            self.logical_graphics_err.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_logical_compute(&self, ok: bool, wall_ns: u64) {
        self.create_compute_wall_ns
            .fetch_add(wall_ns, Ordering::Relaxed);
        if ok {
            self.logical_compute_ok.fetch_add(1, Ordering::Relaxed);
        } else {
            self.logical_compute_err.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_logical_mesh(&self, ok: bool, wall_ns: u64) {
        self.create_mesh_wall_ns
            .fetch_add(wall_ns, Ordering::Relaxed);
        if ok {
            self.logical_mesh_ok.fetch_add(1, Ordering::Relaxed);
        } else {
            self.logical_mesh_err.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_render_targets(
        &self,
        slots: &[Option<RenderTargetState>],
        variant_count: usize,
    ) {
        if slots
            .iter()
            .flatten()
            .any(|target| target.format == Format::A8Unorm)
        {
            self.a8_eligible_graphics.fetch_add(1, Ordering::Relaxed);
        }
        self.a8_variant_hist[variant_count.min(8)].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_module_scan(&self, stage: MetricStage, cache_hit: bool, elapsed_ns: u64) {
        match stage {
            MetricStage::Vertex => {
                self.module_scan_calls_vertex
                    .fetch_add(1, Ordering::Relaxed);
                if cache_hit {
                    self.module_scan_cache_hits_vertex
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.module_scan_ns_vertex
                    .fetch_add(elapsed_ns, Ordering::Relaxed);
            }
            MetricStage::Mesh => {
                self.module_scan_calls_mesh.fetch_add(1, Ordering::Relaxed);
                if cache_hit {
                    self.module_scan_cache_hits_mesh
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.module_scan_ns_mesh
                    .fetch_add(elapsed_ns, Ordering::Relaxed);
            }
            MetricStage::Fragment => {
                self.module_scan_calls_fragment
                    .fetch_add(1, Ordering::Relaxed);
                if cache_hit {
                    self.module_scan_cache_hits_fragment
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.module_scan_ns_fragment
                    .fetch_add(elapsed_ns, Ordering::Relaxed);
            }
            MetricStage::FragmentA8Wrapper => {
                self.module_scan_calls_fragment_a8_wrapper
                    .fetch_add(1, Ordering::Relaxed);
                self.module_scan_ns_fragment_a8_wrapper
                    .fetch_add(elapsed_ns, Ordering::Relaxed);
            }
            MetricStage::Compute => {
                self.module_scan_calls_compute
                    .fetch_add(1, Ordering::Relaxed);
                if cache_hit {
                    self.module_scan_cache_hits_compute
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.module_scan_ns_compute
                    .fetch_add(elapsed_ns, Ordering::Relaxed);
            }
            MetricStage::Internal => {}
        }
    }

    pub(crate) fn record_a8_export_wrapper(&self, elapsed_ns: u64) {
        self.a8_export_wrapper_calls.fetch_add(1, Ordering::Relaxed);
        self.a8_export_wrapper_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    pub(crate) fn record_shader_module_create(&self, stage: MetricStage, elapsed_ns: u64) {
        self.shader_modules_total.fetch_add(1, Ordering::Relaxed);
        self.shader_module_create_ns_total
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        match stage {
            MetricStage::Vertex => {
                self.shader_modules_vertex.fetch_add(1, Ordering::Relaxed);
            }
            MetricStage::Mesh => {
                self.shader_modules_mesh.fetch_add(1, Ordering::Relaxed);
            }
            MetricStage::Fragment => {
                self.shader_modules_fragment.fetch_add(1, Ordering::Relaxed);
            }
            MetricStage::FragmentA8Wrapper => {
                self.shader_modules_fragment_a8_wrapper
                    .fetch_add(1, Ordering::Relaxed);
                self.shader_module_create_ns_a8_wrapper
                    .fetch_add(elapsed_ns, Ordering::Relaxed);
            }
            MetricStage::Compute => {
                self.shader_modules_compute.fetch_add(1, Ordering::Relaxed);
            }
            MetricStage::Internal => {
                self.shader_modules_internal.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn record_pipeline_layout_create(&self, elapsed_ns: u64) {
        self.pipeline_layout_create_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    pub(crate) fn record_vk_graphics_pipeline(&self, ok: bool, elapsed_ns: u64) {
        self.vk_create_graphics_pipelines_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        if ok {
            self.physical_graphics_ok.fetch_add(1, Ordering::Relaxed);
        } else {
            self.physical_graphics_err.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_vk_compute_pipeline(&self, ok: bool, elapsed_ns: u64) {
        self.vk_create_compute_pipelines_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        if ok {
            self.physical_compute_ok.fetch_add(1, Ordering::Relaxed);
        } else {
            self.physical_compute_err.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Fast two-lane 128-bit content hash key for SPIR-V word slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ModuleHashKey {
    len_words: usize,
    h0: u64,
    h1: u64,
}

fn hash_spirv_words(words: &[u32]) -> ModuleHashKey {
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325 ^ (words.len() as u64);
    let mut h1: u64 = 0x9e37_79b9_7f4a_7c15 ^ (words.len() as u64).rotate_left(32);
    let mut chunks = words.chunks_exact(4);
    for chunk in &mut chunks {
        let a = u64::from(chunk[0]) | (u64::from(chunk[1]) << 32);
        let b = u64::from(chunk[2]) | (u64::from(chunk[3]) << 32);
        h0 = (h0 ^ a).wrapping_mul(0x517c_c1b7_2722_0a95).rotate_left(5);
        h1 = (h1 ^ b).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(7);
    }
    for (i, &w) in chunks.remainder().iter().enumerate() {
        let x = u64::from(w) << ((i & 1) * 32);
        if i < 2 {
            h0 = (h0 ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
        } else {
            h1 = (h1 ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    let mut k0 = h0 ^ h1.rotate_left(23);
    let mut k1 = h1 ^ h0.rotate_left(29);
    k0 ^= k0 >> 30;
    k0 = k0.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    k0 ^= k0 >> 27;
    k1 ^= k1 >> 31;
    k1 = k1.wrapping_mul(0x94d0_49bb_1331_11eb);
    k1 ^= k1 >> 29;
    ModuleHashKey {
        len_words: words.len(),
        h0: k0,
        h1: k1,
    }
}

struct CachedModule {
    words: Box<[u32]>,
    module: Arc<Module>,
    last_used: u64,
}

#[derive(Default)]
struct CacheInner {
    buckets: HashMap<ModuleHashKey, Vec<CachedModule>>,
    entry_count: usize,
    total_words: usize,
    clock: u64,
}

impl CacheInner {
    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn get(&mut self, key: ModuleHashKey, words: &[u32]) -> Option<Arc<Module>> {
        let tick = self.next_tick();
        let bucket = self.buckets.get_mut(&key)?;
        let entry = bucket
            .iter_mut()
            .find(|entry| entry.words.as_ref() == words)?;
        entry.last_used = tick;
        Some(Arc::clone(&entry.module))
    }

    fn evict_lru(&mut self) -> bool {
        let mut oldest: Option<(ModuleHashKey, usize, u64)> = None;
        for (&key, bucket) in &self.buckets {
            for (idx, entry) in bucket.iter().enumerate() {
                if oldest.is_none_or(|(_, _, best)| entry.last_used < best) {
                    oldest = Some((key, idx, entry.last_used));
                }
            }
        }
        let Some((key, idx, _)) = oldest else {
            return false;
        };
        let removed = if let Some(bucket) = self.buckets.get_mut(&key) {
            let item = bucket.swap_remove(idx);
            if bucket.is_empty() {
                self.buckets.remove(&key);
            }
            item
        } else {
            return false;
        };
        self.entry_count = self.entry_count.saturating_sub(1);
        self.total_words = self.total_words.saturating_sub(removed.words.len());
        true
    }

    fn insert(
        &mut self,
        key: ModuleHashKey,
        words: &[u32],
        module: Arc<Module>,
        max_entries: usize,
        max_total_words: usize,
    ) -> Arc<Module> {
        if let Some(existing) = self.get(key, words) {
            return existing;
        }
        if max_entries == 0 || words.len() > max_total_words {
            return module;
        }
        while self.entry_count >= max_entries
            || self.total_words.saturating_add(words.len()) > max_total_words
        {
            if !self.evict_lru() {
                return module;
            }
        }
        let tick = self.next_tick();
        self.entry_count += 1;
        self.total_words += words.len();
        self.buckets.entry(key).or_default().push(CachedModule {
            words: words.into(),
            module: Arc::clone(&module),
            last_used: tick,
        });
        module
    }
}

/// Bounded immutable cache of parsed [`Module`] metadata keyed by content hash
/// with exact word verification on hit (collision-safe).
///
/// Modules larger than `max_module_words` bypass the cache so giant single-use
/// shaders never incur hashing overhead or evict hot graphics shaders. Failed
/// scans are never inserted into the cache.
pub(crate) struct ModuleScanCache {
    max_entries: usize,
    max_total_words: usize,
    max_module_words: usize,
    inner: Mutex<CacheInner>,
}

impl Default for ModuleScanCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ModuleScanCache {
    pub(crate) fn new() -> Self {
        Self::with_limits(
            DEFAULT_MODULE_CACHE_MAX_ENTRIES,
            DEFAULT_MODULE_CACHE_MAX_TOTAL_WORDS,
            DEFAULT_MODULE_CACHE_MAX_MODULE_WORDS,
        )
    }

    pub(crate) fn with_limits(
        max_entries: usize,
        max_total_words: usize,
        max_module_words: usize,
    ) -> Self {
        Self {
            max_entries,
            max_total_words,
            max_module_words,
            inner: Mutex::new(CacheInner::default()),
        }
    }

    /// Scan `words`, reusing cached [`Module`] metadata on an exact content
    /// match. Returns `(module, cache_hit)`.
    pub(crate) fn scan(&self, words: &[u32]) -> GpuResult<(Arc<Module>, bool)> {
        if self.max_entries == 0
            || self.max_total_words == 0
            || words.len() > self.max_module_words
            || words.len() > self.max_total_words
        {
            return Module::scan(words).map(|m| (Arc::new(m), false));
        }
        let key = hash_spirv_words(words);
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(hit) = inner.get(key, words) {
                return Ok((hit, true));
            }
        }
        // Scan outside the lock so concurrent cache misses do not serialize.
        let scanned = Arc::new(Module::scan(words)?);
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let stored = inner.insert(key, words, scanned, self.max_entries, self.max_total_words);
        Ok((stored, false))
    }

    /// Scan `words` and record timing and hit/miss counters in `metrics`.
    pub(crate) fn scan_with_metrics(
        &self,
        stage: MetricStage,
        words: &[u32],
        metrics: &PipelineMetrics,
    ) -> GpuResult<Arc<Module>> {
        let t0 = metrics.start_timer();
        let (module, hit) = self.scan(words)?;
        let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        metrics.record_module_scan(stage, hit, elapsed_ns);
        Ok(module)
    }

    #[cfg(test)]
    pub(crate) fn entry_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry_count
    }

    #[cfg(test)]
    pub(crate) fn total_words(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .total_words
    }

    #[cfg(test)]
    fn insert_under_forced_key(&self, forced_key: ModuleHashKey, words: &[u32]) -> Arc<Module> {
        let scanned = Arc::new(Module::scan(words).expect("valid test module"));
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.insert(
            forced_key,
            words,
            scanned,
            self.max_entries,
            self.max_total_words,
        )
    }

    #[cfg(test)]
    fn get_under_forced_key(
        &self,
        forced_key: ModuleHashKey,
        words: &[u32],
    ) -> Option<Arc<Module>> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(forced_key, words)
    }
}

#[cfg(test)]
mod tests {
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
        assert_eq!(cache.total_words(), module_words.len());

        let snap = metrics.snapshot();
        assert_eq!(snap.module_scan_calls_fragment, 2);
        assert_eq!(snap.module_scan_cache_hits_fragment, 1);
        assert_eq!(snap.module_scan_calls_total(), 2);
        assert_eq!(snap.module_scan_cache_hits_total(), 1);
    }

    #[test]
    fn cache_collision_safety_checks_exact_words() {
        let cache = ModuleScanCache::new();
        let m_demote = minimal_module(5379, 0); // uses_demote = true
        let m_bary = minimal_module(5284, 0); // uses_fragment_barycentric = true
        let forced = ModuleHashKey {
            len_words: m_demote.len(),
            h0: 0xDEAD_BEEF,
            h1: 0xCAFE_BABE,
        };

        let a = cache.insert_under_forced_key(forced, &m_demote);
        let b = cache.insert_under_forced_key(forced, &m_bary);

        assert!(!Arc::ptr_eq(&a, &b));
        assert!(a.uses_demote && !a.uses_fragment_barycentric);
        assert!(b.uses_fragment_barycentric && !b.uses_demote);
        assert_eq!(cache.entry_count(), 2);

        let hit_a = cache.get_under_forced_key(forced, &m_demote).unwrap();
        let hit_b = cache.get_under_forced_key(forced, &m_bary).unwrap();
        assert!(Arc::ptr_eq(&hit_a, &a));
        assert!(Arc::ptr_eq(&hit_b, &b));
    }

    #[test]
    fn cache_evicts_lru_on_entry_cap() {
        let cache = ModuleScanCache::with_limits(2, 1024, 256);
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
    fn cache_evicts_to_respect_total_word_budget() {
        let m1 = minimal_module(5379, 5); // 12 words
        let m2 = minimal_module(5284, 5); // 12 words
        let m3 = minimal_module(45, 11); // 18 words
        let cache = ModuleScanCache::with_limits(16, 24, 64);

        assert!(!cache.scan(&m1).unwrap().1);
        assert!(!cache.scan(&m2).unwrap().1);
        assert_eq!(cache.total_words(), 24);
        assert_eq!(cache.entry_count(), 2);

        // m3 (18 words) needs both m1 and m2 evicted (12 + 18 = 30 > 24).
        assert!(!cache.scan(&m3).unwrap().1);
        assert_eq!(cache.entry_count(), 1);
        assert_eq!(cache.total_words(), 18);
        assert!(cache.scan(&m3).unwrap().1);
    }

    #[test]
    fn oversized_and_malformed_modules_never_enter_cache() {
        let cache = ModuleScanCache::with_limits(16, 1024, 8);
        let oversized = minimal_module(5379, 5); // 12 words > max_module_words (8)
        let (_, hit1) = cache.scan(&oversized).unwrap();
        let (_, hit2) = cache.scan(&oversized).unwrap();
        assert!(!hit1);
        assert!(!hit2);
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(cache.total_words(), 0);

        let bad_short = [0x0723_0203u32, 0x0001_0300];
        let bad_magic = [0x1234_5678u32, 0x0001_0300, 0, 1, 0];
        for bad in [&bad_short[..], &bad_magic[..]] {
            assert!(cache.scan(bad).is_err());
            assert!(cache.scan(bad).is_err());
        }
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(cache.total_words(), 0);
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
        metrics.record_vk_graphics_pipeline(true, 300);
        metrics.record_vk_graphics_pipeline(false, 100);
        metrics.record_vk_compute_pipeline(true, 600);
        metrics.record_shader_module_create(MetricStage::Vertex, 50);
        metrics.record_shader_module_create(MetricStage::Fragment, 60);
        metrics.record_shader_module_create(MetricStage::FragmentA8Wrapper, 70);
        metrics.record_shader_module_create(MetricStage::Compute, 80);
        metrics.record_shader_module_create(MetricStage::Internal, 90);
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
}
