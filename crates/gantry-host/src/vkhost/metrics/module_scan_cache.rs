use std::sync::{Arc, Mutex};

use gantry_host_api::GpuResult;

use super::super::shaders::Module;
use super::lru::{hash_spirv_words, LruSlab, ModuleHashKey};
use super::pipeline::{MetricStage, PipelineMetrics};

/// Default cap on cached SPIR-V module entries.
pub(crate) const DEFAULT_MODULE_CACHE_MAX_ENTRIES: usize = 16_384;
/// Default cap on a single cacheable SPIR-V module (`256 KiB`), avoiding
/// hashing and evicting hot graphics modules for giant single-use compute kernels.
pub(crate) const DEFAULT_MODULE_CACHE_MAX_MODULE_WORDS: usize = 65_536;

#[derive(Default)]
pub(super) struct CacheInner {
    pub(super) lru: LruSlab<Arc<Module>>,
}

impl CacheInner {
    fn len(&self) -> usize {
        self.lru.len()
    }

    fn get(&mut self, key: &ModuleHashKey) -> Option<Arc<Module>> {
        self.lru.get_touch(key).map(|module| Arc::clone(module))
    }

    fn insert(
        &mut self,
        key: ModuleHashKey,
        module: Arc<Module>,
        max_entries: usize,
    ) -> Arc<Module> {
        if let Some(existing) = self.get(&key) {
            return existing;
        }
        if max_entries == 0 {
            return module;
        }
        while self.lru.len() >= max_entries {
            if self.lru.pop_lru().is_none() {
                return module;
            }
        }
        self.lru.push_front(key, Arc::clone(&module));
        module
    }
}

/// Bounded immutable cache of parsed [`Module`] metadata keyed by the
/// BLAKE3-256 digest of the SPIR-V words, with exact `O(1)` LRU eviction.
///
/// The cache retains no copy of the words, so a hit costs one hash outside the
/// lock plus a map lookup and list splice inside it. Modules larger than
/// `max_module_words` bypass the cache so giant single-use shaders never incur
/// hashing overhead or evict hot graphics shaders. Failed scans are never
/// inserted into the cache.
pub(crate) struct ModuleScanCache {
    max_entries: usize,
    max_module_words: usize,
    pub(super) inner: Mutex<CacheInner>,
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
            DEFAULT_MODULE_CACHE_MAX_MODULE_WORDS,
        )
    }

    pub(crate) fn with_limits(max_entries: usize, max_module_words: usize) -> Self {
        Self {
            max_entries,
            max_module_words,
            inner: Mutex::new(CacheInner::default()),
        }
    }

    /// Scan `words`, reusing cached [`Module`] metadata on a content-digest
    /// match. Returns `(module, cache_hit)`.
    pub(crate) fn scan(&self, words: &[u32]) -> GpuResult<(Arc<Module>, bool)> {
        if self.max_entries == 0 || words.len() > self.max_module_words {
            return Module::scan(words).map(|m| (Arc::new(m), false));
        }
        // Hash outside the lock so concurrent lookups hash in parallel.
        let key = hash_spirv_words(words);
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(hit) = inner.get(&key) {
                return Ok((hit, true));
            }
        }
        // Lock scope: scan outside the lock so concurrent cache misses do not
        // serialize, and no cache lock is held across `Module::scan` or any
        // subsequent `vkCreate*Pipelines` call.
        let scanned = Arc::new(Module::scan(words)?);
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let stored = inner.insert(key, scanned, self.max_entries);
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
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).len()
    }
}
