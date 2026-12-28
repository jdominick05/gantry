use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use ash::vk;
use gantry_host_api::GpuResult;

use super::super::vk_error;
use super::lru::{hash_spirv_words, LruSlab, ModuleHashKey};
use super::pipeline::{MetricStage, PipelineMetrics};

/// Default cap on cached `VkShaderModule` entries.
///
/// Sized above the ~6,000-module working sets seen across pipeline
/// permutations so they do not suffer eviction churn, yet kept below
/// [`DEFAULT_MODULE_CACHE_MAX_ENTRIES`](super::DEFAULT_MODULE_CACHE_MAX_ENTRIES): the driver may retain its own copy of
/// every live `VkShaderModule`, so raising this is unmeasured driver memory
/// until the shader-module eviction counters justify it.
pub(crate) const DEFAULT_SHADER_MODULE_CACHE_MAX_ENTRIES: usize = 8_192;
/// Default cap on a single cacheable `VkShaderModule` (`1 MiB`), allowing
/// large shaders up to 256K words (beyond the scan cache's 64K cap) to
/// deduplicate while still bypassing oversized single-use kernels.
pub(crate) const DEFAULT_SHADER_MODULE_CACHE_MAX_MODULE_WORDS: usize = 262_144;

struct CachedShaderModule<M> {
    id: u64,
    handle: M,
    in_use: usize,
    spirv_bytes: u64,
}

struct ShaderModuleCacheInner<M> {
    lru: LruSlab<CachedShaderModule<M>>,
    /// Number of entries with an outstanding lease (`in_use > 0`), so the
    /// "everything is pinned" check is `O(1)` instead of a scan.
    leased: usize,
    /// Sum of `spirv_bytes` across all entries currently stored in `lru`.
    total_spirv_bytes: u64,
    next_id: u64,
}

impl<M> Default for ShaderModuleCacheInner<M> {
    fn default() -> Self {
        Self {
            lru: LruSlab::default(),
            leased: 0,
            total_spirv_bytes: 0,
            next_id: 1,
        }
    }
}

impl<M: Copy> ShaderModuleCacheInner<M> {
    fn len(&self) -> usize {
        self.lru.len()
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    fn acquire_existing(&mut self, key: &ModuleHashKey) -> Option<(M, u64)> {
        let entry = self.lru.get_touch(key)?;
        if entry.in_use == 0 {
            self.leased += 1;
        }
        entry.in_use += 1;
        Some((entry.handle, entry.id))
    }

    fn release(&mut self, key: &ModuleHashKey, id: u64) {
        let Some(entry) = self.lru.get_mut(key) else {
            return;
        };
        if entry.id != id {
            return;
        }
        debug_assert!(entry.in_use > 0, "shader module lease count underflow");
        if entry.in_use > 0 {
            entry.in_use -= 1;
            if entry.in_use == 0 {
                self.leased -= 1;
            }
        }
    }

    /// Insert a freshly created, leased entry, evicting least recently used
    /// *unleased* entries when full. Returns `None` (evicting nothing) when
    /// every slot is pinned by a lease, so the caller keeps ownership of the
    /// handle.
    fn try_insert_leased(
        &mut self,
        key: ModuleHashKey,
        handle: M,
        spirv_bytes: u64,
        max_entries: usize,
    ) -> Option<(u64, Vec<M>)> {
        if max_entries == 0 {
            return None;
        }
        let mut evicted = Vec::new();
        if self.len() >= max_entries {
            if self.leased >= max_entries {
                return None;
            }
            while self.len() >= max_entries {
                let victim = self
                    .lru
                    .pop_lru_where(|entry| entry.in_use == 0)
                    .expect("an unleased entry exists while leased < len");
                self.total_spirv_bytes = self.total_spirv_bytes.saturating_sub(victim.spirv_bytes);
                evicted.push(victim.handle);
            }
        }
        let id = self.alloc_id();
        self.leased += 1;
        self.total_spirv_bytes = self.total_spirv_bytes.saturating_add(spirv_bytes);
        self.lru.push_front(
            key,
            CachedShaderModule {
                id,
                handle,
                in_use: 1,
                spirv_bytes,
            },
        );
        Some((id, evicted))
    }
}

pub(super) enum AcquiredModule<M> {
    Cached {
        handle: M,
        key: ModuleHashKey,
        id: u64,
    },
    Owned(M),
}

/// Generic bounded, digest-keyed, lease-guarded shader-module cache so
/// caching, eviction, race dedup, and lease protection can be tested without a
/// Vulkan device.
pub(super) struct RawShaderModuleCache<M> {
    max_entries: usize,
    max_module_words: usize,
    entry_count: AtomicUsize,
    total_spirv_bytes: AtomicU64,
    inner: Mutex<ShaderModuleCacheInner<M>>,
}

impl<M: Copy> RawShaderModuleCache<M> {
    pub(super) fn with_limits(max_entries: usize, max_module_words: usize) -> Self {
        Self {
            max_entries,
            max_module_words,
            entry_count: AtomicUsize::new(0),
            total_spirv_bytes: AtomicU64::new(0),
            inner: Mutex::new(ShaderModuleCacheInner::default()),
        }
    }

    pub(super) fn entry_count(&self) -> usize {
        self.entry_count.load(Ordering::Relaxed)
    }

    /// Snapshot `(cached_module_count, total_spirv_bytes)` atomically under the
    /// cache lock so both values are mutually consistent.
    pub(super) fn stats(&self) -> (u64, u64) {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        (inner.len() as u64, inner.total_spirv_bytes)
    }

    pub(super) fn acquire_with<E, FCreate, FDestroy>(
        &self,
        words: &[u32],
        create: FCreate,
        mut destroy: FDestroy,
    ) -> Result<(AcquiredModule<M>, bool, u64), E>
    where
        FCreate: FnOnce(&[u32]) -> Result<M, E>,
        FDestroy: FnMut(M),
    {
        if self.max_entries == 0 || words.len() > self.max_module_words {
            let handle = create(words)?;
            return Ok((AcquiredModule::Owned(handle), false, 0));
        }
        // Hash outside the lock so concurrent lookups hash in parallel.
        let key = hash_spirv_words(words);
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((handle, id)) = inner.acquire_existing(&key) {
                return Ok((AcquiredModule::Cached { handle, key, id }, true, 0));
            }
        }
        // Lock scope: create outside the lock so concurrent cache misses do not
        // serialize, and no cache lock is held across `vkCreateShaderModule` or
        // any subsequent `vkCreate*Pipelines` call.
        let spirv_bytes = (words.len() as u64).saturating_mul(4);
        let candidate = create(words)?;
        let (acquired, evicted, duplicate) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((handle, id)) = inner.acquire_existing(&key) {
                (
                    AcquiredModule::Cached { handle, key, id },
                    Vec::new(),
                    Some(candidate),
                )
            } else if let Some((id, evicted)) =
                inner.try_insert_leased(key, candidate, spirv_bytes, self.max_entries)
            {
                self.entry_count.store(inner.len(), Ordering::Relaxed);
                self.total_spirv_bytes
                    .store(inner.total_spirv_bytes, Ordering::Relaxed);
                (
                    AcquiredModule::Cached {
                        handle: candidate,
                        key,
                        id,
                    },
                    evicted,
                    None,
                )
            } else {
                (AcquiredModule::Owned(candidate), Vec::new(), None)
            }
        };
        // Destroy race-loser and evicted handles strictly outside the lock.
        if let Some(loser) = duplicate {
            destroy(loser);
        }
        let evicted_count = evicted.len() as u64;
        for handle in evicted {
            destroy(handle);
        }
        Ok((acquired, false, evicted_count))
    }

    pub(super) fn release_lease(&self, key: ModuleHashKey, id: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.release(&key, id);
    }

    pub(super) fn drain_with<FDestroy: FnMut(M)>(&self, mut destroy: FDestroy) {
        let drained: Vec<M> = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let entries = inner.lru.drain_values();
            inner.leased = 0;
            inner.total_spirv_bytes = 0;
            self.entry_count.store(0, Ordering::Relaxed);
            self.total_spirv_bytes.store(0, Ordering::Relaxed);
            entries
                .into_iter()
                .map(|entry| {
                    debug_assert_eq!(
                        entry.in_use, 0,
                        "shader module cache drained while lease is still active"
                    );
                    entry.handle
                })
                .collect()
        };
        for handle in drained {
            destroy(handle);
        }
    }

    #[cfg(test)]
    pub(super) fn in_use_count(&self, key: ModuleHashKey, id: u64) -> Option<usize> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .lru
            .get_mut(&key)
            .filter(|entry| entry.id == id)
            .map(|entry| entry.in_use)
    }

    #[cfg(test)]
    pub(super) fn leased_count(&self) -> usize {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).leased
    }
}

/// Bounded, lease-guarded cache of `VkShaderModule` handles keyed solely on
/// the BLAKE3-256 digest of the SPIR-V words (entry-point agnostic), with exact
/// `O(1)` LRU eviction and no retained copy of the words.
///
/// Entries with an outstanding [`ShaderModuleLease`] (`in_use > 0`) are never
/// evicted or destroyed. Oversized modules bypass the cache and keep the
/// immediate create-and-destroy lifecycle. Failed `vkCreateShaderModule` calls
/// are never inserted.
pub(crate) struct ShaderModuleCache {
    raw: RawShaderModuleCache<vk::ShaderModule>,
}

impl Default for ShaderModuleCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaderModuleCache {
    pub(crate) fn new() -> Self {
        Self {
            raw: RawShaderModuleCache::with_limits(
                DEFAULT_SHADER_MODULE_CACHE_MAX_ENTRIES,
                DEFAULT_SHADER_MODULE_CACHE_MAX_MODULE_WORDS,
            ),
        }
    }

    /// Number of currently cached `VkShaderModule` entries (lock-free).
    pub(crate) fn entry_count(&self) -> usize {
        self.raw.entry_count()
    }

    /// Snapshot `(cached_module_count, total_spirv_bytes)` of currently cached
    /// `VkShaderModule` entries.
    pub(crate) fn stats(&self) -> (u64, u64) {
        self.raw.stats()
    }

    /// Acquire a leased `VkShaderModule` for `words`, creating it outside the
    /// cache lock on miss. Cache hits never increment `shader_modules_total`.
    pub(crate) fn acquire<'a>(
        &'a self,
        device: &'a ash::Device,
        words: &[u32],
        metric_stage: MetricStage,
        metrics: Option<&PipelineMetrics>,
    ) -> GpuResult<ShaderModuleLease<'a>> {
        let (acquired, hit, evicted) = self.raw.acquire_with(
            words,
            |w| {
                let info = vk::ShaderModuleCreateInfo::default().code(w);
                let started = metrics.map(PipelineMetrics::start_timer);
                let module =
                    unsafe { device.create_shader_module(&info, None) }.map_err(vk_error)?;
                if let (Some(metrics), Some(started)) = (metrics, started) {
                    let elapsed_ns =
                        u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    metrics.record_shader_module_create(metric_stage, elapsed_ns);
                }
                Ok(module)
            },
            |module| unsafe { device.destroy_shader_module(module, None) },
        )?;
        if let Some(metrics) = metrics {
            if hit {
                metrics.record_shader_module_cache_hit();
            } else {
                metrics.record_shader_module_cache_miss(evicted);
            }
        }
        Ok(match acquired {
            AcquiredModule::Cached { handle, key, id } => ShaderModuleLease {
                module: handle,
                backing: LeaseBacking::Cached {
                    cache: self,
                    key,
                    id,
                },
            },
            AcquiredModule::Owned(module) => ShaderModuleLease {
                module,
                backing: LeaseBacking::Owned { device },
            },
        })
    }

    /// Destroy all cached `VkShaderModule` handles after the device is idle.
    pub(crate) fn drain(&self, device: &ash::Device) {
        self.raw
            .drain_with(|module| unsafe { device.destroy_shader_module(module, None) });
    }
}

enum LeaseBacking<'a> {
    Cached {
        cache: &'a ShaderModuleCache,
        key: ModuleHashKey,
        id: u64,
    },
    Owned {
        device: &'a ash::Device,
    },
}

/// RAII lease guard over a `VkShaderModule`.
///
/// Dropping a cached lease decrements the entry's `in_use` count without
/// destroying the handle; dropping an uncached/bypassed lease destroys the
/// `VkShaderModule` immediately.
pub(crate) struct ShaderModuleLease<'a> {
    module: vk::ShaderModule,
    backing: LeaseBacking<'a>,
}

impl<'a> ShaderModuleLease<'a> {
    /// Create an uncached `VkShaderModule` owned directly by this guard.
    pub(crate) fn create_uncached(
        device: &'a ash::Device,
        words: &[u32],
        metric_stage: MetricStage,
        metrics: Option<&PipelineMetrics>,
    ) -> GpuResult<Self> {
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        let started = metrics.map(PipelineMetrics::start_timer);
        let module = unsafe { device.create_shader_module(&info, None) }.map_err(vk_error)?;
        if let (Some(metrics), Some(started)) = (metrics, started) {
            let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            metrics.record_shader_module_create(metric_stage, elapsed_ns);
        }
        Ok(Self {
            module,
            backing: LeaseBacking::Owned { device },
        })
    }

    pub(crate) fn module(&self) -> vk::ShaderModule {
        self.module
    }
}

impl Drop for ShaderModuleLease<'_> {
    fn drop(&mut self) {
        match self.backing {
            LeaseBacking::Cached { cache, key, id } => cache.raw.release_lease(key, id),
            LeaseBacking::Owned { device } => unsafe {
                device.destroy_shader_module(self.module, None);
            },
        }
    }
}
