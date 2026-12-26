//! Lightweight pipeline-creation metrics and bounded immutable `Module::scan`
//! caching for [`VkHost`](super::VkHost).
//!
//! - [`PipelineMetrics`] records counts and cumulative CPU durations with
//!   relaxed atomics so reads are lock-free and collection stays cheap even
//!   when never read.
//! - [`ModuleScanCache`] caches parsed [`Module`](super::shaders::Module) metadata keyed by
//!   `(word count, BLAKE3-256 digest)` of the SPIR-V words. No copy of the
//!   words is retained, so a hit is a hash computed outside the lock plus an
//!   `O(1)` map lookup and LRU splice inside it. It is bounded by entry count
//!   and a per-module word cap so giant single-use shaders neither thrash nor
//!   bloat memory. [`ShaderModuleCache`] uses the same key and LRU structure.
//!   A 256-bit cryptographic digest makes an accidental key collision
//!   computationally infeasible.

mod lru;
mod module_scan_cache;
mod pipeline;
mod shader_module_cache;
#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub(crate) use lru::ModuleHashKey;
pub(crate) use module_scan_cache::ModuleScanCache;
#[allow(unused_imports)]
pub(crate) use module_scan_cache::{
    DEFAULT_MODULE_CACHE_MAX_ENTRIES, DEFAULT_MODULE_CACHE_MAX_MODULE_WORDS,
};
pub(crate) use pipeline::{MetricStage, PipelineKind, PipelineMetrics};
pub use pipeline::{PipelineMetricsSnapshot, VK_CREATE_DURATION_BUCKETS};
pub(crate) use shader_module_cache::{ShaderModuleCache, ShaderModuleLease};
#[allow(unused_imports)]
pub(crate) use shader_module_cache::{
    DEFAULT_SHADER_MODULE_CACHE_MAX_ENTRIES, DEFAULT_SHADER_MODULE_CACHE_MAX_MODULE_WORDS,
};
