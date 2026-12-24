//! Lightweight pipeline-creation metrics and bounded immutable `Module::scan`
//! caching for [`VkHost`](super::VkHost).
//!
//! - [`PipelineMetrics`] records counts and cumulative CPU durations with
//!   relaxed atomics so reads are lock-free and collection stays cheap even
//!   when never read.
//! - [`ModuleScanCache`] caches parsed [`Module`] metadata keyed by
//!   `(word count, BLAKE3-256 digest)` of the SPIR-V words. No copy of the
//!   words is retained, so a hit is a hash computed outside the lock plus an
//!   `O(1)` map lookup and LRU splice inside it. It is bounded by entry count
//!   and a per-module word cap so giant single-use shaders neither thrash nor
//!   bloat memory. [`ShaderModuleCache`] uses the same key and LRU structure.
//!   A 256-bit cryptographic digest makes an accidental key collision
//!   computationally infeasible.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ash::vk;
use gantry_host_api::pipeline::RenderTargetState;
use gantry_host_api::resource::Format;
use gantry_host_api::GpuResult;

use super::shaders::Module;
use super::vk_error;

/// Default cap on cached SPIR-V module entries.
pub(crate) const DEFAULT_MODULE_CACHE_MAX_ENTRIES: usize = 16_384;
/// Default cap on a single cacheable SPIR-V module (`256 KiB`), avoiding
/// hashing and evicting hot graphics modules for giant single-use compute kernels.
pub(crate) const DEFAULT_MODULE_CACHE_MAX_MODULE_WORDS: usize = 65_536;

/// Default cap on cached `VkShaderModule` entries.
///
/// Sized above the ~6,000-module working sets seen across pipeline
/// permutations so they do not suffer eviction churn, yet kept below
/// [`DEFAULT_MODULE_CACHE_MAX_ENTRIES`]: the driver may retain its own copy of
/// every live `VkShaderModule`, so raising this is unmeasured driver memory
/// until the shader-module eviction counters justify it.
pub(crate) const DEFAULT_SHADER_MODULE_CACHE_MAX_ENTRIES: usize = 8_192;
/// Default cap on a single cacheable `VkShaderModule` (`1 MiB`), allowing
/// large shaders up to 256K words (beyond the scan cache's 64K cap) to
/// deduplicate while still bypassing oversized single-use kernels.
pub(crate) const DEFAULT_SHADER_MODULE_CACHE_MAX_MODULE_WORDS: usize = 262_144;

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
    pub shader_module_cache_hits: u64,
    pub shader_module_cache_misses: u64,
    pub shader_module_cache_evictions: u64,
    pub shader_module_cache_entries: u64,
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
    pub physical_mesh_ok: u64,
    pub physical_mesh_err: u64,
    pub vk_create_mesh_pipelines_ns: u64,
    pub feedback_valid_graphics: u64,
    pub feedback_valid_mesh: u64,
    pub feedback_valid_compute: u64,
    pub feedback_cache_hit_graphics: u64,
    pub feedback_cache_hit_mesh: u64,
    pub feedback_cache_hit_compute: u64,
    pub feedback_cache_miss_graphics: u64,
    pub feedback_cache_miss_mesh: u64,
    pub feedback_cache_miss_compute: u64,
    pub feedback_base_accel_count: u64,
    pub feedback_duration_ns_graphics: u64,
    pub feedback_duration_ns_mesh: u64,
    pub feedback_duration_ns_compute: u64,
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

/// Which creation entry point a `VkPipelineCreationFeedback` came from.
///
/// Mesh pipelines are tracked separately from vertex-first graphics ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PipelineKind {
    Graphics,
    Mesh,
    Compute,
}

/// Per-kind `VkPipelineCreationFeedback` counters.
#[derive(Default)]
struct FeedbackCounters {
    valid: AtomicU64,
    cache_hit: AtomicU64,
    cache_miss: AtomicU64,
    duration_ns: AtomicU64,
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
    shader_module_cache_hits: AtomicU64,
    shader_module_cache_misses: AtomicU64,
    shader_module_cache_evictions: AtomicU64,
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
    physical_mesh_ok: AtomicU64,
    physical_mesh_err: AtomicU64,
    vk_create_mesh_pipelines_ns: AtomicU64,
    /// Indexed by [`PipelineKind`] (graphics, mesh, compute).
    feedback: [FeedbackCounters; 3],
    feedback_base_accel_count: AtomicU64,
    /// Cache-dirty generation epoch; see [`Self::record_pipeline_feedback`].
    cache_dirty_generation: AtomicU64,
    /// Generation captured before the most recent completed cache fetch.
    cache_saved_generation: AtomicU64,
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
            shader_module_cache_hits: self.shader_module_cache_hits.load(Ordering::Relaxed),
            shader_module_cache_misses: self.shader_module_cache_misses.load(Ordering::Relaxed),
            shader_module_cache_evictions: self
                .shader_module_cache_evictions
                .load(Ordering::Relaxed),
            shader_module_cache_entries: 0,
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
            physical_mesh_ok: self.physical_mesh_ok.load(Ordering::Relaxed),
            physical_mesh_err: self.physical_mesh_err.load(Ordering::Relaxed),
            vk_create_mesh_pipelines_ns: self.vk_create_mesh_pipelines_ns.load(Ordering::Relaxed),
            feedback_valid_graphics: self.feedback_load(PipelineKind::Graphics, |c| &c.valid),
            feedback_valid_mesh: self.feedback_load(PipelineKind::Mesh, |c| &c.valid),
            feedback_valid_compute: self.feedback_load(PipelineKind::Compute, |c| &c.valid),
            feedback_cache_hit_graphics: self
                .feedback_load(PipelineKind::Graphics, |c| &c.cache_hit),
            feedback_cache_hit_mesh: self.feedback_load(PipelineKind::Mesh, |c| &c.cache_hit),
            feedback_cache_hit_compute: self.feedback_load(PipelineKind::Compute, |c| &c.cache_hit),
            feedback_cache_miss_graphics: self
                .feedback_load(PipelineKind::Graphics, |c| &c.cache_miss),
            feedback_cache_miss_mesh: self.feedback_load(PipelineKind::Mesh, |c| &c.cache_miss),
            feedback_cache_miss_compute: self
                .feedback_load(PipelineKind::Compute, |c| &c.cache_miss),
            feedback_base_accel_count: self.feedback_base_accel_count.load(Ordering::Relaxed),
            feedback_duration_ns_graphics: self
                .feedback_load(PipelineKind::Graphics, |c| &c.duration_ns),
            feedback_duration_ns_mesh: self.feedback_load(PipelineKind::Mesh, |c| &c.duration_ns),
            feedback_duration_ns_compute: self
                .feedback_load(PipelineKind::Compute, |c| &c.duration_ns),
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

    pub(crate) fn record_shader_module_cache_hit(&self) {
        self.shader_module_cache_hits
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_shader_module_cache_miss(&self, evicted: u64) {
        self.shader_module_cache_misses
            .fetch_add(1, Ordering::Relaxed);
        if evicted > 0 {
            self.shader_module_cache_evictions
                .fetch_add(evicted, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_pipeline_layout_create(&self, elapsed_ns: u64) {
        self.pipeline_layout_create_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    /// Record a physical `vkCreateGraphicsPipelines` call. `mesh` selects the
    /// mesh-first counters so vertex and mesh physical counts and durations
    /// stay separate.
    pub(crate) fn record_vk_graphics_pipeline(&self, mesh: bool, ok: bool, elapsed_ns: u64) {
        let (ns, ok_counter, err_counter) = if mesh {
            (
                &self.vk_create_mesh_pipelines_ns,
                &self.physical_mesh_ok,
                &self.physical_mesh_err,
            )
        } else {
            (
                &self.vk_create_graphics_pipelines_ns,
                &self.physical_graphics_ok,
                &self.physical_graphics_err,
            )
        };
        ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        if ok {
            ok_counter.fetch_add(1, Ordering::Relaxed);
        } else {
            err_counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn feedback_load(
        &self,
        kind: PipelineKind,
        field: impl Fn(&FeedbackCounters) -> &AtomicU64,
    ) -> u64 {
        field(&self.feedback[kind as usize]).load(Ordering::Relaxed)
    }

    /// Classify the driver's pipeline-level creation feedback for a pipeline
    /// that was created successfully.
    ///
    /// Only feedback with `VALID_BIT` set contributes to the valid, hit/miss,
    /// base-acceleration and duration counters. The cache-dirty generation is
    /// bumped (once per pipeline) for a valid non-hit, for a base-accelerated
    /// pipeline whether or not the hit bit is set, and, fail-safe, whenever `VALID_BIT` is
    /// clear (unknown), so a driver that does not populate feedback never
    /// causes cache updates to be dropped.
    pub(crate) fn record_pipeline_feedback(
        &self,
        kind: PipelineKind,
        feedback: &vk::PipelineCreationFeedback,
    ) {
        let flags = feedback.flags;
        if !flags.contains(vk::PipelineCreationFeedbackFlags::VALID) {
            self.cache_dirty_generation.fetch_add(1, Ordering::AcqRel);
            return;
        }
        let counters = &self.feedback[kind as usize];
        counters.valid.fetch_add(1, Ordering::Relaxed);
        counters
            .duration_ns
            .fetch_add(feedback.duration, Ordering::Relaxed);
        let cache_hit =
            flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
        let base_accel =
            flags.contains(vk::PipelineCreationFeedbackFlags::BASE_PIPELINE_ACCELERATION);
        if cache_hit {
            counters.cache_hit.fetch_add(1, Ordering::Relaxed);
        } else {
            counters.cache_miss.fetch_add(1, Ordering::Relaxed);
        }
        if base_accel {
            self.feedback_base_accel_count
                .fetch_add(1, Ordering::Relaxed);
        }
        // A base-pipeline accelerated pipeline may not have been served from
        // (or added to) the application cache even when the hit bit is set, so
        // treat it like a miss for dirtiness.
        if !cache_hit || base_accel {
            self.cache_dirty_generation.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Current cache-dirty generation. It only ever grows; a consumer
    /// compares it with the value it captured before reading the cache.
    pub(crate) fn cache_dirty_generation(&self) -> u64 {
        self.cache_dirty_generation.load(Ordering::Acquire)
    }

    /// Capture the generation to pass to [`Self::finish_cache_fetch`]. Call
    /// this *before* reading the pipeline cache so a pipeline compiled while
    /// the fetch is in flight leaves the cache dirty.
    pub(crate) fn begin_cache_fetch(&self) -> u64 {
        self.cache_dirty_generation()
    }

    /// Mark the cache as saved up to `generation` after a successful fetch.
    pub(crate) fn finish_cache_fetch(&self, generation: u64) {
        self.cache_saved_generation
            .fetch_max(generation, Ordering::AcqRel);
    }

    /// Whether a pipeline may have been added to the cache since the last
    /// completed fetch (unknown feedback counts as dirty).
    pub(crate) fn cache_dirty(&self) -> bool {
        self.cache_dirty_generation() != self.cache_saved_generation.load(Ordering::Acquire)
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

/// Content key for a SPIR-V word slice: the word count plus its BLAKE3-256
/// digest. Both caches key on this alone and retain no copy of the words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ModuleHashKey {
    len_words: usize,
    digest: [u8; 32],
}

/// Hash `words` with BLAKE3-256 over a length prefix followed by the
/// little-endian bytes of every word.
///
/// This is `O(module bytes)` but touches no shared state, so callers run it
/// before taking a cache lock and concurrent lookups hash in parallel.
fn hash_spirv_words(words: &[u32]) -> ModuleHashKey {
    const CHUNK_WORDS: usize = 1024;
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(words.len() as u64).to_le_bytes());
    let mut buf = [0u8; CHUNK_WORDS * 4];
    for chunk in words.chunks(CHUNK_WORDS) {
        for (dst, word) in buf.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        hasher.update(&buf[..chunk.len() * 4]);
    }
    ModuleHashKey {
        len_words: words.len(),
        digest: *hasher.finalize().as_bytes(),
    }
}

/// Sentinel link meaning "no neighbour" in [`LruSlab`].
const LRU_NIL: usize = usize::MAX;

struct LruNode<V> {
    key: ModuleHashKey,
    value: V,
    /// Neighbour towards the most recently used end.
    prev: usize,
    /// Neighbour towards the least recently used end.
    next: usize,
}

/// Slab of entries indexed by [`ModuleHashKey`] and threaded onto an
/// intrusive doubly-linked recency list, so lookup, touch, insert and removal
/// are all `O(1)` in the entry count.
struct LruSlab<V> {
    nodes: Vec<Option<LruNode<V>>>,
    free: Vec<usize>,
    index: HashMap<ModuleHashKey, usize>,
    /// Most recently used slot.
    head: usize,
    /// Least recently used slot.
    tail: usize,
}

impl<V> Default for LruSlab<V> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            index: HashMap::new(),
            head: LRU_NIL,
            tail: LRU_NIL,
        }
    }
}

impl<V> LruSlab<V> {
    fn len(&self) -> usize {
        self.index.len()
    }

    fn node(&self, slot: usize) -> &LruNode<V> {
        self.nodes[slot].as_ref().expect("live LRU slot")
    }

    fn node_mut(&mut self, slot: usize) -> &mut LruNode<V> {
        self.nodes[slot].as_mut().expect("live LRU slot")
    }

    fn detach(&mut self, slot: usize) {
        let (prev, next) = {
            let node = self.node(slot);
            (node.prev, node.next)
        };
        if prev == LRU_NIL {
            self.head = next;
        } else {
            self.node_mut(prev).next = next;
        }
        if next == LRU_NIL {
            self.tail = prev;
        } else {
            self.node_mut(next).prev = prev;
        }
    }

    fn attach_front(&mut self, slot: usize) {
        let old_head = self.head;
        {
            let node = self.node_mut(slot);
            node.prev = LRU_NIL;
            node.next = old_head;
        }
        if old_head == LRU_NIL {
            self.tail = slot;
        } else {
            self.node_mut(old_head).prev = slot;
        }
        self.head = slot;
    }

    /// Look up `key` and mark it most recently used.
    fn get_touch(&mut self, key: &ModuleHashKey) -> Option<&mut V> {
        let slot = *self.index.get(key)?;
        if self.head != slot {
            self.detach(slot);
            self.attach_front(slot);
        }
        Some(&mut self.node_mut(slot).value)
    }

    /// Look up `key` without changing its recency.
    fn get_mut(&mut self, key: &ModuleHashKey) -> Option<&mut V> {
        let slot = *self.index.get(key)?;
        Some(&mut self.node_mut(slot).value)
    }

    /// Insert a new most-recently-used entry. `key` must not be present.
    fn push_front(&mut self, key: ModuleHashKey, value: V) {
        debug_assert!(!self.index.contains_key(&key), "duplicate LRU key");
        let node = LruNode {
            key,
            value,
            prev: LRU_NIL,
            next: LRU_NIL,
        };
        let slot = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            self.nodes.push(Some(node));
            self.nodes.len() - 1
        };
        self.index.insert(key, slot);
        self.attach_front(slot);
    }

    fn remove_slot(&mut self, slot: usize) -> V {
        self.detach(slot);
        let node = self.nodes[slot].take().expect("live LRU slot");
        self.index.remove(&node.key);
        self.free.push(slot);
        node.value
    }

    /// Remove and return the least recently used entry.
    fn pop_lru(&mut self) -> Option<V> {
        (self.tail != LRU_NIL).then(|| self.remove_slot(self.tail))
    }

    /// Remove and return the least recently used entry for which `evictable`
    /// holds, scanning from the LRU end towards the MRU end.
    fn pop_lru_where(&mut self, evictable: impl Fn(&V) -> bool) -> Option<V> {
        let mut slot = self.tail;
        while slot != LRU_NIL {
            let node = self.node(slot);
            if evictable(&node.value) {
                return Some(self.remove_slot(slot));
            }
            slot = node.prev;
        }
        None
    }

    /// Remove every entry and return the values.
    fn drain_values(&mut self) -> Vec<V> {
        let values = self
            .nodes
            .drain(..)
            .flatten()
            .map(|node| node.value)
            .collect();
        self.free.clear();
        self.index.clear();
        self.head = LRU_NIL;
        self.tail = LRU_NIL;
        values
    }
}

#[derive(Default)]
struct CacheInner {
    lru: LruSlab<Arc<Module>>,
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
        // Scan outside the lock so concurrent cache misses do not serialize.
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

struct CachedShaderModule<M> {
    id: u64,
    handle: M,
    in_use: usize,
}

struct ShaderModuleCacheInner<M> {
    lru: LruSlab<CachedShaderModule<M>>,
    /// Number of entries with an outstanding lease (`in_use > 0`), so the
    /// "everything is pinned" check is `O(1)` instead of a scan.
    leased: usize,
    next_id: u64,
}

impl<M> Default for ShaderModuleCacheInner<M> {
    fn default() -> Self {
        Self {
            lru: LruSlab::default(),
            leased: 0,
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
                evicted.push(victim.handle);
            }
        }
        let id = self.alloc_id();
        self.leased += 1;
        self.lru.push_front(
            key,
            CachedShaderModule {
                id,
                handle,
                in_use: 1,
            },
        );
        Some((id, evicted))
    }
}

enum AcquiredModule<M> {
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
struct RawShaderModuleCache<M> {
    max_entries: usize,
    max_module_words: usize,
    entry_count: AtomicUsize,
    inner: Mutex<ShaderModuleCacheInner<M>>,
}

impl<M: Copy> RawShaderModuleCache<M> {
    fn with_limits(max_entries: usize, max_module_words: usize) -> Self {
        Self {
            max_entries,
            max_module_words,
            entry_count: AtomicUsize::new(0),
            inner: Mutex::new(ShaderModuleCacheInner::default()),
        }
    }

    fn entry_count(&self) -> usize {
        self.entry_count.load(Ordering::Relaxed)
    }

    fn acquire_with<E, FCreate, FDestroy>(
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
        // Create outside the lock so concurrent cache misses do not serialize.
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
                inner.try_insert_leased(key, candidate, self.max_entries)
            {
                self.entry_count.store(inner.len(), Ordering::Relaxed);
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

    fn release_lease(&self, key: ModuleHashKey, id: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.release(&key, id);
    }

    fn drain_with<FDestroy: FnMut(M)>(&self, mut destroy: FDestroy) {
        let drained: Vec<M> = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let entries = inner.lru.drain_values();
            inner.leased = 0;
            self.entry_count.store(0, Ordering::Relaxed);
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
    fn in_use_count(&self, key: ModuleHashKey, id: u64) -> Option<usize> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .lru
            .get_mut(&key)
            .filter(|entry| entry.id == id)
            .map(|entry| entry.in_use)
    }

    #[cfg(test)]
    fn leased_count(&self) -> usize {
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
        let mods: Arc<Vec<Vec<u32>>> =
            Arc::new((0..48).map(|i| minimal_module(4000 + i, 0)).collect());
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
        let mods: Arc<Vec<Vec<u32>>> =
            Arc::new((0..48).map(|i| minimal_module(4000 + i, 0)).collect());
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
                            .acquire_with(
                                &mods[i],
                                |_| Ok::<_, ()>(dev.create()),
                                |h| dev.destroy(h),
                            )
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
}
