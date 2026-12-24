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
pub(crate) const DEFAULT_MODULE_CACHE_MAX_ENTRIES: usize = 2_048;
/// Default cap on total retained SPIR-V words across cached entries (`16 MiB`).
pub(crate) const DEFAULT_MODULE_CACHE_MAX_TOTAL_WORDS: usize = 4 * 1024 * 1024;
/// Default cap on a single cacheable SPIR-V module (`256 KiB`), avoiding
/// hashing and evicting hot graphics modules for giant single-use compute kernels.
pub(crate) const DEFAULT_MODULE_CACHE_MAX_MODULE_WORDS: usize = 65_536;

/// Default cap on cached `VkShaderModule` entries.
///
/// Deliberately sized larger than [`DEFAULT_MODULE_CACHE_MAX_ENTRIES`] so
/// workloads with thousands of unique SPIR-V modules across many pipeline
/// permutations do not suffer eviction churn.
pub(crate) const DEFAULT_SHADER_MODULE_CACHE_MAX_ENTRIES: usize = 8_192;
/// Default cap on total retained SPIR-V words across cached `VkShaderModule`
/// entries (`128 MiB`).
///
/// Separate from [`ModuleScanCache`]'s `16 MiB` word budget (`~144 MiB`
/// worst-case combined word-copy retention on a long-lived `VkHost`) so larger
/// shader working sets keep deduplicating driver module allocations without
/// eviction churn. Sharing the retained word buffer across both caches can be
/// done as a follow-up if peak host RAM ever warrants coupling them.
pub(crate) const DEFAULT_SHADER_MODULE_CACHE_MAX_TOTAL_WORDS: usize = 32 * 1024 * 1024;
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

/// Fast two-lane 128-bit content hash key for SPIR-V word slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ModuleHashKey {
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

struct CachedShaderModule<M> {
    id: u64,
    words: Box<[u32]>,
    handle: M,
    last_used: u64,
    in_use: usize,
}

struct ShaderModuleCacheInner<M> {
    buckets: HashMap<ModuleHashKey, Vec<CachedShaderModule<M>>>,
    entry_count: usize,
    total_words: usize,
    clock: u64,
    next_id: u64,
}

impl<M> Default for ShaderModuleCacheInner<M> {
    fn default() -> Self {
        Self {
            buckets: HashMap::new(),
            entry_count: 0,
            total_words: 0,
            clock: 0,
            next_id: 1,
        }
    }
}

impl<M: Copy> ShaderModuleCacheInner<M> {
    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    fn acquire_existing(&mut self, key: ModuleHashKey, words: &[u32]) -> Option<(M, u64)> {
        let tick = self.next_tick();
        let bucket = self.buckets.get_mut(&key)?;
        let entry = bucket
            .iter_mut()
            .find(|entry| entry.words.as_ref() == words)?;
        entry.last_used = tick;
        entry.in_use += 1;
        Some((entry.handle, entry.id))
    }

    fn evict_lru_unleased(&mut self) -> Option<M> {
        let mut oldest: Option<(ModuleHashKey, usize, u64)> = None;
        for (&key, bucket) in &self.buckets {
            for (idx, entry) in bucket.iter().enumerate() {
                if entry.in_use > 0 {
                    continue;
                }
                if oldest.is_none_or(|(_, _, best)| entry.last_used < best) {
                    oldest = Some((key, idx, entry.last_used));
                }
            }
        }
        let (key, idx, _) = oldest?;
        let removed = {
            let bucket = self.buckets.get_mut(&key)?;
            let item = bucket.swap_remove(idx);
            if bucket.is_empty() {
                self.buckets.remove(&key);
            }
            item
        };
        self.entry_count = self.entry_count.saturating_sub(1);
        self.total_words = self.total_words.saturating_sub(removed.words.len());
        Some(removed.handle)
    }

    fn try_insert_leased(
        &mut self,
        key: ModuleHashKey,
        words: &[u32],
        handle: M,
        max_entries: usize,
        max_total_words: usize,
    ) -> Option<(u64, Vec<M>)> {
        if max_entries == 0 || words.len() > max_total_words {
            return None;
        }
        let need_evict = self.entry_count >= max_entries
            || self.total_words.saturating_add(words.len()) > max_total_words;
        let mut evicted = Vec::new();
        if need_evict {
            let mut unleased_count = 0usize;
            let mut unleased_words = 0usize;
            for bucket in self.buckets.values() {
                for entry in bucket {
                    if entry.in_use == 0 {
                        unleased_count += 1;
                        unleased_words = unleased_words.saturating_add(entry.words.len());
                    }
                }
            }
            let pinned_count = self.entry_count.saturating_sub(unleased_count);
            let pinned_words = self.total_words.saturating_sub(unleased_words);
            if pinned_count >= max_entries
                || pinned_words.saturating_add(words.len()) > max_total_words
            {
                return None;
            }
            while self.entry_count >= max_entries
                || self.total_words.saturating_add(words.len()) > max_total_words
            {
                evicted.push(self.evict_lru_unleased()?);
            }
        }
        let tick = self.next_tick();
        let id = self.alloc_id();
        self.entry_count += 1;
        self.total_words += words.len();
        self.buckets
            .entry(key)
            .or_default()
            .push(CachedShaderModule {
                id,
                words: words.into(),
                handle,
                last_used: tick,
                in_use: 1,
            });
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

/// Generic bounded, collision-safe, lease-guarded shader-module cache so
/// caching, eviction, collision checks, and race dedup can be tested without a
/// Vulkan device.
struct RawShaderModuleCache<M> {
    max_entries: usize,
    max_total_words: usize,
    max_module_words: usize,
    entry_count: AtomicUsize,
    inner: Mutex<ShaderModuleCacheInner<M>>,
}

impl<M: Copy> RawShaderModuleCache<M> {
    fn with_limits(max_entries: usize, max_total_words: usize, max_module_words: usize) -> Self {
        Self {
            max_entries,
            max_total_words,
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
        destroy: FDestroy,
    ) -> Result<(AcquiredModule<M>, bool, u64), E>
    where
        FCreate: FnOnce(&[u32]) -> Result<M, E>,
        FDestroy: FnMut(M),
    {
        if self.max_entries == 0
            || self.max_total_words == 0
            || words.len() > self.max_module_words
            || words.len() > self.max_total_words
        {
            let handle = create(words)?;
            return Ok((AcquiredModule::Owned(handle), false, 0));
        }
        let key = hash_spirv_words(words);
        self.acquire_with_key(key, words, create, destroy)
    }

    fn acquire_with_key<E, FCreate, FDestroy>(
        &self,
        key: ModuleHashKey,
        words: &[u32],
        create: FCreate,
        mut destroy: FDestroy,
    ) -> Result<(AcquiredModule<M>, bool, u64), E>
    where
        FCreate: FnOnce(&[u32]) -> Result<M, E>,
        FDestroy: FnMut(M),
    {
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((handle, id)) = inner.acquire_existing(key, words) {
                return Ok((AcquiredModule::Cached { handle, key, id }, true, 0));
            }
        }
        // Create outside the lock so concurrent cache misses do not serialize.
        let candidate = create(words)?;
        let (acquired, evicted, duplicate) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((handle, id)) = inner.acquire_existing(key, words) {
                (
                    AcquiredModule::Cached { handle, key, id },
                    Vec::new(),
                    Some(candidate),
                )
            } else if let Some((id, evicted)) = inner.try_insert_leased(
                key,
                words,
                candidate,
                self.max_entries,
                self.max_total_words,
            ) {
                self.entry_count.store(inner.entry_count, Ordering::Relaxed);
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
        if let Some(bucket) = inner.buckets.get_mut(&key) {
            if let Some(entry) = bucket.iter_mut().find(|entry| entry.id == id) {
                debug_assert!(entry.in_use > 0, "shader module lease count underflow");
                entry.in_use = entry.in_use.saturating_sub(1);
            }
        }
    }

    fn drain_with<FDestroy: FnMut(M)>(&self, mut destroy: FDestroy) {
        let drained: Vec<M> = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let mut handles = Vec::with_capacity(inner.entry_count);
            for (_, bucket) in inner.buckets.drain() {
                for entry in bucket {
                    debug_assert_eq!(
                        entry.in_use, 0,
                        "shader module cache drained while lease is still active"
                    );
                    handles.push(entry.handle);
                }
            }
            inner.entry_count = 0;
            inner.total_words = 0;
            self.entry_count.store(0, Ordering::Relaxed);
            handles
        };
        for handle in drained {
            destroy(handle);
        }
    }

    #[cfg(test)]
    fn total_words(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .total_words
    }

    #[cfg(test)]
    fn in_use_count(&self, key: ModuleHashKey, id: u64) -> Option<usize> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .buckets
            .get(&key)?
            .iter()
            .find(|entry| entry.id == id)
            .map(|entry| entry.in_use)
    }
}

/// Bounded, collision-safe, lease-guarded cache of `VkShaderModule` handles
/// keyed solely on SPIR-V words (entry-point agnostic).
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
                DEFAULT_SHADER_MODULE_CACHE_MAX_TOTAL_WORDS,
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
    fn shader_cache_forced_collision_checks_exact_words() {
        let cache = RawShaderModuleCache::with_limits(8, 1024, 256);
        let dev = FakeDevice::default();
        let m_a = minimal_module(5379, 0);
        let m_b = minimal_module(5284, 0);
        let forced = ModuleHashKey {
            len_words: m_a.len(),
            h0: 0xDEAD_BEEF,
            h1: 0xCAFE_BABE,
        };

        let (acq_a1, hit, _) = cache
            .acquire_with_key(
                forced,
                &m_a,
                |_| Ok::<_, ()>(dev.create()),
                |h| dev.destroy(h),
            )
            .unwrap();
        assert!(!hit);
        let (acq_b1, hit, _) = cache
            .acquire_with_key(
                forced,
                &m_b,
                |_| Ok::<_, ()>(dev.create()),
                |h| dev.destroy(h),
            )
            .unwrap();
        assert!(!hit);
        let ha = handle_of(&acq_a1);
        let hb = handle_of(&acq_b1);
        assert_ne!(ha, hb);
        assert_eq!(cache.entry_count(), 2);

        let (acq_a2, hit, _) = cache
            .acquire_with_key(
                forced,
                &m_a,
                |_| -> Result<u64, ()> { panic!("must hit exact match for m_a") },
                |h| dev.destroy(h),
            )
            .unwrap();
        assert!(hit);
        assert_eq!(handle_of(&acq_a2), ha);

        let (acq_b2, hit, _) = cache
            .acquire_with_key(
                forced,
                &m_b,
                |_| -> Result<u64, ()> { panic!("must hit exact match for m_b") },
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
        let cache = RawShaderModuleCache::with_limits(2, 1024, 256);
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
        cache.drain_with(|h| dev.destroy(h));
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(cache.total_words(), 0);
        assert_eq!(dev.live_count(), 0);
        assert_eq!(dev.creates.load(Ordering::Relaxed), 4);
        assert_eq!(dev.destroys.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn shader_cache_oversized_and_failed_creates_never_enter_cache() {
        let cache = RawShaderModuleCache::with_limits(8, 1024, 8);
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
        assert_eq!(cache.total_words(), 0);
        assert_eq!(dev.live_count(), 0);
        assert_eq!(dev.creates.load(Ordering::Relaxed), 2);
        assert_eq!(dev.destroys.load(Ordering::Relaxed), 2);

        let ok_mod = minimal_module(5379, 0);
        let failed: Result<(AcquiredModule<u64>, bool, u64), &'static str> =
            cache.acquire_with(&ok_mod, |_| Err("vk error"), |h| dev.destroy(h));
        assert!(failed.is_err());
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(cache.total_words(), 0);
        assert_eq!(dev.destroys.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn shader_cache_concurrent_race_deduplicates_and_destroys_loser() {
        let cache = Arc::new(RawShaderModuleCache::with_limits(8, 1024, 256));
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

        release(&cache, &dev, acq1);
        release(&cache, &dev, acq2);
        cache.drain_with(|h| dev.destroy(h));
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(cache.total_words(), 0);
        assert_eq!(dev.live_count(), 0);
        assert_eq!(dev.destroys.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn shader_cache_word_budget_eviction_respects_leases() {
        let m1 = minimal_module(5379, 5); // 12 words
        let m2 = minimal_module(5284, 5); // 12 words
        let m3 = minimal_module(45, 5); // 12 words
        let m4 = minimal_module(44, 13); // 20 words
        let cache = RawShaderModuleCache::with_limits(16, 24, 64);
        let dev = FakeDevice::default();

        // Pin m1 (12 words); leave m2 (12 words) unleased. Total = 24.
        let (a1, _, _) = cache
            .acquire_with(&m1, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
            .unwrap();
        let (a2, _, _) = cache
            .acquire_with(&m2, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
            .unwrap();
        release(&cache, &dev, a2);

        // m4 (20 words) cannot fit alongside pinned m1 (12 + 20 = 32 > 24).
        // Must NOT evict m2 needlessly; returns Owned m4.
        let (a4, _, evicted) = cache
            .acquire_with(&m4, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
            .unwrap();
        assert_eq!(evicted, 0);
        assert!(matches!(a4, AcquiredModule::Owned(_)));
        assert_eq!(cache.entry_count(), 2);
        assert_eq!(cache.total_words(), 24);
        release(&cache, &dev, a4);

        // m3 (12 words) CAN fit by evicting unleased m2.
        let (a3, _, evicted) = cache
            .acquire_with(&m3, |_| Ok::<_, ()>(dev.create()), |h| dev.destroy(h))
            .unwrap();
        assert_eq!(evicted, 1);
        assert!(matches!(a3, AcquiredModule::Cached { .. }));
        assert_eq!(cache.entry_count(), 2);
        assert_eq!(cache.total_words(), 24);

        release(&cache, &dev, a1);
        release(&cache, &dev, a3);
        cache.drain_with(|h| dev.destroy(h));
        assert_eq!(dev.live_count(), 0);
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
