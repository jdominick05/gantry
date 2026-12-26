use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use ash::vk;
use gantry_host_api::pipeline::RenderTargetState;
use gantry_host_api::resource::Format;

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

/// Number of log-scaled duration buckets for physical `vkCreate*Pipelines` calls.
///
/// Buckets cover: `<1ms`, `1..10ms`, `10..100ms`, `100ms..1s`, `1..5s`, `5..20s`,
/// and `>=20s`.
pub const VK_CREATE_DURATION_BUCKETS: usize = 7;

/// Map a physical `vkCreate*Pipelines` duration in nanoseconds to a bucket index
/// in `0..VK_CREATE_DURATION_BUCKETS`.
pub(crate) fn vk_create_duration_bucket(elapsed_ns: u64) -> usize {
    if elapsed_ns < 1_000_000 {
        0
    } else if elapsed_ns < 10_000_000 {
        1
    } else if elapsed_ns < 100_000_000 {
        2
    } else if elapsed_ns < 1_000_000_000 {
        3
    } else if elapsed_ns < 5_000_000_000 {
        4
    } else if elapsed_ns < 20_000_000_000 {
        5
    } else {
        6
    }
}

/// Snapshot of lock-free pipeline-creation counters and cumulative CPU durations.
///
/// All fields are sampled independently with `Ordering::Relaxed`, so cross-field
/// sums read while calls are active may be momentarily skewed. Peak, overlap,
/// max-duration, and histogram counters are monotonic and never reset over the
/// lifetime of the host.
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
    /// Current in-flight physical `vkCreate*Pipelines` calls.
    pub vk_create_in_flight_graphics: u64,
    pub vk_create_in_flight_mesh: u64,
    pub vk_create_in_flight_compute: u64,
    pub vk_create_in_flight_total: u64,
    /// Monotonic high-water mark of concurrent physical `vkCreate*Pipelines` calls.
    /// Peaks never reset.
    pub vk_create_peak_in_flight_graphics: u64,
    pub vk_create_peak_in_flight_mesh: u64,
    pub vk_create_peak_in_flight_compute: u64,
    pub vk_create_peak_in_flight_total: u64,
    /// Count of physical `vkCreate*Pipelines` calls entered while another call
    /// of the same kind (or any kind for `total`) was already in flight.
    /// Monotonic and never reset.
    pub vk_create_overlapping_calls_graphics: u64,
    pub vk_create_overlapping_calls_mesh: u64,
    pub vk_create_overlapping_calls_compute: u64,
    pub vk_create_overlapping_calls_total: u64,
    /// Monotonic maximum single-call wall duration in nanoseconds for physical
    /// `vkCreate*Pipelines` calls. Never resets.
    pub vk_create_max_ns_graphics: u64,
    pub vk_create_max_ns_mesh: u64,
    pub vk_create_max_ns_compute: u64,
    /// Log-bucketed wall-duration histogram (`<1ms`, `1..10ms`, `10..100ms`,
    /// `100ms..1s`, `1..5s`, `5..20s`, `>=20s`) for physical `vkCreate*Pipelines`
    /// calls. Monotonic and never resets.
    pub vk_create_duration_hist_graphics: [u64; VK_CREATE_DURATION_BUCKETS],
    pub vk_create_duration_hist_mesh: [u64; VK_CREATE_DURATION_BUCKETS],
    pub vk_create_duration_hist_compute: [u64; VK_CREATE_DURATION_BUCKETS],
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

/// Per-kind in-flight concurrency and duration telemetry for physical
/// `vkCreate*Pipelines` calls.
#[derive(Default)]
struct VkCreateCounters {
    in_flight: AtomicU64,
    peak_in_flight: AtomicU64,
    overlapping_calls: AtomicU64,
    max_ns: AtomicU64,
    duration_hist: [AtomicU64; VK_CREATE_DURATION_BUCKETS],
}

/// RAII guard bracketing a single physical `vkCreate*Pipelines` driver call.
///
/// Entry increments per-kind and total in-flight gauges, updates monotonic
/// high-water marks (which never reset), and increments the overlapping-call
/// counter when another call was already in flight. Completion via
/// [`Self::finish`] records both concurrency telemetry and the existing physical
/// ok/err and cumulative duration counters once using this guard's timer; panic
/// unwind through [`Drop`] still decrements both gauges and updates `max_ns`
/// and the duration histogram without fabricating a Vulkan ok/err outcome.
///
/// Overhead is a few relaxed atomics per physical driver call (zero on cache
/// hits or validation failures that never reach `vkCreate*Pipelines`).
pub(crate) struct VkCreateInFlightGuard<'a> {
    metrics: &'a PipelineMetrics,
    kind: PipelineKind,
    started: Instant,
    finished: bool,
}

impl VkCreateInFlightGuard<'_> {
    /// Complete the call using this guard's elapsed wall time and fold it into
    /// the existing physical `vkCreate*Pipelines` counters without double-counting.
    pub(crate) fn finish(mut self, ok: bool) {
        let elapsed_ns = u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.finish_with_elapsed(ok, elapsed_ns);
    }

    #[cfg(test)]
    pub(crate) fn finish_with_elapsed_for_test(mut self, ok: bool, elapsed_ns: u64) {
        self.finish_with_elapsed(ok, elapsed_ns);
    }

    fn finish_with_elapsed(&mut self, ok: bool, elapsed_ns: u64) {
        self.finished = true;
        self.metrics.record_vk_pipeline_exit(self.kind, elapsed_ns);
        match self.kind {
            PipelineKind::Graphics => {
                self.metrics
                    .record_vk_graphics_pipeline(false, ok, elapsed_ns);
            }
            PipelineKind::Mesh => {
                self.metrics
                    .record_vk_graphics_pipeline(true, ok, elapsed_ns);
            }
            PipelineKind::Compute => {
                self.metrics.record_vk_compute_pipeline(ok, elapsed_ns);
            }
        }
    }
}

impl Drop for VkCreateInFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let elapsed_ns = u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.metrics.record_vk_pipeline_exit(self.kind, elapsed_ns);
        }
    }
}

/// Lock-free atomic counters owned by a [`VkHost`](super::super::VkHost).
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
    /// Indexed by [`PipelineKind`] (graphics, mesh, compute).
    vk_create: [VkCreateCounters; 3],
    vk_create_in_flight_total: AtomicU64,
    vk_create_peak_in_flight_total: AtomicU64,
    vk_create_overlapping_calls_total: AtomicU64,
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
            vk_create_in_flight_graphics: self
                .vk_create_load(PipelineKind::Graphics, |c| &c.in_flight),
            vk_create_in_flight_mesh: self.vk_create_load(PipelineKind::Mesh, |c| &c.in_flight),
            vk_create_in_flight_compute: self
                .vk_create_load(PipelineKind::Compute, |c| &c.in_flight),
            vk_create_in_flight_total: self.vk_create_in_flight_total.load(Ordering::Relaxed),
            vk_create_peak_in_flight_graphics: self
                .vk_create_load(PipelineKind::Graphics, |c| &c.peak_in_flight),
            vk_create_peak_in_flight_mesh: self
                .vk_create_load(PipelineKind::Mesh, |c| &c.peak_in_flight),
            vk_create_peak_in_flight_compute: self
                .vk_create_load(PipelineKind::Compute, |c| &c.peak_in_flight),
            vk_create_peak_in_flight_total: self
                .vk_create_peak_in_flight_total
                .load(Ordering::Relaxed),
            vk_create_overlapping_calls_graphics: self
                .vk_create_load(PipelineKind::Graphics, |c| &c.overlapping_calls),
            vk_create_overlapping_calls_mesh: self
                .vk_create_load(PipelineKind::Mesh, |c| &c.overlapping_calls),
            vk_create_overlapping_calls_compute: self
                .vk_create_load(PipelineKind::Compute, |c| &c.overlapping_calls),
            vk_create_overlapping_calls_total: self
                .vk_create_overlapping_calls_total
                .load(Ordering::Relaxed),
            vk_create_max_ns_graphics: self.vk_create_load(PipelineKind::Graphics, |c| &c.max_ns),
            vk_create_max_ns_mesh: self.vk_create_load(PipelineKind::Mesh, |c| &c.max_ns),
            vk_create_max_ns_compute: self.vk_create_load(PipelineKind::Compute, |c| &c.max_ns),
            vk_create_duration_hist_graphics: self.vk_create_hist_load(PipelineKind::Graphics),
            vk_create_duration_hist_mesh: self.vk_create_hist_load(PipelineKind::Mesh),
            vk_create_duration_hist_compute: self.vk_create_hist_load(PipelineKind::Compute),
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

    fn vk_create_load(
        &self,
        kind: PipelineKind,
        field: impl Fn(&VkCreateCounters) -> &AtomicU64,
    ) -> u64 {
        field(&self.vk_create[kind as usize]).load(Ordering::Relaxed)
    }

    fn vk_create_hist_load(&self, kind: PipelineKind) -> [u64; VK_CREATE_DURATION_BUCKETS] {
        let mut hist = [0u64; VK_CREATE_DURATION_BUCKETS];
        for (i, slot) in self.vk_create[kind as usize]
            .duration_hist
            .iter()
            .enumerate()
        {
            hist[i] = slot.load(Ordering::Relaxed);
        }
        hist
    }

    /// Enter a physical `vkCreate*Pipelines` call and return an RAII guard that
    /// tracks in-flight count, monotonic peak, overlap, max duration, and the
    /// duration histogram until dropped or finished.
    pub(crate) fn begin_vk_create(&self, kind: PipelineKind) -> VkCreateInFlightGuard<'_> {
        let counters = &self.vk_create[kind as usize];
        let prev_kind = counters.in_flight.fetch_add(1, Ordering::Relaxed);
        counters
            .peak_in_flight
            .fetch_max(prev_kind + 1, Ordering::Relaxed);
        if prev_kind >= 1 {
            counters.overlapping_calls.fetch_add(1, Ordering::Relaxed);
        }
        let prev_total = self
            .vk_create_in_flight_total
            .fetch_add(1, Ordering::Relaxed);
        self.vk_create_peak_in_flight_total
            .fetch_max(prev_total + 1, Ordering::Relaxed);
        if prev_total >= 1 {
            self.vk_create_overlapping_calls_total
                .fetch_add(1, Ordering::Relaxed);
        }
        VkCreateInFlightGuard {
            metrics: self,
            kind,
            started: Instant::now(),
            finished: false,
        }
    }

    fn record_vk_pipeline_exit(&self, kind: PipelineKind, elapsed_ns: u64) {
        let counters = &self.vk_create[kind as usize];
        counters.max_ns.fetch_max(elapsed_ns, Ordering::Relaxed);
        counters.duration_hist[vk_create_duration_bucket(elapsed_ns)]
            .fetch_add(1, Ordering::Relaxed);
        counters.in_flight.fetch_sub(1, Ordering::Relaxed);
        self.vk_create_in_flight_total
            .fetch_sub(1, Ordering::Relaxed);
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
