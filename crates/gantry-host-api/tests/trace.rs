//! V4: the trace oracle across two host implementations.
//!
//! `Probe` is a test-only host for the buffer path. It forwards buffers,
//! command lists and fences to a `MockHost`, but differs wherever the trace
//! contract allows a host to differ:
//!
//! - it reports a D3D12 identity;
//! - its handles are not the mock's: every buffer, list and fence id it hands
//!   out has its index and generation skewed by `SKEW`, so a replay that
//!   passed a recorded handle through instead of remapping it would fail;
//! - it rewords every `InvalidArgument` and `Unsupported` reason, keeping the
//!   kind;
//! - it can report `timeline_fences: false`;
//! - it counts live mapped windows, so a test can see the player unmap them;
//! - it refuses every call outside the buffer path with a named
//!   `Unsupported`, and answers every RFC 0009 and RFC 0010 growth method with its own
//!   `Unsupported("probe growth")`, so a wrapper that kept the trait's
//!   defaults instead of forwarding would be caught.
//!
//! The fixture must pass on both hosts, in both recording directions.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gantry_host_api::command::{
    Barrier, BarrierTarget, BufferCopy, BufferFill, BufferRange, BufferTextureCopy, ClearColor,
    CommandListKind, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, Extent3,
    IndexBufferView, IndirectArgs, RenderPassDesc, RenderPassDescEx, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, TextureResolve, TextureSubresource, VertexBufferView,
    Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, Api, DeviceInfo, Features};
use gantry_host_api::execution::{
    GlobalBarrier, MemoryCopy, MemoryValue, ValueWait, ValueWrite, WaitCompare,
};
use gantry_host_api::handle::Id;
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx,
    MeshPipelineDesc, MeshPipelineDescEx, PrimitiveTopology, RasterState, RenderTargetState,
    RootSignatureDesc, RootSignatureDescEx, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, SubresourceRange, TextureAspect, TextureDesc, TextureUsage,
    TextureViewDesc,
};
use gantry_host_api::sparse::{TileMapping, TilePoolDesc, TileRegion};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc};
use gantry_host_api::trace::{
    Capability, Expect, Outcome, Pattern, Payload, RecordingHost, Report, Trace, TraceError,
    TraceOp, TracePlayer, fixture, sha256,
};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuAddress, GpuError,
    GpuResult, GraphicsPipelineId, HostGpu, MappedRange, QueryHeapId, RootSignatureId, SwapchainId,
    SwapchainInfo, TextureId, TextureViewId, TilePoolId, conformance,
};

/// How far the probe moves every handle index and generation from the mock's.
const SKEW: u32 = 1000;

/// The probe's refusal for anything outside the buffer path.
const BUFFER_PATH_ONLY: GpuError = GpuError::Unsupported("the probe hosts the buffer path only");

/// The probe's answer to every growth method.
const PROBE_GROWTH: GpuError = GpuError::Unsupported("probe growth");

struct Probe {
    mock: MockHost,
    adapter: AdapterInfo,
    features: Features,
    /// Every call the probe received, so a skip can prove nothing ran.
    calls: AtomicUsize,
    /// Windows mapped and not yet unmapped.
    live_windows: AtomicUsize,
    /// Growth methods that reached the probe, shared so a test can read it
    /// after the probe is boxed inside a wrapper.
    growth_calls: Arc<AtomicUsize>,
}

impl Probe {
    fn new() -> Self {
        let mock = MockHost::new();
        let features = *mock.features();
        Self {
            mock,
            adapter: AdapterInfo::new("Probe Adapter", 0x1234, 0x5678, Api::D3d12),
            features,
            calls: AtomicUsize::new(0),
            live_windows: AtomicUsize::new(0),
            growth_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn without_timeline_fences() -> Self {
        let mut probe = Self::new();
        probe.features.timeline_fences = false;
        probe
    }

    fn called(&self) {
        self.calls.fetch_add(1, Ordering::Relaxed);
    }

    fn grew(&self) -> GpuError {
        self.growth_calls.fetch_add(1, Ordering::Relaxed);
        PROBE_GROWTH
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    fn live_windows(&self) -> usize {
        self.live_windows.load(Ordering::Relaxed)
    }
}

/// The probe's handle for the mock's.
fn out<T>(id: Id<T>) -> Id<T> {
    Id::new(id.index() + SKEW, id.generation() + SKEW)
}

/// The mock's handle for the probe's. A handle the probe never minted maps to
/// one the mock never minted.
fn inn<T>(id: Id<T>) -> Id<T> {
    Id::new(
        id.index().wrapping_sub(SKEW),
        id.generation().wrapping_sub(SKEW),
    )
}

/// Another host's wording of the same refusal.
fn reword<T>(result: GpuResult<T>) -> GpuResult<T> {
    result.map_err(|error| match error {
        GpuError::InvalidArgument(_) => {
            GpuError::InvalidArgument("the probe refuses the arguments")
        }
        GpuError::Unsupported(_) => GpuError::Unsupported("the probe cannot express that"),
        other => other,
    })
}

impl HostGpu for Probe {
    fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter
    }

    fn device_info(&self) -> DeviceInfo {
        self.mock.device_info()
    }

    fn features(&self) -> &Features {
        &self.features
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.called();
        reword(self.mock.create_buffer(desc)).map(out)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.called();
        self.mock.destroy_buffer(inn(buffer));
    }

    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.called();
        reword(self.mock.buffer_desc(inn(buffer)))
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.called();
        reword(self.mock.buffer_address(inn(buffer)))
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.called();
        let result = reword(self.mock.map_buffer(inn(buffer), offset, size));
        if result.is_ok() {
            self.live_windows.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.called();
        self.live_windows.fetch_sub(1, Ordering::Relaxed);
        self.mock.unmap_buffer(range);
    }

    fn create_texture(&self, _: &TextureDesc) -> GpuResult<TextureId> {
        Err(BUFFER_PATH_ONLY)
    }

    fn destroy_texture(&self, _: TextureId) {}

    fn texture_desc(&self, _: TextureId) -> GpuResult<TextureDesc> {
        Err(BUFFER_PATH_ONLY)
    }

    fn create_texture_view(&self, _: &TextureViewDesc) -> GpuResult<TextureViewId> {
        Err(BUFFER_PATH_ONLY)
    }

    fn destroy_texture_view(&self, _: TextureViewId) {}

    fn create_descriptor_heap(&self, _: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        Err(BUFFER_PATH_ONLY)
    }

    fn destroy_descriptor_heap(&self, _: DescriptorHeapId) {}

    fn write_descriptors(&self, _: DescriptorHeapId, _: u32, _: &[Descriptor]) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn copy_descriptors(&self, _: &[DescriptorCopy]) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn descriptors_written(&self, _: DescriptorRange) {}

    fn create_root_signature(&self, _: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        Err(BUFFER_PATH_ONLY)
    }

    fn destroy_root_signature(&self, _: RootSignatureId) {}

    fn create_graphics_pipeline(
        &self,
        _: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        Err(BUFFER_PATH_ONLY)
    }

    fn destroy_graphics_pipeline(&self, _: GraphicsPipelineId) {}

    fn create_compute_pipeline(&self, _: &ComputePipelineDesc<'_>) -> GpuResult<ComputePipelineId> {
        Err(BUFFER_PATH_ONLY)
    }

    fn destroy_compute_pipeline(&self, _: ComputePipelineId) {}

    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.called();
        reword(self.mock.create_command_list(kind)).map(out)
    }

    fn destroy_command_list(&self, list: CommandListId) {
        self.called();
        self.mock.destroy_command_list(inn(list));
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.called();
        reword(self.mock.begin_command_list(inn(list)))
    }

    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.called();
        reword(self.mock.end_command_list(inn(list)))
    }

    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.called();
        reword(self.mock.reset_command_list(inn(list)))
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.called();
        let mut translated = Vec::with_capacity(barriers.len());
        for barrier in barriers {
            match barrier.target {
                BarrierTarget::Buffer(buffer) => {
                    translated.push(Barrier::buffer(inn(buffer), barrier.before, barrier.after))
                }
                _ => return Err(BUFFER_PATH_ONLY),
            }
        }
        reword(self.mock.barriers(inn(list), &translated))
    }

    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.called();
        let copy = BufferCopy::new(
            BufferRange::new(inn(copy.src.buffer), copy.src.offset, copy.src.size),
            inn(copy.dst_buffer),
            copy.dst_offset,
        );
        reword(self.mock.copy_buffer(inn(list), &copy))
    }

    fn copy_texture(&self, _: CommandListId, _: &TextureCopy) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn copy_buffer_to_texture(&self, _: CommandListId, _: &BufferTextureCopy) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn copy_texture_to_buffer(&self, _: CommandListId, _: &BufferTextureCopy) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn clear_render_target(
        &self,
        _: CommandListId,
        _: TextureViewId,
        _: [f32; 4],
    ) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn clear_depth_stencil(
        &self,
        _: CommandListId,
        _: TextureViewId,
        _: f32,
        _: u8,
    ) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn begin_render_pass(&self, _: CommandListId, _: &RenderPassDesc<'_>) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn end_render_pass(&self, _: CommandListId) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn set_viewports(&self, _: CommandListId, _: &[Viewport]) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn set_scissors(&self, _: CommandListId, _: &[ScissorRect]) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn bind_graphics_pipeline(&self, _: CommandListId, _: GraphicsPipelineId) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn bind_compute_pipeline(&self, _: CommandListId, _: ComputePipelineId) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn set_root_constants(&self, _: CommandListId, _: RootConstants<'_>) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn set_root_descriptor(&self, _: CommandListId, _: RootDescriptor) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn set_descriptor_table(&self, _: CommandListId, _: DescriptorTable<'_>) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn set_vertex_buffers(
        &self,
        _: CommandListId,
        _: u32,
        _: &[VertexBufferView],
    ) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn set_index_buffer(&self, _: CommandListId, _: IndexBufferView) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn draw(&self, _: CommandListId, _: DrawArgs) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn draw_indexed(&self, _: CommandListId, _: DrawIndexedArgs) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn dispatch(&self, _: CommandListId, _: DispatchArgs) -> GpuResult<()> {
        Err(BUFFER_PATH_ONLY)
    }

    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.called();
        reword(self.mock.create_fence(initial_value)).map(out)
    }

    fn destroy_fence(&self, fence: FenceId) {
        self.called();
        self.mock.destroy_fence(inn(fence));
    }

    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        self.called();
        reword(self.mock.fence_value(inn(fence)))
    }

    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.called();
        let lists: Vec<CommandListId> = desc.command_lists.iter().copied().map(inn).collect();
        let mut translated = SubmitDesc::new(&lists);
        if let Some(wait) = desc.wait {
            translated = translated.waiting_on(inn(wait.fence), wait.value);
        }
        if let Some(signal) = desc.signal {
            translated = translated.signalling(inn(signal.fence), signal.value);
        }
        reword(self.mock.submit(&translated))
    }

    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.called();
        reword(self.mock.wait_fence(inn(fence), value, timeout_ns))
    }

    fn wait_idle(&self) -> GpuResult<()> {
        self.called();
        reword(self.mock.wait_idle())
    }

    fn create_swapchain(&self, _: &SwapchainDesc) -> GpuResult<SwapchainId> {
        Err(BUFFER_PATH_ONLY)
    }

    fn destroy_swapchain(&self, _: SwapchainId) {}

    fn swapchain_info(&self, _: SwapchainId) -> GpuResult<SwapchainInfo> {
        Err(BUFFER_PATH_ONLY)
    }

    fn acquire_next_image(&self, _: SwapchainId, _: Option<u64>) -> GpuResult<AcquiredImage> {
        Err(BUFFER_PATH_ONLY)
    }

    fn present(&self, _: SwapchainId, _: AcquiredImage) -> GpuResult<PresentResult> {
        Err(BUFFER_PATH_ONLY)
    }

    fn resize_swapchain(&self, _: SwapchainId, _: u32, _: u32) -> GpuResult<SwapchainInfo> {
        Err(BUFFER_PATH_ONLY)
    }

    fn draw_indirect(&self, _: CommandListId, _: IndirectArgs) -> GpuResult<()> {
        Err(self.grew())
    }

    fn draw_indexed_indirect(&self, _: CommandListId, _: IndirectArgs) -> GpuResult<()> {
        Err(self.grew())
    }

    fn dispatch_indirect(&self, _: CommandListId, _: GpuAddress) -> GpuResult<()> {
        Err(self.grew())
    }

    fn create_query_heap(&self, _: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        Err(self.grew())
    }

    fn destroy_query_heap(&self, _: QueryHeapId) {
        self.grew();
    }

    fn reset_queries(&self, _: CommandListId, _: QueryRange) -> GpuResult<()> {
        Err(self.grew())
    }

    fn begin_query(&self, _: CommandListId, _: QueryHeapId, _: u32) -> GpuResult<()> {
        Err(self.grew())
    }

    fn end_query(&self, _: CommandListId, _: QueryHeapId, _: u32) -> GpuResult<()> {
        Err(self.grew())
    }

    fn resolve_queries(&self, _: CommandListId, _: QueryRange, _: GpuAddress) -> GpuResult<()> {
        Err(self.grew())
    }

    fn write_timestamp(&self, _: CommandListId, _: QueryHeapId, _: u32) -> GpuResult<()> {
        Err(self.grew())
    }

    fn create_mesh_pipeline(&self, _: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        Err(self.grew())
    }

    fn draw_mesh_tasks(&self, _: CommandListId, _: DispatchArgs) -> GpuResult<()> {
        Err(self.grew())
    }

    fn create_mesh_pipeline_ex(&self, _: &MeshPipelineDescEx<'_>) -> GpuResult<GraphicsPipelineId> {
        Err(self.grew())
    }

    fn draw_mesh_tasks_indirect(&self, _: CommandListId, _: IndirectArgs) -> GpuResult<()> {
        Err(self.grew())
    }

    fn create_reserved_buffer(&self, _: &BufferDesc) -> GpuResult<BufferId> {
        Err(self.grew())
    }

    fn create_reserved_texture(&self, _: &TextureDesc) -> GpuResult<TextureId> {
        Err(self.grew())
    }

    fn create_tile_pool(&self, _: &TilePoolDesc) -> GpuResult<TilePoolId> {
        Err(self.grew())
    }

    fn destroy_tile_pool(&self, _: TilePoolId) {
        self.grew();
    }

    fn update_tile_mappings(&self, _: &[TileMapping]) -> GpuResult<()> {
        Err(self.grew())
    }

    fn global_barriers(&self, _: CommandListId, _: &[GlobalBarrier]) -> GpuResult<()> {
        Err(self.grew())
    }

    fn copy_memory(&self, _: CommandListId, _: MemoryCopy) -> GpuResult<()> {
        Err(self.grew())
    }

    fn write_value(&self, _: CommandListId, _: ValueWrite) -> GpuResult<()> {
        Err(self.grew())
    }

    fn wait_value(&self, _: CommandListId, _: ValueWait) -> GpuResult<()> {
        Err(self.grew())
    }

    fn clear_depth_stencil_planes(
        &self,
        _: CommandListId,
        _: TextureViewId,
        _: Option<f32>,
        _: Option<u8>,
    ) -> GpuResult<()> {
        Err(self.grew())
    }

    fn create_root_signature_ex(&self, _: &RootSignatureDescEx<'_>) -> GpuResult<RootSignatureId> {
        Err(self.grew())
    }

    fn set_descriptor_heaps(&self, _: CommandListId, _: &[DescriptorHeapId]) -> GpuResult<()> {
        Err(self.grew())
    }

    fn set_stencil_reference(&self, _: CommandListId, _: u32) -> GpuResult<()> {
        Err(self.grew())
    }

    fn set_depth_bounds(&self, _: CommandListId, _: f32, _: f32) -> GpuResult<()> {
        Err(self.grew())
    }

    fn create_graphics_pipeline_ex(
        &self,
        _: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        Err(self.grew())
    }

    fn set_blend_factor(&self, _: CommandListId, _: [f32; 4]) -> GpuResult<()> {
        Err(self.grew())
    }

    fn begin_render_pass_ex(&self, _: CommandListId, _: &RenderPassDescEx<'_>) -> GpuResult<()> {
        Err(self.grew())
    }

    fn dispatch_indirect_ex(&self, _: CommandListId, _: IndirectArgs) -> GpuResult<()> {
        Err(self.grew())
    }

    fn resolve_texture(&self, _: CommandListId, _: &TextureResolve) -> GpuResult<()> {
        Err(self.grew())
    }

    fn fill_buffer(&self, _: CommandListId, _: &BufferFill) -> GpuResult<()> {
        Err(self.grew())
    }

    fn clear_color_texture(
        &self,
        _: CommandListId,
        _: TextureId,
        _: SubresourceRange,
        _: ClearColor,
    ) -> GpuResult<()> {
        Err(self.grew())
    }

    fn signal_fence(&self, _: FenceId, _: u64) -> GpuResult<()> {
        Err(self.grew())
    }
}

fn fixture() -> Trace {
    Trace::from_jsonl(fixture::BUFFER_COPY_JSONL).unwrap()
}

/// The JSONL with every refusal's reason replaced, and the source API fixed,
/// so two recordings can be compared on what the trace makes portable.
fn portable_text(trace: &Trace) -> String {
    let mut trace = trace.clone();
    trace.header.source_api = Api::Vulkan;
    let mut text = trace.to_jsonl();
    let key = "\"what\":\"";
    let mut from = 0;
    while let Some(found) = text[from..].find(key) {
        let start = from + found + key.len();
        let end = start + text[start..].find('"').unwrap();
        text.replace_range(start..end, "_");
        from = start;
    }
    text
}

#[test]
fn the_fixture_is_the_canonical_recording_on_the_mock() {
    let recorded = fixture::record_buffer_copy(Box::new(MockHost::new())).unwrap();
    assert_eq!(recorded.to_jsonl(), fixture::BUFFER_COPY_JSONL);
    assert_eq!(recorded, fixture());
}

#[test]
fn the_fixture_round_trips_byte_for_byte() {
    let trace = fixture();
    assert_eq!(trace.to_jsonl(), fixture::BUFFER_COPY_JSONL);
    assert_eq!(trace.ops.len(), 28);
    assert_eq!(fixture::BUFFER_COPY_JSONL.lines().count(), 29);
    assert!(!fixture::BUFFER_COPY_JSONL.contains('\r'));
    assert_eq!(trace.header.requires, [Capability::TimelineFences]);
}

#[test]
fn the_fixture_reads_back_exactly_the_pattern_it_wrote() {
    let trace = fixture();
    let pattern = Pattern::xorshift32(fixture::BUFFER_COPY_SEED, fixture::BUFFER_COPY_BYTES);
    let bytes = pattern.bytes();
    assert!(trace.ops.contains(&TraceOp::Write {
        buffer: 1,
        offset: 0,
        data: Payload::Pattern(pattern),
        outcome: Ok(()),
    }));
    let reads: Vec<&Outcome<Expect>> = trace
        .ops
        .iter()
        .filter_map(|op| match op {
            TraceOp::Read { outcome, .. } => Some(outcome),
            _ => None,
        })
        .collect();
    assert_eq!(
        reads,
        [
            &Ok(Expect::Sha256(sha256(&bytes))),
            &Ok(Expect::Hex(bytes[..16].to_vec())),
        ]
    );
    // The digest Python's hashlib gives for the same xorshift32 stream.
    assert!(fixture::BUFFER_COPY_JSONL.contains(
        r#""expect_sha256":"84c933f90e873ed2896871ef6e5e5c00f2a8ccf27267d0b7250f345dab137752""#
    ));
}

#[test]
fn the_probe_differs_from_the_mock_where_the_contract_allows() {
    let probe = Probe::new();
    let mock = MockHost::new();
    let desc = BufferDesc::new(16, BufferUsage::STAGING);
    let ours = probe.create_buffer(&desc).unwrap();
    assert_ne!(ours, mock.create_buffer(&desc).unwrap());
    assert!(ours.index() >= SKEW && ours.generation() >= SKEW);
    assert_eq!(probe.adapter_info().api, Api::D3d12);
    assert_eq!(
        probe.map_buffer(ours, 0, 16).err(),
        Some(GpuError::Unsupported("the probe cannot express that"))
    );
    assert!(!Probe::without_timeline_fences().features().timeline_fences);
}

#[test]
fn the_fixture_replays_on_the_mock_and_on_the_probe() {
    let trace = fixture();
    let player = TracePlayer::new(&trace).unwrap();
    assert_eq!(player.play(&MockHost::new()), Report::Pass { ops: 28 });
    assert_eq!(
        player.exact_reasons().play(&MockHost::new()),
        Report::Pass { ops: 28 }
    );
    let probe = Probe::new();
    assert_eq!(player.play(&probe), Report::Pass { ops: 28 });
    assert_eq!(probe.live_windows(), 0);

    // Exact reasons hold the probe to the mock's wording: the first reworded
    // refusal, mapping device-local memory on line 5, is the divergence.
    match player.exact_reasons().play(&Probe::new()) {
        Report::Fail(found) => {
            assert_eq!((found.index, found.line, found.op), (3, 5, "map_buffer"));
            assert_eq!(
                found.expected,
                r#"error unsupported "device-local memory is not mappable""#
            );
            assert_eq!(
                found.actual,
                r#"error unsupported "the probe cannot express that""#
            );
        }
        other => panic!("expected the reworded refusal to diverge, got {other:?}"),
    }
}

#[test]
fn a_trace_recorded_on_the_probe_replays_on_the_mock() {
    let recorded = fixture::record_buffer_copy(Box::new(Probe::new())).unwrap();
    assert_eq!(recorded.header.source_api, Api::D3d12);
    // The probe's handles and wording differ from the mock's; the logical ids,
    // outcomes, readbacks and fence values do not.
    assert_ne!(recorded, fixture());
    assert_eq!(portable_text(&recorded), portable_text(&fixture()));
    let player = TracePlayer::new(&recorded).unwrap();
    assert_eq!(player.play(&MockHost::new()), Report::Pass { ops: 28 });
    assert_eq!(player.play(&Probe::new()), Report::Pass { ops: 28 });
    // Its JSONL round-trips like the fixture's.
    assert_eq!(Trace::from_jsonl(&recorded.to_jsonl()).unwrap(), recorded);
}

#[test]
fn a_missing_capability_is_a_skip_and_never_a_pass() {
    let trace = fixture();
    let probe = Probe::without_timeline_fences();
    let report = TracePlayer::new(&trace).unwrap().play(&probe);
    assert_eq!(
        report,
        Report::Skip {
            missing: vec![Capability::TimelineFences]
        }
    );
    assert!(!report.passed());
    assert_eq!(probe.calls(), 0, "a skipped trace runs nothing");
}

#[test]
fn a_tampered_fixture_names_the_first_divergence() {
    let text = fixture::BUFFER_COPY_JSONL.replace(r#""expect_hex":"19"#, r#""expect_hex":"18"#);
    let trace = Trace::from_jsonl(&text).unwrap();
    match TracePlayer::new(&trace).unwrap().play(&Probe::new()) {
        Report::Fail(found) => {
            assert_eq!((found.line, found.op), (23, "read"));
            assert_eq!(
                found.to_string(),
                "line 23 (read): expected readback 18460c513e552ee03a8fb97bb5a88301 \
                 (byte 0 = 0x18), got readback 19460c513e552ee03a8fb97bb5a88301 (byte 0 = 0x19)"
            );
        }
        other => panic!("expected a divergence, got {other:?}"),
    }
}

#[test]
fn the_player_unmaps_every_window_it_mapped() {
    // A trace that ends with the readback window still mapped.
    let mut trace = fixture();
    let last_unmap = trace
        .ops
        .iter()
        .rposition(|op| matches!(op, TraceOp::Unmap { .. }))
        .unwrap();
    trace.ops.truncate(last_unmap);
    let probe = Probe::new();
    assert!(TracePlayer::new(&trace).unwrap().play(&probe).passed());
    assert_eq!(probe.live_windows(), 0);

    // A trace that diverges inside a window.
    let mut trace = fixture();
    for op in &mut trace.ops {
        if let TraceOp::Read { outcome, .. } = op {
            *outcome = Ok(Expect::Sha256([0; 32]));
        }
    }
    let probe = Probe::new();
    assert!(matches!(
        TracePlayer::new(&trace).unwrap().play(&probe),
        Report::Fail(_)
    ));
    assert_eq!(probe.live_windows(), 0);
}

#[test]
fn the_recording_host_forwards_the_whole_contract() {
    // The recorder is a faithful wrapper: the documented-contract oracle
    // passes through it. Those cases leave the buffer path, so the recording
    // itself is unrecordable, which is the point of the next assertion.
    conformance(|| Box::new(RecordingHost::new(Box::new(MockHost::new()))));
    let host = RecordingHost::new(Box::new(MockHost::new()));
    let _ = host.create_texture(&TextureDesc::texture_2d(
        4,
        4,
        Format::R8Unorm,
        TextureUsage::SAMPLED,
    ));
    assert!(matches!(host.trace(), Err(TraceError::Unrecordable { .. })));
}

#[test]
fn the_recording_host_forwards_every_growth_method() {
    // The probe answers each growth method with its own refusal; the trait's
    // default would name the capability instead.
    let probe = Probe::new();
    let grown = Arc::clone(&probe.growth_calls);
    let host = RecordingHost::new(Box::new(probe));
    let list = CommandListId::new(0, 0);
    let heap = QueryHeapId::new(0, 0);
    let range = QueryRange::new(heap, 0, 1);
    let spirv: &[u32] = &[0x0723_0203];
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let mesh = MeshPipelineDesc {
        root_signature: RootSignatureId::new(0, 0),
        task: None,
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(spirv), "ms"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(spirv), "ps"),
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let graphics = GraphicsPipelineDesc {
        root_signature: RootSignatureId::new(0, 0),
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(spirv), "vs"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(spirv), "ps"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let buffer = BufferDesc::new(1 << 16, BufferUsage::STAGING);
    let texture = TextureDesc::texture_2d(64, 64, Format::R8Unorm, TextureUsage::SAMPLED);
    let refusals = [
        host.draw_indirect(list, IndirectArgs::draws(0, 1)),
        host.draw_indexed_indirect(list, IndirectArgs::indexed_draws(0, 1)),
        host.dispatch_indirect(list, 0),
        host.create_query_heap(&QueryHeapDesc::new(QueryKind::Timestamp, 1))
            .map(drop),
        host.reset_queries(list, range),
        host.begin_query(list, heap, 0),
        host.end_query(list, heap, 0),
        host.resolve_queries(list, range, 0),
        host.write_timestamp(list, heap, 0),
        host.create_mesh_pipeline(&mesh).map(drop),
        host.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1)),
        host.create_mesh_pipeline_ex(&MeshPipelineDescEx::new(mesh).with_subgroup_size(64))
            .map(drop),
        host.draw_mesh_tasks_indirect(list, IndirectArgs::mesh_draws(0, 1)),
        host.create_reserved_buffer(&buffer).map(drop),
        host.create_reserved_texture(&texture).map(drop),
        host.create_tile_pool(&TilePoolDesc::new(1)).map(drop),
        host.update_tile_mappings(&[TileMapping::unmap(TileRegion::buffer(
            BufferId::new(0, 0),
            0,
            1,
        ))]),
        host.global_barriers(list, &[GlobalBarrier::FULL]),
        host.copy_memory(list, MemoryCopy::new(0, 64, 16)),
        host.write_value(list, ValueWrite::new(0, MemoryValue::U32(1))),
        host.wait_value(
            list,
            ValueWait::new(0, MemoryValue::U64(1), WaitCompare::Equal),
        ),
        host.clear_depth_stencil_planes(list, TextureViewId::new(0, 0), Some(1.0), None),
        host.create_root_signature_ex(&RootSignatureDescEx::new(&[]))
            .map(drop),
        host.set_descriptor_heaps(list, &[]),
        host.set_stencil_reference(list, 1),
        host.set_depth_bounds(list, 0.25, 0.75),
        host.create_graphics_pipeline_ex(&GraphicsPipelineDescEx::new(graphics))
            .map(drop),
        host.set_blend_factor(list, [1.0, 0.5, 0.25, 1.0]),
        host.begin_render_pass_ex(list, &RenderPassDescEx::new(&[])),
        host.dispatch_indirect_ex(list, IndirectArgs::dispatches(0, 1, 12)),
        host.resolve_texture(
            list,
            &TextureResolve::new(
                TextureSubresource::whole(TextureId::new(0, 0), TextureAspect::Color),
                TextureSubresource::whole(TextureId::new(1, 0), TextureAspect::Color),
                Extent3::texture_2d(4, 4),
            ),
        ),
        host.fill_buffer(list, &BufferFill::whole(BufferId::new(0, 0), 16, 0)),
        host.clear_color_texture(
            list,
            TextureId::new(0, 0),
            SubresourceRange::single(TextureAspect::Color),
            ClearColor::Float([0.0; 4]),
        ),
        host.signal_fence(FenceId::new(0, 0), 1),
    ];
    for refusal in refusals {
        assert_eq!(refusal, Err(PROBE_GROWTH));
    }
    host.destroy_query_heap(heap);
    host.destroy_tile_pool(TilePoolId::new(0, 0));
    assert!(matches!(
        host.trace(),
        Err(TraceError::Unrecordable {
            call: "draw_indirect",
            ..
        })
    ));
    assert_eq!(
        grown.load(Ordering::Relaxed),
        36,
        "every growth method reached the probe"
    );
}
