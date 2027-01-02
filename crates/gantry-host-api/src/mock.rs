//! A device-free reference [`HostGpu`], used by this crate's conformance tests
//! and available to adapters as a second implementation of the contract.
//!
//! The mock validates what it can without a GPU: handle generations, buffer
//! ranges, descriptor kinds and ranges, view windows, list recording state and
//! submission order. It executes buffer copies at [`HostGpu::submit`] time, so
//! the map/fill/copy/submit/wait/read-back lifecycle is exercised for real,
//! just on CPU memory.
//!
//! It is not a renderer: draws, dispatches and barriers are recorded and
//! accepted but do nothing, and every texture is metadata only. That is enough
//! to prove object safety and the boot/menu call sequence, and it is exactly
//! what the crate's tests need.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::command::{
    Barrier, BarrierTarget, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, DrawArgs, DrawIndexedArgs, Extent3, FenceSignal, FenceWait, IndexBufferView,
    LoadOp, Rect, RenderPassDesc, RootConstants, RootDescriptor, ScissorRect, SubmitDesc,
    TextureCopy, TextureSubresource, VertexBufferView, Viewport,
};
use crate::descriptor::{
    AddressMode, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    SamplerDesc, TextureViewSlots,
};
use crate::device::{A8Support, AdapterInfo, Api, DeviceInfo, Features};
use crate::error::{GpuError, GpuResult};
use crate::handle::{
    BufferId, BufferTag, CommandListId, CommandListTag, ComputePipelineId, ComputePipelineTag,
    DescriptorHeapId, DescriptorHeapTag, FenceId, FenceTag, GraphicsPipelineId,
    GraphicsPipelineTag, RootSignatureId, RootSignatureTag, SwapchainId, SwapchainTag, TextureId,
    TextureTag, TextureViewId, TextureViewTag, TilePoolId,
};
use crate::host::HostGpu;
use crate::loss::{BufferAddressRange, BufferAddressRanges};
use crate::pipeline::{
    BlendState, ColorWriteMask, ComputePipelineDesc, ConservativeRaster, GraphicsPipelineDesc,
    PrimitiveTopology, RootSignatureDesc, ShaderStage, StencilFaceState, StencilOp, StencilState,
    TableRange,
};
use crate::resource::{
    BufferDesc, Format, GpuAddress, HostToken, MappedRange, MemoryClass, ResourceState,
    TextureAspect, TextureDesc, TextureDimension, TextureUsage, TextureViewDesc,
    TextureViewDimension, aspect_compatible, copy_compatible, format_compatible,
};
use crate::sparse::{SparseMemoryStats, TextureTiling, TileMapping, TilePoolDesc};
use crate::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

mod reserved;
mod slots;
#[cfg(test)]
mod tests;

use slots::{Slot, SlotKind, get, mint, peek, release};

const fn mock_buffer_address(index: u32) -> u64 {
    0x1000_0000 + index as u64 * 0x1_0000
}

/// A host that runs entirely on the CPU.
pub struct MockHost {
    adapter: AdapterInfo,
    device: DeviceInfo,
    features: Features,
    /// The identity every range this host mints carries, and the only identity
    /// its `unmap_buffer` accepts. `BufferId`s are slot indices and collide
    /// across hosts, so this is what keeps one host's unmap from clearing
    /// another host's mapping.
    token: HostToken,
    buffer_address_gen: AtomicU64,
    state: Mutex<State>,
    /// Wakes a `wait_fence` when a submission advances a fence.
    progress: Condvar,
}

/// Process-wide source of [`HostToken`]s, so two live hosts never share one.
static NEXT_HOST_TOKEN: AtomicU64 = AtomicU64::new(1);

impl MockHost {
    /// A host with a fixed adapter report and no resources.
    pub fn new() -> Self {
        Self {
            adapter: AdapterInfo::new("Mock Adapter", 0x0000_0000, 0x0000_0000, Api::Vulkan),
            device: DeviceInfo {
                api_version: (1, 3),
                driver_version: (0, 0),
                unified_memory: true,
                memory_budget: 256 << 20,
            },
            features: Features {
                descriptor_buffers: true,
                dynamic_rendering: true,
                max_texture_2d: 8192,
                max_texture_3d: 2048,
                max_array_layers: 16,
                max_mip_levels: 14,
                max_buffer_bytes: 1 << 30,
                max_root_constants_dwords: 64,
                max_descriptor_heap_size: 4096,
                max_vertex_buffers: 8,
                // The mock implements no RFC 0009 growth capability: it
                // reports each one absent and inherits every default method's
                // named `Unsupported`.
                indirect_draws: false,
                queries: false,
                timestamps: false,
                timestamp_frequency: 0,
                mesh_shaders: false,
                sparse_resources: false,
                global_barriers: false,
                memory_commands: false,
                value_waits: false,
                // RFC 0011: the mock stores no texels and has no storage
                // convention, so every colour usage is native and the
                // fallback never applies. It is the device-free reference
                // for D3D12's `A8_UNORM` rows.
                a8: A8Support {
                    native: TextureUsage {
                        sampled: true,
                        render_target: true,
                        depth_stencil: false,
                        unordered_access: true,
                        copy_source: true,
                        copy_dest: true,
                    },
                    fallback: false,
                },
                texture_compression_bc: true,
                selective_depth_stencil_clears: false,
                sampler_mirror_once: false,
                // RFC 0012 section 17: the mock implements no extended
                // sampler; `Descriptor::SamplerEx` and the default
                // `create_root_signature_ex` answer `Unsupported`.
                extended_samplers: false,
                sampler_reduction: false,
                sampler_custom_border_colors: false,
                max_custom_border_colors: 0,
                // RFC 0013 section 9.5: the mock opts in to nothing. A
                // signature with a heap root and `set_descriptor_heaps` answer
                // `Unsupported("descriptor heap roots")`.
                descriptor_heap_roots: false,
                // The mock records a pipeline's stencil state but, opting in
                // to nothing, has no `set_stencil_reference`: it answers
                // `Unsupported("stencil reference")`.
                stencil_reference: false,
                // Likewise it records a pipeline's depth bounds test but has
                // no `set_depth_bounds`: `Unsupported("depth bounds")`.
                depth_bounds: false,
                // Conservative rasterization is a pipeline value the flag
                // gates: the mock refuses a pipeline that asks for it.
                conservative_rasterization: false,
                // Fragment shader barycentrics: the mock opts in to nothing.
                fragment_shader_barycentric: false,
                // RFC 0012 section 8: MockHost opts in to typed buffer views
                // and enforces the shared rows 1-9, as for texture_compression_bc.
                typed_buffer_views: true,
                buffer_counters: true,
                transfer_clears_and_resolve: false,
                shader_signed_zero_inf_nan_preserve_float32: false,
                shader_denorm_flush_to_zero_float32: false,
                device_host_coherent_buffers: false,
                device_host_coherent_heap_bytes: 0,
                concurrent_descriptor_writes: true,
                ..Features::minimal()
            },
            token: HostToken::new(NEXT_HOST_TOKEN.fetch_add(1, Ordering::Relaxed)),
            buffer_address_gen: AtomicU64::new(0),
            state: Mutex::new(State::default()),
            progress: Condvar::new(),
        }
    }

    /// Enable [`MemoryClass::DeviceHostCoherent`] with the reported heap size
    /// in bytes. Passing `0` leaves the capability disabled.
    pub fn with_device_host_coherent(mut self, heap_bytes: u64) -> Self {
        self.features.device_host_coherent_buffers = heap_bytes > 0;
        self.features.device_host_coherent_heap_bytes = heap_bytes;
        self
    }

    /// How many times [`HostGpu::descriptors_written`] has flushed `heap`.
    ///
    /// A descriptor heap must be flushed before a draw reads it; this is the
    /// mock's observable form of that notification.
    pub fn descriptor_flushes(&self, heap: DescriptorHeapId) -> GpuResult<u32> {
        let mut state = self.lock();
        Ok(get(&mut state.heaps, heap)?.flushes)
    }

    /// How many submissions this host has accepted: one per successful
    /// [`HostGpu::submit`], however many command lists it carried.
    pub fn submissions(&self) -> u64 {
        self.lock().submissions
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // A panic in a test must not turn every later call into a poison error;
        // the mock's state is plain data and has no invariant a panic can break.
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn bump_buffer_address_gen(&self, state: &mut State) {
        state.buffer_address_gen = state.buffer_address_gen.wrapping_add(1);
        self.buffer_address_gen
            .store(state.buffer_address_gen, Ordering::Release);
    }

    fn make_texture(state: &mut State, desc: TextureDesc) -> TextureId {
        mint::<TextureTag>(&mut state.textures, MockTexture { desc })
    }

    fn make_swapchain_image(
        state: &mut State,
        width: u32,
        height: u32,
        format: crate::resource::Format,
    ) -> TextureId {
        let texture = TextureDesc {
            memory: MemoryClass::Device,
            initial_state: ResourceState::Present,
            ..TextureDesc::texture_2d(
                width.max(1),
                height.max(1),
                format,
                TextureUsage::RENDER_TARGET,
            )
        };
        Self::make_texture(state, texture)
    }
}

impl Default for MockHost {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Default)]
struct State {
    buffers: Vec<Slot<MockBuffer>>,
    buffer_address_gen: u64,
    textures: Vec<Slot<MockTexture>>,
    views: Vec<Slot<MockView>>,
    heaps: Vec<Slot<MockHeap>>,
    signatures: Vec<Slot<MockSignature>>,
    graphics: Vec<Slot<MockGraphics>>,
    compute: Vec<Slot<MockCompute>>,
    lists: Vec<Slot<MockList>>,
    fences: Vec<Slot<MockFence>>,
    swapchains: Vec<Slot<MockSwapchain>>,
    submissions: u64,
    sparse: reserved::Sparse,
}

/// The aspect a view named, for checking it against the role it is used in.
/// Whether a sampler asks for [`AddressMode::MirrorOnce`] on any axis, which a
/// host without [`Features::sampler_mirror_once`] refuses.
fn uses_mirror_once(desc: &SamplerDesc) -> bool {
    [desc.address_u, desc.address_v, desc.address_w].contains(&AddressMode::MirrorOnce)
}

fn view_aspect(state: &State, view: TextureViewId) -> GpuResult<TextureAspect> {
    Ok(peek(&state.views, view)?.desc.aspect)
}

/// Whether the aspect can back a depth/stencil attachment.
fn is_depth_aspect(aspect: TextureAspect) -> bool {
    matches!(aspect, TextureAspect::Depth | TextureAspect::DepthStencil)
}

/// The description of the texture a view names.
fn view_texture(state: &State, view: TextureViewId) -> GpuResult<TextureDesc> {
    let view = peek(&state.views, view)?;
    Ok(peek(&state.textures, view.desc.texture)?.desc)
}

/// Whether a view's own format is sRGB (a storage record has none).
fn view_is_srgb(state: &State, view: TextureViewId) -> GpuResult<bool> {
    Ok(peek(&state.views, view)?.desc.format.is_srgb())
}

/// The sample count of the texture a view names.
fn view_sample_count(state: &State, view: TextureViewId) -> GpuResult<u32> {
    let view = peek(&state.views, view)?;
    Ok(peek(&state.textures, view.desc.texture)?.desc.sample_count)
}

/// The extent of the mip a view names.
fn view_mip_extent(state: &State, view: TextureViewId) -> GpuResult<(u32, u32)> {
    let view = peek(&state.views, view)?;
    let texture = peek(&state.textures, view.desc.texture)?;
    let (width, height, _) = texture.desc.mip_extent(view.desc.base_mip);
    Ok((width, height))
}

/// Validate a buffer copy without recording it: both handles, both ranges, no
/// overlap and no live mapping. Submission uses the same check before it takes
/// a list's operations, so a refused submission does not lose them.
fn validate_buffer_copy(slots: &[Slot<MockBuffer>], copy: &BufferCopy) -> GpuResult<()> {
    let src = peek(slots, copy.src.buffer)?;
    if src.mapped.is_some() {
        return Err(GpuError::InvalidArgument("source buffer is mapped"));
    }
    if !src.desc.usage.copy_source {
        return Err(GpuError::InvalidArgument(
            "source buffer is not a copy source",
        ));
    }
    if !crate::command::buffer_range_valid(&copy.src, src.desc.size) {
        return Err(GpuError::OutOfRange);
    }
    let dst = peek(slots, copy.dst_buffer)?;
    if dst.mapped.is_some() {
        return Err(GpuError::InvalidArgument("destination buffer is mapped"));
    }
    if !dst.desc.usage.copy_dest {
        return Err(GpuError::InvalidArgument(
            "destination buffer is not a copy destination",
        ));
    }
    if !crate::command::buffer_range_valid(&copy.dst(), dst.desc.size) {
        return Err(GpuError::OutOfRange);
    }
    if copy.overlaps() {
        return Err(GpuError::InvalidArgument("overlapping buffer copy"));
    }
    Ok(())
}

/// Whether a view's shape is one its texture can present.
///
/// A 1D texture presents a single layer (`D1`) or an array (`D1Array`).
/// A 2D texture may present a single layer, an array, a cube (six layers) or a
/// cube array (whole groups of six); a 3D texture presents its volume as `D3`
/// or one slice as `D2`. Anything else — a cube over one layer, a `D3` view of
/// a flat texture — is a shape the texture does not have.
fn view_dimension_compatible(texture: &TextureDesc, view: &TextureViewDesc) -> bool {
    match (texture.dimension, view.dimension) {
        (TextureDimension::D1, TextureViewDimension::D1) => view.layer_count == 1,
        (TextureDimension::D1, TextureViewDimension::D1Array) => view.layer_count >= 1,
        (TextureDimension::D1, _) => false,
        (TextureDimension::D3, TextureViewDimension::D3)
        | (TextureDimension::D3, TextureViewDimension::D2) => view.layer_count == 1,
        (TextureDimension::D3, _) => false,
        (TextureDimension::D2, TextureViewDimension::D2) => view.layer_count == 1,
        (TextureDimension::D2, TextureViewDimension::D2Array) => view.layer_count >= 1,
        (TextureDimension::D2, TextureViewDimension::Cube) => {
            view.layer_count == 6 && view.base_layer % 6 == 0 && texture.width == texture.height
        }
        (TextureDimension::D2, TextureViewDimension::CubeArray) => {
            view.layer_count >= 6
                && view.layer_count % 6 == 0
                && view.base_layer % 6 == 0
                && texture.width == texture.height
        }
        (
            TextureDimension::D2,
            TextureViewDimension::D1 | TextureViewDimension::D1Array | TextureViewDimension::D3,
        ) => false,
    }
}

/// Whether a texture copy reads and writes the same texels of one texture.
///
/// A copy is refused when the two windows name a common mip and layer and
/// their offset-plus-extent boxes intersect on every axis; an adjacent box
/// that merely touches the edge does not overlap.
fn texture_copy_overlaps(copy: &TextureCopy) -> bool {
    if !copy.src.texture.is(copy.dst.texture) {
        return false;
    }
    let src = copy.src.subresource;
    let dst = copy.dst.subresource;
    let mips_overlap = src.mips().start.max(dst.mips().start) < src.mips().end.min(dst.mips().end);
    let layers_overlap =
        src.layers().start.max(dst.layers().start) < src.layers().end.min(dst.layers().end);
    if !mips_overlap || !layers_overlap {
        return false;
    }
    let overlaps = |a: u32, b: u32, len: u32| {
        let a_end = a.saturating_add(len);
        let b_end = b.saturating_add(len);
        a < b_end && b < a_end
    };
    overlaps(copy.src.offset.x, copy.dst.offset.x, copy.extent.width)
        && overlaps(copy.src.offset.y, copy.dst.offset.y, copy.extent.height)
        && overlaps(copy.src.offset.z, copy.dst.offset.z, copy.extent.depth)
}

/// Validate that `window`'s mip/layer range exists in its texture and that
/// `offset + extent` stays inside every mip it names.
fn validate_texture_window(
    slots: &[Slot<MockTexture>],
    window: &TextureSubresource,
    extent: Extent3,
) -> GpuResult<()> {
    let desc = peek(slots, window.texture)?.desc;
    let range = window.subresource;
    if !aspect_compatible(desc.format, range.aspect) {
        return Err(GpuError::InvalidArgument(
            "aspect does not match the format",
        ));
    }
    if range.mip_count == 0 || range.layer_count == 0 {
        return Err(GpuError::InvalidArgument("empty subresource window"));
    }
    if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
        return Err(GpuError::InvalidArgument("zero copy extent"));
    }
    let mip_end = range
        .base_mip
        .checked_add(range.mip_count)
        .ok_or(GpuError::OutOfRange)?;
    let layer_end = range
        .base_layer
        .checked_add(range.layer_count)
        .ok_or(GpuError::OutOfRange)?;
    if mip_end > desc.mip_levels || layer_end > desc.array_layers {
        return Err(GpuError::OutOfRange);
    }
    let (bw, bh) = desc.format.block_extent();
    if window.offset.x % bw != 0 || window.offset.y % bh != 0 {
        return Err(GpuError::InvalidArgument(
            "block-compressed copy offset is not block-aligned",
        ));
    }
    for level in range.mips() {
        let (width, height, depth) = desc.mip_extent(level);
        let overflows = |offset: u32, size: u32, limit: u32| {
            offset.checked_add(size).is_none_or(|end| end > limit)
        };
        if overflows(window.offset.x, extent.width, width)
            || overflows(window.offset.y, extent.height, height)
            || overflows(window.offset.z, extent.depth, depth)
        {
            return Err(GpuError::OutOfRange);
        }
        if bw > 1
            && ((extent.width % bw != 0 && window.offset.x + extent.width != width)
                || (extent.height % bh != 0 && window.offset.y + extent.height != height))
        {
            return Err(GpuError::InvalidArgument(
                "block-compressed copy extent is not block-aligned",
            ));
        }
    }
    Ok(())
}

/// Validate the destination subresource window of a texture copy, scaling
/// `extent` (always given in source texels) when `src_format` and `dst.format`
/// have differing block extents (4×4 compressed <-> 1×1 uncompressed).
fn validate_copy_dst_window(
    slots: &[Slot<MockTexture>],
    src_format: Format,
    window: &TextureSubresource,
    extent: Extent3,
) -> GpuResult<()> {
    let dst = peek(slots, window.texture)?.desc;
    let (src_bw, src_bh) = src_format.block_extent();
    let (dst_bw, dst_bh) = dst.format.block_extent();
    if (src_bw, src_bh) == (dst_bw, dst_bh) {
        return validate_texture_window(slots, window, extent);
    }
    if src_bw > 1 && dst_bw == 1 {
        let dst_extent = Extent3::new(
            extent.width.div_ceil(src_bw),
            extent.height.div_ceil(src_bh),
            extent.depth,
        );
        return validate_texture_window(slots, window, dst_extent);
    }
    let range = window.subresource;
    if !aspect_compatible(dst.format, range.aspect) {
        return Err(GpuError::InvalidArgument(
            "aspect does not match the format",
        ));
    }
    if range.mip_count == 0 || range.layer_count == 0 {
        return Err(GpuError::InvalidArgument("empty subresource window"));
    }
    if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
        return Err(GpuError::InvalidArgument("zero copy extent"));
    }
    let mip_end = range
        .base_mip
        .checked_add(range.mip_count)
        .ok_or(GpuError::OutOfRange)?;
    let layer_end = range
        .base_layer
        .checked_add(range.layer_count)
        .ok_or(GpuError::OutOfRange)?;
    if mip_end > dst.mip_levels || layer_end > dst.array_layers {
        return Err(GpuError::OutOfRange);
    }
    if window.offset.x % dst_bw != 0 || window.offset.y % dst_bh != 0 {
        return Err(GpuError::InvalidArgument(
            "block-compressed copy offset is not block-aligned",
        ));
    }
    let (ox, oy) = (window.offset.x / dst_bw, window.offset.y / dst_bh);
    let overflows =
        |offset: u32, size: u32, limit: u32| offset.checked_add(size).is_none_or(|end| end > limit);
    for level in range.mips() {
        let (width, height, depth) = dst.mip_extent(level);
        if overflows(ox, extent.width, width.div_ceil(dst_bw))
            || overflows(oy, extent.height, height.div_ceil(dst_bh))
            || overflows(window.offset.z, extent.depth, depth)
        {
            return Err(GpuError::OutOfRange);
        }
    }
    Ok(())
}

struct MockBuffer {
    desc: BufferDesc,
    data: Vec<u8>,
    mapped: Option<(u64, u64)>,
    /// Set by `destroy_buffer` on a mapped buffer; the release happens when
    /// the mapping ends, so the window's address stays valid.
    destroy_on_unmap: bool,
}

struct MockTexture {
    desc: TextureDesc,
}

struct MockView {
    desc: TextureViewDesc,
}

struct MockHeap {
    kind: DescriptorKind,
    count: u32,
    shader_visible: bool,
    slots: Vec<Option<Descriptor>>,
    flushes: u32,
}

#[derive(Clone)]
enum MockRootParameter {
    Constants(u32),
    Cbv,
    Srv,
    Uav,
    Table(Vec<TableRange>),
}

struct MockSignature {
    parameters: Vec<MockRootParameter>,
}

struct MockGraphics {
    sample_count: u32,
    color_formats: Vec<Format>,
    #[cfg_attr(not(test), allow(dead_code))]
    blends: Vec<BlendState>,
    #[cfg_attr(not(test), allow(dead_code))]
    write_masks: Vec<ColorWriteMask>,
    depth_format: Option<Format>,
    #[cfg_attr(not(test), allow(dead_code))]
    stencil: Option<StencilState>,
    #[cfg_attr(not(test), allow(dead_code))]
    depth_bounds_test: bool,
    writes_depth: bool,
    writes_stencil: bool,
    root_signature: RootSignatureId,
}

fn stencil_face_writes(face: StencilFaceState) -> bool {
    face.fail != StencilOp::Keep
        || face.pass != StencilOp::Keep
        || face.depth_fail != StencilOp::Keep
}

fn pipeline_writes_stencil(
    depth_format: Option<Format>,
    depth: &crate::pipeline::DepthState,
) -> bool {
    depth_format.is_some_and(Format::has_stencil)
        && depth.stencil.is_some_and(|s| {
            s.write_mask != 0 && (stencil_face_writes(s.front) || stencil_face_writes(s.back))
        })
}

struct MockCompute {
    root_signature: RootSignatureId,
}

struct MockFence {
    value: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveRoot {
    Graphics,
    Compute,
}

struct MockList {
    kind: CommandListKind,
    state: ListState,
    ops: Vec<Op>,
    /// The view bound by the last `set_index_buffer` in this recording, if
    /// any; `draw_indexed` bounds its `first_index + index_count` against it.
    index_buffer: Option<IndexBufferView>,
    /// Whether a render pass is open between `begin_render_pass` and
    /// `end_render_pass`; a list cannot close with one still open.
    in_pass: bool,
    /// The graphics pipeline bound for subsequent draws, if any.
    graphics_pipeline: Option<GraphicsPipelineId>,
    /// The root signature of the bound graphics pipeline, if any.
    graphics_signature: Option<RootSignatureId>,
    /// The compute pipeline bound for subsequent dispatches, if any.
    compute_pipeline: Option<ComputePipelineId>,
    /// The root signature of the bound compute pipeline, if any.
    compute_signature: Option<RootSignatureId>,
    /// Which root state untyped `set_root_*` / `set_descriptor_table` mutate.
    active_root: Option<ActiveRoot>,
    /// The sample count shared by the open pass's attachments, if one is open.
    pass_samples: Option<u32>,
    /// The open pass's colour attachment formats, in order.
    pass_colors: Vec<Format>,
    /// The open pass's depth attachment format, if it has one.
    pass_depth: Option<Format>,
    /// Whether the open pass's depth attachment is read-only.
    pass_depth_read_only: bool,
    pass_stencil_read_only: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ListState {
    Closed,
    Recording,
    Ready,
}

enum Op {
    CopyBuffer(BufferCopy),
    Recorded,
}

struct MockSwapchain {
    info: SwapchainInfo,
    images: Vec<TextureId>,
    next: u32,
    /// The image handed out by `acquire_next_image` and not yet presented.
    outstanding: Option<u32>,
}

impl HostGpu for MockHost {
    fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter
    }

    fn device_info(&self) -> DeviceInfo {
        self.device
    }

    fn features(&self) -> &Features {
        &self.features
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        if desc.size == 0 {
            return Err(GpuError::InvalidArgument("zero-size buffer"));
        }
        if desc.size > self.features.max_buffer_bytes {
            return Err(GpuError::OutOfMemory);
        }
        if !desc.usage.any() {
            return Err(GpuError::InvalidArgument("buffer has no usage"));
        }
        if desc.memory == MemoryClass::DeviceHostCoherent
            && !self.features.device_host_coherent_buffers
        {
            return Err(GpuError::Unsupported(
                "device-local host-coherent memory unavailable",
            ));
        }
        let mut state = self.lock();
        let id = mint::<BufferTag>(
            &mut state.buffers,
            MockBuffer {
                desc: *desc,
                data: vec![0u8; desc.size as usize],
                mapped: None,
                destroy_on_unmap: false,
            },
        );
        self.bump_buffer_address_gen(&mut state);
        Ok(id)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        let mut state = self.lock();
        // A mapped buffer's storage must outlive the mapping: keep the slot
        // (and its bytes) and let `unmap_buffer` free it.
        if let Ok(slot) = get(&mut state.buffers, buffer)
            && slot.mapped.is_some()
        {
            slot.destroy_on_unmap = true;
            return;
        }
        if release(&mut state.buffers, buffer) {
            self.bump_buffer_address_gen(&mut state);
        }
    }

    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        Ok(get(&mut self.lock().buffers, buffer)?.desc)
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        let mut state = self.lock();
        get(&mut state.buffers, buffer)?;
        // A stable, slot-derived address: enough for descriptor tests, and it
        // never looks like a host pointer.
        Ok(mock_buffer_address(buffer.index()))
    }

    fn buffer_address_generation(&self) -> Option<u64> {
        Some(self.buffer_address_gen.load(Ordering::Acquire))
    }

    fn buffer_address_ranges(&self) -> BufferAddressRanges {
        let state = self.lock();
        let ranges = state
            .buffers
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                let buf = slot.value.as_ref()?;
                Some(BufferAddressRange {
                    base: mock_buffer_address(index as u32),
                    size: buf.desc.size,
                })
            })
            .collect();
        BufferAddressRanges {
            generation: state.buffer_address_gen,
            ranges,
        }
    }

    fn buffer_host_ptr(&self, buffer: BufferId) -> GpuResult<*mut u8> {
        let mut state = self.lock();
        let slot = get(&mut state.buffers, buffer)?;
        if !slot.desc.memory.is_host_visible() {
            return Err(GpuError::Unsupported("device-local memory is not mappable"));
        }
        Ok(slot.data.as_mut_ptr())
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        if size == 0 {
            return Err(GpuError::InvalidArgument("zero-size mapping"));
        }
        let mut state = self.lock();
        let slot = get(&mut state.buffers, buffer)?;
        if !slot.desc.memory.is_host_visible() {
            return Err(GpuError::Unsupported("device-local memory is not mappable"));
        }
        let end = offset.checked_add(size).ok_or(GpuError::OutOfRange)?;
        if end > slot.desc.size {
            return Err(GpuError::OutOfRange);
        }
        if slot.mapped.is_some() {
            return Err(GpuError::InvalidArgument("buffer is already mapped"));
        }
        slot.mapped = Some((offset, size));
        let address = slot.data.as_ptr() as usize + offset as usize;
        // SAFETY: `data` is a live allocation of `desc.size` bytes; its heap
        // buffer does not move when the slot vector grows. Device-side writes
        // into a mapped buffer are refused, so no `&mut` aliases the window,
        // and `offset + size` was checked above. The token is this host's, so
        // only this host's `unmap_buffer` can end the mapping.
        Ok(unsafe { MappedRange::new(buffer, offset, size, address, self.token) })
    }

    fn unmap_buffer(&self, range: MappedRange<'_>) {
        // A range minted by another host names that host's slot, not this
        // one's, even when the two `BufferId`s are equal. Ignore it so the
        // colliding binding here keeps its state and its storage.
        if range.host() != self.token {
            return;
        }
        let mut state = self.lock();
        let mut release_now = false;
        if let Ok(slot) = get(&mut state.buffers, range.buffer())
            && slot.mapped == Some((range.offset(), range.len()))
        {
            slot.mapped = None;
            release_now = slot.destroy_on_unmap;
        }
        if release_now && release(&mut state.buffers, range.buffer()) {
            self.bump_buffer_address_gen(&mut state);
        }
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        validate_texture(&self.features, desc)?;
        Ok(Self::make_texture(&mut self.lock(), *desc))
    }

    fn destroy_texture(&self, texture: TextureId) {
        release_texture(&mut self.lock(), texture);
    }

    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.reserved_create(desc)
    }

    fn texture_tiling(&self, texture: TextureId) -> GpuResult<TextureTiling> {
        self.reserved_tiling(texture)
    }

    fn create_tile_pool(&self, desc: &TilePoolDesc) -> GpuResult<TilePoolId> {
        self.pool_create(desc)
    }

    fn destroy_tile_pool(&self, pool: TilePoolId) {
        self.pool_destroy(pool);
    }

    fn update_tile_mappings(&self, mappings: &[TileMapping]) -> GpuResult<()> {
        self.map_tiles(mappings)
    }

    fn update_tile_mappings_fenced(
        &self,
        mappings: &[TileMapping],
        wait: Option<FenceWait>,
        signal: Option<FenceSignal>,
    ) -> GpuResult<()> {
        self.map_tiles_fenced(mappings, wait, signal)
    }

    fn sparse_memory_stats(&self) -> GpuResult<SparseMemoryStats> {
        self.sparse_stats()
    }

    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        Ok(get(&mut self.lock().textures, texture)?.desc)
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        if desc.mip_count == 0 || desc.layer_count == 0 {
            return Err(GpuError::InvalidArgument("empty view window"));
        }
        let mut state = self.lock();
        let texture = get(&mut state.textures, desc.texture)?.desc;
        let mip_end = desc
            .base_mip
            .checked_add(desc.mip_count)
            .ok_or(GpuError::OutOfRange)?;
        let layer_end = desc
            .base_layer
            .checked_add(desc.layer_count)
            .ok_or(GpuError::OutOfRange)?;
        if mip_end > texture.mip_levels || layer_end > texture.array_layers {
            return Err(GpuError::OutOfRange);
        }
        if desc.format.block_bytes().is_none() {
            return Err(GpuError::Unsupported("format has no texel size"));
        }
        if !format_compatible(texture.format, desc.format) {
            return Err(GpuError::InvalidArgument(
                "view format is incompatible with the texture",
            ));
        }
        if !aspect_compatible(texture.format, desc.aspect) {
            return Err(GpuError::InvalidArgument(
                "view aspect does not match the format",
            ));
        }
        if !view_dimension_compatible(&texture, desc) {
            return Err(GpuError::InvalidArgument(
                "view dimension does not match the texture",
            ));
        }
        Ok(mint::<TextureViewTag>(
            &mut state.views,
            MockView { desc: *desc },
        ))
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        release(&mut self.lock().views, view);
    }

    /// The mock has no shader-visible set, so a live view holds no slot.
    fn texture_view_slots(&self, view: TextureViewId) -> GpuResult<TextureViewSlots> {
        peek(&self.lock().views, view)?;
        Ok(TextureViewSlots::default())
    }

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        if desc.count == 0 {
            return Err(GpuError::InvalidArgument("empty descriptor heap"));
        }
        if desc.count > self.features.max_descriptor_heap_size {
            return Err(GpuError::OutOfMemory);
        }
        Ok(mint::<DescriptorHeapTag>(
            &mut self.lock().heaps,
            MockHeap {
                kind: desc.kind,
                count: desc.count,
                shader_visible: desc.shader_visible,
                slots: vec![None; desc.count as usize],
                flushes: 0,
            },
        ))
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        release(&mut self.lock().heaps, heap);
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        let mut state = self.lock();
        let kind = get(&mut state.heaps, heap)?.kind;
        let end = first
            .checked_add(descriptors.len() as u32)
            .ok_or(GpuError::OutOfRange)?;
        {
            let slot = get(&mut state.heaps, heap)?;
            if end > slot.count {
                return Err(GpuError::OutOfRange);
            }
        }
        for descriptor in descriptors {
            match (kind, descriptor) {
                (DescriptorKind::Sampler, Descriptor::Sampler(_)) => {}
                // RFC 0012 section 17: the kind row comes first, as for every
                // descriptor; then the capability's named refusal.
                (DescriptorKind::Sampler, Descriptor::SamplerEx(_)) => {
                    return Err(GpuError::Unsupported("extended samplers"));
                }
                (DescriptorKind::ConstantBufferView, Descriptor::Buffer(_))
                | (DescriptorKind::ShaderResourceView, Descriptor::Buffer(_))
                | (DescriptorKind::UnorderedAccessView, Descriptor::Buffer(_))
                | (DescriptorKind::ShaderResourceView, Descriptor::Texture(_))
                | (DescriptorKind::UnorderedAccessView, Descriptor::Texture(_))
                | (DescriptorKind::ShaderResourceView, Descriptor::StorageTexture(_))
                | (DescriptorKind::UnorderedAccessView, Descriptor::StorageTexture(_))
                | (DescriptorKind::ConstantBufferView, Descriptor::CountedBuffer { .. })
                | (DescriptorKind::ShaderResourceView, Descriptor::CountedBuffer { .. })
                | (DescriptorKind::UnorderedAccessView, Descriptor::CountedBuffer { .. }) => {}
                (DescriptorKind::ConstantBufferView, Descriptor::Texture(_))
                | (DescriptorKind::ConstantBufferView, Descriptor::StorageTexture(_))
                | (DescriptorKind::Sampler, Descriptor::Buffer(_))
                | (DescriptorKind::Sampler, Descriptor::CountedBuffer { .. })
                | (DescriptorKind::Sampler, Descriptor::Texture(_))
                | (DescriptorKind::Sampler, Descriptor::StorageTexture(_))
                | (DescriptorKind::ConstantBufferView, Descriptor::Sampler(_))
                | (DescriptorKind::ShaderResourceView, Descriptor::Sampler(_))
                | (DescriptorKind::UnorderedAccessView, Descriptor::Sampler(_))
                | (DescriptorKind::ConstantBufferView, Descriptor::SamplerEx(_))
                | (DescriptorKind::ShaderResourceView, Descriptor::SamplerEx(_))
                | (DescriptorKind::UnorderedAccessView, Descriptor::SamplerEx(_)) => {
                    return Err(GpuError::InvalidArgument("descriptor kind mismatch"));
                }
            }
            match descriptor {
                Descriptor::Buffer(view) | Descriptor::CountedBuffer { view, .. } => {
                    if view.stride != 0 && view.format.is_some() {
                        return Err(GpuError::InvalidArgument(
                            "structured buffer view cannot have a format",
                        ));
                    }
                    if view.stride != 0 && view.size % u64::from(view.stride) != 0 {
                        return Err(GpuError::InvalidArgument("structured buffer view size"));
                    }
                    if view.format.is_none() && view.address % 4 != 0 {
                        return Err(GpuError::InvalidArgument("buffer view alignment"));
                    }
                    if view.format.is_some() && !self.features.typed_buffer_views {
                        return Err(GpuError::Unsupported("typed buffer view"));
                    }
                    view.check_typed(kind)?;
                    if let Descriptor::CountedBuffer {
                        counter_address, ..
                    } = descriptor
                    {
                        if !self.features.buffer_counters {
                            return Err(GpuError::Unsupported("buffer counter"));
                        }
                        crate::descriptor::BufferView::check_counter_address(*counter_address)?;
                    }
                }
                Descriptor::Texture(view) => {
                    get(&mut state.views, *view)?;
                    let usage = view_texture(&state, *view)?.usage;
                    match kind {
                        DescriptorKind::ShaderResourceView if !usage.sampled => {
                            return Err(GpuError::InvalidArgument(
                                "texture is not a shader resource",
                            ));
                        }
                        DescriptorKind::UnorderedAccessView if !usage.unordered_access => {
                            return Err(GpuError::InvalidArgument(
                                "texture is not an unordered access",
                            ));
                        }
                        DescriptorKind::UnorderedAccessView
                            if view_aspect(&state, *view)? == TextureAspect::Stencil =>
                        {
                            return Err(GpuError::InvalidArgument(
                                "storage texture view cannot name stencil aspect",
                            ));
                        }
                        DescriptorKind::UnorderedAccessView if view_is_srgb(&state, *view)? => {
                            return Err(GpuError::InvalidArgument(
                                "storage view in an sRGB format",
                            ));
                        }
                        _ => {}
                    }
                }
                Descriptor::StorageTexture(view) => {
                    get(&mut state.views, *view)?;
                    let usage = view_texture(&state, *view)?.usage;
                    if !usage.unordered_access {
                        return Err(GpuError::InvalidArgument(
                            "texture is not an unordered access",
                        ));
                    }
                    if view_aspect(&state, *view)? == TextureAspect::Stencil {
                        return Err(GpuError::InvalidArgument(
                            "storage texture view cannot name stencil aspect",
                        ));
                    }
                    if view_is_srgb(&state, *view)? {
                        return Err(GpuError::InvalidArgument("storage view in an sRGB format"));
                    }
                }
                // RFC 0009 section 2.3: a flag with no method. Like every
                // other row, it refuses the batch whole, before anything is
                // stored.
                Descriptor::Sampler(desc)
                    if !self.features.sampler_mirror_once && uses_mirror_once(desc) =>
                {
                    return Err(GpuError::Unsupported("sampler mirror once"));
                }
                _ => {}
            }
        }
        let slot = get(&mut state.heaps, heap)?;
        for (offset, descriptor) in descriptors.iter().enumerate() {
            slot.slots[first as usize + offset] = Some(*descriptor);
        }
        Ok(())
    }

    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        let mut state = self.lock();
        for copy in copies {
            if !copy.is_balanced() {
                return Err(GpuError::InvalidArgument("descriptor copy length mismatch"));
            }
            let src_kind = {
                let slot = get(&mut state.heaps, copy.src.heap)?;
                if copy.src.end() > slot.count {
                    return Err(GpuError::OutOfRange);
                }
                slot.kind
            };
            let dst = get(&mut state.heaps, copy.dst.heap)?;
            if copy.dst.end() > dst.count {
                return Err(GpuError::OutOfRange);
            }
            if dst.kind != src_kind {
                return Err(GpuError::InvalidArgument("descriptor copy kind mismatch"));
            }
            let values: Vec<Option<Descriptor>> = {
                let src = get(&mut state.heaps, copy.src.heap)?;
                src.slots[copy.src.first as usize..copy.src.end() as usize].to_vec()
            };
            let dst = get(&mut state.heaps, copy.dst.heap)?;
            for (offset, value) in values.into_iter().enumerate() {
                dst.slots[copy.dst.first as usize + offset] = value;
            }
        }
        Ok(())
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        if let Ok(heap) = get(&mut self.lock().heaps, range.heap) {
            heap.flushes = heap.flushes.saturating_add(1);
        }
    }

    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        // Only RFC 0008 section 7.3's rows marked "mock" are checked here, so
        // the mock accepts two bindings that overlap a register. That is a gap,
        // not mock policy: section 7.3 makes `InvalidArgument("root register
        // overlap")` a shared row every host returns, and D3D12 refuses the
        // same signatures, so the runtime's D3D12 root-signature adapter (V4
        // #8) cannot take one for the menu boot (V4 #13). The VkHost slice
        // (#145) brings the mock to the shared rows. Until then the
        // conformance suite keeps its own signatures overlap-free (#149), and
        // `tests/forwarding_host.rs` checks every signature the portable cases
        // create against the rule.
        if !self.features.sampler_mirror_once
            && desc
                .static_samplers
                .iter()
                .any(|sampler| uses_mirror_once(&sampler.desc))
        {
            return Err(GpuError::Unsupported("sampler mirror once"));
        }
        for parameter in desc.parameters {
            match *parameter {
                crate::pipeline::RootParameter::Constants { dword_count, .. } => {
                    if dword_count == 0 || dword_count > self.features.max_root_constants_dwords {
                        return Err(GpuError::InvalidArgument("root constants size"));
                    }
                }
                crate::pipeline::RootParameter::Table { ranges, .. } => {
                    if ranges.is_empty() || ranges.iter().any(|range| range.count == 0) {
                        return Err(GpuError::InvalidArgument("empty descriptor table"));
                    }
                }
                crate::pipeline::RootParameter::Cbv { .. }
                | crate::pipeline::RootParameter::Srv { .. }
                | crate::pipeline::RootParameter::Uav { .. } => {}
                crate::pipeline::RootParameter::ResourceHeap
                | crate::pipeline::RootParameter::SamplerHeap => {
                    // RFC 0013 section 9.5: the per-parameter position of the
                    // refusal. The mock's flag is false, so the shared
                    // `duplicate heap root` row is never reached here.
                    return Err(GpuError::Unsupported("descriptor heap roots"));
                }
            }
        }
        let parameters = desc
            .parameters
            .iter()
            .map(|parameter| match *parameter {
                crate::pipeline::RootParameter::Constants { dword_count, .. } => {
                    MockRootParameter::Constants(dword_count)
                }
                crate::pipeline::RootParameter::Cbv { .. } => MockRootParameter::Cbv,
                crate::pipeline::RootParameter::Srv { .. } => MockRootParameter::Srv,
                crate::pipeline::RootParameter::Uav { .. } => MockRootParameter::Uav,
                crate::pipeline::RootParameter::Table { ranges, .. } => {
                    MockRootParameter::Table(ranges.to_vec())
                }
                crate::pipeline::RootParameter::ResourceHeap
                | crate::pipeline::RootParameter::SamplerHeap => {
                    unreachable!("a heap root is refused before the signature is stored")
                }
            })
            .collect();
        Ok(mint::<RootSignatureTag>(
            &mut self.lock().signatures,
            MockSignature { parameters },
        ))
    }

    fn destroy_root_signature(&self, signature: RootSignatureId) {
        release(&mut self.lock().signatures, signature);
    }

    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        if desc.vertex.stage != ShaderStage::Vertex || desc.fragment.stage != ShaderStage::Fragment
        {
            return Err(GpuError::InvalidArgument("graphics pipeline stages"));
        }
        if desc.vertex.code.is_empty() || desc.fragment.code.is_empty() {
            return Err(GpuError::InvalidArgument("empty shader"));
        }
        if !crate::device::is_supported_sample_count(desc.sample_count) {
            return Err(GpuError::InvalidArgument("unsupported sample count"));
        }
        if let Some(format) = desc.depth_format
            && !format.is_depth()
        {
            return Err(GpuError::InvalidArgument("depth format is not depth"));
        }
        crate::pipeline::check_stencil_format(desc.depth_format, &desc.depth)?;
        crate::pipeline::check_depth_bounds_format(desc.depth_format, &desc.depth)?;
        // The conservative-raster flag gates this pipeline value: the mock
        // reports it false, so any mode but off is refused by name.
        if desc.raster.conservative_raster != ConservativeRaster::Off {
            return Err(GpuError::Unsupported("conservative rasterization"));
        }
        if desc.topology == PrimitiveTopology::RectList && !self.features.rect_list {
            return Err(GpuError::Unsupported("rect list"));
        }
        for (index, element) in desc.vertices.iter().enumerate() {
            if desc.vertices[..index]
                .iter()
                .any(|earlier| earlier.location == element.location)
            {
                return Err(GpuError::InvalidArgument("duplicate vertex location"));
            }
            if element.buffer_slot >= self.features.max_vertex_buffers {
                return Err(GpuError::Unsupported("vertex element limits"));
            }
            if element.offset.checked_add(element.format.size()).is_none() {
                return Err(GpuError::OutOfRange);
            }
        }
        for target in desc.render_targets {
            if target.format.is_block_compressed() || target.format == Format::R9G9B9E5Ufloat {
                return Err(GpuError::Unsupported("render target format"));
            }
            if target.blend.enabled {
                if target.format.is_integer() {
                    return Err(GpuError::Unsupported("render target blend"));
                }
                let factors = [
                    target.blend.src,
                    target.blend.dst,
                    target.blend.src_alpha,
                    target.blend.dst_alpha,
                ];
                if !self.features.dual_source_blend && factors.iter().any(|f| f.is_dual_source()) {
                    return Err(GpuError::Unsupported("dual source blend"));
                }
                if !self.features.blend_factor && factors.iter().any(|f| f.uses_constant()) {
                    return Err(GpuError::Unsupported("blend factor"));
                }
            }
        }
        let mut state = self.lock();
        get(&mut state.signatures, desc.root_signature)?;
        Ok(mint::<GraphicsPipelineTag>(
            &mut state.graphics,
            MockGraphics {
                sample_count: desc.sample_count,
                color_formats: desc
                    .render_targets
                    .iter()
                    .map(|target| target.format)
                    .collect(),
                blends: desc
                    .render_targets
                    .iter()
                    .map(|target| target.blend)
                    .collect(),
                write_masks: desc
                    .render_targets
                    .iter()
                    .map(|target| target.write_mask)
                    .collect(),
                depth_format: desc.depth_format,
                stencil: desc.depth.stencil,
                depth_bounds_test: desc.depth.depth_bounds_test,
                writes_depth: desc.depth_format.is_some() && desc.depth.write,
                writes_stencil: pipeline_writes_stencil(desc.depth_format, &desc.depth),
                root_signature: desc.root_signature,
            },
        ))
    }

    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        release(&mut self.lock().graphics, pipeline);
    }

    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        if desc.shader.stage != ShaderStage::Compute {
            return Err(GpuError::InvalidArgument("compute pipeline stage"));
        }
        if desc.shader.code.is_empty() {
            return Err(GpuError::InvalidArgument("empty shader"));
        }
        if let Some(size) = desc.subgroup_size
            && (size == 0 || !size.is_power_of_two())
        {
            return Err(GpuError::InvalidArgument("subgroup size"));
        }
        let mut state = self.lock();
        get(&mut state.signatures, desc.root_signature)?;
        Ok(mint::<ComputePipelineTag>(
            &mut state.compute,
            MockCompute {
                root_signature: desc.root_signature,
            },
        ))
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        release(&mut self.lock().compute, pipeline);
    }

    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        Ok(mint::<CommandListTag>(
            &mut self.lock().lists,
            MockList {
                kind,
                state: ListState::Closed,
                ops: Vec::new(),
                index_buffer: None,
                in_pass: false,
                graphics_pipeline: None,
                graphics_signature: None,
                compute_pipeline: None,
                compute_signature: None,
                active_root: None,
                pass_samples: None,
                pass_colors: Vec::new(),
                pass_depth: None,
                pass_depth_read_only: false,
                pass_stencil_read_only: false,
            },
        ))
    }

    fn destroy_command_list(&self, list: CommandListId) {
        release(&mut self.lock().lists, list);
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let mut state = self.lock();
        let slot = get(&mut state.lists, list)?;
        if slot.state != ListState::Closed {
            return Err(GpuError::InvalidArgument("command list is already open"));
        }
        slot.state = ListState::Recording;
        slot.ops.clear();
        slot.index_buffer = None;
        slot.in_pass = false;
        slot.graphics_pipeline = None;
        slot.graphics_signature = None;
        slot.compute_pipeline = None;
        slot.compute_signature = None;
        slot.active_root = None;
        slot.pass_samples = None;
        slot.pass_colors.clear();
        slot.pass_depth = None;
        slot.pass_depth_read_only = false;
        slot.pass_stencil_read_only = false;
        Ok(())
    }

    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let mut state = self.lock();
        let slot = get(&mut state.lists, list)?;
        if slot.state != ListState::Recording {
            return Err(GpuError::InvalidArgument(crate::command::NOT_RECORDING));
        }
        if slot.in_pass {
            return Err(GpuError::InvalidArgument("render pass is still open"));
        }
        slot.state = ListState::Ready;
        Ok(())
    }

    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let mut state = self.lock();
        let slot = get(&mut state.lists, list)?;
        slot.state = ListState::Closed;
        slot.ops.clear();
        slot.index_buffer = None;
        slot.in_pass = false;
        slot.graphics_pipeline = None;
        slot.graphics_signature = None;
        slot.compute_pipeline = None;
        slot.compute_signature = None;
        slot.active_root = None;
        Ok(())
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        let mut state = self.lock();
        recording(&mut state, list)?;
        // Validate the whole batch before recording any of it: a stale handle
        // or an out-of-range window must not leave half the barriers queued.
        for barrier in barriers {
            match barrier.target {
                BarrierTarget::Buffer(buffer) => {
                    peek(&state.buffers, buffer)?;
                }
                BarrierTarget::Texture {
                    texture,
                    subresource,
                } => {
                    let desc = peek(&state.textures, texture)?.desc;
                    if subresource.mip_count == 0 || subresource.layer_count == 0 {
                        return Err(GpuError::InvalidArgument("empty subresource window"));
                    }
                    let mip_end = subresource
                        .base_mip
                        .checked_add(subresource.mip_count)
                        .ok_or(GpuError::OutOfRange)?;
                    let layer_end = subresource
                        .base_layer
                        .checked_add(subresource.layer_count)
                        .ok_or(GpuError::OutOfRange)?;
                    if mip_end > desc.mip_levels || layer_end > desc.array_layers {
                        return Err(GpuError::OutOfRange);
                    }
                }
            }
        }
        // Transitions have no meaning for CPU memory; record that they were
        // accepted so the boot path still runs the same call sequence.
        let slot = get(&mut state.lists, list)?;
        for _ in barriers {
            slot.ops.push(Op::Recorded);
        }
        Ok(())
    }

    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        let mut state = self.lock();
        recording(&mut state, list)?;
        outside_pass(&mut state, list)?;
        validate_buffer_copy(&state.buffers, copy)?;
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::CopyBuffer(*copy));
        Ok(())
    }

    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        let mut state = self.lock();
        recording(&mut state, list)?;
        outside_pass(&mut state, list)?;
        validate_texture_window(&state.textures, &copy.src, copy.extent)?;
        let src = peek(&state.textures, copy.src.texture)?.desc;
        validate_copy_dst_window(&state.textures, src.format, &copy.dst, copy.extent)?;
        // A raw copy moves one aspect's texels to the same aspect: a depth
        // window cannot fill a combined depth/stencil destination.
        if copy.src.subresource.aspect != copy.dst.subresource.aspect {
            return Err(GpuError::InvalidArgument("copy aspects differ"));
        }
        if texture_copy_overlaps(copy) {
            return Err(GpuError::InvalidArgument("overlapping texture copy"));
        }
        // A texture copy is raw texels, never a conversion or a broadcast:
        // the two textures must have the same dimensionality, the formats must
        // share one texel layout, and the windows must name the same number of
        // mips and layers so every source subresource has a destination.
        let dst = peek(&state.textures, copy.dst.texture)?.desc;
        if src.dimension != dst.dimension {
            return Err(GpuError::InvalidArgument(
                "copy dimensions are incompatible",
            ));
        }
        if copy.src.subresource.mip_count != copy.dst.subresource.mip_count
            || copy.src.subresource.layer_count != copy.dst.subresource.layer_count
        {
            return Err(GpuError::InvalidArgument("copy subresource counts differ"));
        }
        if src.sample_count != dst.sample_count {
            return Err(GpuError::InvalidArgument("copy sample counts differ"));
        }
        // A copy takes the view rule plus the D3D12 typeless groups
        // (RFC 0011 section 4.2); both hosts share `copy_compatible`.
        if !copy_compatible(src.format, dst.format) {
            return Err(GpuError::InvalidArgument("copy formats are incompatible"));
        }
        if !src.usage.copy_source {
            return Err(GpuError::InvalidArgument(
                "source texture is not a copy source",
            ));
        }
        if !dst.usage.copy_dest {
            return Err(GpuError::InvalidArgument(
                "destination texture is not a copy destination",
            ));
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.record_buffer_texture_copy(list, copy, true)
    }

    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.record_buffer_texture_copy(list, copy, false)
    }

    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        _color: [f32; 4],
    ) -> GpuResult<()> {
        let mut state = self.lock();
        recording_graphics_or_compute(&mut state, list)?;
        if view_aspect(&state, view)? != TextureAspect::Color {
            return Err(GpuError::InvalidArgument(
                "render target view is not colour",
            ));
        }
        if !view_texture(&state, view)?.usage.render_target {
            return Err(GpuError::InvalidArgument(
                "colour attachment is not a render target",
            ));
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        _depth: f32,
        _stencil: u8,
    ) -> GpuResult<()> {
        let mut state = self.lock();
        recording_graphics_or_compute(&mut state, list)?;
        if !is_depth_aspect(view_aspect(&state, view)?) {
            return Err(GpuError::InvalidArgument("depth view is not depth"));
        }
        if !view_texture(&state, view)?.usage.depth_stencil {
            return Err(GpuError::InvalidArgument(
                "depth attachment is not a depth target",
            ));
        }
        let list_slot = get(&mut state.lists, list)?;
        if list_slot.pass_depth_read_only || list_slot.pass_stencil_read_only {
            return Err(GpuError::InvalidArgument(
                "depth clear in a read-only depth pass",
            ));
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Graphics)?;
        if get(&mut state.lists, list)?.in_pass {
            return Err(GpuError::InvalidArgument("render pass already active"));
        }
        if desc.is_empty() && desc.area.is_none() {
            return Err(GpuError::InvalidArgument("render pass has no attachments"));
        }
        let mut samples = None;
        let mut pass_colors = Vec::with_capacity(desc.colors.len());
        for attachment in desc.colors {
            if view_aspect(&state, attachment.view)? != TextureAspect::Color {
                return Err(GpuError::InvalidArgument(
                    "colour attachment view is not colour",
                ));
            }
            pass_colors.push(peek(&state.views, attachment.view)?.desc.format);
            if !view_texture(&state, attachment.view)?.usage.render_target {
                return Err(GpuError::InvalidArgument(
                    "colour attachment is not a render target",
                ));
            }
            let count = view_sample_count(&state, attachment.view)?;
            match samples {
                Some(expected) if expected != count => {
                    return Err(GpuError::InvalidArgument("attachment sample counts differ"));
                }
                _ => samples = Some(count),
            }
        }
        let mut pass_depth = None;
        let mut pass_depth_read_only = false;
        let mut pass_stencil_read_only = false;
        if let Some(depth) = desc.depth {
            let depth_format = peek(&state.views, depth.view)?.desc.format;
            pass_depth = Some(depth_format);
            if !is_depth_aspect(view_aspect(&state, depth.view)?) {
                return Err(GpuError::InvalidArgument(
                    "depth attachment view is not depth",
                ));
            }
            if !view_texture(&state, depth.view)?.usage.depth_stencil {
                return Err(GpuError::InvalidArgument(
                    "depth attachment is not a depth target",
                ));
            }
            let stencil_ro = depth.stencil_read_only.unwrap_or(depth.read_only);
            if (depth.read_only && depth.depth_load == LoadOp::Clear)
                || (stencil_ro && depth_format.has_stencil() && depth.stencil_load == LoadOp::Clear)
            {
                return Err(GpuError::InvalidArgument(
                    "read-only depth attachment cannot clear",
                ));
            }
            pass_depth_read_only = depth.read_only;
            pass_stencil_read_only = stencil_ro;
            let count = view_sample_count(&state, depth.view)?;
            if let Some(expected) = samples
                && expected != count
            {
                return Err(GpuError::InvalidArgument("attachment sample counts differ"));
            }
            if samples.is_none() {
                samples = Some(count);
            }
        }
        // The render area is explicit, or the whole of the first attachment;
        // either way it must fit every attachment it renders to, measured at
        // the view's base mip, so a pass cannot name pixels the attachment
        // does not have.
        let area = match desc.area {
            Some(area) => {
                if area.width == 0 || area.height == 0 {
                    return Err(GpuError::InvalidArgument("empty render area"));
                }
                area
            }
            None => {
                let first = desc
                    .colors
                    .first()
                    .map(|attachment| attachment.view)
                    .or(desc.depth.map(|depth| depth.view))
                    .ok_or(GpuError::InvalidArgument("render pass has no attachments"))?;
                let (width, height) = view_mip_extent(&state, first)?;
                Rect::new(0, 0, width, height)
            }
        };
        let fits = |view: TextureViewId| -> GpuResult<()> {
            let (width, height) = view_mip_extent(&state, view)?;
            let inside = area
                .x
                .checked_add(area.width)
                .is_some_and(|end| end <= width)
                && area
                    .y
                    .checked_add(area.height)
                    .is_some_and(|end| end <= height);
            if inside {
                Ok(())
            } else {
                Err(GpuError::OutOfRange)
            }
        };
        for attachment in desc.colors {
            fits(attachment.view)?;
        }
        if let Some(depth) = desc.depth {
            fits(depth.view)?;
        }
        let slot = get(&mut state.lists, list)?;
        slot.in_pass = true;
        slot.pass_samples = Some(samples.unwrap_or(1));
        slot.pass_colors = pass_colors;
        slot.pass_depth = pass_depth;
        slot.pass_depth_read_only = pass_depth_read_only;
        slot.pass_stencil_read_only = pass_stencil_read_only;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Graphics)?;
        let slot = get(&mut state.lists, list)?;
        if !slot.in_pass {
            return Err(GpuError::InvalidArgument("no render pass is active"));
        }
        slot.in_pass = false;
        slot.pass_samples = None;
        slot.pass_colors.clear();
        slot.pass_depth = None;
        slot.pass_depth_read_only = false;
        slot.pass_stencil_read_only = false;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Graphics)?;
        if viewports
            .iter()
            .any(|viewport| viewport.width <= 0.0 || viewport.height <= 0.0)
        {
            return Err(GpuError::InvalidArgument("empty viewport"));
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Graphics)?;
        if scissors
            .iter()
            .any(|scissor| scissor.width == 0 || scissor.height == 0)
        {
            return Err(GpuError::InvalidArgument("empty scissor"));
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Graphics)?;
        let signature = get(&mut state.graphics, pipeline)?.root_signature;
        let slot = get(&mut state.lists, list)?;
        slot.graphics_pipeline = Some(pipeline);
        slot.graphics_signature = Some(signature);
        slot.active_root = Some(ActiveRoot::Graphics);
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Compute)?;
        let signature = get(&mut state.compute, pipeline)?.root_signature;
        let slot = get(&mut state.lists, list)?;
        slot.compute_pipeline = Some(pipeline);
        slot.compute_signature = Some(signature);
        slot.active_root = Some(ActiveRoot::Compute);
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        let mut state = self.lock();
        recording_graphics_or_compute(&mut state, list)?;
        if constants.data.len() > self.features.max_root_constants_dwords as usize {
            return Err(GpuError::OutOfRange);
        }
        match bound_parameter(&mut state, list, constants.parameter)? {
            Some(MockRootParameter::Constants(dword_count))
                if constants.data.len() as u32 <= dword_count => {}
            Some(MockRootParameter::Constants(_)) => {
                return Err(GpuError::InvalidArgument(
                    "root constants exceed the signature",
                ));
            }
            Some(_) => {
                return Err(GpuError::InvalidArgument("root parameter kind mismatch"));
            }
            None => {}
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        let mut state = self.lock();
        recording_graphics_or_compute(&mut state, list)?;
        if descriptor.size == 0 {
            return Err(GpuError::InvalidArgument("empty root descriptor"));
        }
        match bound_parameter(&mut state, list, descriptor.parameter)? {
            Some(MockRootParameter::Cbv)
            | Some(MockRootParameter::Srv)
            | Some(MockRootParameter::Uav)
            | None => {}
            Some(_) => {
                return Err(GpuError::InvalidArgument("root parameter kind mismatch"));
            }
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        let mut state = self.lock();
        recording_graphics_or_compute(&mut state, list)?;
        if table.ranges.is_empty() || table.ranges.iter().any(|range| range.is_empty()) {
            return Err(GpuError::InvalidArgument("empty descriptor table"));
        }
        match bound_parameter(&mut state, list, table.parameter)? {
            Some(MockRootParameter::Table(declared)) => {
                if declared.len() != table.ranges.len() {
                    return Err(GpuError::InvalidArgument(
                        "descriptor table does not match the signature",
                    ));
                }
                for (range, expected) in table.ranges.iter().zip(&declared) {
                    let kind = get(&mut state.heaps, range.heap)?.kind;
                    if kind != expected.kind || range.count != expected.count {
                        return Err(GpuError::InvalidArgument(
                            "descriptor table does not match the signature",
                        ));
                    }
                }
            }
            Some(_) => {
                return Err(GpuError::InvalidArgument("root parameter kind mismatch"));
            }
            None => {}
        }
        for range in table.ranges {
            let mut textures = Vec::new();
            {
                let slot = get(&mut state.heaps, range.heap)?;
                if range.end() > slot.count {
                    return Err(GpuError::OutOfRange);
                }
                if !slot.shader_visible {
                    return Err(GpuError::InvalidArgument(
                        "descriptor heap is not shader visible",
                    ));
                }
                // A table a shader reads must have every slot written; a fresh
                // heap or a hole in it would bind undefined descriptors.
                let written = &slot.slots[range.first as usize..range.end() as usize];
                if written.iter().any(Option::is_none) {
                    return Err(GpuError::InvalidArgument("descriptor range is not written"));
                }
                for descriptor in written.iter().flatten() {
                    if let Descriptor::Texture(view) | Descriptor::StorageTexture(view) = descriptor
                    {
                        textures.push(*view);
                    }
                }
            }
            // A descriptor written before its texture was destroyed is stale:
            // resolve the view and its texture before the shader reads them.
            for view in textures {
                view_texture(&state, view)?;
            }
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Graphics)?;
        if !views.is_empty() {
            let end = first_slot
                .checked_add(views.len() as u32)
                .ok_or(GpuError::OutOfRange)?;
            if end > self.features.max_vertex_buffers {
                return Err(GpuError::OutOfRange);
            }
        }
        for view in views {
            let buffer = get(&mut state.buffers, view.buffer)?;
            if !buffer.desc.usage.vertex {
                return Err(GpuError::InvalidArgument(
                    "vertex buffer is missing vertex usage",
                ));
            }
            let size = buffer.desc.size;
            if view.stride == 0 || view.offset.saturating_add(view.size) > size {
                return Err(GpuError::OutOfRange);
            }
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Graphics)?;
        if view.offset % u64::from(view.format.size()) != 0 {
            return Err(GpuError::InvalidArgument(
                "index buffer offset is not aligned",
            ));
        }
        let buffer = get(&mut state.buffers, view.buffer)?;
        if !buffer.desc.usage.index {
            return Err(GpuError::InvalidArgument(
                "index buffer is missing index usage",
            ));
        }
        let size = buffer.desc.size;
        if view.offset.saturating_add(view.size) > size {
            return Err(GpuError::OutOfRange);
        }
        let slot = get(&mut state.lists, list)?;
        slot.index_buffer = Some(view);
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Graphics)?;
        if !get(&mut state.lists, list)?.in_pass {
            return Err(GpuError::InvalidArgument(
                "draw needs an active render pass",
            ));
        }
        let (
            bound,
            pass_samples,
            pass_colors,
            pass_depth,
            pass_depth_read_only,
            pass_stencil_read_only,
        ) = {
            let slot = get(&mut state.lists, list)?;
            (
                slot.graphics_pipeline,
                slot.pass_samples,
                slot.pass_colors.clone(),
                slot.pass_depth,
                slot.pass_depth_read_only,
                slot.pass_stencil_read_only,
            )
        };
        let pipeline = bound.ok_or(GpuError::InvalidArgument("draw needs a bound pipeline"))?;
        let pipeline = get(&mut state.graphics, pipeline)?;
        if Some(pipeline.sample_count) != pass_samples {
            return Err(GpuError::InvalidArgument(
                "draw sample count does not match the pass",
            ));
        }
        if pipeline.color_formats != pass_colors || pipeline.depth_format != pass_depth {
            return Err(GpuError::InvalidArgument(
                "draw attachments do not match the pipeline",
            ));
        }
        if pass_depth_read_only && pipeline.writes_depth {
            return Err(GpuError::InvalidArgument(
                "depth write in a read-only depth pass",
            ));
        }
        if pass_stencil_read_only && pipeline.writes_stencil {
            return Err(GpuError::InvalidArgument(
                "stencil write in a read-only depth pass",
            ));
        }
        if args.vertex_count == 0 || args.instance_count == 0 {
            return Err(GpuError::InvalidArgument("zero draw"));
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Graphics)?;
        if !get(&mut state.lists, list)?.in_pass {
            return Err(GpuError::InvalidArgument(
                "draw needs an active render pass",
            ));
        }
        let (
            bound,
            pass_samples,
            pass_colors,
            pass_depth,
            pass_depth_read_only,
            pass_stencil_read_only,
        ) = {
            let slot = get(&mut state.lists, list)?;
            (
                slot.graphics_pipeline,
                slot.pass_samples,
                slot.pass_colors.clone(),
                slot.pass_depth,
                slot.pass_depth_read_only,
                slot.pass_stencil_read_only,
            )
        };
        let pipeline = bound.ok_or(GpuError::InvalidArgument("draw needs a bound pipeline"))?;
        let pipeline = get(&mut state.graphics, pipeline)?;
        if Some(pipeline.sample_count) != pass_samples {
            return Err(GpuError::InvalidArgument(
                "draw sample count does not match the pass",
            ));
        }
        if pipeline.color_formats != pass_colors || pipeline.depth_format != pass_depth {
            return Err(GpuError::InvalidArgument(
                "draw attachments do not match the pipeline",
            ));
        }
        if pass_depth_read_only && pipeline.writes_depth {
            return Err(GpuError::InvalidArgument(
                "depth write in a read-only depth pass",
            ));
        }
        if pass_stencil_read_only && pipeline.writes_stencil {
            return Err(GpuError::InvalidArgument(
                "stencil write in a read-only depth pass",
            ));
        }
        if args.index_count == 0 || args.instance_count == 0 {
            return Err(GpuError::InvalidArgument("zero indexed draw"));
        }
        let view = get(&mut state.lists, list)?
            .index_buffer
            .ok_or(GpuError::InvalidArgument("no index buffer bound"))?;
        // The binding is recording state; the buffer may have been destroyed
        // since it was recorded, so resolve it before the draw.
        peek(&state.buffers, view.buffer)?;
        // Checked so a huge `first_index` cannot wrap back into the view. The
        // view's capacity is a count of whole indices, so the draw must end at
        // or below it.
        let end = args
            .first_index
            .checked_add(args.index_count)
            .ok_or(GpuError::OutOfRange)?;
        if u64::from(end) > view.index_count() {
            return Err(GpuError::InvalidArgument(
                "indexed draw exceeds the bound index buffer",
            ));
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        let mut state = self.lock();
        recording_as(&mut state, list, CommandListKind::Compute)?;
        if get(&mut state.lists, list)?.in_pass {
            return Err(GpuError::InvalidArgument("dispatch inside a render pass"));
        }
        let pipeline = get(&mut state.lists, list)?
            .compute_pipeline
            .ok_or(GpuError::InvalidArgument("dispatch needs a bound pipeline"))?;
        get(&mut state.compute, pipeline)?;
        if args.x == 0 || args.y == 0 || args.z == 0 {
            return Err(GpuError::InvalidArgument("zero dispatch"));
        }
        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }

    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        Ok(mint::<FenceTag>(
            &mut self.lock().fences,
            MockFence {
                value: initial_value,
            },
        ))
    }

    fn destroy_fence(&self, fence: FenceId) {
        release(&mut self.lock().fences, fence);
    }

    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        Ok(get(&mut self.lock().fences, fence)?.value)
    }

    fn signal_fence(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        let mut state = self.lock();
        reserved::finish_bind(&mut state, fence);
        let slot = get(&mut state.fences, fence)?;
        slot.value = slot.value.max(value);
        drop(state);
        self.progress.notify_all();
        Ok(())
    }

    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        let mut state = self.lock();
        if desc.is_empty() {
            return Err(GpuError::InvalidArgument("empty submission"));
        }
        // Validate everything before taking a list's operations, so a refused
        // submission neither runs half a batch nor discards the recorded work.
        for (index, list) in desc.command_lists.iter().enumerate() {
            if desc.command_lists[..index].contains(list) {
                return Err(GpuError::InvalidArgument(
                    "duplicate command list in submission",
                ));
            }
        }
        let mut copies = Vec::new();
        for list in desc.command_lists {
            let slot = get(&mut state.lists, *list)?;
            if slot.state != ListState::Ready {
                return Err(GpuError::InvalidArgument("command list is not closed"));
            }
            for op in &slot.ops {
                if let Op::CopyBuffer(copy) = op {
                    copies.push(*copy);
                }
            }
        }
        for copy in &copies {
            validate_buffer_copy(&state.buffers, copy)?;
        }
        if let Some(wait) = desc.wait {
            reserved::finish_bind(&mut state, wait.fence);
            let fence = get(&mut state.fences, wait.fence)?;
            if wait.value > fence.value {
                return Err(GpuError::InvalidArgument(
                    "submission waits on a value that was never signalled",
                ));
            }
        }
        if let Some(signal) = desc.signal {
            reserved::finish_bind(&mut state, signal.fence);
            get(&mut state.fences, signal.fence)?;
        }

        for list in desc.command_lists {
            let ops = {
                let slot = get(&mut state.lists, *list)?;
                std::mem::take(&mut slot.ops)
            };
            for op in ops {
                match op {
                    Op::CopyBuffer(copy) => apply_buffer_copy(&mut state, &copy)?,
                    Op::Recorded => {}
                }
            }
            let slot = get(&mut state.lists, *list)?;
            slot.state = ListState::Closed;
        }

        if let Some(signal) = desc.signal {
            let fence = get(&mut state.fences, signal.fence)?;
            fence.value = fence.value.max(signal.value);
        }
        state.submissions = state.submissions.saturating_add(1);
        drop(state);
        self.progress.notify_all();
        Ok(())
    }

    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        let deadline = timeout_ns.map(|ns| Instant::now() + Duration::from_nanos(ns));
        let mut state = self.lock();
        reserved::finish_bind_for_wait(&mut state, fence, timeout_ns);
        loop {
            if get(&mut state.fences, fence)?.value >= value {
                return Ok(());
            }
            state = match deadline {
                None => self
                    .progress
                    .wait(state)
                    .unwrap_or_else(|poison| poison.into_inner()),
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(GpuError::Timeout);
                    }
                    let (guard, _) = self
                        .progress
                        .wait_timeout(state, deadline - now)
                        .unwrap_or_else(|poison| poison.into_inner());
                    guard
                }
            };
        }
    }

    fn wait_idle(&self) -> GpuResult<()> {
        self.finish_tile_binds();
        Ok(())
    }

    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        if desc.width == 0 || desc.height == 0 {
            return Err(GpuError::InvalidArgument("zero swapchain extent"));
        }
        if desc.image_count < 2 {
            return Err(GpuError::InvalidArgument("swapchain needs two images"));
        }
        if desc.format.is_depth() || desc.format.bytes_per_pixel().is_none() {
            return Err(GpuError::InvalidArgument("swapchain format is not colour"));
        }
        let mut state = self.lock();
        let images = (0..desc.image_count)
            .map(|_| Self::make_swapchain_image(&mut state, desc.width, desc.height, desc.format))
            .collect();
        Ok(mint::<SwapchainTag>(
            &mut state.swapchains,
            MockSwapchain {
                info: SwapchainInfo {
                    width: desc.width,
                    height: desc.height,
                    format: desc.format,
                    image_count: desc.image_count,
                    generation: 0,
                },
                images,
                next: 0,
                outstanding: None,
            },
        ))
    }

    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        let mut state = self.lock();
        // Take the images out first, so the swapchain borrow ends before the
        // textures and their views are dropped.
        let images = match get(&mut state.swapchains, swapchain) {
            Ok(slot) => {
                slot.outstanding = None;
                std::mem::take(&mut slot.images)
            }
            Err(_) => Vec::new(),
        };
        for image in images {
            release_texture(&mut state, image);
        }
        release(&mut state.swapchains, swapchain);
    }

    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        Ok(get(&mut self.lock().swapchains, swapchain)?.info)
    }

    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        _timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        let mut state = self.lock();
        let slot = get(&mut state.swapchains, swapchain)?;
        if slot.info.is_empty() {
            return Err(GpuError::OutOfDate);
        }
        if slot.outstanding.is_some() {
            return Err(GpuError::InvalidArgument("an image is still acquired"));
        }
        let index = slot.next;
        slot.next = (slot.next + 1) % slot.info.image_count;
        slot.outstanding = Some(index);
        Ok(AcquiredImage {
            index,
            texture: slot.images[index as usize],
            suboptimal: false,
        })
    }

    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        let mut state = self.lock();
        let slot = get(&mut state.swapchains, swapchain)?;
        if slot.info.is_empty() {
            return Err(GpuError::OutOfDate);
        }
        if !slot.info.contains(image.index) || slot.images[image.index as usize] != image.texture {
            return Err(GpuError::InvalidArgument("image was not acquired here"));
        }
        if slot.outstanding != Some(image.index) {
            return Err(GpuError::InvalidArgument("image is not currently acquired"));
        }
        slot.outstanding = None;
        Ok(PresentResult::default())
    }

    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        let mut state = self.lock();
        if width == 0 || height == 0 {
            // Minimised: keep the generation and the image ids, report an empty
            // swapchain, and let acquire fail until a real size arrives.
            let slot = get(&mut state.swapchains, swapchain)?;
            slot.info.width = 0;
            slot.info.height = 0;
            return Ok(slot.info);
        }
        let (images, format, generation) = {
            let slot = get(&mut state.swapchains, swapchain)?;
            (
                std::mem::take(&mut slot.images),
                slot.info.format,
                slot.info.generation,
            )
        };
        for image in images {
            release_texture(&mut state, image);
        }
        let image_count = get(&mut state.swapchains, swapchain)?.info.image_count;
        let images = (0..image_count)
            .map(|_| Self::make_swapchain_image(&mut state, width, height, format))
            .collect();
        let slot = get(&mut state.swapchains, swapchain)?;
        slot.images = images;
        slot.next = 0;
        slot.outstanding = None;
        slot.info.width = width;
        slot.info.height = height;
        slot.info.generation = generation.wrapping_add(1);
        Ok(slot.info)
    }
}

impl MockHost {
    fn record_buffer_texture_copy(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
        buffer_is_source: bool,
    ) -> GpuResult<()> {
        let mut state = self.lock();
        recording(&mut state, list)?;
        outside_pass(&mut state, list)?;
        validate_texture_window(&state.textures, &copy.texture, copy.extent)?;
        // A buffer-image copy describes one subresource's rows and slices; a
        // multi-mip or multi-layer window needs a layout this v0 does not
        // express, so it is refused rather than under-counted.
        if copy.texture.subresource.mip_count != 1 || copy.texture.subresource.layer_count != 1 {
            return Err(GpuError::InvalidArgument(
                "buffer copy addresses one subresource",
            ));
        }
        // A buffer transfer addresses one aspect: a combined depth/stencil
        // window has two planes and no single row layout.
        if copy.texture.subresource.aspect == TextureAspect::DepthStencil {
            return Err(GpuError::InvalidArgument(
                "buffer copy needs one texture aspect",
            ));
        }
        let texture = peek(&state.textures, copy.texture.texture)?.desc;
        // Nor is it a resolve: a multisampled texture has no single row order.
        if texture.sample_count != 1 {
            return Err(GpuError::InvalidArgument("buffer copy needs one sample"));
        }
        if buffer_is_source && !texture.usage.copy_dest {
            return Err(GpuError::InvalidArgument(
                "texture is not a copy destination",
            ));
        }
        if !buffer_is_source && !texture.usage.copy_source {
            return Err(GpuError::InvalidArgument("texture is not a copy source"));
        }

        let buffer = peek(&state.buffers, copy.buffer)?;
        if buffer.mapped.is_some() {
            return Err(GpuError::InvalidArgument("buffer is mapped"));
        }
        if buffer_is_source && !buffer.desc.usage.copy_source {
            return Err(GpuError::InvalidArgument("buffer is not a copy source"));
        }
        if !buffer_is_source && !buffer.desc.usage.copy_dest {
            return Err(GpuError::InvalidArgument(
                "buffer is not a copy destination",
            ));
        }
        let format = peek(&state.textures, copy.texture.texture)?.desc.format;
        let (bw, bh) = format.block_extent();
        let unit = u64::from(
            match copy.texture.subresource.aspect {
                TextureAspect::Color => format.block_bytes(),
                aspect => format.texel_size(aspect),
            }
            .ok_or(GpuError::Unsupported("format has no texel size"))?,
        );
        let row_blocks = u64::from(copy.extent.width).div_ceil(u64::from(bw));
        let block_rows = u64::from(copy.extent.height).div_ceil(u64::from(bh));
        let row = row_blocks.checked_mul(unit).ok_or(GpuError::OutOfRange)?;
        // A depth/stencil transfer starts on a four-byte boundary even when
        // its plane is one or two bytes (`S8` / `D16`).
        let offset_alignment = if matches!(
            copy.texture.subresource.aspect,
            TextureAspect::Depth | TextureAspect::Stencil | TextureAspect::DepthStencil
        ) {
            4
        } else {
            unit
        };
        // A transfer's buffer offset and pitches are block/texel-aligned: a
        // layout that starts or steps halfway through a block is invalid.
        if copy.buffer_offset % offset_alignment != 0 {
            return Err(GpuError::InvalidArgument(if format.is_block_compressed() {
                "buffer offset is not block-aligned"
            } else {
                "buffer offset is not texel-aligned"
            }));
        }
        if u64::from(copy.row_pitch) % unit != 0 {
            return Err(GpuError::InvalidArgument(if format.is_block_compressed() {
                "row pitch is not block-aligned"
            } else {
                "row pitch is not texel-aligned"
            }));
        }
        if u64::from(copy.slice_pitch) % unit != 0 {
            return Err(GpuError::InvalidArgument(if format.is_block_compressed() {
                "slice pitch is not block-aligned"
            } else {
                "slice pitch is not texel-aligned"
            }));
        }
        if u64::from(copy.row_pitch) < row {
            return Err(GpuError::InvalidArgument("row pitch is too small"));
        }
        if copy.extent.depth > 1
            && u64::from(copy.slice_pitch) < u64::from(copy.row_pitch) * block_rows
        {
            return Err(GpuError::InvalidArgument("slice pitch is too small"));
        }
        // The last byte the transfer touches: every row starts `row_pitch`
        // apart and every slice `slice_pitch` apart, and the final row is
        // `row` bytes wide. Checked arithmetic so a huge pitch cannot wrap.
        let tail = u64::from(copy.extent.depth - 1)
            .checked_mul(u64::from(copy.slice_pitch))
            .and_then(|last| last.checked_add((block_rows - 1) * u64::from(copy.row_pitch)))
            .and_then(|last| last.checked_add(row))
            .ok_or(GpuError::OutOfRange)?;
        let end = copy
            .buffer_offset
            .checked_add(tail)
            .ok_or(GpuError::OutOfRange)?;
        if end > buffer.desc.size {
            return Err(GpuError::OutOfRange);
        }

        let slot = get(&mut state.lists, list)?;
        slot.ops.push(Op::Recorded);
        Ok(())
    }
}

fn release_texture(state: &mut State, texture: TextureId) {
    // A view never outlives its texture. Clear the matching slots in place:
    // removing entries would shift every later slot and silently invalidate
    // the ids minted for them, while clearing lets `mint` reuse the slot with
    // a bumped generation.
    for slot in &mut state.views {
        let matches = slot
            .value
            .as_ref()
            .is_some_and(|view| view.desc.texture.is(texture));
        if matches {
            slot.value = None;
        }
    }
    release(&mut state.textures, texture);
    state.sparse.release_texture(texture);
}

fn recording(state: &mut State, list: CommandListId) -> GpuResult<CommandListKind> {
    let slot = get(&mut state.lists, list)?;
    if slot.state != ListState::Recording {
        return Err(GpuError::InvalidArgument(crate::command::NOT_RECORDING));
    }
    Ok(slot.kind)
}

fn recording_as(state: &mut State, list: CommandListId, kind: CommandListKind) -> GpuResult<()> {
    let actual = recording(state, list)?;
    let allowed = match kind {
        CommandListKind::Graphics => actual.allows_graphics(),
        CommandListKind::Compute => actual.allows_compute(),
        CommandListKind::Direct => actual == CommandListKind::Direct,
        CommandListKind::Copy => actual == CommandListKind::Copy,
    };
    if allowed {
        Ok(())
    } else {
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this",
        ))
    }
}

/// The signature parameter a root binding names, when this list has a bound
/// pipeline on the active root. No pipeline means no layout to check against
/// yet.
fn bound_parameter(
    state: &mut State,
    list: CommandListId,
    parameter: u32,
) -> GpuResult<Option<MockRootParameter>> {
    let slot = get(&mut state.lists, list)?;
    let signature = match slot.active_root {
        Some(ActiveRoot::Graphics) => slot.graphics_signature,
        Some(ActiveRoot::Compute) => slot.compute_signature,
        None => None,
    };
    let Some(signature) = signature else {
        return Ok(None);
    };
    let signature = peek(&state.signatures, signature)?;
    signature
        .parameters
        .get(parameter as usize)
        .cloned()
        .map(Some)
        .ok_or(GpuError::InvalidArgument("root parameter does not exist"))
}

/// Clears are valid on graphics, compute, and direct lists, but not on a copy
/// list.
fn recording_graphics_or_compute(state: &mut State, list: CommandListId) -> GpuResult<()> {
    if recording(state, list)?.allows_clears() {
        Ok(())
    } else {
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this",
        ))
    }
}

/// Transfer commands are recorded outside a render pass, never inside one.
fn outside_pass(state: &mut State, list: CommandListId) -> GpuResult<()> {
    if get(&mut state.lists, list)?.in_pass {
        Err(GpuError::InvalidArgument("transfer inside a render pass"))
    } else {
        Ok(())
    }
}

fn apply_buffer_copy(state: &mut State, copy: &BufferCopy) -> GpuResult<()> {
    let bytes = {
        let src = get(&mut state.buffers, copy.src.buffer)?;
        if src.mapped.is_some() {
            return Err(GpuError::InvalidArgument("source buffer is mapped"));
        }
        let start = copy.src.offset as usize;
        let end = start + copy.src.size as usize;
        if end > src.data.len() {
            return Err(GpuError::OutOfRange);
        }
        src.data[start..end].to_vec()
    };
    let dst = get(&mut state.buffers, copy.dst_buffer)?;
    if dst.mapped.is_some() {
        return Err(GpuError::InvalidArgument("destination buffer is mapped"));
    }
    let start = copy.dst_offset as usize;
    let end = start + bytes.len();
    if end > dst.data.len() {
        return Err(GpuError::OutOfRange);
    }
    dst.data[start..end].copy_from_slice(&bytes);
    Ok(())
}

fn validate_texture(features: &Features, desc: &TextureDesc) -> GpuResult<()> {
    if desc.width == 0 || desc.height == 0 || desc.depth == 0 {
        return Err(GpuError::InvalidArgument("zero texture extent"));
    }
    if desc.mip_levels == 0 || desc.array_layers == 0 {
        return Err(GpuError::InvalidArgument("zero mip or layer count"));
    }
    if !crate::device::is_supported_sample_count(desc.sample_count) {
        return Err(GpuError::InvalidArgument("unsupported sample count"));
    }
    // A mip chain halves the largest axis until it reaches one texel, so a
    // 1x1 texture has exactly one level and 4x4 has three.
    let largest = desc.width.max(desc.height).max(desc.depth);
    let max_mips = u32::BITS - largest.leading_zeros();
    if desc.mip_levels > max_mips {
        return Err(GpuError::InvalidArgument(
            "mip count exceeds the texture dimensions",
        ));
    }
    // A multisampled texture has exactly one level, and only a 2D image may
    // be multisampled at all.
    if desc.sample_count > 1 && desc.mip_levels != 1 {
        return Err(GpuError::InvalidArgument(
            "multisampled texture has more than one mip",
        ));
    }
    if desc.sample_count > 1 && desc.dimension == TextureDimension::D1 {
        return Err(GpuError::InvalidArgument(
            "a 1D texture cannot be multisampled",
        ));
    }
    if desc.sample_count > 1 && desc.dimension == TextureDimension::D3 {
        return Err(GpuError::InvalidArgument(
            "a 3D texture cannot be multisampled",
        ));
    }
    if !desc.usage.any() {
        return Err(GpuError::InvalidArgument("texture has no usage"));
    }
    let volume_mismatch = match desc.dimension {
        TextureDimension::D1 => desc.height != 1 || desc.depth != 1,
        TextureDimension::D2 => desc.depth != 1,
        TextureDimension::D3 => desc.array_layers != 1,
    };
    if volume_mismatch {
        return Err(GpuError::InvalidArgument(
            "dimension does not match depth/layers",
        ));
    }
    if desc.format.block_bytes().is_none() {
        return Err(GpuError::Unsupported("format has no texel size"));
    }
    if desc.format.is_block_compressed() {
        if !features.texture_compression_bc {
            return Err(GpuError::Unsupported("texture compression bc"));
        }
        if desc.sample_count > 1 {
            return Err(GpuError::Unsupported("multisampled compressed texture"));
        }
        if desc.dimension == TextureDimension::D1 {
            return Err(GpuError::Unsupported("1D compressed texture"));
        }
        if desc.usage.render_target || desc.usage.depth_stencil || desc.usage.unordered_access {
            return Err(GpuError::Unsupported("compressed texture usage"));
        }
    }
    if !features.accepts_texture(desc) {
        return Err(GpuError::OutOfRange);
    }
    if desc.memory == MemoryClass::DeviceHostCoherent {
        return Err(GpuError::Unsupported(
            "device-local host-coherent textures are unsupported",
        ));
    }
    Ok(())
}
