//! The object-safe [`HostGpu`] trait — the whole neutral device surface.
//!
//! # The one-way rule
//!
//! An external GPU runtime depends on this crate; this crate depends on nothing
//! but `std`. The direction never reverses:
//!
//! ```text
//! external runtime + D3D12 adapter  ──►  gantry-host-api  ◄──  VkHost
//! ```
//!
//! Gantry (this repository) never depends on an external runtime, and this
//! crate never depends on `gantry-host`. `VkHost` lives in `crates/gantry-host`
//! and implements [`HostGpu`] over Vulkan 1.3; a companion D3D12 adapter can
//! live in an external host runtime and implement the same trait. Neither
//! adapter is a dependency of the other.
//!
//! # Object safety
//!
//! [`HostGpu`] is designed to be used as `Box<dyn HostGpu>` or `&dyn HostGpu`:
//! every method takes `&self`, no method is generic, and there are no associated
//! types or constants. Handles are opaque generational [`Id`](crate::Id)s
//! minted by the implementation, not associated types, so one trait object can
//! own buffers, textures, pipelines, command lists and a swapchain at once.
//!
//! The trait is `Send + Sync`. Implementations synchronise internally, so a
//! caller may record from one thread while another waits on a fence; nothing in
//! this API requires an external lock.
//!
//! # Lifecycle
//!
//! - A create call returns an id; a destroy call consumes it. Destroying an
//!   unknown or already-destroyed id is a no-op. The caller must not destroy a
//!   resource the GPU may still be using: wait on the fence first.
//! - Reusing a destroyed slot must bump the generation, so a stale id is
//!   rejected with [`GpuError::InvalidHandle`](crate::GpuError::InvalidHandle) rather than aliasing the new
//!   object.
//! - A mapped range is valid from `map_buffer` to `unmap_buffer`, is bound to
//!   the host that minted it, and does not keep the buffer alive. Passing it to
//!   another host's `unmap_buffer` is ignored, because two hosts can hand out
//!   the same `BufferId` for different storage.
//! - Descriptor writes are not visible until `descriptors_written` names the
//!   range. A host backed by a descriptor buffer must flush there; a host where
//!   writes are immediately visible makes it a no-op.
//!
//! # What v0 covers
//!
//! The boot/menu path: adapter and device reports; buffers and textures
//! (2D/3D/array/mips/depth); semantic descriptor heaps; root signatures;
//! graphics and compute pipelines over DXIL or SPIR-V; command lists with
//! barriers, copies, clears, render passes, draws and dispatches; fences and
//! submission; and a single-plane swapchain. These are the required methods.
//!
//! Indirect draws, queries and timestamps, mesh shaders, sparse resources,
//! global barriers, memory commands and value waits
//! have entry points (see [Growth](HostGpu#growth)) whose default bodies answer
//! [`GpuError::Unsupported`](crate::GpuError::Unsupported) until a host
//! implements them. Texture detiling, upscaling and frame pacing are later
//! slices and are not expressible here yet.

use crate::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, CommandListKind,
    DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, FenceSignal, FenceWait,
    IndexBufferView, IndirectArgs, RenderPassDesc, RenderPassDescEx, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, TextureResolve, VertexBufferView, Viewport,
};
use crate::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange, TextureViewSlots,
};
use crate::device::{
    AdapterInfo, DeviceInfo, Features, HostImportBudget, HostMemoryStats, MemoryBudgetUsage,
};
use crate::error::GpuResult;
use crate::execution::{GlobalBarrier, MemoryCopy, ValueWait, ValueWrite};
use crate::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, QueryHeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId, TilePoolId,
};
use crate::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc,
    MeshPipelineDescEx, RootSignatureDesc, RootSignatureDescEx,
};
use crate::query::{QueryHeapDesc, QueryRange};
use crate::resource::{
    BufferDesc, ComponentMapping, GpuAddress, MappedRange, MemoryHeapDesc, MemoryRequirements,
    SubresourceRange, TextureDesc, TextureViewDesc,
};
use crate::sparse::{
    SparseMemoryStats, SparseTimingStats, TextureTiling, TileMapping, TilePoolDesc,
};
use crate::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

/// A neutral GPU host: the one seam every runtime adapter implements.
///
/// Read the [module documentation](self) for the dependency rule, the object
/// safety contract and the lifecycle rules. The methods are grouped by what they
/// create or record; none of them blocks except the explicit waits.
///
/// # Growth
///
/// The trait grows without breaking an implementor. RFC 0009,
/// `docs/rfc/0009-hostgpu-api-growth.md`, is the full rule:
///
/// - **The required methods are frozen.** Every method without a default body
///   (the device, buffer, texture, descriptor, pipeline, command-list, fence
///   and swapchain groups) keeps its name and signature, and no required
///   method is added or removed. An adapter that compiles against this
///   version keeps compiling.
/// - **A new capability is a set of default methods.** Each default body
///   returns [`GpuError::Unsupported`](crate::GpuError::Unsupported) naming
///   the capability — `"indirect draws"`, `"queries"`, `"timestamps"`,
///   `"mesh shaders"`, `"sparse resources"` (RFC 0009), `"global barriers"`,
///   `"memory commands"`, `"value waits"` (RFC 0010) or
///   `"selective depth/stencil clears"` today — and a destroy
///   defaults to a no-op, because a host that cannot create the object never
///   minted an id to destroy. A host opts in by overriding the capability's
///   methods.
/// - **Each capability has a [`Features`] flag that defaults to `false`.** A
///   host sets it only when it overrides the capability's methods, and a
///   caller checks it before calling them instead of probing for the error.
/// - **A signature change needs a new method or a new trait.** A required or
///   defaulted method is never re-typed in place; a capability that needs
///   different arguments adds another default method under a new name, and a
///   change to the required set is a new trait version.
pub trait HostGpu: Send + Sync {
    // ── device ──────────────────────────────────────────────────────────────

    /// The adapter the device was opened on.
    fn adapter_info(&self) -> &AdapterInfo;

    /// The device's version, memory model and budget.
    fn device_info(&self) -> DeviceInfo;

    /// Optional features and hard limits.
    fn features(&self) -> &Features;

    // ── buffers ─────────────────────────────────────────────────────────────

    /// Allocate a buffer.
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId>;

    /// Release a buffer. A no-op for an unknown or destroyed id.
    ///
    /// The caller must have waited for any submission that read or wrote it.
    /// Destroying a buffer that is still mapped is allowed: the host keeps the
    /// storage alive until [`HostGpu::unmap_buffer`] so a live
    /// [`MappedRange`] never points at freed memory.
    fn destroy_buffer(&self, buffer: BufferId);

    /// The description the buffer was created with.
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc>;

    /// The buffer's GPU address, which a buffer descriptor and a shader
    /// constant both use.
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress>;

    /// Map `offset..offset + size` of a host-visible buffer.
    ///
    /// Fails with [`GpuError::Unsupported`](crate::GpuError::Unsupported) for a
    /// [`MemoryClass::Device`](crate::resource::MemoryClass::Device) buffer and
    /// with [`GpuError::OutOfRange`](crate::GpuError::OutOfRange) when the
    /// window leaves the buffer. `size` must be non-zero.
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>>;

    /// Unmap a range returned by [`HostGpu::map_buffer`]. A no-op for a range
    /// that is not currently mapped on this host, including a range another
    /// host minted: handles are only unique inside one host, so the range's
    /// [`HostToken`](crate::resource::HostToken) must match this host's before
    /// any mapping state is cleared or deferred storage is released.
    ///
    /// The host makes the mapped writes visible to the device (and device
    /// writes visible to the CPU) before this returns; a coherent-memory host
    /// has nothing to do, a non-coherent one flushes or invalidates here.
    fn unmap_buffer(&self, range: MappedRange<'_>);

    // ── textures and views ───────────────────────────────────────────────────

    /// Allocate a texture.
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId>;

    /// Release a texture and every view over it. A no-op for an unknown or
    /// destroyed id.
    fn destroy_texture(&self, texture: TextureId);

    /// The description the texture was created with.
    ///
    /// A swapchain image is a texture too and answers with the swapchain's
    /// current format and extent.
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc>;

    /// Create a view over a texture (or a swapchain image) for a descriptor or
    /// a render pass.
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId>;

    /// Release a view. A no-op for an unknown or destroyed id.
    fn destroy_texture_view(&self, view: TextureViewId);

    // ── descriptors ──────────────────────────────────────────────────────────

    /// Allocate a homogeneous descriptor heap.
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId>;

    /// Release a heap. A no-op for an unknown or destroyed id.
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId);

    /// Write `descriptors` into consecutive slots starting at `first`.
    ///
    /// Every descriptor must match the heap's
    /// [`DescriptorKind`](crate::descriptor::DescriptorKind); the write fails
    /// with [`GpuError::InvalidArgument`](crate::GpuError::InvalidArgument)
    /// otherwise, and with
    /// [`GpuError::OutOfRange`](crate::GpuError::OutOfRange) when the run
    /// leaves the heap. A sampler that uses
    /// [`AddressMode::MirrorOnce`](crate::descriptor::AddressMode::MirrorOnce)
    /// is refused whole with `Unsupported("sampler mirror once")` unless
    /// [`Features::sampler_mirror_once`](crate::device::Features::sampler_mirror_once)
    /// is set. The write is not visible to the GPU until
    /// [`HostGpu::descriptors_written`] names the range.
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()>;

    /// Copy descriptors between heaps of the same kind.
    ///
    /// Both sides must have the same non-zero length
    /// ([`DescriptorCopy::is_balanced`]); a mismatch is
    /// [`GpuError::InvalidArgument`](crate::GpuError::InvalidArgument).
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()>;

    /// Announce that descriptors in `range` now hold visible contents.
    ///
    /// This is the one notification a host needs to make a write visible to the
    /// GPU: a descriptor-buffer host flushes or barriers the heap here, a host
    /// whose descriptor writes are immediate treats it as a no-op. It must be
    /// called after the writes that changed the range and before the draw or
    /// dispatch that reads it. A range that is stale or unknown is ignored.
    fn descriptors_written(&self, range: DescriptorRange);

    // ── pipelines ────────────────────────────────────────────────────────────

    /// Create a root signature.
    ///
    /// A Vulkan host lays the signature out as one push-constant block of
    /// inline constants, buffer descriptors and table addresses, with no
    /// descriptor set or binding for any buffer, and refuses a signature that
    /// does not fit. The layout, the shader-side contract and the named
    /// refusals are RFC 0008, `docs/rfc/0008-root-signature-addressing.md`.
    /// A static sampler that uses
    /// [`AddressMode::MirrorOnce`](crate::descriptor::AddressMode::MirrorOnce)
    /// is refused with `Unsupported("sampler mirror once")` unless
    /// [`Features::sampler_mirror_once`](crate::device::Features::sampler_mirror_once)
    /// is set.
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId>;

    /// Release a root signature.
    fn destroy_root_signature(&self, signature: RootSignatureId);

    /// Create a graphics pipeline.
    ///
    /// The two shader stages may be in different formats; a host that cannot
    /// consume the requested [`ShaderFormat`](crate::pipeline::ShaderFormat)
    /// answers [`GpuError::Unsupported`](crate::GpuError::Unsupported) instead
    /// of translating silently.
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId>;

    /// Release a graphics pipeline.
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId);

    /// Create a compute pipeline.
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId>;

    /// Release a compute pipeline.
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId);

    // ── command lists ────────────────────────────────────────────────────────

    /// Create a command list that may record `kind`.
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId>;

    /// Release a command list. A no-op for an unknown or destroyed id, and the
    /// caller must ensure it is not in flight.
    fn destroy_command_list(&self, list: CommandListId);

    /// Start recording. The list must not already be recording.
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()>;

    /// Finish recording. The list may be submitted afterwards.
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()>;

    /// Discard anything recorded and return to the closed state.
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()>;

    /// Transition resources between states.
    ///
    /// Every barrier's `before` must be the state the resource is actually in;
    /// hosts are not required to invent a transition they were not told about.
    /// An empty batch is legal and records nothing.
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()>;

    /// Copy bytes between buffers.
    ///
    /// Both ranges must be inside their buffers and must not overlap; an
    /// overlapping copy is refused with
    /// [`GpuError::InvalidArgument`](crate::GpuError::InvalidArgument).
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()>;

    /// Copy texels or blocks between textures.
    ///
    /// Formats must satisfy
    /// [`copy_compatible`](crate::resource::copy_compatible), and coordinates
    /// follow [`TextureCopy`] (`extent` in source
    /// texels, scaling between 4×4 compressed and 1×1 uncompressed formats).
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()>;

    /// Copy rows from a buffer into a texture.
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()>;

    /// Copy rows from a texture into a buffer.
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()>;

    /// Clear a colour attachment to `color`.
    ///
    /// `color` is four `f32`s for every format. A float or unorm format
    /// stores the components it has. For an integer format
    /// ([`Format::is_integer`](crate::resource::Format::is_integer):
    /// `R32Uint`, `R16Uint` and `R8Uint`) each component converts as the
    /// D3D11.1 `ClearView` documentation states for integer formats: the value
    /// is read as an integral float and rounded toward zero, NaN becomes 0, and
    /// a value or infinity outside the format's range clamps to it (`0..=255`
    /// for `R8Uint`, `0..=65535` for `R16Uint`, `0..=u32::MAX` for
    /// `R32Uint`). `A8Unorm` stores `color[3]` (RFC 0011 section 4.3).
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()>;

    /// Clear a depth/stencil attachment.
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()>;

    /// Begin a render pass over `desc`'s attachments.
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()>;

    /// End the current render pass.
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()>;

    /// Set the viewports for subsequent draws.
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()>;

    /// Set the scissor rectangles for subsequent draws.
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()>;

    /// Bind a graphics pipeline.
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()>;

    /// Bind a compute pipeline.
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()>;

    /// Bind inline root constants.
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()>;

    /// Bind a single-buffer root descriptor.
    fn set_root_descriptor(&self, list: CommandListId, descriptor: RootDescriptor)
    -> GpuResult<()>;

    /// Bind a descriptor table.
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()>;

    /// Bind vertex buffers starting at `first_slot`.
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()>;

    /// Bind an index buffer.
    ///
    /// The binding is recording state: it lasts until the next
    /// [`HostGpu::reset_command_list`] or the next
    /// [`HostGpu::begin_command_list`], survives any number of recorded
    /// commands in between, and bounds every later [`HostGpu::draw_indexed`].
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()>;

    /// Draw without indices.
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()>;

    /// Draw with indices.
    ///
    /// An index buffer must be bound with [`HostGpu::set_index_buffer`], and the
    /// draw's `first_index..first_index + index_count` must fit inside that
    /// view's [`IndexBufferView::index_count`]. A draw with no binding, or one
    /// that runs past the end, is refused rather than silently dropped.
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()>;

    /// Dispatch compute work.
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()>;

    // ── fences and submission ────────────────────────────────────────────────

    /// Create a timeline fence starting at `initial_value`.
    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId>;

    /// Release a fence. A no-op for an unknown or destroyed id, and the caller
    /// must ensure nothing waits on it.
    fn destroy_fence(&self, fence: FenceId);

    /// The fence's current completed value.
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64>;

    /// Submit recorded command lists.
    ///
    /// `desc.wait` makes the submission wait until that fence reaches its
    /// value; `desc.signal` makes it signal its value when the submission
    /// completes. A submission with no signal is legal; the caller then waits
    /// only through [`HostGpu::wait_idle`] or a later submission's signal.
    ///
    /// A submission may name no command list when it names a wait or a signal:
    /// a signal-only submission signals its fence once everything submitted
    /// before it has completed. One that names no list, no wait and no signal
    /// does nothing, and a host may refuse it.
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()>;

    /// Wait until `fence` reaches `value`.
    ///
    /// `None` waits forever; `Some(nanoseconds)` returns
    /// [`GpuError::Timeout`](crate::GpuError::Timeout) when the value is not
    /// reached in time. Waiting for a value the fence has already reached
    /// succeeds immediately.
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()>;

    /// Wait until every submitted command has completed.
    fn wait_idle(&self) -> GpuResult<()>;

    /// What this host saw of a device loss: `None` from a host that saw none, and from one
    /// that keeps no account of it.
    ///
    /// The report is kept when the call that found the loss has had its answer from the
    /// driver and the driver has been asked for its fault information. Until then, while that
    /// call is still in the driver among other times, this answers `None`. It may be asked
    /// from another thread, and can answer before the failing call has returned to its caller.
    fn lost_device_report(&self) -> Option<crate::loss::LostDeviceReport> {
        None
    }

    // ── swapchain ────────────────────────────────────────────────────────────

    /// Create a single-plane swapchain over `desc`'s surface.
    ///
    /// The actual format may differ from the requested one if the surface does
    /// not support it; [`SwapchainInfo`] reports what was created.
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId>;

    /// Release a swapchain and its images.
    fn destroy_swapchain(&self, swapchain: SwapchainId);

    /// What the swapchain currently is.
    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo>;

    /// Acquire the next back buffer.
    ///
    /// Returns [`GpuError::OutOfDate`](crate::GpuError::OutOfDate) when the
    /// surface no longer matches the swapchain and
    /// [`GpuError::SurfaceLost`](crate::GpuError::SurfaceLost) when the surface
    /// is gone; both are the caller's cue to resize or recreate.
    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage>;

    /// Present an image acquired from this swapchain.
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult>;

    /// Resize the swapchain, bumping its generation.
    ///
    /// A zero width or height is legal and means minimised: the swapchain
    /// reports an empty [`SwapchainInfo`], acquires fail with
    /// [`GpuError::OutOfDate`](crate::GpuError::OutOfDate), and nothing is
    /// presented until a non-zero resize.
    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo>;

    // ── growth: default methods only (RFC 0009) ──────────────────────────────
    //
    // Nothing below is required. Every body answers the capability's named
    // `Unsupported` (a destroy is a no-op), and the matching `Features` flag
    // stays false until a host overrides the group.

    // ── indirect draws ───────────────────────────────────────────────────────

    /// Draw from [`DrawArgs`] records the GPU reads at `args.address`.
    ///
    /// Recorded like [`HostGpu::draw`]: inside a render pass, with a graphics
    /// pipeline bound. Requires [`Features::indirect_draws`]; the default
    /// answers `Unsupported("indirect draws")`.
    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        let _ = (list, args);
        Err(crate::GpuError::Unsupported("indirect draws"))
    }

    /// Draw from [`DrawIndexedArgs`] records the GPU reads at `args.address`.
    ///
    /// Recorded like [`HostGpu::draw_indexed`], against the bound index
    /// buffer; the indices each record names are not bounds-checked on the
    /// CPU, because the CPU never sees them. Requires
    /// [`Features::indirect_draws`]; the default answers
    /// `Unsupported("indirect draws")`.
    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        let _ = (list, args);
        Err(crate::GpuError::Unsupported("indirect draws"))
    }

    /// Dispatch the one [`DispatchArgs`] record the GPU reads at `address`
    /// (4-byte aligned, [`IndirectArgs::DISPATCH_RECORD_BYTES`] long).
    ///
    /// Recorded like [`HostGpu::dispatch`], with a compute pipeline bound.
    /// Requires [`Features::indirect_draws`]; the default answers
    /// `Unsupported("indirect draws")`.
    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        let _ = (list, address);
        Err(crate::GpuError::Unsupported("indirect draws"))
    }

    // ── queries and timestamps ───────────────────────────────────────────────

    /// Create a heap of query slots.
    ///
    /// Requires [`Features::queries`] for an occlusion heap and
    /// [`Features::timestamps`] for a timestamp heap; the default answers
    /// `Unsupported` with [`QueryKind::capability`](crate::query::QueryKind::capability),
    /// `"queries"` or `"timestamps"`.
    fn create_query_heap(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        Err(crate::GpuError::Unsupported(desc.kind.capability()))
    }

    /// Release a query heap. A no-op for an unknown or destroyed id, which is
    /// every id on a host that cannot create one.
    fn destroy_query_heap(&self, heap: QueryHeapId) {
        let _ = heap;
    }

    /// Reset `range` before it is recorded into again.
    ///
    /// A host whose queries need no reset records nothing. Requires
    /// [`Features::queries`] or [`Features::timestamps`]; the default answers
    /// `Unsupported("queries")`.
    fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
        let _ = (list, range);
        Err(crate::GpuError::Unsupported("queries"))
    }

    /// Start counting into slot `index` of an occlusion heap.
    ///
    /// Requires [`Features::queries`]; the default answers
    /// `Unsupported("queries")`.
    fn begin_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        let _ = (list, heap, index);
        Err(crate::GpuError::Unsupported("queries"))
    }

    /// Stop counting into slot `index`, which [`HostGpu::begin_query`] started
    /// on the same list.
    ///
    /// Requires [`Features::queries`]; the default answers
    /// `Unsupported("queries")`.
    fn end_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        let _ = (list, heap, index);
        Err(crate::GpuError::Unsupported("queries"))
    }

    /// Write the results of `range` to GPU memory at `destination`.
    ///
    /// Each slot becomes one little-endian `u64`, packed in slot order, so
    /// the write is [`QueryRange::resolved_bytes`] long; `destination` is
    /// 8-byte aligned. Requires [`Features::queries`] or
    /// [`Features::timestamps`]; the default answers `Unsupported("queries")`.
    fn resolve_queries(
        &self,
        list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        let _ = (list, range, destination);
        Err(crate::GpuError::Unsupported("queries"))
    }

    /// Write the GPU clock into slot `index` of a timestamp heap once every
    /// earlier command on the list has completed.
    ///
    /// Requires [`Features::timestamps`]; the default answers
    /// `Unsupported("timestamps")`.
    fn write_timestamp(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        let _ = (list, heap, index);
        Err(crate::GpuError::Unsupported("timestamps"))
    }

    // ── mesh shaders ─────────────────────────────────────────────────────────

    /// Create a mesh pipeline: a graphics pipeline with an optional task stage
    /// and a mesh stage in place of vertex input.
    ///
    /// The result is bound with [`HostGpu::bind_graphics_pipeline`] and
    /// released with [`HostGpu::destroy_graphics_pipeline`].
    /// [`HostGpu::create_mesh_pipeline_ex`] is the form that can pin a subgroup
    /// size. Requires [`Features::mesh_shaders`]; the default answers
    /// `Unsupported("mesh shaders")`.
    fn create_mesh_pipeline(&self, desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        let _ = desc;
        Err(crate::GpuError::Unsupported("mesh shaders"))
    }

    /// Launch `args.x * args.y * args.z` task workgroups (mesh workgroups
    /// when the pipeline has no task stage) with a mesh pipeline bound,
    /// inside a render pass.
    ///
    /// Requires [`Features::mesh_shaders`]; the default answers
    /// `Unsupported("mesh shaders")`.
    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        let _ = (list, args);
        Err(crate::GpuError::Unsupported("mesh shaders"))
    }

    // ── sparse resources ─────────────────────────────────────────────────────

    /// Create a reserved buffer: an address range with no memory until
    /// [`HostGpu::update_tile_mappings`] maps its tiles.
    ///
    /// The result is an ordinary [`BufferId`], released with
    /// [`HostGpu::destroy_buffer`]; it cannot be mapped. Requires
    /// [`Features::sparse_resources`]; the default answers
    /// `Unsupported("sparse resources")`.
    fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let _ = desc;
        Err(crate::GpuError::Unsupported("sparse resources"))
    }

    /// Create a reserved texture, whose tiles have no memory until
    /// [`HostGpu::update_tile_mappings`] maps them.
    ///
    /// The result is an ordinary [`TextureId`], released with
    /// [`HostGpu::destroy_texture`]. Only the textures
    /// [`check_reserved_texture`](crate::sparse::check_reserved_texture)
    /// accepts can be reserved, and only in a format and usage the device has
    /// 64 KiB tiles for; the others are `Unsupported("sparse textures")`.
    /// Requires [`Features::sparse_textures`]; the default answers
    /// `Unsupported("sparse resources")`.
    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        let _ = desc;
        Err(crate::GpuError::Unsupported("sparse resources"))
    }

    /// Allocate a pool of tile memory.
    ///
    /// Requires [`Features::sparse_textures`] or
    /// [`Features::sparse_resources`]; the default answers
    /// `Unsupported("sparse resources")`.
    fn create_tile_pool(&self, desc: &TilePoolDesc) -> GpuResult<TilePoolId> {
        let _ = desc;
        Err(crate::GpuError::Unsupported("sparse resources"))
    }

    /// Release a tile pool. A no-op for an unknown or destroyed id, which is
    /// every id on a host that cannot create one.
    ///
    /// Tiles may still map into the pool: the host keeps its memory until the
    /// last such mapping is gone and the work submitted before has finished.
    /// No new mapping may name the pool.
    ///
    /// The host returns the memory in a later call that finds them finished,
    /// a submission or a destroy among them. After [`HostGpu::wait_idle`] it
    /// is returned.
    fn destroy_tile_pool(&self, pool: TilePoolId) {
        let _ = pool;
    }

    /// Apply `mappings` in order, and make later submissions wait for them.
    ///
    /// This is a queue operation, not a recording, ordered with
    /// [`HostGpu::submit`]: work submitted earlier sees the old mappings and
    /// work submitted later sees the new ones. A later mapping of the same
    /// tile replaces an earlier one. All of them apply or none.
    /// [`TileTable::apply`](crate::sparse::TileTable::apply) holds the
    /// refusals every host shares. Requires [`Features::sparse_textures`] for
    /// texture regions and [`Features::sparse_resources`] for buffer regions;
    /// the default answers `Unsupported("sparse resources")`.
    fn update_tile_mappings(&self, mappings: &[TileMapping]) -> GpuResult<()> {
        let _ = mappings;
        Err(crate::GpuError::Unsupported("sparse resources"))
    }

    // ── global barriers (RFC 0010) ───────────────────────────────────────────

    /// Order the work recorded before this call against the work recorded
    /// after it, for the whole device rather than one resource.
    ///
    /// Each element is one [`GlobalBarrier`]: every earlier command finishes
    /// its `before` stages before any later command starts an `after` stage,
    /// and the `before_access` writes become available and visible to the
    /// `after_access`. No resource changes state; a layout transition stays
    /// the required [`HostGpu::barriers`]. An empty slice records nothing.
    /// [`GlobalBarrier::check`] holds the refusals every host shares.
    /// Requires [`Features::global_barriers`]; the default answers
    /// `Unsupported("global barriers")`.
    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        let _ = (list, barriers);
        Err(crate::GpuError::Unsupported("global barriers"))
    }

    // ── memory commands (RFC 0010) ───────────────────────────────────────────

    /// Copy `copy.size` bytes between two GPU addresses once every earlier
    /// command on the list has finished.
    ///
    /// The ranges must not overlap. A later reader of the destination needs a
    /// barrier whose first scope covers the write, as for
    /// [`HostGpu::copy_buffer`]. Requires [`Features::memory_commands`]; the
    /// default answers `Unsupported("memory commands")`.
    fn copy_memory(&self, list: CommandListId, copy: MemoryCopy) -> GpuResult<()> {
        let _ = (list, copy);
        Err(crate::GpuError::Unsupported("memory commands"))
    }

    /// Write a 32- or 64-bit value to a GPU address once every earlier
    /// command on the list has finished.
    ///
    /// Exactly 4 or 8 little-endian bytes are written; an 8-byte write is not
    /// promised to be single-copy atomic. Requires
    /// [`Features::memory_commands`]; the default answers
    /// `Unsupported("memory commands")`.
    fn write_value(&self, list: CommandListId, write: ValueWrite) -> GpuResult<()> {
        let _ = (list, write);
        Err(crate::GpuError::Unsupported("memory commands"))
    }

    // ── value waits (RFC 0010) ───────────────────────────────────────────────

    /// Hold every command recorded after this call until the value at
    /// `wait.address` compares true, once every earlier command on the list
    /// has finished. [`ValueWait::holds`] is the one definition of the
    /// comparison.
    ///
    /// Requires [`Features::value_waits`]; the default answers
    /// `Unsupported("value waits")`.
    fn wait_value(&self, list: CommandListId, wait: ValueWait) -> GpuResult<()> {
        let _ = (list, wait);
        Err(crate::GpuError::Unsupported("value waits"))
    }

    // ── selective depth/stencil clears ──────────────────────────────────────

    /// Clear `depth`, `stencil`, or both planes of depth/stencil `view` outside
    /// a render pass without touching the omitted plane.
    ///
    /// A host with [`Features::selective_depth_stencil_clears`] validates `list`
    /// and `view` for `(None, None)` as a no-op, clears only the requested
    /// planes, and refuses a `stencil` clear on a depth-only format.
    ///
    /// Requires [`Features::selective_depth_stencil_clears`]; the default
    /// answers `Unsupported("selective depth/stencil clears")`.
    fn clear_depth_stencil_planes(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> GpuResult<()> {
        let _ = (list, view, depth, stencil);
        Err(crate::GpuError::Unsupported(
            "selective depth/stencil clears",
        ))
    }

    // ── extended samplers (RFC 0012) ─────────────────────────────────────────

    /// Create a root signature whose static samplers are extended
    /// ([`SamplerDescEx`](crate::descriptor::SamplerDescEx)): the same
    /// parameters, registers and rows as
    /// [`create_root_signature`](HostGpu::create_root_signature), with
    /// separate min/mag filters, and a reduction mode or custom border colour
    /// where the host reports them.
    ///
    /// Requires [`Features::extended_samplers`]; the default answers
    /// `Unsupported("extended samplers")`. A `Descriptor::SamplerEx` written
    /// to a sampler heap is gated by the same flag.
    fn create_root_signature_ex(
        &self,
        desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        let _ = desc;
        Err(crate::GpuError::Unsupported("extended samplers"))
    }

    // ── descriptor heap roots (RFC 0013) ─────────────────────────────────────

    /// Set the shader-visible descriptor heaps a recording list reads
    /// through [`RootParameter::ResourceHeap`](crate::pipeline::RootParameter::ResourceHeap)
    /// and [`RootParameter::SamplerHeap`](crate::pipeline::RootParameter::SamplerHeap).
    ///
    /// D3D12's `SetDescriptorHeaps`: all the heaps in use are set in one call,
    /// every previously set heap is unset by it, and at most one heap of each
    /// class is named. A heap of kind `Sampler` is the sampler heap; any other
    /// kind is the resource heap. Two heaps of one class are
    /// `InvalidArgument("descriptor heaps of one kind")`, a heap that is not
    /// shader visible `InvalidArgument("descriptor heap is not shader
    /// visible")` and a destroyed heap `InvalidHandle`; an empty slice unsets
    /// both. It records into a graphics or compute list.
    ///
    /// Requires [`Features::descriptor_heap_roots`]; the default answers
    /// `Unsupported("descriptor heap roots")`.
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        let _ = (list, heaps);
        Err(crate::GpuError::Unsupported("descriptor heap roots"))
    }

    // ── mesh shaders, continued (RFC 0014) ───────────────────────────────────

    /// Create a mesh pipeline that may pin an exact subgroup size for the mesh
    /// stage.
    ///
    /// [`HostGpu::create_mesh_pipeline`] is this call with
    /// [`MeshPipelineDescEx::subgroup_size`] `None`:
    /// [`MeshPipelineDesc`] has public fields, so the size is carried by a new
    /// description under a new name (RFC 0009 section 2.4). The result is a
    /// [`GraphicsPipelineId`], bound and destroyed like any other graphics
    /// pipeline.
    ///
    /// Requires [`Features::mesh_shaders`]; the default answers
    /// `Unsupported("mesh shaders")`.
    fn create_mesh_pipeline_ex(
        &self,
        desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let _ = desc;
        Err(crate::GpuError::Unsupported("mesh shaders"))
    }

    /// Launch mesh workgroups from [`DispatchArgs`] records the GPU reads at
    /// `args.address` (group counts X, Y and Z as `u32`s,
    /// [`IndirectArgs::MESH_RECORD_BYTES`] each; build the argument with
    /// [`IndirectArgs::mesh_draws`]).
    ///
    /// Recorded like [`HostGpu::draw_mesh_tasks`]: inside a render pass, with a
    /// mesh pipeline bound. `args.count`, `args.stride` and
    /// `args.count_address` mean what they mean for
    /// [`HostGpu::draw_indirect`]. A host with [`Features::mesh_shaders`] and
    /// without [`Features::indirect_draws`] answers
    /// `Unsupported("indirect draws")`.
    ///
    /// The host cannot read a record the GPU has not written, so keeping each
    /// group count within the device's mesh limits and their product within
    /// the total is the caller's to guarantee, as for D3D12's `ExecuteIndirect`
    /// and for [`HostGpu::dispatch_indirect`].
    ///
    /// Requires [`Features::mesh_shaders`]; the default answers
    /// `Unsupported("mesh shaders")`.
    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        let _ = (list, args);
        Err(crate::GpuError::Unsupported("mesh shaders"))
    }

    // ── stencil reference ────────────────────────────────────────────────────

    /// Set the stencil reference the draws that follow compare against and
    /// `Replace` into the stencil plane (D3D12's `OMSetStencilRef`: one
    /// reference for both faces).
    ///
    /// It is list state, 0 when the list begins or is reset, and it persists
    /// across pipeline binds and draws until set again, so one pipeline serves
    /// every reference. Only the low eight bits are used, as the stencil
    /// plane is eight bits wide. It has no effect on a draw whose pipeline
    /// has no [`DepthState::stencil`](crate::pipeline::DepthState::stencil).
    /// Valid on a graphics list inside or outside a render pass.
    ///
    /// Requires [`Features::stencil_reference`]; the default answers
    /// `Unsupported("stencil reference")`.
    fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
        let _ = (list, reference);
        Err(crate::GpuError::Unsupported("stencil reference"))
    }

    // ── depth bounds ─────────────────────────────────────────────────────────

    /// Set the depth bounds range the draws that follow test stored depth
    /// against (D3D12's `OMSetDepthBounds`): a sample whose depth in the
    /// attachment is outside `[min_depth, max_depth]`, endpoints included,
    /// discards its coverage.
    ///
    /// It is list state, `[0.0, 1.0]` when the list begins or is reset, and
    /// it persists across pipeline binds and draws until set again, so one
    /// pipeline with
    /// [`DepthState::depth_bounds_test`](crate::pipeline::DepthState::depth_bounds_test)
    /// serves every range. It has no effect on a draw whose pipeline has no
    /// bounds test. Valid on a graphics list inside or outside a render
    /// pass. The range must satisfy `0.0 <= min_depth <= max_depth <= 1.0`
    /// ([`check_depth_bounds_range`](crate::pipeline::check_depth_bounds_range));
    /// a host that implements the method refuses any other range with
    /// `InvalidArgument("depth bounds range")` and records nothing. The
    /// neutral contract narrows D3D12 here: `OMSetDepthBounds` accepts an
    /// inverted range (every sample then fails) and converts a NaN bound
    /// to 0, but this API refuses both shapes, and any bound outside
    /// `[0, 1]`, so a caller modelling D3D12 must map those cases itself.
    ///
    /// Requires [`Features::depth_bounds`]; the default answers
    /// `Unsupported("depth bounds")`.
    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        let _ = (list, min_depth, max_depth);
        Err(crate::GpuError::Unsupported("depth bounds"))
    }

    // ── graphics subgroup-size pinning ───────────────────────────────────────

    /// Create a graphics pipeline with extended per-stage options
    /// ([`GraphicsPipelineDescEx`]), including optional Vulkan 1.3 required
    /// subgroup sizes on the vertex and/or fragment stages.
    ///
    /// The default implementation refuses with `Unsupported("subgroup size")`
    /// without mutating state (RFC 0009 section 2.2), so hosts that have not
    /// implemented graphics subgroup-size pinning never silently ignore a
    /// requested width. Callers with no subgroup sizes may use
    /// [`Self::create_graphics_pipeline`].
    fn create_graphics_pipeline_ex(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let _ = desc;
        Err(crate::GpuError::Unsupported("subgroup size"))
    }

    // ── blend factor, sparse render targets, multi/counted indirect dispatch ──

    /// Set the RGBA blend constant factor for draws whose bound pipeline uses
    /// [`BlendFactor::ConstantColor`](crate::pipeline::BlendFactor::ConstantColor),
    /// [`BlendFactor::OneMinusConstantColor`](crate::pipeline::BlendFactor::OneMinusConstantColor),
    /// [`BlendFactor::ConstantAlpha`](crate::pipeline::BlendFactor::ConstantAlpha),
    /// or [`BlendFactor::OneMinusConstantAlpha`](crate::pipeline::BlendFactor::OneMinusConstantAlpha)
    /// (D3D12 `OMSetBlendFactor` / Vulkan `vkCmdSetBlendConstants`).
    ///
    /// List state, `[1.0, 1.0, 1.0, 1.0]` on begin or reset, persisting across
    /// pipeline binds and draws. Valid on a graphics list inside or outside a
    /// render pass. Requires [`Features::blend_factor`]; default answers
    /// `Unsupported("blend factor")`.
    fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
        let _ = (list, factor);
        Err(crate::GpuError::Unsupported("blend factor"))
    }

    /// Begin a render pass with optional (`None`) colour attachment holes
    /// (`VK_FORMAT_UNDEFINED` / `VK_NULL_HANDLE`).
    ///
    /// Requires [`Features::sparse_render_targets`]; default answers
    /// `Unsupported("sparse render targets")`.
    fn begin_render_pass_ex(
        &self,
        list: CommandListId,
        desc: &RenderPassDescEx<'_>,
    ) -> GpuResult<()> {
        let _ = (list, desc);
        Err(crate::GpuError::Unsupported("sparse render targets"))
    }

    /// Launch up to `args.count` indirect compute dispatches from 12-byte
    /// `DispatchArgs` records at `args.address` (`args.stride` bytes apart),
    /// optionally capped on the GPU by a `u32` count at `args.count_address`.
    ///
    /// Recorded on a compute list outside a render pass with a compute pipeline
    /// bound. Requires [`Features::indirect_dispatch_multi`] (and
    /// [`Features::indirect_dispatch_count`] when `args.count_address.is_some()`).
    /// Default answers `Unsupported("indirect dispatch multi")`.
    fn dispatch_indirect_ex(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        let _ = (list, args);
        Err(crate::GpuError::Unsupported("indirect dispatch multi"))
    }

    // ── host memory import ───────────────────────────────────────────────────

    /// Minimum byte alignment required by [`Self::import_host_buffer`], or
    /// `None` when this host does not support zero-copy host virtual memory
    /// import (`VK_EXT_external_memory_host`).
    fn host_memory_import_alignment(&self) -> Option<u64> {
        None
    }

    /// Import an already-committed, alignment-matching host virtual memory
    /// range `[host_ptr, host_ptr + desc.size)` as a zero-copy GPU buffer.
    ///
    /// # Safety
    /// The caller guarantees that:
    /// - `[host_ptr, host_ptr + desc.size)` stays valid and committed until
    ///   after `destroy_buffer` returns and every GPU submission that could
    ///   access it has completed,
    /// - the range does not overlap another active imported host buffer, and
    /// - host and device accesses to the range are externally synchronized
    ///   according to `VK_EXT_external_memory_host`.
    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        let _ = (desc, host_ptr);
        Err(crate::GpuError::Unsupported("host memory import"))
    }

    // ── placed resources & aliased heaps (RFC 0021) ──────────────────────────

    /// Query the heap size and offset alignment required to place a buffer
    /// described by `desc` inside a [`MemoryHeapDesc`] heap.
    ///
    /// Requires [`Features::placed_resources`]; default answers
    /// `Unsupported("placed resources")`.
    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        let _ = desc;
        Err(crate::GpuError::Unsupported("placed resources"))
    }

    /// Query the heap size and offset alignment required to place a texture
    /// described by `desc` inside a [`MemoryHeapDesc`] heap.
    ///
    /// Requires [`Features::placed_resources`]; default answers
    /// `Unsupported("placed resources")`.
    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        let _ = desc;
        Err(crate::GpuError::Unsupported("placed resources"))
    }

    /// Allocate an explicit GPU memory heap for placed and aliased resources.
    ///
    /// Requires [`Features::placed_resources`]; default answers
    /// `Unsupported("placed resources")`.
    fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        let _ = desc;
        Err(crate::GpuError::Unsupported("placed resources"))
    }

    /// Release a heap handle. Placed resources already bound to the heap keep
    /// its backing memory alive until they are destroyed. A no-op for an
    /// unknown or already-destroyed id.
    fn destroy_heap(&self, heap: HeapId) {
        let _ = heap;
    }

    /// Create a buffer placed at `offset` bytes inside `heap`.
    ///
    /// Requires [`Features::placed_resources`]; default answers
    /// `Unsupported("placed resources")`.
    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        let _ = (heap, offset, desc);
        Err(crate::GpuError::Unsupported("placed resources"))
    }

    /// Create a texture placed at `offset` bytes inside `heap`.
    ///
    /// Requires [`Features::placed_resources`]; default answers
    /// `Unsupported("placed resources")`.
    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        let _ = (heap, offset, desc);
        Err(crate::GpuError::Unsupported("placed resources"))
    }

    // ── transfer clears and resolve ──────────────────────────────────────────

    /// Resolve a multisampled colour texture into a single-sampled colour texture
    /// outside a render pass.
    ///
    /// Source must be in [`ResourceState::CopySource`](crate::resource::ResourceState::CopySource)
    /// and destination in [`ResourceState::CopyDest`](crate::resource::ResourceState::CopyDest).
    /// Both windows must address a single mip level with matching layer counts,
    /// matching colour format, and `src.sample_count > 1` / `dst.sample_count == 1`.
    ///
    /// Requires [`Features::transfer_clears_and_resolve`]; default answers
    /// `Unsupported("transfer clears and resolve")`.
    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        let _ = (list, resolve);
        Err(crate::GpuError::Unsupported("transfer clears and resolve"))
    }

    /// Fill a 4-byte-aligned range of a buffer with a repeating 32-bit `data` word
    /// outside a render pass.
    ///
    /// The buffer must carry [`BufferUsage::copy_dest`](crate::resource::BufferUsage::copy_dest)
    /// and be in [`ResourceState::CopyDest`](crate::resource::ResourceState::CopyDest).
    /// `fill.offset` and `fill.size` must be multiples of 4, `fill.size` must be
    /// non-zero, and `fill.offset + fill.size` must not exceed the buffer's size.
    ///
    /// Requires [`Features::transfer_clears_and_resolve`]; default answers
    /// `Unsupported("transfer clears and resolve")`.
    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        let _ = (list, fill);
        Err(crate::GpuError::Unsupported("transfer clears and resolve"))
    }

    /// Clear a colour texture subresource window to an exact [`ClearColor`] outside
    /// a render pass.
    ///
    /// The texture must carry [`TextureUsage::copy_dest`](crate::resource::TextureUsage::copy_dest),
    /// be in [`ResourceState::CopyDest`](crate::resource::ResourceState::CopyDest),
    /// and have an uncompressed colour format. [`ClearColor`] variant must match
    /// the format class (`Float` for non-integer, `Uint` for unsigned integer,
    /// `Int` for signed integer).
    ///
    /// Requires [`Features::transfer_clears_and_resolve`]; default answers
    /// `Unsupported("transfer clears and resolve")`.
    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        let _ = (list, texture, subresource, color);
        Err(crate::GpuError::Unsupported("transfer clears and resolve"))
    }

    // ── live memory budget & usage ───────────────────────────────────────────

    /// Query live process-scoped device-local memory usage and budget
    /// (`VK_EXT_memory_budget`), or `None` when the host cannot report live
    /// memory budget information.
    ///
    /// Both fields of [`MemoryBudgetUsage`] are process-scoped sums over all
    /// `DEVICE_LOCAL` heaps, so `device_local_budget` is not total physical
    /// VRAM and `device_local_budget - device_local_usage` is not a promised
    /// free allocation size. A host that supports the query on a device with
    /// no `DEVICE_LOCAL` heap returns
    /// `Some(MemoryBudgetUsage { device_local_usage: 0, device_local_budget: 0 })`;
    /// `None` means the query is unavailable.
    fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        None
    }

    /// Usage and budget of the heap that imported host memory counts against,
    /// or `None` when the host imports no host memory.
    ///
    /// Every import counts in full, also one over pages that another import
    /// holds already. `budget - usage` is an advisory headroom signal rather
    /// than a promised size; without `usage`, `budget` is the heap's size.
    fn host_import_budget(&self) -> Option<HostImportBudget> {
        None
    }

    // ── host-side fence signalling ───────────────────────────────────────────

    /// Advance `fence` to `value` from the CPU without submitting GPU work.
    ///
    /// If `fence` is already scheduled at or above `value`, this is a no-op
    /// and returns `Ok(())`. Otherwise it signals the timeline fence to
    /// `value`, waking any thread blocked in [`HostGpu::wait_fence`] and
    /// allowing later submissions to wait on values up to `value`.
    ///
    /// Default answers [`GpuError::Unsupported`](crate::GpuError::Unsupported)`("signal_fence")`.
    fn signal_fence(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        let _ = (fence, value);
        Err(crate::GpuError::Unsupported("signal_fence"))
    }

    // ── persistent host pointer ──────────────────────────────────────────────

    /// Return the stable, persistently-mapped CPU base pointer for a
    /// host-visible buffer (such as
    /// [`MemoryClass::DeviceHostCoherent`](crate::resource::MemoryClass::DeviceHostCoherent),
    /// [`MemoryClass::Upload`](crate::resource::MemoryClass::Upload), or
    /// [`MemoryClass::Readback`](crate::resource::MemoryClass::Readback)).
    ///
    /// Unlike [`HostGpu::map_buffer`], this does not borrow `&self` for the
    /// lifetime of the pointer and does not consume the exclusive
    /// [`MappedRange`] slot. The returned pointer remains valid until
    /// [`HostGpu::destroy_buffer`] consumes `buffer` (or, if destroyed while
    /// mapped, until [`HostGpu::unmap_buffer`] finishes). Callers must
    /// synchronize CPU reads and writes with GPU submissions.
    ///
    /// Fails with [`GpuError::InvalidHandle`](crate::GpuError::InvalidHandle)
    /// for an unknown or destroyed id, and with
    /// [`GpuError::Unsupported`](crate::GpuError::Unsupported) for a
    /// non-host-visible buffer or a host that does not expose persistent
    /// pointers.
    ///
    /// Default answers [`GpuError::Unsupported`](crate::GpuError::Unsupported)`("buffer_host_ptr")`.
    fn buffer_host_ptr(&self, buffer: BufferId) -> GpuResult<*mut u8> {
        let _ = buffer;
        Err(crate::GpuError::Unsupported("buffer_host_ptr"))
    }

    // ── host-tracked GPU memory statistics ───────────────────────────────────

    /// Snapshot real GPU memory allocations and CPU-side graphics object counts
    /// currently tracked by this host, or `None` when the host does not report
    /// allocation statistics.
    ///
    /// Reads maintained host counters without issuing GPU work or scanning
    /// resource tables, so it is cheap enough to poll periodically (for example
    /// every 2 seconds).
    ///
    /// # Subset and disjointness rules
    ///
    /// See [`HostMemoryStats`] and
    /// [`MemoryKindStats`](crate::device::MemoryKindStats) for the exact subset
    /// relationships between fields. In summary:
    /// - Within each [`MemoryKindStats`](crate::device::MemoryKindStats),
    ///   `bytes_requested <= used_bytes <= block_bytes`.
    /// - The four per-class suballocator pools and
    ///   `dedicated_or_placed_heap_bytes` are mutually disjoint backing pools;
    ///   [`HostMemoryStats::total_gpu_allocated_bytes`] sums them without
    ///   double-counting.
    /// - `live_image_requirements_bytes` and `live_buffer_requirements_bytes`
    ///   overlap the suballocator and placed-heap backing pools, and
    ///   `staging_and_upload_buffer_bytes` is a subset of
    ///   `live_buffer_requirements_bytes`; do not add them to
    ///   [`HostMemoryStats::total_gpu_allocated_bytes`].
    /// - `imported_host_bytes` and `imported_host_count` represent caller-owned
    ///   host memory mapped into the GPU address space and are **never**
    ///   included in any GPU total.
    /// - Driver-internal memory (compiled pipeline binaries, `VkPipelineCache`
    ///   storage, driver copies of cached shader modules, command pools,
    ///   swapchain images, and hidden driver metadata) cannot be measured
    ///   directly; the CPU-side object counts in [`HostMemoryStats`] serve as
    ///   indirect proxies alongside [`HostGpu::memory_budget_usage`].
    fn memory_stats(&self) -> Option<HostMemoryStats> {
        None
    }

    // ── descriptor diagnostics ───────────────────────────────────────────────

    /// The fixed-set slots `view` holds now, so that a diagnostic that knows
    /// which indexes shaders used can name the images behind them.
    ///
    /// A lookup only: it never takes a slot, so it can be asked of every
    /// live view. A view gets its slots from the first descriptor write (or
    /// host-specific slot call) that needs them and keeps them until it is
    /// destroyed; before that the fields are `None`. The slot of a destroyed
    /// view is given to a later view once the GPU has finished with it, so an
    /// index read back from an earlier submission can belong to another view
    /// by then.
    ///
    /// A dead view is [`GpuError::InvalidHandle`](crate::GpuError::InvalidHandle).
    /// A host that does not answer the query, the default, and a host with no
    /// fixed set return
    /// [`GpuError::Unsupported`](crate::GpuError::Unsupported). A wrapper
    /// around another host must forward the call.
    fn texture_view_slots(&self, view: TextureViewId) -> GpuResult<TextureViewSlots> {
        let _ = view;
        Err(crate::GpuError::Unsupported("texture view slots"))
    }

    // ── reserved textures ────────────────────────────────────────────────────

    /// How a reserved texture is divided into tiles. A texture that is not
    /// reserved is [`GpuError::InvalidHandle`](crate::GpuError::InvalidHandle).
    ///
    /// Requires [`Features::sparse_textures`]; the default answers
    /// `Unsupported("sparse textures")`.
    fn texture_tiling(&self, texture: TextureId) -> GpuResult<TextureTiling> {
        let _ = texture;
        Err(crate::GpuError::Unsupported("sparse textures"))
    }

    /// With `signal`, later submissions do not wait: `mappings` are usable from N.
    ///
    /// N is the signal's value. Until [`HostGpu::fence_value`] has reached it,
    /// no work may access a tile the call maps or unmaps, unless its
    /// submission waits for the value. A caller that streams a level in keeps
    /// its view on the old levels until then. A bind of any size holds no
    /// frame up this way. Some devices happen to make later work wait anyway;
    /// code must not rely on it.
    ///
    /// The mappings apply after `wait`, and after the work submitted before
    /// the call, which sees the old ones. `wait` and `signal` follow the rules
    /// of a submission's. An empty `mappings` still waits and signals.
    ///
    /// Without a `signal` the order with [`HostGpu::submit`] holds as for
    /// [`HostGpu::update_tile_mappings`]: work submitted after the call sees
    /// the new mappings.
    ///
    /// A host may make the bind after the call returns. A driver's refusal
    /// then shows where something waits for the value: in
    /// [`HostGpu::wait_fence`] or a submission that waits for it.
    ///
    /// Requires [`Features::sparse_textures`]; the default answers
    /// `Unsupported("sparse textures")`.
    fn update_tile_mappings_fenced(
        &self,
        mappings: &[TileMapping],
        wait: Option<FenceWait>,
        signal: Option<FenceSignal>,
    ) -> GpuResult<()> {
        let _ = (mappings, wait, signal);
        Err(crate::GpuError::Unsupported("sparse textures"))
    }

    /// Bytes of the live reserved textures and tile pools.
    ///
    /// Requires [`Features::sparse_textures`]; the default answers
    /// `Unsupported("sparse textures")`.
    fn sparse_memory_stats(&self) -> GpuResult<SparseMemoryStats> {
        Err(crate::GpuError::Unsupported("sparse textures"))
    }

    /// Where the time of fenced mappings and binds went.
    ///
    /// Requires [`Features::sparse_textures`], and a host that times them; the
    /// default answers `Unsupported("sparse textures")`.
    fn sparse_timing_stats(&self) -> GpuResult<SparseTimingStats> {
        Err(crate::GpuError::Unsupported("sparse textures"))
    }

    /// Keep pipelines as binaries in `store` from now on, instead of in a
    /// pipeline cache: each is loaded from the store when it has it, and
    /// captured into it otherwise. Call it once, before creating pipelines.
    ///
    /// Requires [`Features::pipeline_binaries`]; the default answers
    /// `Unsupported("pipeline binaries")`.
    ///
    /// [`Features::pipeline_binaries`]: crate::device::Features::pipeline_binaries
    fn set_pipeline_binary_store(
        &self,
        store: std::sync::Arc<dyn crate::pipeline_binary::PipelineBinaryStore>,
    ) -> GpuResult<()> {
        let _ = store;
        Err(crate::GpuError::Unsupported("pipeline binaries"))
    }

    /// Create a view whose shader reads take their channels as `mapping` says.
    ///
    /// An identity mapping is [`HostGpu::create_texture_view`]. Any other view
    /// can only be sampled: it is refused as an attachment or a storage image.
    ///
    /// Requires [`Features::view_component_mapping`]; the default answers
    /// `Unsupported("view component mapping")` for any other mapping.
    ///
    /// [`Features::view_component_mapping`]: crate::device::Features::view_component_mapping
    fn create_texture_view_mapped(
        &self,
        desc: &TextureViewDesc,
        mapping: ComponentMapping,
    ) -> GpuResult<TextureViewId> {
        if mapping.is_identity() {
            self.create_texture_view(desc)
        } else {
            Err(crate::GpuError::Unsupported("view component mapping"))
        }
    }

    // ── image address diagnostics ────────────────────────────────────────────

    /// GPU virtual address ranges of live images and recently destroyed images,
    /// for post-loss fault address attribution.
    ///
    /// Intended for the device-loss reporting path rather than per-frame
    /// polling. The default implementation reports
    /// [`ImageAddressRanges::Unavailable`](crate::loss::ImageAddressRanges::Unavailable).
    fn image_address_ranges(&self) -> crate::loss::ImageAddressRanges {
        crate::loss::ImageAddressRanges::Unavailable {
            reason: "unavailable".to_owned(),
        }
    }

    // ── buffer address diagnostics ───────────────────────────────────────────

    /// A counter that changes whenever a buffer with a GPU device address is
    /// created or actually destroyed, including buffers the host allocates for
    /// itself.
    ///
    /// Callers that keep a copy of [`HostGpu::buffer_address_ranges`] can read
    /// this counter to check cheaply whether the live set has changed. A buffer
    /// stays live until its underlying device buffer is actually destroyed,
    /// after any deferred release finishes.
    ///
    /// Returns `None` when this host does not track buffer address ranges (the
    /// default).
    fn buffer_address_generation(&self) -> Option<u64> {
        None
    }

    /// Snapshot of every live buffer's GPU address range, including memory the
    /// host allocates on its own with a device address (such as shader-visible
    /// descriptor heaps, static sampler tables, staging and placed buffers, and
    /// imported host memory).
    ///
    /// Each entry's `size` is the size asked for at creation. The returned
    /// [`BufferAddressRanges::generation`](crate::loss::BufferAddressRanges::generation)
    /// matches the state of `ranges` when the snapshot was taken, so it can be
    /// compared against [`HostGpu::buffer_address_generation`] to tell when a
    /// cached copy is stale.
    ///
    /// The default returns generation `0` and an empty list.
    fn buffer_address_ranges(&self) -> crate::loss::BufferAddressRanges {
        crate::loss::BufferAddressRanges::default()
    }

    // ── batched descriptor writes ────────────────────────────────────────────

    /// Write multiple `(first, descriptors)` runs into `heap` in a single call.
    ///
    /// Hosts that override this method may amortise locking and timeline
    /// polling across the batch and validate every run up front so a refusal
    /// leaves the heap unchanged. Empty runs are skipped. The default forwards
    /// each non-empty run sequentially to [`HostGpu::write_descriptors`],
    /// stopping at the first error (earlier runs may already be applied).
    ///
    /// As with [`HostGpu::write_descriptors`], writes are not guaranteed
    /// visible to the GPU until [`HostGpu::descriptors_written`] names the
    /// changed ranges.
    fn write_descriptor_runs(
        &self,
        heap: DescriptorHeapId,
        runs: &[(u32, &[Descriptor])],
    ) -> GpuResult<()> {
        for &(first, descriptors) in runs {
            if !descriptors.is_empty() {
                self.write_descriptors(heap, first, descriptors)?;
            }
        }
        Ok(())
    }
}
