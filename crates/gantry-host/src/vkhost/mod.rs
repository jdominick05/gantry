//! V5: `VkHost`, the Vulkan implementation of [`HostGpu`] (#153, #155, #157,
//! #159, #161, #165, #168 and #177, slices of the VkHost epic #145).
//!
//! `VkHost` owns a [`Context`] and an [`Allocator`] and serves the neutral
//! device surface from them:
//!
//! - [`HostGpu::adapter_info`], [`HostGpu::device_info`] and
//!   [`HostGpu::features`] are read once from the physical device. Limits are
//!   the device's; a capability flag is true only when this host implements
//!   the methods behind it. Today that is `coherent_memory`,
//!   `timeline_fences`, `dynamic_rendering`, `descriptor_buffers` (#177) and,
//!   on a context opened with a window, `single_plane_swapchain`. Every RFC
//!   0009 growth flag stays false until its slice lands.
//! - Buffers are [`Buffer`]s from the shared allocator behind generational ids
//!   (`BufferTable`). Every host-visible class maps `HOST_COHERENT` memory
//!   persistently (`MemoryKind::required`), so `map_buffer` returns a window
//!   into that mapping and `unmap_buffer` has nothing to flush or invalidate.
//! - (#155) A command list is a primary command buffer of a shared command pool
//!   (`pool_cache`) behind a generational id (`commands::Commands`). It records
//!   buffer barriers through [`Barriers`](crate::barriers::Barriers) and buffer copies through the same checked
//!   recorder as [`crate::command::CommandList::copy_buffer`], after the
//!   neutral checks in `MockHost`'s order and categories. Every non-empty
//!   submission ends with one pre-recorded global memory barrier command buffer
//!   that makes its writes available and visible to the host and to later
//!   submissions, so a fence wait is enough before a readback map, as on a
//!   D3D12 host. `begin` never blocks: it takes a
//!   command pool no other list is recording into and a new buffer of it,
//!   whatever the GPU still runs.
//! - A fence is one timeline semaphore with the caller's values. `submit` puts
//!   every list in one `vkQueueSubmit2` with the caller's wait and signal plus
//!   the host's own timeline signal, whose value is committed only after the
//!   submit succeeds; that timeline tells `begin` and the deferred releases
//!   when a pool or fence is free. A submission is checked whole first, so a
//!   refusal changes nothing.
//! - `wait_fence` is `vkWaitSemaphores` outside every lock; `wait_idle` is
//!   `vkDeviceWaitIdle` under the queue lock.
//! - (#157) A texture is an optimal-tiling image from the shared allocator
//!   behind a generational id (`textures::TextureTable`), checked first in
//!   `MockHost`'s order and then against the device's format limits. A new
//!   image is moved into its initial state's layout by a host submission that
//!   nothing waits for, so the first barrier's `before` is true on the queue.
//!   Views are image views; destroying a texture destroys its views. Texture
//!   barriers translate both states through [`Barriers`](crate::barriers::Barriers), with the old layout
//!   taken from `before`, and texture copies record `vkCmdCopyImage` and the
//!   buffer/image copies in the transfer layouts. When a submission contains
//!   at least one command list, one pre-recorded global memory barrier command
//!   buffer is appended at the tail of `vkQueueSubmit2` to make its writes
//!   available and visible to the host and to later submissions, so a fence
//!   wait is enough before a readback map, as on a D3D12 host. `begin` never
//!   blocks: it takes a
//! - (#159) A root signature is RFC 0008's push-constant block
//!   (`roots::root_layout`), checked by the shared refusals and the block
//!   budget before anything is created; static samplers take RFC 0005
//!   sampler slots in the host's texture set and an S# table the signature
//!   owns. A pipeline consumes SPIR-V only: each module's entry point, push
//!   block and bindings are read from its words and checked against the
//!   signature (`shaders::Module`), and its layout is the signature's push
//!   range plus RFC 0005's set 0 when a module declares it. Graphics
//!   pipelines render dynamically. A pipeline bind and each root binding
//!   write the list's CPU shadow of the block and push what changed, after
//!   `MockHost`'s binding checks. Signatures and pipelines a submission may
//!   still use are retired against it.
//! - (#161) A render pass is one dynamic-rendering instance over its
//!   attachment views, in the layouts of the `RenderTarget` and
//!   `DepthStencilWrite` states (the caller moves them there, as on D3D12),
//!   and the two clears are one-attachment instances with a clear load in the
//!   same layouts; `draws` checks both. Each instance first waits for every
//!   earlier attachment write, because D3D12 orders writes to a target in one
//!   state with no barrier. Viewports and scissors are dynamic state with
//!   counts; vertex and index buffers are bound by the draw that reads them;
//!   draws and dispatches record after `MockHost`'s rows and Vulkan's. A
//!   copy inside a pass answers the mock's `"transfer inside a render pass"`
//!   and a barrier inside one is refused by name, because a barrier inside a
//!   dynamic-rendering instance is invalid without local-read support.
//! - (#165) A swapchain is a Win32 surface and a chain (`present`), planned
//!   from the surface's capabilities, formats and present modes
//!   (`swapchain`). Its images are texture ids the swapchain owns. Views,
//!   barriers, clears, passes and copies take them like any texture.
//!   `destroy_texture` leaves them, and a resize or destroy releases them, so
//!   old ids answer `InvalidHandle`. On a swapchain image `Present` (and
//!   `Common`, the same D3D12 state) names `PRESENT_SRC_KHR`. Acquire and
//!   present each make one host submission that orders them against the
//!   caller's submissions; one image is acquired at a time. A context opened
//!   without a window has no presentation extensions, and its host answers
//!   `Unsupported("swapchain")`.
//! - (#168) RFC 0005's fixed set is bound and filled. A draw or dispatch whose
//!   pipeline declares set 0 binds the host's selected backend for the set
//!   first (a descriptor-buffer heap or, on a device without
//!   `VK_EXT_descriptor_buffer`, the RFC 0023 legacy update-after-bind
//!   descriptor set). Host-specific methods, not `HostGpu` ones, fill it:
//!   [`VkHost::image_slot`] writes a view into an image slot the view owns
//!   until it (or its texture) is destroyed, and
//!   [`VkHost::acquire_sampler_slot`]/[`VkHost::release_sampler_slot`] hold
//!   and give back a sampler slot that equal descriptions, static samplers
//!   included, share. A slot let go is reused only once every submission made
//!   before then has completed.
//! - (#177) A descriptor heap is plain addressable memory holding console
//!   records (RFC 0008 section 4), not `VK_EXT_descriptor_buffer`
//!   (`heaps`, `records`): a shader-visible heap is one upload buffer of
//!   32-byte V#/T# records (16-byte S#s in a sampler heap) the host writes
//!   through its coherent mapping, and a staging heap a CPU array that is
//!   only a copy source. A T# holds the view's RFC 0005 image slot and an S#
//!   one use of a sampler slot. `set_descriptor_table` writes each range's
//!   `heap address + first * stride` into the table's `uvec2` fields of the
//!   root shadow and pushes them; a draw or dispatch whose signature has a
//!   table no binding wrote is refused by name. The ranges a table names are
//!   checked again on their current records whenever the list records, ends
//!   or is submitted, so a destroyed heap, an emptied slot or a T# whose view
//!   is gone invalidates the recording.
//!
//! - (#189, V6a) `global_barriers` (RFC 0010 section 4) is one
//!   `vkCmdPipelineBarrier2` with one `VkMemoryBarrier2` per element that is
//!   not a no-op. `execution.rs` is the device-free half: it answers the
//!   section 4.5 rows 3-6 over the whole slice before anything is recorded
//!   (rows 1-2 are the registry's, rows 5-6 `GlobalBarrier::check`) and maps
//!   each stage and access bit through section 4.6's tables. Nothing changes
//!   state: the list remembers no resource and no layout moves.
//!
//! - (RFC 0011 F2b, #198) An `A8Unorm` texture has one path, `Native` or
//!   `Fallback`, from `Features::a8` and its usage (`a8` is the device-free
//!   half). A fallback texture is an `R8_UNORM` image: its views are identity
//!   views, [`VkHost::image_slot`] writes a second `(ZERO, ZERO, ZERO, R)`
//!   view the view owns, a clear records `(c[3], 0, 0, 0)`, a graphics
//!   pipeline holds one variant per allowed per-attachment path combination
//!   (each with the fragment module `shaders` rewrites at its fallback
//!   locations), a copy between the two paths goes through a staging buffer,
//!   and [`VkHost::with_a8_hook`] limits the rule so a mixed host is testable.
//!
//! Every required method is implemented; the RFC 0009 growth methods and the
//! rest of RFC 0010 keep their `Unsupported` defaults. Nothing is
//! approximated: a later slice replaces one group's answers and sets its flag
//! in the same change.
//!
//! `resources --vkhost` (`bin/resources.rs`) is the device proof; `present
//! --vkhost` (`bin/present.rs`) proves the swapchain on a window, and
//! `texsample --vkhost` (`bin/texsample.rs`) samples a texture through the
//! fixed set.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use binder::Binder;

use ash::vk;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, ColorAttachment,
    CommandListKind, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, FenceSignal,
    FenceWait, IndexBufferView, IndirectArgs, RenderPassDesc, RenderPassDescEx, RootConstants,
    RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, TextureResolve, VertexBufferView,
    Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange, TextureViewSlots,
};
#[cfg(test)]
use gantry_host_api::device::A8Support;
use gantry_host_api::device::{
    A8Path, AdapterInfo, Api, DeviceInfo, Features as HostFeatures, HostImportBudget,
    HostMemoryStats, MemoryBudgetUsage,
};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::handle::{
    BufferId, CommandListId, CommandListTag, ComputePipelineId, DescriptorHeapId, FenceId,
    GraphicsPipelineId, HeapId, HeapTag, QueryHeapId, RootSignatureId, SwapchainId, TextureId,
    TextureViewId, TilePoolId,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc,
    MeshPipelineDescEx, RootSignatureDesc, RootSignatureDescEx,
};
use gantry_host_api::query::{QueryHeapDesc, QueryRange};
use gantry_host_api::resource::{
    BufferDesc, ComponentMapping, GpuAddress, HostToken, MappedRange, MemoryHeapDesc,
    MemoryRequirements, SubresourceRange, TextureDesc, TextureViewDesc,
};
#[cfg(test)]
use gantry_host_api::resource::{BufferUsage, MemoryClass};
use gantry_host_api::sparse::{
    SparseMemoryStats, SparseTimingStats, TextureTiling, TileMapping, TilePoolDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
#[cfg(test)]
use gantry_host_api::GpuError;
use gantry_host_api::{GpuResult, HostGpu};

use crate::barriers::{ImageWindow, ResourceState as VkState};
use crate::context::{Context, MeshLimits};
#[cfg(test)]
use crate::resources::MemoryKind;
use crate::resources::{Allocation, Allocator, Buffer};
use crate::sync::Timeline;

#[cfg(test)]
use commands::{check_copy, check_fill_buffer, Checked, Retired, Used};
use commands::{Commands, Fences, List, Registry};
#[cfg(test)]
use device::{
    allocation_error, buffer_usage, check_buffer_desc, check_placement,
    device_local_memory_budget_usage, heap_import_budget, memory_kind, mip_levels,
};
use device::{
    api_version, driver_version, host_features, max_buffer_bytes, memory_budget_supported,
    query_host_import_budget, query_memory_budget_usage, timestamp_support, unified_memory,
    vk_error,
};
use draws::{Clear, Draw, DrawCaps};
use heaps::Heaps;
#[cfg(test)]
use lifecycle::collect_due;
use lifecycle::{begin_recording_raw, create_visible_ring, VisibleCmdRing};
use loss::DeviceLossGate;
use metrics::{ModuleScanCache, PipelineMetrics};
pub use metrics::{PipelineMetricsSnapshot, VK_CREATE_DURATION_BUCKETS};
use pipeline_cache::create_pipeline_cache;
#[cfg(test)]
use pipeline_cache::{
    read_pipeline_cache_data, valid_pipeline_cache_blob, validate_pipeline_cache_blob,
    PIPELINE_CACHE_DATA_MAX_ATTEMPTS,
};
pub use pipeline_cache::{PipelineCacheInitStatus, PipelineCacheRejectReason};
use pipelines::{
    ClampDispatchPipeline, PipelineLayoutCache, StaticSamplers, TextureSet, TextureSetBinder,
    VkPipeline,
};
use placed::VkBuffer;
use pool_cache::{PoolCacheLimits, PoolId, SharedPools};
use present::{Presenter, VkSwapchain};
use queries::Queries;
use record_draw::IndirectDraw;
use rect_list::{rect_list_gs_cache_stats, RectListGsCache};
use roots::{BoundPipeline, Roots, SetSlot};
use shaders::{GraphicsCaps, SubgroupCaps};
use staging_pool::{StagingBufferPool, StagingPoolLimits};
use submit_gate::SubmitBufferGate;
use swapchain::Swapchains;
pub(crate) use tables::BufferTable;
use tables::{lock_list, lock_list_live, write_set};
use textures::TextureTable;
pub use textures::{a8_support, A8Hook};

mod a8;
mod amd_descriptor;
mod binary_pipelines;
mod binder;
mod call_marks;
mod commands;
mod device;
mod draws;
mod execution;
mod heap_blocks;
mod heaps;
mod image_addresses;
mod lifecycle;
mod loss;
mod loss_report;
mod markers;
mod mesh;
mod metrics;
mod pipeline_cache;
mod pipeline_content;
use binary_pipelines::PipelineMaker;
mod empty_range;
mod pipeline_ops;
mod pipelines;
mod placed;
mod pool_cache;
mod present;
mod queries;
mod record_cmd;
mod record_draw;
mod records;
mod records_shared;
mod rect_list;
mod roots;
mod scrub;
mod shaders;
mod slots;
mod sparse;
mod staging_pool;
mod submit_gate;
mod swapchain;
mod tables;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_a8;
#[cfg(test)]
mod tests_address_report;
#[cfg(test)]
mod tests_draws;
#[cfg(test)]
mod tests_execution;
#[cfg(test)]
mod tests_formats;
#[cfg(test)]
mod tests_heap_blocks;
#[cfg(test)]
mod tests_heaps;
#[cfg(test)]
mod tests_locks;
#[cfg(test)]
mod tests_mapping;
#[cfg(test)]
mod tests_markers;
#[cfg(test)]
mod tests_mesh;
#[cfg(test)]
mod tests_queries;
#[cfg(test)]
mod tests_reserved;
#[cfg(test)]
mod tests_roots;
#[cfg(test)]
mod tests_samplers;
#[cfg(test)]
mod tests_slots;
#[cfg(test)]
mod tests_swapchain;
#[cfg(test)]
mod tests_textures;
mod textures;

/// A view's image view and the usages it was created with, which an
/// attachment checks.
#[derive(Clone, Copy, Debug)]
struct VkView {
    /// The identity view, which attachments and clears use (RFC 0011
    /// section 7.1: Vulkan allows a swizzle on sampled views only).
    view: vk::ImageView,
    usage: vk::ImageUsageFlags,
    /// (#168) The RFC 0005 image slot the view holds, once
    /// [`VkHost::image_slot`] gave it one; destroying the view lets it go.
    slot: Option<u32>,
    /// (#210) The RFC 0005 storage-image slot (binding 2) the view holds, once
    /// [`VkHost::storage_image_slot`] gave it one; tracked independently of
    /// `slot` so a `SAMPLED | STORAGE` view can hold both.
    storage_slot: Option<u32>,
    /// (RFC 0011 section 7.1) The `(ZERO, ZERO, ZERO, R)` view over the same
    /// subresources of a fallback `A8Unorm` texture, which the slot reads. The
    /// view owns it: it is created with the slot and destroyed with the view
    /// or its texture.
    slot_view: Option<vk::ImageView>,
    /// Whether `view` was created with a component mapping: a shader reads it
    /// as it is, and it is never an attachment or a storage image.
    mapped: bool,
    /// Lazy `VK_FORMAT_R64_UINT` storage image view and binding-2 slot for
    /// 64-bit `image_atomic_*` on `R32G32Uint` storage textures.
    r64_view: Option<vk::ImageView>,
    storage_slot_r64: Option<u32>,
    /// Cached immutable SRV T# words (with `words[0] == slot`) populated once
    /// `slot` is assigned and all MockHost + VkHost SRV checks pass.
    srv_words: Option<[u32; 8]>,
    /// Cached immutable UAV T# words (with `words[0] == storage_slot` and
    /// `words[7] == storage_slot_r64.unwrap_or(0)`) populated once the needed
    /// storage slot(s) are assigned and all MockHost + VkHost UAV checks pass.
    uav_words: Option<[u32; 8]>,
}

/// Per-command-list state and unsubmitted cross-path staging buffers, protected
/// by its own per-list mutex so recording on distinct command lists scales
/// concurrently across worker threads.
struct VkListEntry {
    list: List<VkList>,
    /// (RFC 0011 section 6.7) Staging buffers of cross-path copies or
    /// GPU-counted indirect dispatches recorded since this list's last begin:
    /// nothing has run them yet, so a begin, reset or destroy recycles them
    /// immediately, and a submission retires them into `staging_pool`.
    staging: Vec<Buffer>,
    /// Tombstone set under this entry's mutex by `destroy_command_list` so a
    /// concurrent recorder that cloned the `Arc` before removal returns
    /// `InvalidHandle` without touching the freed pool or command buffer.
    destroyed: bool,
    /// Opt-in per-call GPU marker state while this list is recording or ready
    /// (`GANTRY_SUBMIT_MARKERS=calls`); `None` by default.
    call_marks: Option<call_marks::ListCallRecorder>,
    /// Last `vk::Pipeline` bound at `VK_PIPELINE_BIND_POINT_GRAPHICS` during
    /// the current recording (kept in sync with A8 fallback variant binds).
    last_bound_graphics_vk: Option<vk::Pipeline>,
    /// Last `vk::Pipeline` bound at `VK_PIPELINE_BIND_POINT_COMPUTE` during
    /// the current recording (invalidated across internal helper dispatches).
    last_bound_compute_vk: Option<vk::Pipeline>,
    /// Whether the global RFC 0005 descriptor buffer has been bound on this
    /// command buffer (`vkCmdBindDescriptorBuffersEXT`).
    descriptor_buffer_bound: bool,
    /// Layout with which RFC 0005 set 0 is currently bound on `GRAPHICS`.
    graphics_set_layout: Option<vk::PipelineLayout>,
    /// Layout with which RFC 0005 set 0 is currently bound on `COMPUTE`.
    compute_set_layout: Option<vk::PipelineLayout>,
    /// Last dynamic stencil reference emitted on this command buffer.
    last_stencil_ref: Option<u32>,
    /// Last dynamic depth bounds `(min.to_bits(), max.to_bits())` emitted.
    last_depth_bounds: Option<(u32, u32)>,
    /// Last dynamic blend constants (`f32::to_bits`) emitted.
    last_blend_constants: Option<[u32; 4]>,
    /// Last index buffer binding emitted on this command buffer.
    last_index_buffer: Option<(vk::Buffer, u64, vk::IndexType)>,
    /// Whether prior attachment writes (possibly from an earlier list in the
    /// same submission, or a closed pass / attachment clear in this list) have
    /// not yet been synchronized before the next `vkCmdBeginRendering`.
    attachments_dirty: bool,
    /// Reusable barrier batch scratch to avoid per-call heap allocations in
    /// `barriers_now`.
    barrier_scratch: crate::barriers::Barriers,
}

impl VkListEntry {
    fn new(kind: CommandListKind) -> Self {
        Self {
            list: List::new(VkList::default(), kind),
            staging: Vec::new(),
            destroyed: false,
            call_marks: None,
            last_bound_graphics_vk: None,
            last_bound_compute_vk: None,
            descriptor_buffer_bound: false,
            graphics_set_layout: None,
            compute_set_layout: None,
            last_stencil_ref: None,
            last_depth_bounds: None,
            last_blend_constants: None,
            last_index_buffer: None,
            attachments_dirty: true,
            barrier_scratch: crate::barriers::Barriers::new(),
        }
    }

    fn clear_cached_vk_state(&mut self) {
        self.last_bound_graphics_vk = None;
        self.last_bound_compute_vk = None;
        self.descriptor_buffer_bound = false;
        self.graphics_set_layout = None;
        self.compute_set_layout = None;
        self.last_stencil_ref = None;
        self.last_depth_bounds = None;
        self.last_blend_constants = None;
        self.last_index_buffer = None;
        self.attachments_dirty = true;
        self.barrier_scratch.clear();
    }

    /// Record that `vkCmdPushConstants` was called with `layout`. Per Vulkan's
    /// pipeline-layout compatibility rules, pushing with an incompatible layout
    /// disturbs set 0 bindings on both graphics and compute bind points.
    fn note_pushed_layout(&mut self, layout: vk::PipelineLayout) {
        if self.graphics_set_layout != Some(layout) {
            self.graphics_set_layout = None;
        }
        if self.compute_set_layout != Some(layout) {
            self.compute_set_layout = None;
        }
    }

    fn bind_texture_set_cached(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        binder: &TextureSetBinder,
        layout: vk::PipelineLayout,
    ) {
        let slot = match bind_point {
            vk::PipelineBindPoint::GRAPHICS => &mut self.graphics_set_layout,
            vk::PipelineBindPoint::COMPUTE => &mut self.compute_set_layout,
            _ => unreachable!("only graphics and compute bind points are used"),
        };
        if *slot == Some(layout) {
            return;
        }
        binder.bind_cached(
            device,
            cmd,
            bind_point,
            layout,
            &mut self.descriptor_buffer_bound,
        );
        *slot = Some(layout);
    }
}

impl VkView {
    /// Every Vulkan view this one owns.
    fn views(&self) -> impl Iterator<Item = vk::ImageView> {
        std::iter::once(self.view)
            .chain(self.slot_view)
            .chain(self.r64_view)
    }

    /// Every RFC 0005 fixed-set slot this view holds.
    fn slots(&self) -> impl Iterator<Item = SetSlot> {
        self.slot
            .map(SetSlot::Image)
            .into_iter()
            .chain(self.storage_slot.map(SetSlot::StorageImage))
            .chain(self.storage_slot_r64.map(SetSlot::StorageImage))
    }

    /// Cached immutable `(Record, SetSlot)` for `view` in the SRV (`storage ==
    /// false`) or UAV (`storage == true`) descriptor role.
    fn cached_record(
        &self,
        view: TextureViewId,
        storage: bool,
    ) -> Option<(heaps::Record, SetSlot)> {
        let words = if storage {
            self.uav_words?
        } else {
            self.srv_words?
        };
        let set_slot = if storage {
            SetSlot::StorageImage(words[0])
        } else {
            SetSlot::Image(words[0])
        };
        Some((
            heaps::Record {
                words,
                names: heaps::Names::Texture(view),
            },
            set_slot,
        ))
    }
}

/// Device-owning wrapper around a timeline `vk::Semaphore`.
///
/// Held behind an `Arc` in the fence registry, the retired queue, and any
/// in-flight `fence_value`/`wait_fence` caller so `vkDestroySemaphore` runs
/// only after both the GPU retirement gate and all CPU callers have released
/// the handle (`VUID-vkDestroySemaphore-semaphore-05149`).
pub(super) struct OwnedSemaphore {
    device: Arc<ash::Device>,
    semaphore: vk::Semaphore,
}

impl OwnedSemaphore {
    pub(super) fn new(device: Arc<ash::Device>, semaphore: vk::Semaphore) -> Self {
        Self { device, semaphore }
    }

    pub(super) fn raw(&self) -> vk::Semaphore {
        self.semaphore
    }
}

impl Drop for OwnedSemaphore {
    fn drop(&mut self) {
        unsafe { self.device.destroy_semaphore(self.semaphore, None) };
    }
}

/// One variant of a graphics pipeline (RFC 0011 section 6.5), as
/// [`VkHost::graphics_variants`] reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphicsVariant {
    /// The path of each colour target: `None` for a target that is not
    /// `A8Unorm`.
    pub paths: Vec<Option<A8Path>>,
    /// The fragment module the variant was built from when the export wrapper
    /// rewrote it (section 7.3), or `None` for the shader's own module.
    pub fragment: Option<Vec<u32>>,
}

/// A signature's payload: its static samplers, if it has any.
type SignaturePayload = Option<StaticSamplers>;

/// The high bits of every VkHost token ("VK" in ASCII). `MockHost` counts its
/// tokens up from 1, so a VkHost token never equals one; the low 48 bits count
/// VkHosts, so two live VkHosts never share one either.
const TOKEN_TAG: u64 = 0x564b << 48;
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn host_token(serial: u64) -> HostToken {
    HostToken::new(TOKEN_TAG | (serial & ((1 << 48) - 1)))
}

/// A [`HostGpu`] over one Vulkan device.
pub struct VkHost {
    adapter: AdapterInfo,
    device: DeviceInfo,
    features: HostFeatures,
    /// Cached `VK_EXT_memory_budget` availability for live
    /// [`HostGpu::memory_budget_usage`] queries.
    memory_budget_supported: bool,
    /// Cached physical device memory heap metadata for live
    /// [`HostGpu::memory_budget_usage`] queries.
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// `maxTimelineSemaphoreValueDifference`: how far a fence signal may run
    /// ahead of the fence's counter.
    max_fence_step: u64,
    /// Whether `imageCubeArray` is enabled, which `Context` does whenever the
    /// device has it.
    cube_arrays: bool,
    gather_extended: bool,
    min_lod: bool,
    /// `maxPushConstantsSize / 4`: the largest root-signature block.
    max_push_dwords: u32,
    /// `maxSamplerLodBias`, which a static sampler's bias must not pass.
    max_lod_bias: f32,
    /// `maxSamplerAnisotropy` when `samplerAnisotropy` is enabled, or `1.0`
    /// when it is not.
    max_sampler_anisotropy: f32,
    /// What a graphics pipeline's fixed-function state may ask for.
    graphics_caps: GraphicsCaps,
    /// What subgroup operations and compute subgroup sizes the device allows.
    subgroup_caps: SubgroupCaps,
    /// What a pass, a draw and a dispatch may ask for.
    draw_caps: DrawCaps,
    /// (RFC 0014 H3) `VK_EXT_mesh_shader`'s draw entry points, on a device
    /// that enabled the extension.
    mesh_loader: Option<ash::ext::mesh_shader::Device>,
    /// RFC 0005's set 0, on a device with either its descriptor-buffer or
    /// legacy update-after-bind backend (RFC 0023): its layout, storage and
    /// slots (#168). A leaf lock (Level 9): mutations take this lock, while
    /// draws/dispatches bind set 0 lock-free via `texture_binder`.
    texture_set: Option<Mutex<TextureSet>>,
    /// Immutable lock-free binder for RFC 0005's set 0 during recording.
    texture_binder: Option<TextureSetBinder>,
    /// The texture set's layout, which pipelines read without its lock.
    texture_layout: Option<vk::DescriptorSetLayout>,
    /// (#165) The presentation entry points, when the context was opened
    /// with a window; without them every swapchain method answers
    /// `Unsupported("swapchain")`.
    presenter: Option<Presenter>,
    /// Strict lock hierarchy (always acquired in ascending order):
    /// 0. `swapchains` (the registry and, through its write lock, each
    ///    swapchain's external synchronisation). Held across the blocking
    ///    `vkAcquireNextImageKHR`, so it sits above `submission`: acquire,
    ///    present, resize and destroy drop `submission` around their blocking
    ///    Vulkan calls and take it again only for timeline and retire
    ///    bookkeeping. Nothing that holds `submission` may take `swapchains`.
    /// 1. `lists` (registry lookup/insert/remove; ALWAYS dropped before Level 2)
    /// 2. per-list `Mutex<VkListEntry>` (sorted by `id.index()` when multiple).
    ///    Sits above `submission` so `submit` validates lists, checks resource
    ///    liveness (`read_tables`, dropped before Level 3), builds submit
    ///    arrays, and pre-queries fence counters without holding `submission`.
    ///    Nothing holding `submission` (or Levels 3b..9) may acquire `lists`
    ///    or any `VkListEntry`.
    /// 3. `submission` (host submission timeline ordering, atomic fence
    ///    planning/commit for submissions, pending initial texture transitions,
    ///    retired fences/staging/views). Never held across list lookup, list
    ///    validation, resets of the callers' command pools, or resource
    ///    destruction. The pool of the initial transitions is the host's own
    ///    and records barriers only; it is reset under this lock, keeping its
    ///    memory.
    /// 3b. `fences` (the fence registry; `fence_value` and `wait_fence` clone
    ///    the `Arc<OwnedSemaphore>` out of its read lock and release the lock
    ///    before they query or wait, so they never touch `submission`)
    /// 3c. `queue_lock` (a leaf-like lock around every `vkQueue*` call and
    ///    `vkDeviceWaitIdle`, which Vulkan makes externally synchronised;
    ///    taken inside `submission` or on its own, never above them)
    /// 4. `roots`
    /// 5. `heaps`
    /// 6. `queries`
    /// 7. `buffers`
    /// 8. `textures`
    /// 9. `texture_set` / `clamp_dispatch` / `rect_list_gs_cache` /
    ///    `pipeline_layouts` / `command_pools` / `staging_pool` (leaf locks;
    ///    `command_pools` and `staging_pool` never make Vulkan calls while held)
    /// Immutable handle to `Submission::timeline`'s semaphore (destroyed in `Drop`),
    /// allowing lock-free `vkGetSemaphoreCounterValue` queries without taking `submission`.
    timeline_semaphore: vk::Semaphore,
    /// Highest host-timeline value observed as completed by the GPU.
    last_completed: AtomicU64,
    /// Last host-timeline value committed to the Vulkan queue (lock-free copy
    /// of `Submission::timeline.value()` for device-loss diagnostics).
    last_submitted: AtomicU64,
    /// The highest bind-timeline value seen as completed.
    bind_completed: AtomicU64,
    /// The thread that makes sparse binds, on a device with sparse textures.
    binder: Option<Binder>,
    submission: Mutex<Submission>,
    /// Reserved textures, tile pools and mappings; taken after `submission`
    /// and before `queue_lock`.
    sparse: Mutex<sparse::SparseState>,
    /// The memory type of tile pools, on a device with sparse textures.
    sparse_memory_type: Option<u32>,
    /// Where a T# points when a shader reads it as a buffer.
    empty_range: Option<empty_range::EmptyRange>,
    /// Fence registry, split from `submission` (#62).
    fences: RwLock<Fences<Arc<OwnedSemaphore>>>,
    /// (#165) Swapchains, split from `submission` (#62): acquire and present
    /// hold its write lock, which gives each swapchain the external
    /// synchronisation Vulkan asks for, without holding `submission`.
    swapchains: RwLock<Swapchains<VkSwapchain, vk::Semaphore>>,
    /// Serialises `vkQueueSubmit2`, `vkQueuePresentKHR` and
    /// `vkDeviceWaitIdle`, which need the queue externally synchronised, and
    /// the binds where they share the queue.
    queue_lock: Arc<Mutex<()>>,
    lists: RwLock<Registry<CommandListTag, Arc<Mutex<VkListEntry>>>>,
    /// The command pools lists record into (Level 9 leaf lock; no Vulkan
    /// calls while held).
    command_pools: SharedPools<vk::CommandPool, vk::CommandBuffer>,
    /// Immutable pool owning `Submission::visible_ring`, destroyed in `Drop`.
    visible_pool: vk::CommandPool,
    /// Recycled `DEVICE_LOCAL` transient staging/indirect-clamp buffers (Level
    /// 9 leaf lock; no Vulkan calls while held).
    staging_pool: StagingBufferPool<Buffer>,
    /// Lower bound on timeline values in non-pool retired queues
    /// (`submission.commands`, `views_retired`, `roots`, `heaps`, `queries`,
    /// `textures`, `texture_set`), `u64::MAX` when empty, allowing `submit` to
    /// skip re-acquiring `submission` when nothing is due.
    other_retired_min: AtomicU64,
    roots: RwLock<Roots<SignaturePayload, VkPipeline>>,
    heaps: RwLock<Heaps<Buffer>>,
    queries: RwLock<Queries<vk::QueryPool>>,
    buffers: RwLock<BufferTable<VkBuffer>>,
    textures: RwLock<TextureTable<VkTexture, VkView>>,
    placed_heaps: RwLock<Registry<HeapTag, Arc<placed::HeapBacking>>>,
    /// Lazily compiled compute clamp pass for GPU-counted `dispatch_indirect_ex` (leaf lock).
    clamp_dispatch: Mutex<Option<ClampDispatchPipeline>>,
    /// Synthesized geometry shader modules for `PrimitiveTopology::RectList` (leaf lock).
    rect_list_gs_cache: RectListGsCache,
    /// Host-owned Vulkan pipeline cache shared across graphics, compute, and
    /// internal helper pipelines; destroyed before `Context` drops the device.
    pipeline_cache: vk::PipelineCache,
    /// Creates every pipeline: into `pipeline_cache`, or from a binary store.
    /// Its own lock is a leaf.
    pipelines: PipelineMaker,
    /// Diagnostic status recorded during `pipeline_cache` initialization.
    pipeline_cache_init_status: PipelineCacheInitStatus,
    /// Atomic pipeline-creation metrics.
    metrics: PipelineMetrics,
    /// Bounded immutable cache of parsed `Module::scan` metadata.
    module_cache: ModuleScanCache,
    /// (#62) `VkPipelineLayout`s shared by every pipeline of the same push
    /// range and set layout, destroyed once in `Drop` (a leaf lock, Level 9).
    pipeline_layouts: PipelineLayoutCache,
    allocator: Allocator,
    /// Declared last so it drops last: `Context`'s drop destroys the device,
    /// and `Drop for VkHost` has released every buffer, texture, list and
    /// fence by then.
    /// Monotonic odd counters bumped under the owning write lock whenever a
    /// resource is destroyed (`destroy_epoch`) or descriptor slots are copied
    /// (`range_epoch`), allowing per-list `verify_used` to skip redundant
    /// O(used) scans in O(1) when nothing has been invalidated.
    destroy_epoch: std::sync::atomic::AtomicU64,
    buf_destroy_epoch: std::sync::atomic::AtomicU64,
    range_epoch: std::sync::atomic::AtomicU64,
    buf_submit_gate: SubmitBufferGate,
    loss: DeviceLossGate,
    /// Marks around each submission of command lists, for a loss report.
    markers: markers::Markers,
    /// Opt-in marks around each shader-running call inside a command list.
    call_marks: call_marks::CallMarks,
    /// What was seen of a device loss.
    lost_report: Mutex<Option<gantry_host_api::LostDeviceReport>>,
    /// Lock-free `VK_EXT_descriptor_buffer` loader for host-only image
    /// descriptor queries on the device-loss path.
    descriptor_buffer: Option<crate::descriptors::DescriptorBuffer>,
    /// Whether destroyed image addresses are captured into `destroyed_images`
    /// (true only on decodable AMD devices while fault diagnostics are active).
    track_destroyed_images: bool,
    /// Bounded 4,096-entry ring of recently destroyed image addresses.
    destroyed_images: image_addresses::DestroyedImages,
    context: Context,
}

struct ImageSpec {
    format: vk::Format,
    ty: vk::ImageType,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
    view_formats: Option<[vk::Format; 2]>,
}

/// Metadata allocations and bind-timeline retirement gate of a reserved
/// (sparse) image.
#[derive(Debug)]
pub(super) struct SparseTexture {
    pub(super) metadata: Vec<Allocation>,
    /// Bind-timeline value captured when the texture is destroyed, which must
    /// complete before the `VkImage` and its metadata allocations are freed.
    pub(super) bind_gate: u64,
    /// Virtual address space size (`VkMemoryRequirements::size`).
    pub(super) size: u64,
}

/// A texture's image and the memory bound to it. A swapchain image has no
/// allocation: the swapchain owns it and destroys it.
#[derive(Debug)]
struct VkTexture {
    image: vk::Image,
    allocation: Option<Allocation>,
    placed_heap: Option<Arc<placed::HeapBacking>>,
    /// `VkMemoryRequirements::size` recorded when a host-owned image is
    /// committed (`None` for swapchain images or untracked test images).
    req_size: Option<u64>,
    /// A reserved image, with the memory the host bound to it itself (its
    /// metadata aspect) and its bind-timeline retirement gate. Its tiles belong
    /// to tile pools.
    sparse: Option<SparseTexture>,
    /// Cached decoded GPU base address populated when a view is bound to a
    /// fixed-set descriptor-buffer slot while fault diagnostics are active.
    cached_address: Option<image_addresses::CachedImageAddress>,
}

/// A command list's buffer and the shared pool it is from; the default while
/// the list has none, which is whenever it is closed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VkList {
    id: PoolId,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}

/// Host submission ordering and non-pool deferred retirement state.
///
/// The `submission` lock now protects ONLY:
/// - `timeline`: strictly contiguous host-timeline allocation (`next`) paired
///   with `vkQueueSubmit2` (under `queue_lock`) and `commit` on success, so
///   host-timeline values reach the Vulkan queue in ascending order with no
///   gaps on failure;
/// - atomic fence scheduling (`plan_fences` -> `vkQueueSubmit2` ->
///   `submitted_fences`, `signal_fence`, `destroy_fence`), so concurrent
///   submissions sharing a timeline fence never submit out-of-order signals or
///   regress `scheduled`;
/// - `pending_transitions`: flushing queued `UNDEFINED -> initial_state`
///   texture barriers strictly before any submission, idle wait, or texture
///   destroy that depends on them;
/// - non-pool deferred release queues (`commands` for retired fences,
///   `views_retired`, and coordination with resource-table retirements during
///   `release_due` / `destroy_*`).
///
/// Command list lookups, per-list locking, list state and resource liveness
/// checks, submit-array construction, fence counter pre-queries, `mark_submitted`,
/// command pool reuse, and Vulkan object destruction all run outside
/// this lock.
struct Submission {
    commands: Commands<VkList, Arc<OwnedSemaphore>>,
    /// (#62) Textures whose move out of `UNDEFINED` has not been submitted
    /// yet. Each is in the texture table with a `u64::MAX` `ready`, and
    /// [`VkHost::flush_transitions`] submits all of them at once.
    pending_transitions: Vec<PendingTransition>,
    /// Views of destroyed textures or views whose Vulkan image views must
    /// outlive every submission made before their destruction.
    views_retired: Vec<(u64, VkView)>,
    /// Swapchains whose `destroy_swapchain` idle wait failed, deferred until
    /// host teardown so in-flight swapchain handles are not destroyed early.
    swapchains_retired: Vec<swapchain::Swapchain<VkSwapchain, vk::Semaphore>>,
    /// One value per successful submission; it says when a finished command
    /// buffer may be freed, and a retired pool or fence when it may be
    /// released.
    timeline: Timeline,
    /// Bounded ring of pre-recorded non-simultaneous primary command buffers
    /// containing only `record_visible`, appended once per non-empty
    /// submission instead of at the end of every command list. Protected by
    /// `submission`, which `submit_now` already holds across `vkQueueSubmit2`.
    visible_ring: VisibleCmdRing,
}

/// A texture's initial transition that is waiting for the next flush.
struct PendingTransition {
    texture: TextureId,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    window: ImageWindow,
    state: VkState,
}

/// The `ready` of a texture whose initial transition is still pending: it
/// is never complete, so a destroy retires the image instead of freeing it.
const TRANSITION_PENDING: u64 = u64::MAX;

impl VkHost {
    /// A host over `context`'s device.
    ///
    /// The host takes the context because it must release every buffer, list
    /// and fence before the device goes away; the reports are read here, once.
    /// Fails only when the host's submission timeline cannot be created.
    pub fn new(context: Context) -> anyhow::Result<Self> {
        Self::with_a8_hook(context, A8Hook::Auto)
    }

    /// A host over `context`'s device whose `A8Unorm` rule the test hook
    /// limits (RFC 0011 section 6.2): [`A8Hook::Auto`] is [`VkHost::new`]'s
    /// rule, [`A8Hook::Fallback`] makes every texture take the fallback path,
    /// and [`A8Hook::NativeOnly`] imitates a device whose native A8 lacks the
    /// other usages, so mixed hosts are testable on one machine. The reported
    /// `Features::a8` is always the rule the host applies. This is a
    /// `VkHost` option, not a `HostGpu` method, and changes no neutral API.
    pub fn with_a8_hook(context: Context, hook: A8Hook) -> anyhow::Result<Self> {
        Self::with_options(context, hook, None)
    }

    /// A host over `context`'s device seeded with initial `VkPipelineCache`
    /// bytes (for example from a previous [`Self::pipeline_cache_data`] call).
    /// Empty, stale, or incompatible cache bytes fall back cleanly to an empty
    /// cache per the Vulkan specification.
    pub fn with_pipeline_cache(context: Context, initial_data: &[u8]) -> anyhow::Result<Self> {
        Self::with_options(context, A8Hook::Auto, Some(initial_data))
    }

    /// A host over `context`'s device configured with an explicit `A8Hook` and
    /// optional serialized `VkPipelineCache` seed bytes.
    pub fn with_options(
        context: Context,
        hook: A8Hook,
        pipeline_cache_data: Option<&[u8]>,
    ) -> anyhow::Result<Self> {
        let instance = &context.instance;
        let pd = context.pd;
        let properties = unsafe { instance.get_physical_device_properties(pd) };
        let mut v11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut properties2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13);
        unsafe { instance.get_physical_device_properties2(pd, &mut properties2) };
        let memory = unsafe { instance.get_physical_device_memory_properties(pd) };
        let memory_budget_supported = memory_budget_supported(&context);
        let initial_memory_budget =
            query_memory_budget_usage(&context, &memory, memory_budget_supported)
                .map_or(0, |usage| usage.device_local_budget);

        let adapter = AdapterInfo::new(
            context.name.clone(),
            properties.vendor_id,
            properties.device_id,
            Api::Vulkan,
        );
        let device = DeviceInfo {
            api_version: api_version(properties.api_version),
            driver_version: driver_version(properties.vendor_id, properties.driver_version),
            unified_memory: unified_memory(properties.device_type),
            memory_budget: initial_memory_budget,
        };
        let presenter = Presenter::new(&context);
        // RFC 0011 section 6.2: the A8 rule is read once, from the
        // maintenance5 feature and the format's own optimal-tiling features.
        // The format is asked about only when the feature is enabled: without
        // it the enum belongs to an extension the device does not have.
        let a8_features = if context.features.maintenance5 {
            unsafe { instance.get_physical_device_format_properties(pd, vk::Format::A8_UNORM_KHR) }
                .optimal_tiling_features
        } else {
            vk::FormatFeatureFlags::empty()
        };
        let mut a8 = hook.apply(a8_support(context.features.maintenance5, a8_features));
        // The fallback slot view reads alpha through an R8_UNORM component
        // swizzle: without `imageViewFormatSwizzle`, the fallback path is not
        // offered rather than promising a view the portability subset forbids.
        if !context
            .features
            .portability_subset
            .allows_image_view_format_swizzle()
        {
            a8.fallback = false;
        }
        let (timestamps, timestamp_frequency) = timestamp_support(
            context.features.timestamp_valid_bits,
            properties.limits.timestamp_period,
        );
        let mut features = host_features(
            &properties.limits,
            max_buffer_bytes(v13.max_buffer_size, v11.max_memory_allocation_size),
            presenter.is_some(),
            a8,
            context.features.texture_compression_bc,
            context.features.occlusion_query_precise,
            timestamps,
            timestamp_frequency,
            context.features.sampler_mirror_clamp_to_edge,
        );
        let allocator = Allocator::new(
            context.device.clone(),
            memory,
            properties.limits.buffer_image_granularity,
        );
        // Tile pools take the memory type a sparse image asks for, so reserved
        // textures exist only where such an image and type are found.
        let sparse_memory_type = sparse::memory_type(&context, &allocator);
        features.sparse_textures =
            sparse_memory_type.is_some() && context.features.residency_non_resident_strict;
        features.view_component_mapping = context
            .features
            .portability_subset
            .allows_image_view_format_swizzle();
        // A driver that wants its binaries left in its own cache is not asked
        // for them.
        let pipeline_binaries = context
            .features
            .pipeline_binaries_usable()
            .then(|| context.pipeline_binaries())
            .flatten();
        features.pipeline_binaries = pipeline_binaries.is_some();
        let timeline = Timeline::new(&context.device)?;
        let timeline_semaphore = timeline.semaphore();
        let (pipeline_cache, pipeline_cache_init_status) =
            match create_pipeline_cache(&context.device, &properties, pipeline_cache_data) {
                Ok(pair) => pair,
                Err(error) => {
                    unsafe { context.device.destroy_semaphore(timeline.semaphore(), None) };
                    return Err(error);
                }
            };
        let (visible_pool, visible_ring) =
            match create_visible_ring(&context.device, context.family) {
                Ok(pair) => pair,
                Err(error) => {
                    unsafe {
                        context.device.destroy_pipeline_cache(pipeline_cache, None);
                        context.device.destroy_semaphore(timeline.semaphore(), None);
                    }
                    return Err(error.into());
                }
            };
        let texture_set = match TextureSet::new(&context, &allocator) {
            Ok(set) => set,
            Err(error) => {
                unsafe {
                    context.device.destroy_command_pool(visible_pool, None);
                    context.device.destroy_pipeline_cache(pipeline_cache, None);
                    context.device.destroy_semaphore(timeline.semaphore(), None);
                }
                return Err(error);
            }
        };
        // Destroy partially constructed host objects in reverse order on any
        // subsequent error return (or unwind) until `Self` takes ownership.
        struct InitCleanup<'a> {
            device: &'a ash::Device,
            allocator: &'a Allocator,
            timeline: vk::Semaphore,
            pipeline_cache: vk::PipelineCache,
            visible_pool: vk::CommandPool,
            texture_set: Option<TextureSet>,
            armed: bool,
        }
        impl Drop for InitCleanup<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                if let Some(set) = self.texture_set.take() {
                    set.destroy(self.device, self.allocator);
                }
                unsafe {
                    self.device.destroy_command_pool(self.visible_pool, None);
                    self.device
                        .destroy_pipeline_cache(self.pipeline_cache, None);
                    self.device.destroy_semaphore(self.timeline, None);
                }
            }
        }
        let mut init_cleanup = InitCleanup {
            device: &context.device,
            allocator: &allocator,
            timeline: timeline_semaphore,
            pipeline_cache,
            visible_pool,
            texture_set,
            armed: true,
        };
        // (RFC 0012 SX1) Extended samplers are a sampler in a slot of RFC
        // 0005's set, so they exist exactly where the set does. Separate min
        // and mag filters are core `VkSamplerCreateInfo` fields.
        features.extended_samplers = init_cleanup.texture_set.is_some();
        // (RFC 0012 SX2) Reduction is a property of a sampler in that same
        // set, so it is reported only where extended samplers are, and then
        // only when the device proves it (`samplerFilterMinmax` and
        // `filterMinmaxImageComponentMapping`, section 13.2).
        features.sampler_reduction =
            features.extended_samplers && context.features.sampler_reduction();
        // (RFC 0012 SX3) Custom border colours are likewise a property of a
        // sampler in that set. The device proves them (`customBorderColors`
        // and `customBorderColorWithoutFormat`, section 13.2) and the set
        // holds the budget: `maxCustomBorderColorSamplers` capped at its slot
        // count, which is 0 exactly where the flag is false.
        features.max_custom_border_colors = init_cleanup
            .texture_set
            .as_ref()
            .map_or(0, |set| set.max_custom_border_colors());
        features.sampler_custom_border_colors = features.max_custom_border_colors > 0;
        let token = host_token(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed));
        // `Context` enables each of these whenever the device has it.
        let enabled = unsafe { instance.get_physical_device_features(pd) };
        let limits = &properties.limits;
        let max_lod_bias = if context
            .features
            .portability_subset
            .allows_sampler_mip_lod_bias()
        {
            limits.max_sampler_lod_bias
        } else {
            0.0
        };
        let graphics_caps = GraphicsCaps {
            max_color_attachments: limits.max_color_attachments,
            max_vertex_attributes: limits.max_vertex_input_attributes,
            max_vertex_bindings: limits.max_vertex_input_bindings,
            max_vertex_offset: limits.max_vertex_input_attribute_offset,
            color_samples: limits.framebuffer_color_sample_counts,
            depth_samples: limits.framebuffer_depth_sample_counts,
            stencil_samples: limits.framebuffer_stencil_sample_counts,
            no_attachments_samples: limits.framebuffer_no_attachments_sample_counts,
            depth_clamp: enabled.depth_clamp == vk::TRUE,
            fill_mode_non_solid: enabled.fill_mode_non_solid == vk::TRUE,
            independent_blend: enabled.independent_blend == vk::TRUE,
            depth_bounds: context.features.depth_bounds,
            conservative_rasterization: context.features.conservative_rasterization,
            conservative_point_and_line_rasterization: context
                .features
                .conservative_raster_limits
                .conservative_point_and_line_rasterization,
            fragment_shader_barycentric: context.features.fragment_shader_barycentric,
            barycentric_tri_strip_independent: context.features.barycentric_tri_strip_independent,
            shader_clip_distance: context.features.shader_clip_distance,
            shader_cull_distance: context.features.shader_cull_distance,
            max_clip_distances: context.features.max_clip_distances,
            max_cull_distances: context.features.max_cull_distances,
            max_combined_clip_and_cull_distances: context
                .features
                .max_combined_clip_and_cull_distances,
            shader_output_layer: context.features.shader_output_layer,
            shader_output_viewport_index: context.features.shader_output_viewport_index,
            multi_viewport: context.features.multi_viewport,
            large_points: context.features.large_points,
            point_size_range: context.features.point_size_range,
            depth_bias_clamp: context.features.depth_bias_clamp,
            dual_src_blend: context.features.dual_src_blend,
            max_fragment_dual_src_attachments: limits.max_fragment_dual_src_attachments,
            geometry_shader: context.features.geometry_shader,
            constant_alpha_color_blend_factors: context
                .features
                .portability_subset
                .allows_constant_alpha_color_blend_factors(),
        };
        let mut subgroup_caps = SubgroupCaps::from_features(&context.features);
        let shader_signed_zero_inf_nan_preserve_float32 =
            v12.shader_signed_zero_inf_nan_preserve_float32 == vk::TRUE;
        subgroup_caps.shader_signed_zero_inf_nan_preserve_float32 =
            shader_signed_zero_inf_nan_preserve_float32;
        let shader_denorm_flush_to_zero_float32 = v12.shader_denorm_flush_to_zero_float32
            == vk::TRUE
            && v12.denorm_behavior_independence != vk::ShaderFloatControlsIndependence::NONE;
        subgroup_caps.shader_denorm_flush_to_zero_float32 = shader_denorm_flush_to_zero_float32;
        let draw_caps = DrawCaps {
            max_color_attachments: limits.max_color_attachments,
            max_framebuffer: [
                limits.max_framebuffer_width,
                limits.max_framebuffer_height,
                limits.max_framebuffer_layers,
            ],
            max_viewports: if enabled.multi_viewport == vk::TRUE {
                limits.max_viewports
            } else {
                1
            },
            max_viewport_dimensions: limits.max_viewport_dimensions,
            viewport_bounds: limits.viewport_bounds_range,
            max_vertex_stride: limits.max_vertex_input_binding_stride,
            max_dispatch: limits.max_compute_work_group_count,
            robust_vertex_fetch: context.features.robust_buffer_access,
            multi_draw_indirect: context.features.multi_draw_indirect,
            draw_indirect_count: context.features.draw_indirect_count,
            max_draw_indirect_count: limits.max_draw_indirect_count,
            max_mesh_group_count: context.features.mesh.max_work_group_count,
            max_mesh_group_total_count: context.features.mesh.max_work_group_total_count,
            separate_depth_stencil_layouts: context.features.separate_depth_stencil_layouts,
            min_vertex_stride_alignment: context
                .features
                .portability_subset
                .min_vertex_stride_alignment(),
        };
        // (RFC 0014 section 7.2, D10) The flag is true exactly when `Context`
        // enabled the extension and `meshShader` on a device that meets the
        // floor, which is when the three mesh methods below can run.
        features.mesh_shaders = context.features.mesh_shader;
        // (#360) The depth bounds range and conservative rasterization are
        // the device's own gates, enabled by `Context` exactly where the
        // feature and extension are offered.
        features.depth_bounds = context.features.depth_bounds;
        features.conservative_rasterization = context.features.conservative_rasterization;
        // (#373) `VK_KHR_fragment_shader_barycentric`, enabled by `Context`
        // where offered and supported.
        features.fragment_shader_barycentric = context.features.fragment_shader_barycentric;
        features.depth_bias_clamp = context.features.depth_bias_clamp;
        features.dual_source_blend =
            context.features.dual_src_blend && limits.max_fragment_dual_src_attachments > 0;
        features.separate_depth_stencil_layouts = context.features.separate_depth_stencil_layouts;
        features.placed_resources = true;
        features.shader_signed_zero_inf_nan_preserve_float32 =
            shader_signed_zero_inf_nan_preserve_float32;
        features.shader_denorm_flush_to_zero_float32 = shader_denorm_flush_to_zero_float32;
        features.rect_list = context.features.geometry_shader;
        if let Some((_type_index, heap_bytes)) =
            crate::resources::device_host_coherent_info(&memory)
        {
            features.device_host_coherent_buffers = true;
            features.device_host_coherent_heap_bytes = heap_bytes;
        }
        let mesh_loader = context
            .features
            .mesh_shader
            .then(|| ash::ext::mesh_shader::Device::new(&context.instance, &context.device));
        let texture_binder = match init_cleanup.texture_set.as_ref() {
            Some(set) => Some(set.binder(&context)?),
            None => None,
        };
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(2);
        let pool_limits = PoolCacheLimits::from_device(&memory, device.unified_memory, threads);
        let queue_lock = Arc::new(Mutex::new(()));
        let binder = match context.bind_queue {
            Some(queue) if sparse_memory_type.is_some() => {
                let lock = if queue == context.queue {
                    Arc::clone(&queue_lock)
                } else {
                    Arc::default()
                };
                let device = Arc::clone(&context.device);
                let binder = Binder::new(device, queue, lock, timeline_semaphore)
                    .map_err(|error| anyhow::anyhow!("the sparse bind thread: {error:?}"))?;
                Some(binder)
            }
            _ => None,
        };
        let markers = markers::Markers::new(&context, &allocator);
        let call_marks = call_marks::CallMarks::new(&context, &allocator, markers.is_on());
        let descriptor_buffer = context
            .features
            .descriptor_buffer
            .then(|| crate::descriptors::DescriptorBuffer::new(&context).ok())
            .flatten();
        let track_destroyed_images = Self::should_track_destroyed_images(
            adapter.vendor_id,
            descriptor_buffer.is_some(),
            &context,
            markers.is_on(),
        );
        // Last: nothing after it fails, so the host always releases it.
        let empty_range = empty_range::EmptyRange::new(&context, v13.max_buffer_size);
        init_cleanup.armed = false;
        let texture_set = init_cleanup.texture_set.take();
        drop(init_cleanup);
        Ok(Self {
            adapter,
            device,
            features,
            memory_budget_supported,
            memory_properties: memory,
            max_fence_step: v12.max_timeline_semaphore_value_difference,
            cube_arrays: context.features.image_cube_array,
            gather_extended: context.features.shader_image_gather_extended,
            min_lod: context.features.shader_resource_min_lod,
            max_push_dwords: limits.max_push_constants_size / 4,
            max_lod_bias,
            max_sampler_anisotropy: if context.features.sampler_anisotropy {
                limits.max_sampler_anisotropy
            } else {
                1.0
            },
            graphics_caps,
            subgroup_caps,
            draw_caps,
            mesh_loader,
            texture_layout: texture_set.as_ref().map(|set| set.layout_handle()),
            texture_set: texture_set.map(Mutex::new),
            texture_binder,
            presenter,
            timeline_semaphore,
            last_completed: AtomicU64::new(0),
            last_submitted: AtomicU64::new(0),
            bind_completed: AtomicU64::new(0),
            binder,
            sparse: Mutex::new(sparse::SparseState::default()),
            sparse_memory_type,
            empty_range,
            submission: Mutex::new(Submission {
                commands: Commands::new(),
                pending_transitions: Vec::new(),
                views_retired: Vec::new(),
                swapchains_retired: Vec::new(),
                timeline,
                visible_ring,
            }),
            fences: RwLock::new(Fences::new()),
            swapchains: RwLock::new(Swapchains::new()),
            queue_lock,
            lists: RwLock::new(Registry::new()),
            command_pools: SharedPools::new(pool_limits),
            visible_pool,
            staging_pool: StagingBufferPool::new(StagingPoolLimits::default()),
            other_retired_min: AtomicU64::new(u64::MAX),
            roots: RwLock::new(Roots::new()),
            heaps: RwLock::new(Heaps::new()),
            queries: RwLock::new(Queries::new()),
            buffers: RwLock::new(BufferTable::new(token)),
            textures: RwLock::new(TextureTable::new()),
            placed_heaps: RwLock::new(Registry::new()),
            clamp_dispatch: Mutex::new(None),
            rect_list_gs_cache: Mutex::new(HashMap::new()),
            pipeline_cache,
            pipeline_cache_init_status,
            pipelines: PipelineMaker::new(pipeline_cache, pipeline_binaries),
            metrics: PipelineMetrics::new(),
            module_cache: ModuleScanCache::new(),
            pipeline_layouts: Mutex::new(HashMap::new()),
            allocator,
            destroy_epoch: std::sync::atomic::AtomicU64::new(1),
            buf_destroy_epoch: std::sync::atomic::AtomicU64::new(1),
            range_epoch: std::sync::atomic::AtomicU64::new(1),
            buf_submit_gate: SubmitBufferGate::new(),
            loss: DeviceLossGate::new(),
            markers,
            call_marks,
            lost_report: Mutex::new(None),
            descriptor_buffer,
            track_destroyed_images,
            destroyed_images: image_addresses::DestroyedImages::default(),
            context,
        })
    }

    /// Snapshot lock-free pipeline-creation counters and cumulative CPU timings.
    pub fn pipeline_metrics(&self) -> PipelineMetricsSnapshot {
        self.metrics.snapshot()
    }

    /// How many `VkPipelineLayout`s the host holds. Pipelines of the same push
    /// range, stages and texture-set layout share one, so this grows with the
    /// distinct layouts and not with the pipelines.
    pub fn pipeline_layout_count(&self) -> usize {
        self.pipeline_layouts
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .len()
    }

    /// How many submissions the host itself has made to the queue (its
    /// timeline's value): every `submit` (which merges queued initial texture
    /// transitions as element 0), plus standalone flushes for `wait_idle`,
    /// `destroy_texture`, and fenced sparse binds, and swapchain waits/signals.
    pub fn submission_count(&self) -> u64 {
        self.submission().timeline.value()
    }

    /// How many new textures still wait for their first layout transition,
    /// which the next `submit` prepends to its command buffers and `wait_idle`,
    /// `destroy_texture` or fenced sparse binds submit standalone.
    pub fn pending_texture_transitions(&self) -> usize {
        self.submission().pending_transitions.len()
    }

    /// The context the host owns, for host-specific callers.
    pub fn context(&self) -> &Context {
        &self.context
    }

    /// (RFC 0011 sections 6.5 and 7.3, host-specific, not a `HostGpu`
    /// method) The variants `pipeline` was built with, in the order
    /// `create_graphics_pipeline` made them: the path of each colour target
    /// and the fragment module the variant uses when that is not the
    /// shader's own, so a caller can scan what the export wrapper rewrote.
    pub fn graphics_variants(
        &self,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<Vec<GraphicsVariant>> {
        let roots = self.roots_read();
        let payload = &roots.graphics.get(pipeline)?.payload;
        Ok(payload
            .variants
            .iter()
            .map(|variant| GraphicsVariant {
                paths: variant.paths.clone(),
                fragment: variant.fragment.clone(),
            })
            .collect())
    }

    /// (RFC 0014 section 7.2, host-specific, not a `HostGpu` method) What the
    /// device reports for `VK_EXT_mesh_shader`: the extension, `meshShader`
    /// and the limits mesh pipelines are checked against. The extension is
    /// enabled on the device exactly when [`MeshLimits::meets_floor`] holds.
    /// `Features::mesh_shaders` is true on exactly the devices where it does
    /// (H3, which implements the mesh methods); `probe` prints the same value
    /// per device.
    pub fn mesh_limits(&self) -> MeshLimits {
        self.context.features.mesh
    }

    /// (RFC 0014 section 7.3 rows 1 to 8, host-specific, not a `HostGpu`
    /// method) The device-free checks a mesh pipeline description passes
    /// before any Vulkan object exists, against this device's limits: the
    /// device condition (`Unsupported("mesh shaders")`), a task stage
    /// (`"task shaders"`), the stage slots (`"mesh pipeline stages"`), the
    /// module (`"mesh shader module"`), its group size (`"mesh workgroup
    /// size"`), output counts (`"mesh output counts"`), output memory
    /// (`"mesh output memory"`) and a pinned subgroup size (`"mesh subgroup
    /// size"`), in that order. It does not create a pipeline:
    /// `create_mesh_pipeline[_ex]` runs these rows, then row 9 (the fragment
    /// stage's own checks) and creates it.
    pub fn check_mesh_pipeline(&self, desc: &MeshPipelineDescEx<'_>) -> GpuResult<()> {
        mesh::check_mesh_pipeline(desc, &self.context.features.mesh, &self.subgroup_caps)
            .map(|_| ())
    }
}

impl HostGpu for VkHost {
    // ── device ──────────────────────────────────────────────────────────────

    fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter
    }

    fn device_info(&self) -> DeviceInfo {
        self.device
    }

    fn features(&self) -> &HostFeatures {
        &self.features
    }

    fn set_pipeline_binary_store(
        &self,
        store: Arc<dyn gantry_host_api::PipelineBinaryStore>,
    ) -> GpuResult<()> {
        self.pipelines.set_store(store)
    }

    fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        query_memory_budget_usage(
            &self.context,
            &self.memory_properties,
            self.memory_budget_supported,
        )
    }

    fn memory_stats(&self) -> Option<HostMemoryStats> {
        let mut stats = self.allocator.memory_stats();
        // The synthesized RectList modules are the only ones kept between
        // pipeline creations.
        let (gs_count, gs_bytes) = rect_list_gs_cache_stats(&self.rect_list_gs_cache);
        stats.cached_shader_modules = gs_count;
        stats.cached_shader_module_spirv_bytes = gs_bytes;
        self.command_pools.report(&mut stats);
        Some(stats)
    }

    // ── buffers ─────────────────────────────────────────────────────────────

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.create_buffer_now(desc)
    }

    fn host_memory_import_alignment(&self) -> Option<u64> {
        self.context.features.external_memory_host_alignment
    }

    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        unsafe { self.import_host_buffer_now(desc, host_ptr) }
    }

    fn host_import_budget(&self) -> Option<HostImportBudget> {
        self.context.features.external_memory_host_alignment?;
        let type_index = self.allocator.host_import_type()?;
        query_host_import_budget(
            &self.context,
            &self.memory_properties,
            self.memory_budget_supported,
            type_index,
        )
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.destroy_buffer_now(buffer);
    }

    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.buffers_read().desc(buffer)
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        Ok(self.buffers_read().payload(buffer)?.address)
    }

    fn buffer_host_ptr(&self, buffer: BufferId) -> GpuResult<*mut u8> {
        self.buffers_read().host_ptr(buffer)
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.map_buffer_now(buffer, offset, size)
    }

    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.unmap_buffer_now(range);
    }

    // ── textures and views ───────────────────────────────────────────────────

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.create_texture_now(desc)
    }

    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.require_reserved()?;
        self.create_reserved_texture_now(desc)
    }

    fn texture_tiling(&self, texture: TextureId) -> GpuResult<TextureTiling> {
        self.texture_tiling_now(texture)
    }

    fn create_tile_pool(&self, desc: &TilePoolDesc) -> GpuResult<TilePoolId> {
        self.require_reserved()?;
        self.create_tile_pool_now(desc)
    }

    fn destroy_tile_pool(&self, pool: TilePoolId) {
        self.destroy_tile_pool_now(pool);
    }

    fn update_tile_mappings(&self, mappings: &[TileMapping]) -> GpuResult<()> {
        self.require_reserved()?;
        self.update_tile_mappings_now(mappings, None, None)
    }

    fn update_tile_mappings_fenced(
        &self,
        mappings: &[TileMapping],
        wait: Option<FenceWait>,
        signal: Option<FenceSignal>,
    ) -> GpuResult<()> {
        self.update_tile_mappings_now(mappings, wait, signal)
    }

    fn sparse_memory_stats(&self) -> GpuResult<SparseMemoryStats> {
        self.sparse_memory_stats_now()
    }

    fn sparse_timing_stats(&self) -> GpuResult<SparseTimingStats> {
        self.sparse_timing_stats_now()
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.destroy_texture_now(texture);
    }

    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.textures_read().desc(texture)
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.create_texture_view_now(desc, ComponentMapping::IDENTITY)
    }

    fn create_texture_view_mapped(
        &self,
        desc: &TextureViewDesc,
        mapping: ComponentMapping,
    ) -> GpuResult<TextureViewId> {
        self.create_texture_view_now(desc, mapping)
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        self.destroy_texture_view_now(view);
    }

    fn texture_view_slots(&self, view: TextureViewId) -> GpuResult<TextureViewSlots> {
        self.held_view_slots(view)
    }

    // ── descriptors ──────────────────────────────────────────────────────────

    // (#177) `records.rs` is the Vulkan half and `heaps.rs` the rules.

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.create_heap_now(desc)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.destroy_heap_now(heap);
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.write_heap_now(heap, first, descriptors)
    }

    fn write_descriptor_runs(
        &self,
        heap: DescriptorHeapId,
        runs: &[(u32, &[Descriptor])],
    ) -> GpuResult<()> {
        self.write_heap_runs_now(heap, runs)
    }

    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.copy_heap_now(copies)
    }

    /// A no-op on this host: every heap is `HOST_COHERENT` upload memory,
    /// so a write is visible to the next submission without a flush (RFC
    /// 0008 section 4). It is still the point where a heap's writes become
    /// visible, and a heap in other memory would flush or upload here.
    fn descriptors_written(&self, range: DescriptorRange) {
        self.heap_written_now(range);
    }

    // ── pipelines ────────────────────────────────────────────────────────────

    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.create_root_signature_now(desc)
    }

    fn create_root_signature_ex(
        &self,
        desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        self.create_root_signature_ex_now(desc)
    }

    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.destroy_root_signature_now(signature);
    }

    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.create_graphics_pipeline_ex(&GraphicsPipelineDescEx::new(*desc))
    }

    fn create_graphics_pipeline_ex(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.create_graphics_pipeline_ex_now(desc)
    }

    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.destroy_graphics_pipeline_now(pipeline);
    }

    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.create_compute_pipeline_now(desc)
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.destroy_compute_pipeline_now(pipeline);
    }

    // ── mesh shaders (RFC 0014 H3) ──────────────────────────────────────────

    fn create_mesh_pipeline(&self, desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        self.create_mesh_pipeline_ex(&MeshPipelineDescEx::new(*desc))
    }

    fn create_mesh_pipeline_ex(
        &self,
        desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.create_mesh_pipeline_ex_now(desc)
    }

    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.record_draw(list, Draw::Mesh(args))
    }

    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.record_draw_indirect(list, IndirectDraw::Mesh, args)
    }

    // ── stencil reference ────────────────────────────────────────────────────

    fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
        self.set_stencil_reference_now(list, reference)
    }

    // ── depth bounds ─────────────────────────────────────────────────────────

    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        self.set_depth_bounds_now(list, min_depth, max_depth)
    }

    fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
        self.set_blend_factor_now(list, factor)
    }

    // ── command lists ────────────────────────────────────────────────────────

    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.create_command_list_now(kind)
    }

    fn destroy_command_list(&self, list: CommandListId) {
        self.destroy_command_list_now(list);
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.begin_command_list_now(list)
    }

    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.end_command_list_now(list)
    }

    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.reset_command_list_now(list)
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.barriers_now(list, barriers)
    }

    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.copy_buffer_now(list, copy)
    }

    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.copy_texture_now(list, copy)
    }

    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.copy_buffer_texture(list, copy, true)
    }

    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.copy_buffer_texture(list, copy, false)
    }

    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.clear(list, view, Clear::Color(color))
    }

    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.clear(list, view, Clear::Depth(depth, stencil))
    }

    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        let slots: Vec<Option<ColorAttachment>> = desc.colors.iter().copied().map(Some).collect();
        let ex = RenderPassDescEx {
            colors: &slots,
            depth: desc.depth,
            area: desc.area,
        };
        self.begin_render_pass_ex(list, &ex)
    }

    fn begin_render_pass_ex(
        &self,
        list: CommandListId,
        desc: &RenderPassDescEx<'_>,
    ) -> GpuResult<()> {
        self.begin_render_pass_ex_now(list, desc)
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.end_render_pass_now(list)
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.set_viewports_now(list, viewports)
    }

    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.set_scissors_now(list, scissors)
    }

    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.bind_pipeline(list, BoundPipeline::Graphics(pipeline))
    }

    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.bind_pipeline(list, BoundPipeline::Compute(pipeline))
    }

    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        let max_dwords = self.features.max_root_constants_dwords;
        self.root_binding(list, |root| root.constants(constants, max_dwords))
    }

    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.root_binding(list, |root| root.descriptor(descriptor))
    }

    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        // (#177) Each range's heap address into the table's fields.
        self.set_table_now(list, table)
    }

    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        // (RFC 0013 VH1) The heap roots' base and size.
        self.set_heaps_now(list, heaps)
    }

    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.set_vertex_buffers_now(list, first_slot, views)
    }

    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.set_index_buffer_now(list, view)
    }

    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.record_draw(list, Draw::Plain(args))
    }

    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.record_draw(list, Draw::Indexed(args))
    }

    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.dispatch_now(list, args)
    }

    // ── fences and submission ────────────────────────────────────────────────

    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.create_fence_now(initial_value)
    }

    fn destroy_fence(&self, fence: FenceId) {
        self.destroy_fence_now(fence);
    }

    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        self.fence_value_now(fence)
    }

    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.submit_now(desc)
    }

    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.wait_fence_now(fence, value, timeout_ns)
    }

    fn signal_fence(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        self.signal_fence_now(fence, value)
    }

    fn wait_idle(&self) -> GpuResult<()> {
        self.wait_idle_now()
    }

    fn lost_device_report(&self) -> Option<gantry_host_api::LostDeviceReport> {
        self.lost_report
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    fn image_address_ranges(&self) -> gantry_host_api::ImageAddressRanges {
        self.image_address_ranges_now()
    }

    fn buffer_address_generation(&self) -> Option<u64> {
        Some(self.allocator.buffer_addresses().generation())
    }

    fn buffer_address_ranges(&self) -> gantry_host_api::BufferAddressRanges {
        self.allocator.buffer_addresses().snapshot()
    }

    // ── swapchain ────────────────────────────────────────────────────────────
    //
    // (#165) `present.rs` is the Vulkan half and `swapchain.rs` the rules; a
    // host whose context has no window answers `Unsupported("swapchain")`.

    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.create_swapchain_now(desc)
    }

    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        self.destroy_swapchain_now(swapchain);
    }

    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.swapchain_info_now(swapchain)
    }

    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.acquire_now(swapchain, timeout_ns)
    }

    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.present_now(swapchain, image)
    }

    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.resize_now(swapchain, width, height)
    }

    // (#189) RFC 0010 global barriers. The other RFC 0010 groups keep their
    // `Unsupported` defaults until their slices land.

    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        self.global_barriers_now(list, barriers)
    }

    // ── indirect draws and dispatches (RFC 0009) ────────────────────────────

    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.record_draw_indirect(list, IndirectDraw::Plain, args)
    }

    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.record_draw_indirect(list, IndirectDraw::Indexed, args)
    }

    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.dispatch_indirect_now(list, address)
    }

    fn dispatch_indirect_ex(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.dispatch_indirect_ex_now(list, args)
    }

    // ── queries and timestamps (RFC 0009) ───────────────────────────────────

    fn create_query_heap(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        self.create_query_heap_now(desc)
    }

    fn destroy_query_heap(&self, heap: QueryHeapId) {
        self.destroy_query_heap_now(heap);
    }

    fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
        self.reset_queries_now(list, range)
    }

    fn begin_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.begin_query_now(list, heap, index)
    }

    fn end_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.end_query_now(list, heap, index)
    }

    fn resolve_queries(
        &self,
        list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        self.resolve_queries_now(list, range, destination)
    }

    fn write_timestamp(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.write_timestamp_now(list, heap, index)
    }

    // ── selective depth/stencil clears ──────────────────────────────────────

    fn clear_depth_stencil_planes(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> GpuResult<()> {
        self.clear_depth_stencil_planes_now(list, view, depth, stencil)
    }

    // ── placed resources & aliased heaps (RFC 0021) ──────────────────────────

    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        self.buffer_memory_requirements_now(desc)
    }

    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        self.texture_memory_requirements_now(desc)
    }

    fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        self.create_placed_heap_now(desc)
    }

    fn destroy_heap(&self, heap: HeapId) {
        self.destroy_placed_heap_now(heap);
    }

    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        self.create_placed_buffer_now(heap, offset, desc)
    }

    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        self.create_placed_texture_now(heap, offset, desc)
    }

    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        self.resolve_texture_now(list, resolve)
    }

    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        self.fill_buffer_now(list, fill)
    }

    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        self.clear_color_texture_now(list, texture, subresource, color)
    }
}
