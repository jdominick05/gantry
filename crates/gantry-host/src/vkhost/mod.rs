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
//! - (#155) A command list is its own command pool and primary command buffer
//!   behind a generational id (`commands::Commands`). It records buffer
//!   barriers through [`Barriers`] and buffer copies through the same checked
//!   recorder as [`crate::command::CommandList::copy_buffer`], after the
//!   neutral checks in `MockHost`'s order and categories. Every list ends with
//!   one global memory barrier that makes its writes available and visible to
//!   the host and to later submissions, so a fence wait is enough before a
//!   readback map, as on a D3D12 host. `begin` never blocks: an idle list's
//!   pool is reset and reused, and a list whose last submission may still run
//!   records into a fresh pool while the old one is retired against that
//!   submission.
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
//!   barriers translate both states through [`Barriers`], with the old layout
//!   taken from `before`, and texture copies record `vkCmdCopyImage` and the
//!   buffer/image copies in the transfer layouts.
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

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use ash::vk;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, ColorAttachment,
    CommandListKind, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView,
    IndirectArgs, RenderPassDesc, RenderPassDescEx, RootConstants, RootDescriptor, ScissorRect,
    SubmitDesc, TextureCopy, TextureResolve, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange, SamplerDesc, SamplerDescEx,
};
use gantry_host_api::device::{
    A8Path, A8Support, AdapterInfo, Api, DeviceInfo, Features as HostFeatures,
};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::handle::{
    BufferId, CommandListId, CommandListTag, ComputePipelineId, DescriptorHeapId, FenceId,
    GraphicsPipelineId, HeapId, HeapTag, QueryHeapId, RootSignatureId, SwapchainId, TextureId,
    TextureViewId,
};
use gantry_host_api::pipeline::{
    check_depth_bias, check_depth_bounds_format, check_depth_bounds_range,
    check_render_target_slots, check_stencil_format, ComputePipelineDesc, GraphicsPipelineDesc,
    GraphicsPipelineDescEx, MeshPipelineDesc, MeshPipelineDescEx, RootSignatureDesc,
    RootSignatureDescEx,
};
use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, GpuAddress, HostToken, MappedRange, MemoryClass,
    MemoryHeapDesc, MemoryRequirements, SubresourceRange, TextureDesc, TextureDimension,
    TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{GpuError, GpuResult, HostGpu};

use crate::barriers::{Barriers, ImageWindow, ResourceState as VkState};
use crate::command::{check_indexed_draw, record_buffer_copy};
use crate::context::{Context, MeshLimits};
use crate::resources::{Allocation, Allocator, Buffer, MemoryKind, Placement};
use crate::sync::{barrier as memory_barrier, timeline_semaphore, Timeline};
use crate::texture;

use commands::{
    check_barriers_with_separate, check_copy, check_fill_buffer, Begin, Checked, Commands, Fences,
    List, ListState, Registry, Retired, Used, WRONG_KIND,
};
use draws::{
    check_clear, check_clear_depth_planes, check_dispatch, check_dispatch_indirect,
    check_dispatch_indirect_ex, check_draw, check_draw_indirect, check_index_buffer,
    check_mesh_draw_indirect, check_vertex_buffers, clear_color, index_type, pass_plan_ex,
    vk_scissors, vk_viewports, Attached, Clear, Draw, DrawCaps, DrawPlan, Ops, Outputs, Target,
    Within, PASS_STILL_OPEN, TRANSFER_IN_PASS,
};
use execution::plan as plan_global_barriers;
use heaps::{max_heap_slots, range_live, sampler_record_for, Heaps};
pub use metrics::PipelineMetricsSnapshot;
use metrics::{MetricStage, ModuleScanCache, PipelineMetrics, ShaderModuleCache};
use pipelines::{
    create_compute, create_graphics, drain_pipeline_layouts, push, ClampDispatchPipeline,
    FirstStage, PipelineLayoutCache, StaticSamplers, TextureSet, TextureSetBinder, VariantSpec,
    VkPipeline,
};
use present::{Presenter, VkSwapchain};
use queries::{
    check_begin_query, check_end_query, check_heap_desc, check_reset, check_resolve,
    check_write_timestamp, Queries,
};
use roots::{
    check_sampler_for_device, root_layout, root_layout_ex, BoundPipeline, Pipeline, RetiredRoot,
    RootLayout, RootState, Roots, SetSlot, Signature,
};
use shaders::{
    check_compute, check_compute_subgroup_size, check_graphics_ex, check_graphics_subgroup_size,
    check_graphics_subgroup_size_arg, check_pass_shape_slots, effective_render_targets,
    graphics_state_with_ex, spirv, GraphicsCaps, Module, SubgroupCaps, COMPUTE_MODEL,
    FRAGMENT_MODEL, MESH_MODEL, VERTEX_MODEL,
};
use swapchain::{check_swapchain_view, presentable, Swapchains};
use textures::{
    a8_path, block_staging_plan, check_buffer_texture_copy, check_clear_color_texture,
    check_format_usage_via_partner, check_image_limits, check_image_slot, check_storage_image_slot,
    check_texture_copy, check_texture_desc_with_portability, check_texture_resolve, check_view,
    full_aspect, image_flags, image_format_list, image_query_error, image_usage,
    image_view_formats, rgb9e5_partner_plan, rgb9e5_view_partner_refusal,
    rgb9e5_view_partner_supported, srgb_partner, texture_state, view_usage_for, view_vk_format,
    vk_format, TextureTable, FALLBACK_SLOT_SWIZZLE,
};
pub use textures::{a8_support, A8Hook};

mod a8;
mod commands;
mod draws;
mod execution;
mod heaps;
mod mesh;
mod metrics;
mod pipelines;
mod placed;
mod present;
use placed::VkBuffer;
mod queries;
mod records;
mod roots;
mod scrub;
mod shaders;
mod swapchain;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_a8;
#[cfg(test)]
mod tests_draws;
#[cfg(test)]
mod tests_execution;
#[cfg(test)]
mod tests_formats;
#[cfg(test)]
mod tests_heaps;
#[cfg(test)]
mod tests_locks;
#[cfg(test)]
mod tests_mesh;
#[cfg(test)]
mod tests_queries;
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
    /// Lazy `VK_FORMAT_R64_UINT` storage image view and binding-2 slot for
    /// 64-bit `image_atomic_*` on `R32G32Uint` storage textures.
    r64_view: Option<vk::ImageView>,
    storage_slot_r64: Option<u32>,
}

/// Per-command-list state and unsubmitted cross-path staging buffers, protected
/// by its own per-list mutex so recording on distinct command lists scales
/// concurrently across worker threads.
struct VkListEntry {
    list: List<VkList>,
    /// (RFC 0011 section 6.7) Staging buffers of cross-path copies or
    /// GPU-counted indirect dispatches recorded since this list's last begin:
    /// nothing has run them yet, so a begin, reset or destroy frees them at
    /// once, and a submission moves them to `Submission::staging_retired`.
    staging: Vec<Buffer>,
    /// Tombstone set under this entry's mutex by `destroy_command_list` so a
    /// concurrent recorder that cloned the `Arc` before removal returns
    /// `InvalidHandle` without touching the freed pool or command buffer.
    destroyed: bool,
}

impl VkView {
    /// Every Vulkan view this one owns.
    fn views(&self) -> impl Iterator<Item = vk::ImageView> {
        std::iter::once(self.view)
            .chain(self.slot_view)
            .chain(self.r64_view)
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
    /// 1. `submission` (timeline, retired pools, staging and the pending
    ///    initial texture transitions). Above `fences`: `submit` plans and
    ///    commits its fences under it.
    /// 1b. `fences` (the fence registry; `fence_value` and `wait_fence` copy
    ///    the semaphore out of its read lock and release it before they query
    ///    or wait, so they never touch `submission`)
    /// 1c. `queue` (a leaf-like lock around every `vkQueue*` call and
    ///    `vkDeviceWaitIdle`, which Vulkan makes externally synchronised;
    ///    taken inside `submission` or on its own, never above them)
    /// 2. `lists` (registry lookup/insert/remove; dropped before Level 3)
    /// 3. per-list `Mutex<VkListEntry>` (sorted by `id.index()` when multiple)
    /// 4. `roots`
    /// 5. `heaps`
    /// 6. `queries`
    /// 7. `buffers`
    /// 8. `textures`
    /// 9. `texture_set` / `clamp_dispatch` / `pipeline_layouts` (leaf locks)
    /// Immutable handle to `Submission::timeline`'s semaphore (destroyed in `Drop`),
    /// allowing lock-free `vkGetSemaphoreCounterValue` queries without taking `submission`.
    timeline_semaphore: vk::Semaphore,
    /// Highest host-timeline value observed as completed by the GPU.
    last_completed: AtomicU64,
    submission: Mutex<Submission>,
    /// Fence registry, split from `submission` (#62).
    fences: RwLock<Fences<vk::Semaphore>>,
    /// (#165) Swapchains, split from `submission` (#62): acquire and present
    /// hold its write lock, which gives each swapchain the external
    /// synchronisation Vulkan asks for, without holding `submission`.
    swapchains: RwLock<Swapchains<VkSwapchain, vk::Semaphore>>,
    /// Serialises `vkQueueSubmit2`, `vkQueuePresentKHR` and
    /// `vkDeviceWaitIdle`, which need the queue externally synchronised.
    queue_lock: Mutex<()>,
    lists: RwLock<Registry<CommandListTag, Arc<Mutex<VkListEntry>>>>,
    roots: RwLock<Roots<SignaturePayload, VkPipeline>>,
    heaps: RwLock<Heaps<Buffer>>,
    queries: RwLock<Queries<vk::QueryPool>>,
    buffers: RwLock<BufferTable<VkBuffer>>,
    textures: RwLock<TextureTable<VkTexture, VkView>>,
    placed_heaps: RwLock<Registry<HeapTag, Arc<placed::HeapBacking>>>,
    /// Lazily compiled compute clamp pass for GPU-counted `dispatch_indirect_ex` (leaf lock).
    clamp_dispatch: Mutex<Option<ClampDispatchPipeline>>,
    /// Host-owned Vulkan pipeline cache shared across graphics, compute, and
    /// internal helper pipelines; destroyed before `Context` drops the device.
    pipeline_cache: vk::PipelineCache,
    /// Diagnostic status recorded during `pipeline_cache` initialization.
    pipeline_cache_init_status: PipelineCacheInitStatus,
    /// Atomic pipeline-creation metrics.
    metrics: PipelineMetrics,
    /// Bounded immutable cache of parsed `Module::scan` metadata.
    module_cache: ModuleScanCache,
    /// Bounded, collision-safe, lease-guarded cache of `VkShaderModule` handles.
    shader_module_cache: ShaderModuleCache,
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
    fault_reported: std::sync::atomic::AtomicBool,
    context: Context,
}

struct ImageSpec {
    format: vk::Format,
    ty: vk::ImageType,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
    view_formats: Option<[vk::Format; 2]>,
}

/// A texture's image and the memory bound to it. A swapchain image has no
/// allocation: the swapchain owns it and destroys it.
#[derive(Debug)]
struct VkTexture {
    image: vk::Image,
    allocation: Option<Allocation>,
    placed_heap: Option<Arc<placed::HeapBacking>>,
}

/// A command list's Vulkan objects: its own pool and the one primary buffer
/// allocated from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VkList {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}

/// Retired pools and fences, staging, the pending initial texture
/// transitions and the host's own submission timeline. Its lock orders every
/// submission, so timeline values reach the queue in order; the queue itself
/// is `VkHost::queue_lock`'s.
struct Submission {
    commands: Commands<VkList, vk::Semaphore>,
    /// (#62) Textures whose move out of `UNDEFINED` has not been submitted
    /// yet. Each is in the texture table with a `u64::MAX` `ready`, and
    /// [`VkHost::flush_transitions`] submits all of them at once.
    pending_transitions: Vec<PendingTransition>,
    /// Staging buffers of submitted lists with the host-timeline value that
    /// completes their last use; released like the host's other per-list
    /// objects.
    staging_retired: Vec<(u64, Buffer)>,
    /// One value per successful submission; a list's last value says whether
    /// its pool may be reset, and a retired pool or fence when it may be
    /// released.
    timeline: Timeline,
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
            memory_budget: memory_budget(&context, &memory),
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
        let texture_set = match TextureSet::new(&context, &allocator) {
            Ok(set) => set,
            Err(error) => {
                unsafe {
                    context.device.destroy_pipeline_cache(pipeline_cache, None);
                    context.device.destroy_semaphore(timeline.semaphore(), None);
                }
                return Err(error);
            }
        };
        // (RFC 0012 SX1) Extended samplers are a sampler in a slot of RFC
        // 0005's set, so they exist exactly where the set does. Separate min
        // and mag filters are core `VkSamplerCreateInfo` fields.
        features.extended_samplers = texture_set.is_some();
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
        features.max_custom_border_colors = texture_set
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
            constant_alpha_color_blend_factors: context
                .features
                .portability_subset
                .allows_constant_alpha_color_blend_factors(),
        };
        let subgroup_caps = SubgroupCaps::from_features(&context.features);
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
        let mesh_loader = context
            .features
            .mesh_shader
            .then(|| ash::ext::mesh_shader::Device::new(&context.instance, &context.device));
        let texture_binder = match texture_set.as_ref() {
            Some(set) => Some(set.binder(&context)?),
            None => None,
        };
        Ok(Self {
            adapter,
            device,
            features,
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
            submission: Mutex::new(Submission {
                commands: Commands::new(),
                pending_transitions: Vec::new(),
                staging_retired: Vec::new(),
                timeline,
            }),
            fences: RwLock::new(Fences::new()),
            swapchains: RwLock::new(Swapchains::new()),
            queue_lock: Mutex::new(()),
            lists: RwLock::new(Registry::new()),
            roots: RwLock::new(Roots::new()),
            heaps: RwLock::new(Heaps::new()),
            queries: RwLock::new(Queries::new()),
            buffers: RwLock::new(BufferTable::new(token)),
            textures: RwLock::new(TextureTable::new()),
            placed_heaps: RwLock::new(Registry::new()),
            clamp_dispatch: Mutex::new(None),
            pipeline_cache,
            pipeline_cache_init_status,
            metrics: PipelineMetrics::new(),
            module_cache: ModuleScanCache::new(),
            shader_module_cache: ShaderModuleCache::new(),
            pipeline_layouts: Mutex::new(HashMap::new()),
            allocator,
            destroy_epoch: std::sync::atomic::AtomicU64::new(1),
            buf_destroy_epoch: std::sync::atomic::AtomicU64::new(1),
            range_epoch: std::sync::atomic::AtomicU64::new(1),
            fault_reported: std::sync::atomic::AtomicBool::new(false),
            context,
        })
    }

    /// Serialize the host's current `VkPipelineCache` bytes (`vkGetPipelineCacheData`).
    ///
    /// Uses a two-step raw query with fallible allocation (`try_reserve_exact`)
    /// so an unexpectedly large cache returns `Err(GpuError::OutOfMemory)`
    /// rather than aborting the host process, and retries boundedly on
    /// `VK_INCOMPLETE` if the cache grows between the size query and readback.
    pub fn pipeline_cache_data(&self) -> GpuResult<Vec<u8>> {
        // Capture the dirty generation before reading so a pipeline compiled
        // while the fetch is in flight keeps the cache dirty.
        let generation = self.metrics.begin_cache_fetch();
        let device = &self.context.device;
        let get_data = device.fp_v1_0().get_pipeline_cache_data;
        let handle = device.handle();
        let cache = self.pipeline_cache;
        let query_size =
            |size: &mut usize| unsafe { get_data(handle, cache, size, std::ptr::null_mut()) };
        let fill_data =
            |ptr: *mut u8, size: &mut usize| unsafe { get_data(handle, cache, size, ptr.cast()) };
        // SAFETY: `handle` and `cache` stay live for `&self`, and Vulkan's
        // `vkGetPipelineCacheData` contract guarantees that on `VK_SUCCESS` it
        // writes at most the caller-supplied `*pDataSize` bytes into `pData`
        // and updates `*pDataSize` to the number of initialized bytes written.
        let data = unsafe { read_pipeline_cache_data(query_size, fill_data) }?;
        self.metrics.finish_cache_fetch(generation);
        Ok(data)
    }

    /// Whether pipelines may have been compiled since the last successful
    /// [`Self::pipeline_cache_data`] call (or since host creation), so a
    /// caller can skip re-saving an unchanged cache.
    ///
    /// Driven by `VkPipelineCreationFeedback`: a valid application-cache hit
    /// leaves the cache clean, while a valid miss, or a driver that leaves
    /// `VALID_BIT` clear, marks it dirty. Pipelines created while a fetch is
    /// in flight keep it dirty.
    pub fn pipeline_cache_dirty(&self) -> bool {
        self.metrics.cache_dirty()
    }

    /// Return diagnostic status recorded when the host's `VkPipelineCache` was
    /// initialized (whether supplied bytes were accepted, empty, or replaced
    /// with an empty fallback cache).
    pub fn pipeline_cache_init_status(&self) -> PipelineCacheInitStatus {
        self.pipeline_cache_init_status
    }

    /// Snapshot lock-free pipeline-creation counters and cumulative CPU timings.
    pub fn pipeline_metrics(&self) -> PipelineMetricsSnapshot {
        let mut snap = self.metrics.snapshot();
        snap.shader_module_cache_entries = self.shader_module_cache.entry_count() as u64;
        snap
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
    /// timeline's value): every `submit`, plus the internal ones that flush
    /// queued texture transitions and that wait on or signal a swapchain.
    pub fn submission_count(&self) -> u64 {
        self.submission().timeline.value()
    }

    /// How many new textures still wait for their first layout transition,
    /// which the next `submit`, `wait_idle` or `destroy_texture` submits for
    /// all of them in one command buffer.
    pub fn pending_texture_transitions(&self) -> usize {
        self.submission().pending_transitions.len()
    }

    /// Query `VK_EXT_device_fault` once on `ERROR_DEVICE_LOST` and map any
    /// faulting GPU addresses against live `VkHost` buffers.
    pub(crate) fn report_device_lost(&self, site: &str) {
        if self
            .fault_reported
            .swap(true, std::sync::atomic::Ordering::AcqRel)
        {
            return;
        }
        let addrs = self.context.query_device_fault(site);
        if addrs.is_empty() {
            return;
        }
        let buffers = self.buffers_read();
        for (i, info) in addrs.iter().enumerate() {
            let addr = info.reported_address;
            if addr == 0 {
                continue;
            }
            if let Some((&base, &id)) = buffers.by_address.range(..=addr).next_back() {
                if let Ok(entry) = buffers.entry(id) {
                    let end = base.saturating_add(entry.desc.size);
                    let relation = if addr < end {
                        format!("INSIDE +{:#x}", addr - base)
                    } else {
                        format!("AFTER_END +{:#x}", addr - end)
                    };
                    eprintln!(
                        "[vk-fault]   addr[{i}] prev buf={id:?} base={base:#018x} size={:#x} ({relation}) mem={:?} usage={:?}",
                        entry.desc.size, entry.desc.memory, entry.desc.usage
                    );
                }
            }
            if let Some((&base, &id)) = buffers.by_address.range(addr..).next() {
                if let Ok(entry) = buffers.entry(id) {
                    eprintln!(
                        "[vk-fault]   addr[{i}] next buf={id:?} base={base:#018x} size={:#x} (BEFORE -{:#x}) mem={:?} usage={:?}",
                        entry.desc.size,
                        base.saturating_sub(addr),
                        entry.desc.memory,
                        entry.desc.usage
                    );
                }
            }
        }
    }

    pub(crate) fn map_vk_error(&self, site: &str, result: vk::Result) -> GpuError {
        if result == vk::Result::ERROR_DEVICE_LOST {
            self.report_device_lost(site);
        }
        vk_error(result)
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

    // ── RFC 0005's fixed set (#168) ──────────────────────────────────────────
    //
    /// Whether the device offers linear filtering of `format`'s sampled
    /// images in optimal tiling, which every image slot needs (RFC 0011
    /// section 6.4) for a view of `texture` as `format`, in the Vulkan format
    /// its path stores (an `A8Unorm` view of a fallback texture is
    /// `R8_UNORM`). A format with no mapping is not filterable.
    pub(crate) fn linear_filterable(&self, texture: &TextureDesc, format: Format) -> bool {
        let Ok(format) = view_vk_format(texture, format, &self.features.a8) else {
            return false;
        };
        self.format_features(format)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    }

    /// (#210) Whether the device offers `STORAGE_WRITE_WITHOUT_FORMAT` for
    /// `format`'s optimal-tiling storage images, which every binding-2 storage
    /// slot needs (`OpTypeImage ... Unknown`). A format with no mapping is not
    /// writable without format.
    pub(crate) fn storage_write_without_format(
        &self,
        texture: &TextureDesc,
        format: Format,
    ) -> bool {
        let Ok(format) = view_vk_format(texture, format, &self.features.a8) else {
            return false;
        };
        self.format_features2(format)
            .contains(vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT)
    }

    /// The `VkImageView` an image slot writes for `view` (RFC 0011 sections
    /// 6.4 and 7.1): the view's own identity view, except for a fallback
    /// `A8Unorm` texture, whose slot reads a second `R8_UNORM` view over the
    /// same subresources with components `(ZERO, ZERO, ZERO, R)`, so a read
    /// returns `(0, 0, 0, a)`. It is created at the first call, kept on the
    /// view, and destroyed with the view or its texture. The caller holds the
    /// texture lock and has checked the view against `check_image_slot`.
    fn slot_image_view(
        &self,
        textures: &mut TextureTable<VkTexture, VkView>,
        view: TextureViewId,
    ) -> GpuResult<vk::ImageView> {
        let (desc, payload) = textures.view(view)?;
        let texture = textures.get(desc.texture)?;
        if a8_path(&texture.desc, &self.features.a8) != Some(A8Path::Fallback) {
            return Ok(payload.view);
        }
        if !self
            .context
            .features
            .portability_subset
            .allows_image_view_format_swizzle()
        {
            return Err(GpuError::Unsupported("image view format swizzle"));
        }
        if let Some(existing) = payload.slot_view {
            return Ok(existing);
        }
        let view_type = match desc.dimension {
            TextureViewDimension::D1 => vk::ImageViewType::TYPE_1D,
            TextureViewDimension::D1Array => vk::ImageViewType::TYPE_1D_ARRAY,
            TextureViewDimension::D2 => vk::ImageViewType::TYPE_2D,
            TextureViewDimension::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
            TextureViewDimension::D3 => vk::ImageViewType::TYPE_3D,
            TextureViewDimension::Cube => vk::ImageViewType::CUBE,
            TextureViewDimension::CubeArray => vk::ImageViewType::CUBE_ARRAY,
        };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let info = vk::ImageViewCreateInfo::default()
            .image(texture.payload.image)
            .view_type(view_type)
            .format(vk::Format::R8_UNORM)
            .components(FALLBACK_SLOT_SWIZZLE)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: desc.base_mip,
                level_count: desc.mip_count,
                base_array_layer: desc.base_layer,
                layer_count: desc.layer_count,
            })
            .push_next(&mut usage);
        let created =
            unsafe { self.context.device.create_image_view(&info, None) }.map_err(vk_error)?;
        textures.view_payload_mut(view)?.slot_view = Some(created);
        Ok(created)
    }

    /// (RFC 0012 section 14.1, P6) Whether a reduction sampler (`Min` or
    /// `Max`) may sample `view`: the Vulkan format the view is stored in has
    /// `SAMPLED_IMAGE_FILTER_MINMAX` in its optimal-tiling features (an
    /// `A8Unorm` view of a fallback texture is `R8_UNORM`). A sampler and a
    /// view meet in the shader, so the host cannot refuse the pairing at
    /// creation, and Vulkan makes the other pairing invalid usage; a caller
    /// that sees both asks this first. It answers the format rule alone: a
    /// reduction sampler still needs `Features::sampler_reduction` (P3), and a
    /// format with no Vulkan mapping is `false`. `InvalidHandle` for a dead
    /// view.
    pub fn view_supports_reduction(&self, view: TextureViewId) -> GpuResult<bool> {
        let textures = self.textures_read();
        let (desc, _) = textures.view(view)?;
        let texture = textures.desc(desc.texture)?;
        let Ok(format) = view_vk_format(&texture, desc.format, &self.features.a8) else {
            return Ok(false);
        };
        Ok(self
            .format_features(format)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX))
    }

    /// The device's optimal-tiling features of `format`. `A8_UNORM` belongs to
    /// `VK_KHR_maintenance5` on this host's 1.3 device, so it is asked about
    /// only when the feature is enabled; otherwise it has none.
    fn format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        if format == vk::Format::A8_UNORM_KHR && !self.context.features.maintenance5 {
            return vk::FormatFeatureFlags::empty();
        }
        let (instance, pd) = (&self.context.instance, self.context.pd);
        unsafe { instance.get_physical_device_format_properties(pd, format) }
            .optimal_tiling_features
    }

    /// The device's Vulkan 1.3 optimal-tiling features (`VkFormatProperties3`)
    /// of `format`. `A8_UNORM` belongs to `VK_KHR_maintenance5` on this host's
    /// 1.3 device, so it is asked about only when the feature is enabled;
    /// otherwise it has none.
    fn format_features2(&self, format: vk::Format) -> vk::FormatFeatureFlags2 {
        if format == vk::Format::A8_UNORM_KHR && !self.context.features.maintenance5 {
            return vk::FormatFeatureFlags2::empty();
        }
        let mut props3 = vk::FormatProperties3::default();
        let mut props2 = vk::FormatProperties2::default().push_next(&mut props3);
        let (instance, pd) = (&self.context.instance, self.context.pd);
        unsafe { instance.get_physical_device_format_properties2(pd, format, &mut props2) };
        props3.optimal_tiling_features
    }

    // Host-specific, not `HostGpu` (RFC 0005 section 5 is the exception the
    // neutral API does not carry): the runtime that translates a T# or an S#
    // asks for the slot it writes into the descriptor's word 0. A draw or
    // dispatch whose pipeline declares set 0 binds the set itself.

    /// The RFC 0005 image slot that holds `view`, for word 0 of a translated
    /// T#. The first call writes the view into a free slot of the fixed set's
    /// image array; later calls return the same slot. The slot belongs to the
    /// view: destroying the view, or its texture, lets it go, and it is reused
    /// only once every submission made before that destroy has completed. A
    /// full array collects completed retirements before it answers
    /// `Unsupported("image slots exhausted")`. Slot 0, the null sentinel, is
    /// never returned.
    ///
    /// A shader reads the view in the layout of the `ShaderResource` state,
    /// so the caller moves the texture there before the submission that reads
    /// it, as on D3D12. Refused: `Unsupported("texture binding features")` on
    /// a device without RFC 0005's set, `InvalidHandle` for a dead view,
    /// `InvalidArgument("texture slot needs a sampled view")`,
    /// `Unsupported("texture slot view")` for anything but a single-sampled
    /// view whose shape/layer invariants fail, `Unsupported("texture slot format")`
    /// for an integer or depth/stencil format, and
    /// `Unsupported("image slots exhausted")`.
    ///
    /// (RFC 0011 section 6.4) A shader picks its sampler at run time, so any
    /// S# may filter a slot's view: a view whose format lacks
    /// `SAMPLED_IMAGE_FILTER_LINEAR` is `Unsupported("texture slot filter")`.
    pub fn image_slot(&self, view: TextureViewId) -> GpuResult<u32> {
        let set = self.texture_set()?;
        if let Some(slot) = self.textures_read().view(view)?.1.slot {
            return Ok(slot);
        }
        let completed = self.poll_timeline_completed();
        let mut textures = self.textures_write();
        let (desc, payload) = textures.view(view)?;
        if let Some(slot) = payload.slot {
            return Ok(slot);
        }
        let sampled = payload.usage.contains(vk::ImageUsageFlags::SAMPLED);
        let texture = textures.desc(desc.texture)?;
        let filterable = self.linear_filterable(&texture, desc.format);
        check_image_slot(&desc, &texture, sampled, filterable)?;
        // The texture lock is held, so the view is still live below.
        let layout = if payload
            .usage
            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            if self.context.features.separate_depth_stencil_layouts {
                match desc.aspect {
                    gantry_host_api::resource::TextureAspect::Depth => {
                        vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
                    }
                    gantry_host_api::resource::TextureAspect::Stencil => {
                        vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL
                    }
                    _ => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                }
            } else {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            }
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let image_view = self.slot_image_view(&mut textures, view)?;
        let slot =
            write_set(set).write_image(&self.context.device, image_view, layout, completed)?;
        textures.view_payload_mut(view)?.slot = Some(slot);
        Ok(slot)
    }

    /// (#210) The RFC 0005 storage-image slot (binding 2) that holds `view`,
    /// for word 0 of a UAV T#. The first call writes the view into a free
    /// slot of binding 2 in `VK_IMAGE_LAYOUT_GENERAL`; later calls return the
    /// same slot. Tracked independently of [`image_slot`](Self::image_slot),
    /// so a `SAMPLED | STORAGE` view may hold both. Slot 0 is never returned.
    pub fn storage_image_slot(&self, view: TextureViewId) -> GpuResult<u32> {
        let set = self.texture_set()?;
        if let Some(slot) = self.textures_read().view(view)?.1.storage_slot {
            return Ok(slot);
        }
        let completed = self.poll_timeline_completed();
        let mut textures = self.textures_write();
        let (desc, payload) = textures.view(view)?;
        if let Some(slot) = payload.storage_slot {
            return Ok(slot);
        }
        let storage = payload.usage.contains(vk::ImageUsageFlags::STORAGE);
        let texture = textures.desc(desc.texture)?;
        let write_without_format = self.storage_write_without_format(&texture, desc.format);
        check_storage_image_slot(&desc, &texture, storage, write_without_format)?;
        // Storage slots always use the identity view (`A8Unorm` fallback does
        // not support `unordered_access`).
        let image_view = payload.view;
        let slot =
            write_set(set).write_storage_image(&self.context.device, image_view, completed)?;
        textures.view_payload_mut(view)?.storage_slot = Some(slot);
        Ok(slot)
    }

    /// A hold on the RFC 0005 sampler slot of a sampler for `desc`, for word
    /// 0 of a translated S#. Equal descriptions share one slot and one
    /// `VkSampler`, a signature's static samplers included (RFC 0005 section
    /// 4.6); each call takes one more hold, which
    /// [`release_sampler_slot`](Self::release_sampler_slot) gives back. A
    /// description is checked by a static sampler's rows:
    /// `Unsupported("sampler anisotropy")`, `"sampler mirror once"` (only
    /// when `Features::sampler_mirror_once` is false), `"sampler lod bias"` and `"sampler lod range"`;
    /// `Unsupported("texture binding features")` on a device without RFC 0005's
    /// set and `Unsupported("sampler slots exhausted")` when the array is full
    /// after completed retirements are collected.
    pub fn acquire_sampler_slot(&self, desc: &SamplerDesc) -> GpuResult<u32> {
        self.acquire_sampler_slot_ex(&SamplerDescEx::from_legacy(desc))
    }

    /// [`acquire_sampler_slot`](Self::acquire_sampler_slot) for an extended
    /// description (RFC 0012): separate min/mag/mip filters. Equal
    /// descriptions share one slot and one `VkSampler` whichever form named
    /// them, so `acquire_sampler_slot(&d)` and
    /// `acquire_sampler_slot_ex(&SamplerDescEx::from_legacy(&d))` return one
    /// slot, and so do two colours equal by value. Beyond the legacy rows, the
    /// shared `SamplerDescEx::check` rows (P1, P2) are `InvalidArgument`; a
    /// `Min`/`Max` reduction is `Unsupported("sampler reduction")` (P3) when
    /// `Features::sampler_reduction` is false, a custom border colour that is
    /// not a built-in one is `Unsupported("sampler custom border colour")`
    /// (P4) when `Features::sampler_custom_border_colors` is false, and a new
    /// custom-colour sampler past `Features::max_custom_border_colors` live
    /// ones (retired but not yet destroyed included, after completed
    /// retirements are collected) is `Unsupported("custom border colour
    /// samplers exhausted")` (P5, section 14.2).
    pub fn acquire_sampler_slot_ex(&self, desc: &SamplerDescEx) -> GpuResult<u32> {
        let set = self.texture_set()?;
        check_sampler_for_device(
            desc,
            self.max_lod_bias,
            self.max_sampler_anisotropy,
            self.features.sampler_mirror_once,
            self.features.sampler_reduction,
            self.features.sampler_custom_border_colors,
            self.context
                .features
                .portability_subset
                .allows_mutable_comparison_samplers(),
        )?;
        let completed = self.poll_timeline_completed();
        write_set(set).hold_sampler(&self.context.device, desc, completed)
    }

    /// (RFC 0012 section 14.2) How many samplers with a custom border colour
    /// this host has created and not yet destroyed: the number the device's
    /// `maxCustomBorderColorSamplers` limits. A slot let go keeps its sampler,
    /// and its count, until the submissions that could read it complete. A
    /// colour equal to a built-in one is the built-in sampler and is not
    /// counted. `Unsupported("texture binding features")` on a device without
    /// RFC 0005's set.
    pub fn custom_border_samplers(&self) -> GpuResult<usize> {
        Ok(write_set(self.texture_set()?).custom_border_samplers())
    }

    /// (RFC 0013 VH2, section 8.3; RFC 0023) How many slots each array of
    /// RFC 0005's set holds on this device: what
    /// [`texture::SlotCounts::BINDLESS`] asked for, lowered on the
    /// descriptor-buffer backend by the device's per-stage limits,
    /// `maxSamplerAllocationCount` and its descriptor-buffer ranges, and on
    /// the legacy backend by the update-after-bind per-stage/per-set limits,
    /// `maxSamplerAllocationCount`, `maxPerStageUpdateAfterBindResources` and
    /// `maxUpdateAfterBindDescriptorsInAllPools`. Slot 0 of each array is the
    /// null sentinel, so one less is usable. `Unsupported("texture binding
    /// features")` on a device without RFC 0005's set.
    pub fn texture_slot_counts(&self) -> GpuResult<texture::SlotCounts> {
        Ok(write_set(self.texture_set()?).counts())
    }

    /// (RFC 0023) The selected backend: `DescriptorBuffer` when
    /// `VK_EXT_descriptor_buffer` is enabled, otherwise the legacy
    /// update-after-bind descriptor set when its features and limits fit.
    pub fn texture_binding_path(&self) -> Option<texture::TextureBindingPath> {
        self.texture_set.as_ref().map(|set| write_set(set).path())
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

    /// Give back one hold [`acquire_sampler_slot`](Self::acquire_sampler_slot)
    /// took on `slot`. The slot keeps its sampler until every submission made
    /// before this call has completed; then, if that was its last user, the
    /// sampler is destroyed and the slot is free for another description. A
    /// slot the caller holds no hold on is ignored, so a stray release never
    /// takes a static sampler's slot away.
    pub fn release_sampler_slot(&self, slot: u32) {
        self.retire_slots([SetSlot::Sampler(slot)]);
    }

    /// RFC 0005's set, or the refusal on a device without its features.
    fn texture_set(&self) -> GpuResult<&Mutex<TextureSet>> {
        self.texture_set
            .as_ref()
            .ok_or(GpuError::Unsupported("texture binding features"))
    }

    /// Retire `slots` against the last submission made so far, then release
    /// whatever is due. Takes the submission lock, then the set's, and only
    /// when there is a slot; the caller holds neither.
    fn retire_slots(&self, slots: impl IntoIterator<Item = SetSlot>) {
        let slots: Vec<SetSlot> = slots.into_iter().collect();
        let Some(set) = self.texture_set.as_ref().filter(|_| !slots.is_empty()) else {
            return;
        };
        let submission = self.submission();
        let (value, completed) = (submission.timeline.value(), self.completed(&submission));
        drop(submission);
        write_set(set).retire(&self.context.device, slots, value, completed);
    }

    /// The lock-free binder and bound pipeline layout when a checked draw or
    /// dispatch reads RFC 0005's set, resolved before anything is recorded.
    fn set_binding(
        &self,
        reads: bool,
        roots: &Roots<SignaturePayload, VkPipeline>,
        bound: Option<&roots::Bound>,
    ) -> GpuResult<Option<(&TextureSetBinder, vk::PipelineLayout)>> {
        if !reads {
            return Ok(None);
        }
        // A pipeline that declares the set exists only where the set does,
        // and the check that returned `reads` resolved the bound pipeline.
        let binder = self
            .texture_binder
            .as_ref()
            .ok_or(GpuError::Unsupported("texture binding features"))?;
        let bound = bound.ok_or(GpuError::InvalidHandle)?;
        Ok(Some((
            binder,
            roots.pipeline(bound.pipeline)?.payload.layout,
        )))
    }

    fn submission(&self) -> MutexGuard<'_, Submission> {
        self.submission
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn fences_read(&self) -> RwLockReadGuard<'_, Fences<vk::Semaphore>> {
        self.fences
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn fences_write(&self) -> RwLockWriteGuard<'_, Fences<vk::Semaphore>> {
        self.fences
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn swapchains_read(&self) -> RwLockReadGuard<'_, Swapchains<VkSwapchain, vk::Semaphore>> {
        self.swapchains
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn swapchains_write(&self) -> RwLockWriteGuard<'_, Swapchains<VkSwapchain, vk::Semaphore>> {
        self.swapchains
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// `vkQueueSubmit2` on the host's queue, which is externally
    /// synchronised by `queue_lock`. The caller holds `submission` when the
    /// submit carries a host-timeline value, so those reach the queue in order.
    fn queue_submit(&self, info: vk::SubmitInfo2<'_>) -> Result<(), vk::Result> {
        let _queue = self
            .queue_lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        unsafe {
            self.context
                .device
                .queue_submit2(self.context.queue, &[info], vk::Fence::null())
        }
    }

    /// `vkDeviceWaitIdle`, which needs every queue externally synchronised,
    /// under `queue_lock`.
    fn device_idle(&self) -> Result<(), vk::Result> {
        let _queue = self
            .queue_lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        unsafe { self.context.device.device_wait_idle() }
    }

    fn lists_read(&self) -> RwLockReadGuard<'_, Registry<CommandListTag, Arc<Mutex<VkListEntry>>>> {
        self.lists
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn lists_write(
        &self,
    ) -> RwLockWriteGuard<'_, Registry<CommandListTag, Arc<Mutex<VkListEntry>>>> {
        self.lists
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn list_entry(&self, list: CommandListId) -> GpuResult<Arc<Mutex<VkListEntry>>> {
        self.lists_read().get(list).cloned()
    }

    fn roots_read(&self) -> RwLockReadGuard<'_, Roots<SignaturePayload, VkPipeline>> {
        self.roots
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn roots_write(&self) -> RwLockWriteGuard<'_, Roots<SignaturePayload, VkPipeline>> {
        self.roots
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn heaps_read(&self) -> RwLockReadGuard<'_, Heaps<Buffer>> {
        self.heaps
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn heaps_write(&self) -> RwLockWriteGuard<'_, Heaps<Buffer>> {
        self.heaps
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn queries_read(&self) -> RwLockReadGuard<'_, Queries<vk::QueryPool>> {
        self.queries
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn queries_write(&self) -> RwLockWriteGuard<'_, Queries<vk::QueryPool>> {
        self.queries
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn buffers_read(&self) -> RwLockReadGuard<'_, BufferTable<VkBuffer>> {
        self.buffers
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn buffers_write(&self) -> RwLockWriteGuard<'_, BufferTable<VkBuffer>> {
        self.buffers
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn textures_read(&self) -> RwLockReadGuard<'_, TextureTable<VkTexture, VkView>> {
        self.textures
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn textures_write(&self) -> RwLockWriteGuard<'_, TextureTable<VkTexture, VkView>> {
        self.textures
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Bump `destroy_epoch` by 2 (always odd, never 0) while holding the write
    /// lock that removed the object so any subsequent `read_tables()` observes it.
    pub(super) fn bump_destroy_epoch(&self) {
        self.destroy_epoch
            .fetch_add(2, std::sync::atomic::Ordering::Release);
    }

    /// Bump `buf_destroy_epoch` by 2 (always odd, never 0) while holding
    /// `buffers.write()` when a buffer is destroyed.
    pub(super) fn bump_buf_destroy_epoch(&self) {
        self.buf_destroy_epoch
            .fetch_add(2, std::sync::atomic::Ordering::Release);
    }

    /// Bump `range_epoch` by 2 (always odd, never 0) while holding `heaps.write()`
    /// when `copy_descriptors` mutates descriptor slots.
    pub(super) fn bump_range_epoch(&self) {
        self.range_epoch
            .fetch_add(2, std::sync::atomic::Ordering::Release);
    }

    /// Verify `list` is recording and live. Fast path takes ZERO table locks
    /// when no relevant epoch changed since last check; if only `buf_destroy_epoch`
    /// moved, takes only `buffers_read()` and verifies only `Used::Buffer` entries.
    #[inline]
    fn recording_live(&self, list: &List<VkList>) -> GpuResult<VkList> {
        let epochs = (
            self.destroy_epoch
                .load(std::sync::atomic::Ordering::Acquire),
            self.buf_destroy_epoch
                .load(std::sync::atomic::Ordering::Acquire),
            self.range_epoch.load(std::sync::atomic::Ordering::Acquire),
        );
        if let Some(vk_list) = list.is_recording_fast(epochs) {
            return Ok(vk_list);
        }
        {
            let buffers = self.buffers_read();
            let buf_epochs = (
                self.destroy_epoch
                    .load(std::sync::atomic::Ordering::Acquire),
                self.buf_destroy_epoch
                    .load(std::sync::atomic::Ordering::Acquire),
                self.range_epoch.load(std::sync::atomic::Ordering::Acquire),
            );
            if let Some(res) =
                list.verify_buffers_only(buf_epochs, |buffer| buffers.desc(buffer).is_ok())
            {
                return res;
            }
        }
        self.read_tables().recording(list)
    }

    /// Acquire shared read locks on all resource registries in strict ascending
    /// order (Levels 4 -> 5 -> 6 -> 7 -> 8) and capture the invalidation epochs.
    /// Zero contention between concurrent recording workers on distinct lists.
    fn read_tables(&self) -> RecordTables<'_> {
        let roots = self.roots_read();
        let heaps = self.heaps_read();
        let queries = self.queries_read();
        let buffers = self.buffers_read();
        let textures = self.textures_read();
        let epochs = (
            self.destroy_epoch
                .load(std::sync::atomic::Ordering::Acquire),
            self.buf_destroy_epoch
                .load(std::sync::atomic::Ordering::Acquire),
            self.range_epoch.load(std::sync::atomic::Ordering::Acquire),
        );
        RecordTables {
            roots,
            heaps,
            queries,
            buffers,
            textures,
            epochs,
        }
    }

    /// Lock-free query of the host-timeline value the GPU has finished.
    /// Per Vulkan spec, `vkGetSemaphoreCounterValue` needs no external
    /// synchronization on the semaphore.
    fn poll_timeline_completed(&self) -> u64 {
        let observed = unsafe {
            self.context
                .device
                .get_semaphore_counter_value(self.timeline_semaphore)
        }
        .unwrap_or(0);
        let prev = self.last_completed.fetch_max(observed, Ordering::AcqRel);
        prev.max(observed)
    }

    /// The host-timeline value the GPU has finished, or 0 when the device
    /// cannot say; a 0 only keeps a retired object waiting longer.
    fn completed(&self, submission: &Submission) -> u64 {
        let observed = submission
            .timeline
            .completed(&self.context.device)
            .unwrap_or(0);
        let prev = self.last_completed.fetch_max(observed, Ordering::AcqRel);
        prev.max(observed)
    }

    /// A command pool on the queue's family and one primary buffer from it.
    fn create_vk_list(&self) -> GpuResult<VkList> {
        let device = &self.context.device;
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(self.context.family);
        let pool = unsafe { device.create_command_pool(&info, None) }.map_err(vk_error)?;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        match unsafe { device.allocate_command_buffers(&info) } {
            Ok(buffers) => Ok(VkList {
                pool,
                cmd: buffers[0],
            }),
            Err(result) => {
                unsafe { device.destroy_command_pool(pool, None) };
                Err(vk_error(result))
            }
        }
    }

    fn release(&self, item: Retired<VkList, vk::Semaphore>) {
        let device = &self.context.device;
        match item {
            // Destroying the pool frees its command buffer.
            Retired::List(list) => unsafe { device.destroy_command_pool(list.pool, None) },
            Retired::Fence(semaphore) => unsafe { device.destroy_semaphore(semaphore, None) },
        }
    }

    fn prepare_image_spec(
        &self,
        desc: &TextureDesc,
        extra_flags: vk::ImageCreateFlags,
    ) -> GpuResult<ImageSpec> {
        let format = check_texture_desc_with_portability(
            desc,
            &self.features,
            &self.context.features.portability_subset,
        )?;
        let (instance, pd) = (&self.context.instance, self.context.pd);
        // RFC 0011 section 6.3: the format's own features answer for each
        // requested usage first, so a refusal names the format and the usage.
        // An sRGB/linear pair also lets the partner carry a usage a view
        // exercises (storage, typically, is linear only): the image is then
        // created extended-usage, with both formats listed.
        let offered = self.format_features(format);
        let reinterpret = self
            .context
            .features
            .portability_subset
            .allows_image_view_format_reinterpretation();
        let partner = if reinterpret && desc.sample_count == 1 {
            srgb_partner(desc.format)
                .and_then(vk_format)
                .map(|partner| self.format_features(partner))
        } else {
            None
        };
        let srgb_extended =
            check_format_usage_via_partner(desc.format, desc.usage, offered, partner)?;
        let r64_atomic = desc.format == Format::R32G32Uint
            && desc.usage.unordered_access
            && self.r64_storage_atomic_supported()
            && reinterpret;
        let rgb9e5_features =
            if reinterpret && desc.sample_count == 1 && desc.format == Format::R32Uint {
                self.format_features(vk::Format::E5B9G9R9_UFLOAT_PACK32)
            } else {
                vk::FormatFeatureFlags::empty()
            };
        let (allow_partner, rgb9e5_extended) =
            rgb9e5_partner_plan(desc, reinterpret, rgb9e5_features);
        let extended = srgb_extended || rgb9e5_extended;
        let (usage, mut flags) = (
            image_usage(desc.usage),
            image_flags(desc, extended) | extra_flags,
        );
        if !reinterpret || !allow_partner {
            flags &= !(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE);
        }
        if r64_atomic {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        let ty = match desc.dimension {
            TextureDimension::D1 => vk::ImageType::TYPE_1D,
            TextureDimension::D2 => vk::ImageType::TYPE_2D,
            TextureDimension::D3 => vk::ImageType::TYPE_3D,
        };
        let tiling = vk::ImageTiling::OPTIMAL;
        let view_formats = if r64_atomic {
            Some([vk::Format::R32G32_UINT, vk::Format::R64_UINT])
        } else if reinterpret && allow_partner {
            image_view_formats(desc)
        } else {
            None
        };
        // The query carries the creation's flags and format list, so the
        // limits are those of the image about to be made.
        let mut query_list = image_format_list(view_formats.as_ref());
        let mut query = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(ty)
            .tiling(tiling)
            .usage(usage)
            .flags(flags);
        if view_formats.is_some() {
            query = query.push_next(&mut query_list);
        }
        let mut properties = vk::ImageFormatProperties2::default();
        unsafe {
            instance.get_physical_device_image_format_properties2(pd, &query, &mut properties)
        }
        .map_err(|result| image_query_error(result, srgb_extended, desc, offered))?;
        let limits = properties.image_format_properties;
        check_image_limits(desc, &limits)?;
        Ok(ImageSpec {
            format,
            ty,
            usage,
            flags,
            view_formats,
        })
    }

    fn release_buffer(&self, buffer: VkBuffer) {
        if buffer.placed_heap.is_some() {
            unsafe {
                self.context
                    .device
                    .destroy_buffer(buffer.inner.buffer, None)
            };
            // `buffer.placed_heap` drops here, freeing the heap memory once
            // every bound resource and the HeapId itself are gone.
        } else {
            self.allocator.destroy_buffer(buffer.inner);
        }
    }

    fn release_texture(&self, texture: VkTexture) {
        // A swapchain image is its swapchain's to destroy.
        if let Some(allocation) = texture.allocation {
            unsafe { self.context.device.destroy_image(texture.image, None) };
            self.allocator.free(allocation);
        } else if texture.placed_heap.is_some() {
            unsafe { self.context.device.destroy_image(texture.image, None) };
        }
    }

    /// Release every retired list, fence and texture whose submission is at
    /// or below `completed`. Both queues are collected before the submission
    /// lock is dropped: every submission and every retirement takes it, so
    /// nothing submitted after the caller observed `completed` joins a queue
    /// in between. The objects are released outside the locks.
    fn release_due(&self, mut submission: MutexGuard<'_, Submission>, completed: u64) {
        // Check under shared read locks first so common submits with empty retired
        // queues never take exclusive write locks on `roots`/`heaps`/`queries`/`textures`.
        let roots = if self.roots_read().has_retired() {
            self.roots_write().due(completed)
        } else {
            Vec::new()
        };
        let heaps = if self.heaps_read().has_retired() {
            self.heaps_write().due(completed)
        } else {
            Vec::new()
        };
        let query_pools = if self.queries_read().has_retired() {
            self.queries_write().due(completed)
        } else {
            Vec::new()
        };
        let due = submission.commands.due(completed);
        let textures = if self.textures_read().has_retired() {
            self.textures_write().due(completed)
        } else {
            Vec::new()
        };
        // (RFC 0011 section 6.7) Cross-path copy staging whose submission
        // has completed.
        let (staging, keep) = std::mem::take(&mut submission.staging_retired)
            .into_iter()
            .partition(|(value, _)| *value <= completed);
        submission.staging_retired = keep;
        drop(submission);
        for (_, buffer) in staging {
            self.allocator.destroy_buffer(buffer);
        }
        for item in due {
            self.release(item);
        }
        for texture in textures {
            self.release_texture(texture);
        }
        for item in roots {
            self.release_root(item);
        }
        // (#177) The memory of heaps destroyed while a submission could read
        // them.
        for buffer in heaps {
            self.allocator.destroy_buffer(buffer);
        }
        for pool in query_pools {
            unsafe { self.context.device.destroy_query_pool(pool, None) };
        }
        // (#168) The set's slots retired at or below `completed`, after the
        // signatures above gave their static samplers back.
        if let Some(set) = &self.texture_set {
            write_set(set).due(&self.context.device, completed);
        }
    }

    fn release_root(&self, item: RetiredRoot<SignaturePayload, VkPipeline>) {
        let device = &self.context.device;
        match item {
            RetiredRoot::Pipeline(pipeline) => unsafe {
                // Every variant of a graphics pipeline (RFC 0011 section 6.5).
                // Its layout is shared through `pipeline_layouts` and
                // destroyed with the host.
                for variant in pipeline.pipelines() {
                    device.destroy_pipeline(variant, None);
                }
            },
            RetiredRoot::Signature(Some(samplers)) => self.release_samplers(samplers),
            RetiredRoot::Signature(None) => {}
        }
    }

    /// Let a signature's sampler slots go and destroy its S# table.
    fn release_samplers(&self, samplers: StaticSamplers) {
        if let Some(set) = &self.texture_set {
            let mut set = write_set(set);
            for slot in samplers.slots {
                set.release_sampler(&self.context.device, slot);
            }
        }
        self.allocator.destroy_buffer(samplers.table);
    }

    /// A signature of `layout` whose static samplers are `descs`, in order:
    /// the sampler slots and the S# table exist only once every row of the
    /// layout has passed (RFC 0008 section 7.3).
    fn insert_signature(
        &self,
        layout: RootLayout,
        descs: &[SamplerDescEx],
    ) -> GpuResult<RootSignatureId> {
        let samplers = match descs {
            [] => None,
            descs => Some(self.create_static_samplers(descs)?),
        };
        let sampler_table = samplers
            .as_ref()
            .map_or(0, |samplers| samplers.table.address);
        Ok(self.roots_write().signatures.insert(Signature {
            layout: Arc::new(layout),
            payload: samplers,
            sampler_table,
        }))
    }

    /// RFC 0008 section 5: a sampler slot per static sampler, shared with
    /// every equal description, and the S# table whose entry `i` is
    /// `static_samplers[i]`'s translated S#: word 0 the slot, words 1-3 zero.
    fn create_static_samplers(&self, samplers: &[SamplerDescEx]) -> GpuResult<StaticSamplers> {
        let set = self
            .texture_set
            .as_ref()
            .ok_or(GpuError::Unsupported("texture binding features"))?;
        for sampler in samplers {
            check_sampler_for_device(
                sampler,
                self.max_lod_bias,
                self.max_sampler_anisotropy,
                self.features.sampler_mirror_once,
                self.features.sampler_reduction,
                self.features.sampler_custom_border_colors,
                self.context
                    .features
                    .portability_subset
                    .allows_mutable_comparison_samplers(),
            )?;
        }
        let device = &self.context.device;
        let completed = {
            let submission = self.submission();
            self.completed(&submission)
        };
        let mut set = write_set(set);
        let mut slots = Vec::with_capacity(samplers.len());
        for sampler in samplers {
            match set.acquire_sampler(device, sampler, completed) {
                Ok(slot) => slots.push(slot),
                Err(error) => {
                    for slot in slots {
                        set.release_sampler(device, slot);
                    }
                    return Err(error);
                }
            }
        }
        let words: Vec<u8> = slots
            .iter()
            .zip(samplers)
            .flat_map(|(&slot, desc)| {
                let words = sampler_record_for(slot, desc).words;
                [words[0], words[1], words[2], words[3]]
            })
            .flat_map(u32::to_le_bytes)
            .collect();
        let table = self
            .allocator
            .create_buffer(
                words.len() as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryKind::Upload,
            )
            .map_err(|error| allocation_error(&error));
        // SAFETY: an upload buffer is persistently mapped and at least
        // `words.len()` bytes long; nothing else holds it yet.
        let written = table.and_then(|table| match unsafe { table.allocation.write(&words) } {
            Some(()) => Ok(table),
            None => {
                self.allocator.destroy_buffer(table);
                Err(GpuError::Unsupported("host-visible memory"))
            }
        });
        match written {
            Ok(table) => Ok(StaticSamplers { table, slots }),
            Err(error) => {
                for slot in slots {
                    set.release_sampler(device, slot);
                }
                Err(error)
            }
        }
    }

    /// The pipeline layout of the texture set when a module declares it, or
    /// the refusal on a device without RFC 0005's features.
    fn set_layout(&self, declared: bool) -> GpuResult<Option<vk::DescriptorSetLayout>> {
        match (declared, self.texture_layout) {
            (false, _) => Ok(None),
            (true, Some(layout)) => Ok(Some(layout)),
            (true, None) => Err(GpuError::Unsupported("texture binding features")),
        }
    }

    /// The block of a live signature, for a pipeline created on it.
    fn signature_layout(&self, signature: RootSignatureId) -> GpuResult<Arc<roots::RootLayout>> {
        Ok(self.roots_read().signatures.get(signature)?.layout.clone())
    }

    /// Bind `pipeline` on a list of its kind: the list checks, then the
    /// pipeline and its signature, then the bind and one push of the whole
    /// shadow (RFC 0008 section 7.2).
    fn bind_pipeline(&self, list: CommandListId, pipeline: BoundPipeline) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        let roots = self.roots_read();
        let (wanted, bind_point) = match pipeline {
            BoundPipeline::Graphics(_) => {
                (CommandListKind::Graphics, vk::PipelineBindPoint::GRAPHICS)
            }
            BoundPipeline::Compute(_) => (CommandListKind::Compute, vk::PipelineBindPoint::COMPUTE),
        };
        if entry.list.kind != wanted {
            return Err(WRONG_KIND);
        }
        let pipe_entry = roots.pipeline(pipeline)?;
        let (vk_pipeline, vk_layout) = (pipe_entry.payload.pipeline, pipe_entry.payload.layout);
        let (signature, layout) = (pipe_entry.signature, pipe_entry.layout.clone());
        // A destroyed signature cannot be bound: the root bindings check
        // against it, and its S# table is gone.
        let sampler_table = roots.signatures.get(signature)?.sampler_table;
        unsafe { device.cmd_bind_pipeline(vk_list.cmd, bind_point, vk_pipeline) };
        let written = entry
            .list
            .root
            .bind(pipeline, signature, layout, sampler_table);
        push(
            device,
            vk_list.cmd,
            vk_layout,
            self.context.features.pipeline_stages(),
            0,
            &entry.list.root.shadow[written],
        );
        let used = [pipeline.into(), Used::Signature(signature)];
        entry.list.uses(&used);
        Ok(())
    }

    /// A root binding: the list checks, then `write`'s rows and its shadow
    /// write, then one push of the dwords it wrote through the bound
    /// pipeline's layout. Nothing is recorded when a check fails.
    fn root_binding(
        &self,
        list: CommandListId,
        write: impl FnOnce(&mut RootState) -> GpuResult<Range<usize>>,
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == CommandListKind::Copy {
            return Err(WRONG_KIND);
        }
        let written = write(&mut entry.list.root)?;
        // `write` succeeds only with a pipeline bound, and a bound pipeline
        // is live while the list is recording.
        let bound = entry
            .list
            .root
            .bound
            .as_ref()
            .ok_or(GpuError::InvalidArgument("root binding without a pipeline"))?;
        let roots = self.roots_read();
        let layout = roots.pipeline(bound.pipeline)?.payload.layout;
        push(
            device,
            vk_list.cmd,
            layout,
            self.context.features.pipeline_stages(),
            written.start,
            &entry.list.root.shadow[written],
        );
        Ok(())
    }

    /// Insert `texture` into the table. When it must leave `UNDEFINED` for
    /// `state` (`None`: it stays there), its barrier is queued instead of
    /// submitted: the texture carries the never-complete [`TRANSITION_PENDING`]
    /// `ready` until [`VkHost::flush_transitions`] submits every queued
    /// barrier at once, so the first barrier's `before` is true by the time
    /// any later submission runs.
    fn insert_texture(
        &self,
        desc: &TextureDesc,
        texture: VkTexture,
        state: Option<VkState>,
    ) -> TextureId {
        let Some(state) = state else {
            return self.textures_write().insert(*desc, texture, 0);
        };
        let image = texture.image;
        // The table entry and the queue entry appear together, under the lock
        // every flush and every destroy takes.
        let mut submission = self.submission();
        let id = self
            .textures_write()
            .insert(*desc, texture, TRANSITION_PENDING);
        submission.pending_transitions.push(PendingTransition {
            texture: id,
            image,
            aspect: full_aspect(desc.format),
            window: ImageWindow {
                mip_count: desc.mip_levels,
                layer_count: desc.array_layers,
                ..ImageWindow::FIRST
            },
            state,
        });
        id
    }

    /// Submit every queued initial transition as one standalone submission
    /// that signals the host timeline, without waiting. Each texture's
    /// `ready` becomes that value, and the one command list is retired
    /// against it. Nothing is queued after a failure, so a later flush
    /// retries the same transitions. A caller holding `submission` calls this
    /// before anything that makes a texture's image visible to the queue:
    /// `submit`, `wait_idle` and `destroy_texture`.
    fn flush_transitions(&self, submission: &mut Submission) -> GpuResult<()> {
        if submission.pending_transitions.is_empty() {
            return Ok(());
        }
        let device = &self.context.device;
        let list = self.create_vk_list()?;
        let mut batch = Barriers::new();
        for pending in &submission.pending_transitions {
            batch.transition_window(
                pending.image,
                pending.aspect,
                pending.window,
                None,
                pending.state,
            );
        }
        let recorded = begin_recording(device, list.cmd).and_then(|()| {
            batch.record(device, list.cmd);
            record_visible(device, list.cmd);
            unsafe { device.end_command_buffer(list.cmd) }.map_err(vk_error)
        });
        // The host timeline's value is committed only after the submit
        // succeeds; otherwise a later wait for it would never return.
        let value = submission.timeline.next();
        let submitted = recorded.and_then(|()| {
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(submission.timeline.semaphore())
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let lists = [vk::CommandBufferSubmitInfo::default().command_buffer(list.cmd)];
            let info = vk::SubmitInfo2::default()
                .command_buffer_infos(&lists)
                .signal_semaphore_infos(&signals);
            self.queue_submit(info)
                .map_err(|error| self.map_vk_error("initial_transition", error))
        });
        if let Err(error) = submitted {
            // Never submitted, so it can go at once.
            self.release(Retired::List(list));
            return Err(error);
        }
        submission.timeline.commit(value);
        submission.commands.retire(value, Retired::List(list));
        let pending = std::mem::take(&mut submission.pending_transitions);
        let mut textures = self.textures_write();
        for pending in pending {
            textures.set_ready(pending.texture, value);
        }
        Ok(())
    }
    /// The shared half of the two buffer/texture copies.
    fn copy_buffer_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
        to_texture: bool,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let buffers = self.buffers_read();
        let textures = self.textures_read();
        let region = check_buffer_texture_copy(
            copy,
            to_texture,
            |texture| textures.desc(texture),
            |buffer| buffers.desc(buffer),
        )?;
        let buffer = buffers.payload(copy.buffer)?.buffer;
        let image = textures.get(copy.texture.texture)?.payload.image;
        let device = &self.context.device;
        unsafe {
            if to_texture {
                let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                device.cmd_copy_buffer_to_image(vk_list.cmd, buffer, image, layout, &[region]);
            } else {
                let layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                device.cmd_copy_image_to_buffer(vk_list.cmd, image, layout, buffer, &[region]);
            }
        }
        let used = [copy.buffer.into(), copy.texture.texture.into()];
        entry.list.uses(&used);
        Ok(())
    }

    /// The Vulkan clear value for `color` in a view of `texture` as `format`:
    /// the integer conversion for an integer target, and for a fallback
    /// `A8Unorm` texture (RFC 0011 section 7.2) the alpha in red,
    /// `(c[3], 0, 0, 0)`, because the image is `R8_UNORM`. A native texture
    /// takes the colour as given: Vulkan's clear stores element 3.
    fn color_clear(
        &self,
        texture: &TextureDesc,
        format: Format,
        color: [f32; 4],
    ) -> vk::ClearColorValue {
        let color = a8::fallback_clear(a8_path(texture, &self.features.a8), color);
        clear_color(format, color)
    }

    /// The two clears: the list rows, then [`check_clear`], then one
    /// rendering instance with a clear load over the view's whole mip and
    /// layers, in the attachment layout. `vkCmdClearColorImage` would need a
    /// transfer layout, while D3D12 clears a target in its attachment state.
    /// (#184) Inside an open pass the clear is `vkCmdClearAttachments` on
    /// the pass's own instance instead, so it keeps the pass's attachment
    /// order, layouts and operations and records no barrier.
    fn clear(&self, list: CommandListId, view: TextureViewId, clear: Clear) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == CommandListKind::Copy {
            return Err(WRONG_KIND);
        }
        let pass = entry.list.draw.pass.clone();
        let textures = self.textures_read();
        let found = attached(&textures, view)?;
        let plan = check_clear(&found, clear, pass.as_ref(), &self.draw_caps)?;
        if plan.within != Within::Instance {
            let used = [Used::View(view), Used::Texture(found.view.texture)];
            let attachment = match (plan.within, clear) {
                (Within::Color(index), Clear::Color(color)) => vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    color_attachment: index,
                    clear_value: vk::ClearValue {
                        color: self.color_clear(&found.desc, found.view.format, color),
                    },
                },
                (_, Clear::Depth(depth, stencil)) => vk::ClearAttachment {
                    aspect_mask: if plan.stencil {
                        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
                    } else {
                        vk::ImageAspectFlags::DEPTH
                    },
                    color_attachment: 0,
                    clear_value: depth_clear(depth, stencil),
                },
                // `check_clear` plans a colour index for a colour clear only.
                (_, Clear::Color(_)) => return Err(GpuError::InvalidArgument("clear")),
            };
            // The plan holds only when the render area is the view's whole
            // mip over the pass's layers, so this rectangle is the view.
            let rect = vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: plan.width,
                        height: plan.height,
                    },
                },
                base_array_layer: 0,
                layer_count: plan.layers,
            };
            unsafe { device.cmd_clear_attachments(vk_list.cmd, &[attachment], &[rect]) };
            entry.list.uses(&used);
            return Ok(());
        }
        let image_view = textures.view(view)?.1.view;
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: plan.width,
                height: plan.height,
            },
        };
        let info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(plan.layers);
        let ops = Ops {
            load: vk::AttachmentLoadOp::CLEAR,
            store: vk::AttachmentStoreOp::STORE,
        };
        match clear {
            Clear::Color(color) => {
                let value = vk::ClearValue {
                    color: self.color_clear(&found.desc, found.view.format, color),
                };
                let layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                let colors = [attachment(image_view, layout, ops, value)];
                begin_rendering(device, vk_list.cmd, &info.color_attachments(&colors));
            }
            Clear::Depth(depth, stencil) => {
                let value = depth_clear(depth, stencil);
                let (depth_layout, stencil_layout) =
                    if self.context.features.separate_depth_stencil_layouts {
                        (
                            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL,
                        )
                    } else {
                        (
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        )
                    };
                let depth = attachment(image_view, depth_layout, ops, value);
                let stencil = attachment(image_view, stencil_layout, ops, value);
                let mut info = info.depth_attachment(&depth);
                if plan.stencil {
                    info = info.stencil_attachment(&stencil);
                }
                begin_rendering(device, vk_list.cmd, &info);
            }
        }
        unsafe { device.cmd_end_rendering(vk_list.cmd) };
        let used = [Used::View(view), Used::Texture(found.view.texture)];
        entry.list.uses(&used);
        Ok(())
    }

    /// The Vulkan pipelines of a graphics or mesh pipeline whose first stage
    /// (`first`, with `first_texture_set` whether its module declares RFC
    /// 0005's set) and fragment stage have passed their own checks: the
    /// fixed-function state of each A8 path combination (RFC 0011 section
    /// 6.5), the fragment outputs against the targets, the wrapped fragment
    /// modules of the fallback variants and the pipelines themselves. `desc`
    /// is the pipeline in graphics terms; a mesh pipeline's is
    /// [`mesh::as_graphics`].
    #[allow(clippy::too_many_arguments)]
    fn graphics_payload(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
        layout: &RootLayout,
        first: FirstStage<'_>,
        first_texture_set: bool,
        fragment_module: &Module,
        fragment: &[u32],
        fragment_subgroup_size: Option<u32>,
    ) -> GpuResult<VkPipeline> {
        let base = &desc.base;
        fragment_module.check(
            FRAGMENT_MODEL,
            base.fragment.entry_point,
            layout,
            &self.subgroup_caps,
        )?;
        fragment_module.check_image_caps(
            self.cube_arrays,
            self.gather_extended,
            self.min_lod,
            self.context.features.shader_image_int64_atomics,
            self.context
                .features
                .shader_storage_image_read_without_format,
        )?;
        fragment_module.check_position_output_caps(
            FRAGMENT_MODEL,
            base.fragment.entry_point,
            &self.graphics_caps,
        )?;
        fragment_module.check_fragment_barycentric(base.topology, &self.graphics_caps)?;
        let fragment_plan = match fragment_subgroup_size {
            Some(width) => Some(check_graphics_subgroup_size(
                vk::ShaderStageFlags::FRAGMENT,
                width,
                fragment_module.subgroup_size_ops(),
                &self.subgroup_caps,
            )?),
            None => None,
        };
        let slots = effective_render_targets(base.render_targets, desc.render_target_slots);
        let combinations = a8::bounded_variants_slots(
            &slots,
            &self.features.a8,
            self.graphics_caps.max_color_attachments,
        )?;
        self.metrics
            .record_render_targets(&slots, combinations.len());
        let states = combinations
            .iter()
            .map(|paths| {
                graphics_state_with_ex(
                    desc,
                    &self.graphics_caps,
                    |format| self.format_features(format),
                    Some(paths),
                )
            })
            .collect::<GpuResult<Vec<_>>>()?;
        fragment_module.check_outputs_slots(base.fragment.entry_point, &slots)?;
        let entry = base.fragment.entry_point;
        let wrapped = a8::fragment_modules_with_metrics(
            fragment,
            entry,
            &combinations,
            Some(&self.metrics),
            |module| {
                module.check(FRAGMENT_MODEL, entry, layout, &self.subgroup_caps)?;
                module.check_outputs_slots(entry, &slots)
            },
        )?;
        let set = self.set_layout(first_texture_set || fragment_module.texture_set)?;
        let specs: Vec<VariantSpec<'_>> = combinations
            .into_iter()
            .zip(states)
            .zip(&wrapped)
            .map(|((paths, state), words)| VariantSpec {
                paths,
                state,
                fragment: words.as_deref().unwrap_or(fragment),
                wrapped: words.is_some(),
            })
            .collect();
        create_graphics(
            &self.context.device,
            self.pipeline_cache,
            &self.pipeline_layouts,
            self.context.features.pipeline_stages(),
            &specs,
            first,
            base.fragment.entry_point,
            fragment_plan,
            4 * layout.push_dwords(),
            set,
            self.context.features.descriptor_buffer,
            Outputs::of_ex(desc),
            slots
                .iter()
                .map(|slot| slot.is_some_and(|target| target.blend.enabled))
                .collect(),
            Some(&self.metrics),
            Some(&self.shader_module_cache),
        )
    }

    /// A draw on a graphics list: [`check_draw`], Vulkan's whole-buffer index
    /// rule as [`crate::command::CommandList::draw_indexed`] checks it, then
    /// the vertex and index bindings it reads and the draw. Nothing is
    /// recorded when a check fails.
    fn record_draw(&self, list: CommandListId, draw: Draw) -> GpuResult<()> {
        if matches!(draw, Draw::Mesh(_)) && self.mesh_loader.is_none() {
            return Err(GpuError::Unsupported("mesh shaders"));
        }
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        let roots_guard = self.roots_read();
        let buffers_guard = self.buffers_read();
        let roots = &*roots_guard;
        let buffers = &*buffers_guard;
        let state = &entry.list.draw;
        let root = &entry.list.root;
        let pipeline = |id| -> GpuResult<Target<'_>> {
            let payload = &roots.graphics.get(id)?.payload;
            Ok(Target {
                outputs: payload.outputs.as_ref().ok_or(GpuError::InvalidHandle)?,
                texture_set: payload.texture_set,
                mesh: payload.mesh,
            })
        };
        let buffer = |id| buffers.desc(id);
        let plan = check_draw(
            state,
            root.bound.as_ref(),
            pipeline,
            draw,
            &self.draw_caps,
            buffer,
        )?;
        // (RFC 0011 section 6.5) The variant whose per-attachment paths are
        // the open pass's; a fallback view where the pipeline blends has none
        // (`"a8 blending"`). Chosen before anything is recorded.
        let variant = self.select_draw_variant(roots, root.bound.as_ref(), &state.a8_paths)?;
        let stencil = draw_stencil_reference(roots, root.bound.as_ref(), state.stencil_reference)?;
        let depth_bounds = draw_depth_bounds(roots, root.bound.as_ref(), state.depth_bounds)?;
        let blend_constants = draw_blend_factor(roots, root.bound.as_ref(), state.blend_factor)?;
        let (vertex, mut used) = self.collect_vertex_bindings(&plan, buffers)?;
        let index = match (draw, plan.index) {
            (Draw::Indexed(args), Some(view)) => {
                let buffer = buffers.payload(view.buffer)?;
                let ty = index_type(view.format);
                check_indexed_draw(buffer, view.offset, ty, args.index_count, args.first_index)
                    .map_err(|_| GpuError::OutOfRange)?;
                used.push(Used::Buffer(view.buffer));
                Some((buffer.buffer, view.offset, ty))
            }
            _ => None,
        };
        let set = self.set_binding(plan.texture_set, roots, root.bound.as_ref())?;
        let cmd = vk_list.cmd;
        self.bind_draw_state(
            cmd,
            set,
            variant,
            stencil,
            depth_bounds,
            blend_constants,
            &vertex,
            index,
        );
        unsafe {
            match draw {
                // `record_draw` refused a mesh draw without the loader above.
                Draw::Mesh(args) => {
                    if let Some(loader) = &self.mesh_loader {
                        loader.cmd_draw_mesh_tasks(cmd, args.x, args.y, args.z);
                    }
                }
                Draw::Plain(args) => device.cmd_draw(
                    cmd,
                    args.vertex_count,
                    args.instance_count,
                    args.first_vertex,
                    args.first_instance,
                ),
                Draw::Indexed(args) => device.cmd_draw_indexed(
                    cmd,
                    args.index_count,
                    args.instance_count,
                    args.first_index,
                    args.base_vertex,
                    args.first_instance,
                ),
            }
        }
        entry.list.uses(&used);
        Ok(())
    }

    fn select_draw_variant(
        &self,
        roots: &Roots<SignaturePayload, VkPipeline>,
        bound: Option<&roots::Bound>,
        a8_paths: &[Option<A8Path>],
    ) -> GpuResult<Option<vk::Pipeline>> {
        let Some(BoundPipeline::Graphics(id)) = bound.map(|bound| bound.pipeline) else {
            return Ok(None);
        };
        let payload = &roots.graphics.get(id)?.payload;
        let index = a8::select(
            payload.variants.iter().map(|variant| &variant.paths),
            &payload.blends,
            a8_paths,
        )?;
        Ok((payload.variants.len() > 1).then(|| payload.variants[index].pipeline))
    }

    fn collect_vertex_bindings(
        &self,
        plan: &DrawPlan,
        buffers: &BufferTable<VkBuffer>,
    ) -> GpuResult<(Vec<(u32, draws::VertexBinding, vk::Buffer)>, Vec<Used>)> {
        let mut used = Vec::with_capacity(plan.vertex.len() + 3);
        let mut vertex = Vec::with_capacity(plan.vertex.len());
        for &(slot, binding) in &plan.vertex {
            vertex.push((slot, binding, buffers.payload(binding.buffer)?.buffer));
            used.push(Used::Buffer(binding.buffer));
        }
        Ok((vertex, used))
    }

    fn bind_draw_state(
        &self,
        cmd: vk::CommandBuffer,
        set: Option<(&TextureSetBinder, vk::PipelineLayout)>,
        variant: Option<vk::Pipeline>,
        stencil: Option<u32>,
        depth_bounds: Option<(f32, f32)>,
        blend_constants: Option<[f32; 4]>,
        vertex: &[(u32, draws::VertexBinding, vk::Buffer)],
        index: Option<(vk::Buffer, u64, vk::IndexType)>,
    ) {
        let device = &self.context.device;
        unsafe {
            if let Some(pipeline) = variant {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            }
        }
        if let Some((binder, layout)) = set {
            binder.bind(device, cmd, vk::PipelineBindPoint::GRAPHICS, layout);
        }
        unsafe {
            // Dynamic state on a stencil pipeline only: set before the draw
            // that reads it, because the list owns the value.
            if let Some(reference) = stencil {
                device.cmd_set_stencil_reference(
                    cmd,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    reference,
                );
            }
            // Dynamic state on a depth bounds pipeline only: set before the
            // draw that reads it, because the list owns the value.
            if let Some((min_depth, max_depth)) = depth_bounds {
                device.cmd_set_depth_bounds(cmd, min_depth, max_depth);
            }
            if let Some(constants) = blend_constants {
                device.cmd_set_blend_constants(cmd, &constants);
            }
            for &(slot, binding, buffer) in vertex {
                device.cmd_bind_vertex_buffers2(
                    cmd,
                    slot,
                    &[buffer],
                    &[binding.offset],
                    Some(&[binding.size]),
                    Some(&[u64::from(binding.stride)]),
                );
            }
            if let Some((buffer, offset, ty)) = index {
                device.cmd_bind_index_buffer(cmd, buffer, offset, ty);
            }
        }
    }

    fn record_draw_indirect(
        &self,
        list: CommandListId,
        draw_kind: IndirectDraw,
        args: IndirectArgs,
    ) -> GpuResult<()> {
        if draw_kind == IndirectDraw::Mesh && self.mesh_loader.is_none() {
            return Err(GpuError::Unsupported("mesh shaders"));
        }
        let indexed = draw_kind == IndirectDraw::Indexed;
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        let roots_guard = self.roots_read();
        let buffers_guard = self.buffers_read();
        let roots = &*roots_guard;
        let buffers = &*buffers_guard;
        let state = &entry.list.draw;
        let root = &entry.list.root;
        let pipeline = |id| -> GpuResult<Target<'_>> {
            let payload = &roots.graphics.get(id)?.payload;
            Ok(Target {
                outputs: payload.outputs.as_ref().ok_or(GpuError::InvalidHandle)?,
                texture_set: payload.texture_set,
                mesh: payload.mesh,
            })
        };
        let plan = match draw_kind {
            IndirectDraw::Mesh => check_mesh_draw_indirect(
                state,
                root.bound.as_ref(),
                pipeline,
                args,
                &self.draw_caps,
                |id| buffers.desc(id),
                |addr| buffers.resolve_address(addr),
            ),
            IndirectDraw::Plain | IndirectDraw::Indexed => check_draw_indirect(
                state,
                root.bound.as_ref(),
                pipeline,
                indexed,
                args,
                &self.draw_caps,
                |id| buffers.desc(id),
                |addr| buffers.resolve_address(addr),
            ),
        }?;
        if !plan.record {
            return Ok(());
        }
        let variant = self.select_draw_variant(roots, root.bound.as_ref(), &state.a8_paths)?;
        let stencil = draw_stencil_reference(roots, root.bound.as_ref(), state.stencil_reference)?;
        let depth_bounds = draw_depth_bounds(roots, root.bound.as_ref(), state.depth_bounds)?;
        let blend_constants = draw_blend_factor(roots, root.bound.as_ref(), state.blend_factor)?;
        let (vertex, mut used) = self.collect_vertex_bindings(&plan.draw, buffers)?;
        let index = match plan.draw.index {
            Some(view) => {
                let buffer = buffers.payload(view.buffer)?.buffer;
                used.push(Used::Buffer(view.buffer));
                Some((buffer, view.offset, index_type(view.format)))
            }
            None => None,
        };
        let arg_vk = buffers.payload(plan.buffer)?.buffer;
        used.push(Used::Buffer(plan.buffer));
        let count_vk = match plan.count_buffer {
            Some((cnt_id, cnt_off)) => {
                let cnt_buf = buffers.payload(cnt_id)?.buffer;
                used.push(Used::Buffer(cnt_id));
                Some((cnt_buf, cnt_off))
            }
            None => None,
        };
        let set = self.set_binding(plan.draw.texture_set, roots, root.bound.as_ref())?;
        let cmd = vk_list.cmd;
        self.bind_draw_state(
            cmd,
            set,
            variant,
            stencil,
            depth_bounds,
            blend_constants,
            &vertex,
            index,
        );
        unsafe {
            match (draw_kind, count_vk) {
                (IndirectDraw::Mesh, count) => {
                    // Refused above without the loader.
                    if let Some(loader) = &self.mesh_loader {
                        match count {
                            None => loader.cmd_draw_mesh_tasks_indirect(
                                cmd,
                                arg_vk,
                                plan.offset,
                                args.count,
                                args.stride,
                            ),
                            Some((cnt_buf, cnt_off)) => loader.cmd_draw_mesh_tasks_indirect_count(
                                cmd,
                                arg_vk,
                                plan.offset,
                                cnt_buf,
                                cnt_off,
                                args.count,
                                args.stride,
                            ),
                        }
                    }
                }
                (IndirectDraw::Plain, None) => {
                    device.cmd_draw_indirect(cmd, arg_vk, plan.offset, args.count, args.stride);
                }
                (IndirectDraw::Plain, Some((cnt_buf, cnt_off))) => {
                    device.cmd_draw_indirect_count(
                        cmd,
                        arg_vk,
                        plan.offset,
                        cnt_buf,
                        cnt_off,
                        args.count,
                        args.stride,
                    );
                }
                (IndirectDraw::Indexed, None) => {
                    device.cmd_draw_indexed_indirect(
                        cmd,
                        arg_vk,
                        plan.offset,
                        args.count,
                        args.stride,
                    );
                }
                (IndirectDraw::Indexed, Some((cnt_buf, cnt_off))) => {
                    device.cmd_draw_indexed_indirect_count(
                        cmd,
                        arg_vk,
                        plan.offset,
                        cnt_buf,
                        cnt_off,
                        args.count,
                        args.stride,
                    );
                }
            }
        }
        entry.list.uses(&used);
        Ok(())
    }
}

/// Which indirect draw [`VkHost::record_draw_indirect`] records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndirectDraw {
    Plain,
    Indexed,
    /// (RFC 0014 section 7.5) `draw_mesh_tasks_indirect`.
    Mesh,
}

fn lock_list(entry: &Mutex<VkListEntry>) -> MutexGuard<'_, VkListEntry> {
    entry.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn lock_list_live(entry: &Mutex<VkListEntry>) -> GpuResult<MutexGuard<'_, VkListEntry>> {
    let guard = lock_list(entry);
    if guard.destroyed {
        return Err(GpuError::InvalidHandle);
    }
    Ok(guard)
}

fn write_set(set: &Mutex<TextureSet>) -> MutexGuard<'_, TextureSet> {
    set.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// The stencil reference a draw records, or `None` when the bound pipeline
/// has no stencil test (it declares no dynamic reference). Only the stencil
/// plane's eight bits are meaningful, and Vulkan takes them from the low bits.
fn draw_stencil_reference(
    roots: &Roots<SignaturePayload, VkPipeline>,
    bound: Option<&roots::Bound>,
    reference: u32,
) -> GpuResult<Option<u32>> {
    let Some(BoundPipeline::Graphics(id)) = bound.map(|bound| bound.pipeline) else {
        return Ok(None);
    };
    Ok(roots
        .graphics
        .get(id)?
        .payload
        .stencil
        .then_some(reference & 0xff))
}

/// The depth bounds range a draw records, or `None` when the bound pipeline
/// has no depth bounds test (it declares no dynamic range). The range is
/// the list's, `[0.0, 1.0]` until `set_depth_bounds` sets it.
fn draw_depth_bounds(
    roots: &Roots<SignaturePayload, VkPipeline>,
    bound: Option<&roots::Bound>,
    range: (f32, f32),
) -> GpuResult<Option<(f32, f32)>> {
    let Some(BoundPipeline::Graphics(id)) = bound.map(|bound| bound.pipeline) else {
        return Ok(None);
    };
    Ok(roots
        .graphics
        .get(id)?
        .payload
        .depth_bounds
        .then_some(range))
}

/// What `view` resolves to as an attachment.
fn attached(
    textures: &TextureTable<VkTexture, VkView>,
    view: TextureViewId,
) -> GpuResult<Attached> {
    let (desc, payload) = textures.view(view)?;
    Ok(Attached {
        view: desc,
        desc: textures.desc(desc.texture)?,
        usage: payload.usage,
    })
}

/// One rendering attachment in `layout`.
fn attachment(
    view: vk::ImageView,
    layout: vk::ImageLayout,
    ops: Ops,
    clear: vk::ClearValue,
) -> vk::RenderingAttachmentInfo<'static> {
    vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(layout)
        .load_op(ops.load)
        .store_op(ops.store)
        .clear_value(clear)
}

fn depth_clear(depth: f32, stencil: u8) -> vk::ClearValue {
    vk::ClearValue {
        depth_stencil: vk::ClearDepthStencilValue {
            depth,
            stencil: u32::from(stencil),
        },
    }
}

/// Begin a rendering instance after every earlier attachment write, so its
/// loads and writes follow them as D3D12 orders writes to a target in one
/// state with no barrier.
fn begin_rendering(device: &ash::Device, cmd: vk::CommandBuffer, info: &vk::RenderingInfo<'_>) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let stages = S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    let barriers = [memory_barrier(
        stages,
        A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        stages,
        A::COLOR_ATTACHMENT_READ
            | A::COLOR_ATTACHMENT_WRITE
            | A::DEPTH_STENCIL_ATTACHMENT_READ
            | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
    )];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&barriers),
        );
        device.cmd_begin_rendering(cmd, info);
    }
}

/// Shared read locks on all resource registries, acquired in strict ascending
/// order (Levels 4 -> 5 -> 6 -> 7 -> 8) so no resource can die between a
/// list's liveness check and its recording, while allowing all worker threads
/// to record into distinct command lists concurrently.
struct RecordTables<'a> {
    roots: RwLockReadGuard<'a, Roots<SignaturePayload, VkPipeline>>,
    heaps: RwLockReadGuard<'a, Heaps<Buffer>>,
    queries: RwLockReadGuard<'a, Queries<vk::QueryPool>>,
    buffers: RwLockReadGuard<'a, BufferTable<VkBuffer>>,
    textures: RwLockReadGuard<'a, TextureTable<VkTexture, VkView>>,
    epochs: (u64, u64, u64),
}

impl RecordTables<'_> {
    fn live(&self, used: Used) -> bool {
        let roots = &*self.roots;
        match used {
            Used::Buffer(buffer) => self.buffers.desc(buffer).is_ok(),
            Used::Texture(texture) => self.textures.desc(texture).is_ok(),
            Used::View(view) => self.textures.view_texture(view).is_ok(),
            Used::Signature(signature) => roots.signatures.get(signature).is_ok(),
            Used::Graphics(pipeline) => roots.graphics.get(pipeline).is_ok(),
            Used::Compute(pipeline) => roots.compute.get(pipeline).is_ok(),
            // (#177) The range's current records, not the ones it was bound
            // with: the shader reads the heap when the list runs.
            Used::Range(range) => range_live(&self.heaps, &range, |view| {
                self.textures.view_texture(view).is_ok()
            }),
            Used::Heap(heap) => self.heaps.get(heap).is_ok(),
            Used::QueryHeap(heap) => self.queries.is_live(heap),
        }
    }

    /// The payload of a recording list whose recorded resources all live.
    fn recording(&self, list: &List<VkList>) -> GpuResult<VkList> {
        list.recording_at(self.epochs, |used| self.live(used))
    }
}

/// Every retired list, fence and texture whose submission is at or below
/// `completed`, a host-timeline value the caller observed. The caller holds
/// the submission lock, so neither queue can grow while this runs.
#[cfg(test)]
fn collect_due<P: Copy, S: Copy, I, V>(
    commands: &mut Commands<P, S>,
    textures: &mut TextureTable<I, V>,
    completed: u64,
) -> (Vec<Retired<P, S>>, Vec<I>) {
    (commands.due(completed), textures.due(completed))
}

/// Make every write recorded so far available, and visible to the host and to
/// later submissions; every host command buffer ends with it.
fn record_visible(device: &ash::Device, cmd: vk::CommandBuffer) {
    let barriers = [memory_barrier(
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_WRITE,
        vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::MEMORY_READ
            | vk::AccessFlags2::MEMORY_WRITE
            | vk::AccessFlags2::HOST_READ,
    )];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&barriers),
        )
    };
}

impl Drop for VkHost {
    fn drop(&mut self) {
        // A caller destroys its objects itself; this releases what it leaked
        // (or what a forgotten range kept mapped) once the device is idle, so
        // the context never destroys the device under a live object.
        unsafe {
            let _ = self.context.device.device_wait_idle();
        }
        // (RFC 0013 VH2) The scrub holds each heap's mapping: forget them all
        // before any heap buffer is released below.
        if let Some(set) = self.texture_set.as_mut() {
            set.get_mut()
                .unwrap_or_else(|poison| poison.into_inner())
                .forget_heaps();
        }
        let leaked = self
            .buffers
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain();
        for buffer in leaked {
            self.release_buffer(buffer);
        }
        let (images, views) = self
            .textures
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain();
        for view in views.iter().flat_map(VkView::views) {
            unsafe { self.context.device.destroy_image_view(view, None) };
        }
        for texture in images {
            self.release_texture(texture);
        }
        // Placed heaps drop after all buffers and textures bound to them are destroyed.
        let _placed_heaps: Vec<_> = self
            .placed_heaps
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain()
            .collect();
        let submission = self
            .submission
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut leaked = submission.commands.drain();
        // (#62) The device is idle, and every texture below is released
        // whatever it waited for, so a queued transition is just dropped.
        submission.pending_transitions.clear();
        leaked.extend(
            self.fences
                .get_mut()
                .unwrap_or_else(|poison| poison.into_inner())
                .drain()
                .into_iter()
                .map(Retired::Fence),
        );
        let mut staging: Vec<Buffer> = std::mem::take(&mut submission.staging_retired)
            .into_iter()
            .map(|(_, buffer)| buffer)
            .collect();
        for entry_arc in self
            .lists
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain()
        {
            let mut entry = lock_list(&entry_arc);
            leaked.push(Retired::List(entry.list.payload));
            staging.extend(entry.staging.drain(..));
        }
        let roots = self
            .roots
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain();
        let swapchains: Vec<_> = self
            .swapchains
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain()
            .collect();
        // (#177) Heap memory, live or retired; the set's teardown below
        // destroys the samplers their S#s used.
        let heaps = self
            .heaps
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain();
        let query_pools = self
            .queries
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain();
        let clamp_dispatch = self
            .clamp_dispatch
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        let timeline = submission.timeline.semaphore();
        for item in leaked {
            self.release(item);
        }
        for buffer in staging {
            self.allocator.destroy_buffer(buffer);
        }
        for buffer in heaps {
            self.allocator.destroy_buffer(buffer);
        }
        for pool in query_pools {
            unsafe { self.context.device.destroy_query_pool(pool, None) };
        }
        // The views over swapchain images went with the texture table above.
        if let Some(presenter) = &self.presenter {
            for swapchain in swapchains {
                self.destroy_vk_swapchain(presenter, swapchain);
            }
        }
        // Signatures give their sampler slots back before the set goes.
        for item in roots {
            self.release_root(item);
        }
        if let Some(clamp) = clamp_dispatch {
            clamp.destroy(&self.context.device);
        }
        if let Some(set) = self.texture_set.take() {
            let set = set
                .into_inner()
                .unwrap_or_else(|poison| poison.into_inner());
            set.destroy(&self.context.device, &self.allocator);
        }
        self.shader_module_cache.drain(&self.context.device);
        // Every pipeline is released above, so the shared layouts can go.
        drain_pipeline_layouts(&mut self.pipeline_layouts, &self.context.device);
        unsafe {
            self.context
                .device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            self.context.device.destroy_semaphore(timeline, None);
        }
    }
}

/// Fixed byte size of Vulkan's `VkPipelineCacheHeaderVersionOne` header.
const PIPELINE_CACHE_HEADER_SIZE: usize = 32;

/// Why a supplied serialized `VkPipelineCache` blob failed header validation
/// before being passed to `vkCreatePipelineCache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineCacheRejectReason {
    /// The blob is shorter than the 32-byte `VkPipelineCacheHeaderVersionOne` header.
    TooShort,
    /// The header's `headerSize` field is not 32 bytes.
    InvalidHeaderSize,
    /// The header's `headerVersion` field is not `VK_PIPELINE_CACHE_HEADER_VERSION_ONE`.
    InvalidHeaderVersion,
    /// The header's `vendorID` does not match the active physical device.
    VendorMismatch,
    /// The header's `deviceID` does not match the active physical device.
    DeviceMismatch,
    /// The header's `pipelineCacheUUID` does not match the active physical device.
    UuidMismatch,
}

/// Diagnostic status reported by [`VkHost::pipeline_cache_init_status`] after
/// initializing the host-owned `VkPipelineCache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineCacheInitStatus {
    /// No pipeline cache bytes were supplied (`None`).
    NotSupplied,
    /// An empty slice (`Some(&[])`) was supplied.
    EmptySupplied,
    /// Header validation passed and `vkCreatePipelineCache` succeeded with the
    /// supplied `initial_data`.
    Accepted {
        /// Byte length of the supplied cache blob.
        supplied_bytes: usize,
        /// Byte size reported by a zero-allocation `vkGetPipelineCacheData`
        /// probe immediately after creation, if the query returned `VK_SUCCESS`.
        post_init_bytes: Option<usize>,
        /// Byte size of a freshly created empty `VkPipelineCache` probed via
        /// zero-allocation `vkGetPipelineCacheData`, capturing any trailing
        /// driver metadata beyond the 32-byte header.
        empty_baseline_bytes: Option<usize>,
    },
    /// Header validation failed, so the host fell back to an empty cache.
    HeaderRejectedFallback {
        /// Byte length of the rejected cache blob.
        supplied_bytes: usize,
        /// Specific header validation failure.
        reason: PipelineCacheRejectReason,
        /// Byte size of the fallback empty cache reported by a zero-allocation
        /// `vkGetPipelineCacheData` probe, if the query returned `VK_SUCCESS`.
        post_init_bytes: Option<usize>,
    },
    /// Header validation passed, but `vkCreatePipelineCache` returned an error
    /// when given `initial_data`, so the host fell back to an empty cache.
    DriverRejectedFallback {
        /// Byte length of the rejected cache blob.
        supplied_bytes: usize,
        /// Raw `VkResult` error code returned by `vkCreatePipelineCache`.
        vk_result: i32,
        /// Byte size of the fallback empty cache reported by a zero-allocation
        /// `vkGetPipelineCacheData` probe, if the query returned `VK_SUCCESS`.
        post_init_bytes: Option<usize>,
    },
}

impl PipelineCacheInitStatus {
    /// Returns the byte length of the cache blob supplied during host creation.
    pub const fn supplied_bytes(self) -> usize {
        match self {
            Self::NotSupplied | Self::EmptySupplied => 0,
            Self::Accepted { supplied_bytes, .. }
            | Self::HeaderRejectedFallback { supplied_bytes, .. }
            | Self::DriverRejectedFallback { supplied_bytes, .. } => supplied_bytes,
        }
    }

    /// Returns the post-init cache byte size from the zero-allocation size
    /// probe, if recorded and successful.
    pub const fn post_init_bytes(self) -> Option<usize> {
        match self {
            Self::NotSupplied | Self::EmptySupplied => None,
            Self::Accepted {
                post_init_bytes, ..
            }
            | Self::HeaderRejectedFallback {
                post_init_bytes, ..
            }
            | Self::DriverRejectedFallback {
                post_init_bytes, ..
            } => post_init_bytes,
        }
    }

    /// Returns the empty-cache baseline byte size measured on the
    /// [`Self::Accepted`] path, if recorded and successful.
    pub const fn empty_baseline_bytes(self) -> Option<usize> {
        match self {
            Self::Accepted {
                empty_baseline_bytes,
                ..
            } => empty_baseline_bytes,
            _ => None,
        }
    }

    /// Returns `true` if header validation passed and `vkCreatePipelineCache`
    /// succeeded with the supplied initial data.
    pub const fn was_accepted(self) -> bool {
        matches!(self, Self::Accepted { .. })
    }

    /// Returns `true` if supplied bytes were rejected (by header validation or
    /// by the driver) and replaced with an empty fallback cache.
    pub const fn was_replaced_with_empty(self) -> bool {
        matches!(
            self,
            Self::HeaderRejectedFallback { .. } | Self::DriverRejectedFallback { .. }
        )
    }

    /// For [`Self::Accepted`], returns whether the post-init cache size
    /// exceeds the driver's empty-cache baseline (`empty_baseline_bytes`,
    /// falling back to the 32-byte header size when unavailable), helping
    /// detect drivers that return `VK_SUCCESS` while silently discarding cache
    /// payload data into an empty cache (including drivers whose empty caches
    /// include trailing metadata beyond the 32-byte header).
    ///
    /// Returns `None` for non-accepted statuses or when the size probe failed.
    pub const fn driver_retained_data(self) -> Option<bool> {
        match self {
            Self::Accepted {
                post_init_bytes: Some(bytes),
                empty_baseline_bytes,
                ..
            } => {
                let baseline = match empty_baseline_bytes {
                    Some(base) => base,
                    None => PIPELINE_CACHE_HEADER_SIZE,
                };
                Some(bytes > baseline)
            }
            _ => None,
        }
    }

    /// Returns `true` when supplied bytes were accepted by the driver and
    /// [`Self::driver_retained_data`] reports `Some(true)`.
    pub const fn is_warm_accepted(self) -> bool {
        matches!(self.driver_retained_data(), Some(true))
    }
}

pub(crate) fn validate_pipeline_cache_blob(
    bytes: &[u8],
    vendor_id: u32,
    device_id: u32,
    uuid: [u8; vk::UUID_SIZE],
) -> Result<(), PipelineCacheRejectReason> {
    if bytes.len() < PIPELINE_CACHE_HEADER_SIZE {
        return Err(PipelineCacheRejectReason::TooShort);
    }
    let header_size = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if header_size != PIPELINE_CACHE_HEADER_SIZE as u32 {
        return Err(PipelineCacheRejectReason::InvalidHeaderSize);
    }
    let header_version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if header_version != vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32 {
        return Err(PipelineCacheRejectReason::InvalidHeaderVersion);
    }
    let blob_vendor = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if blob_vendor != vendor_id {
        return Err(PipelineCacheRejectReason::VendorMismatch);
    }
    let blob_device = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if blob_device != device_id {
        return Err(PipelineCacheRejectReason::DeviceMismatch);
    }
    if bytes[16..PIPELINE_CACHE_HEADER_SIZE] != uuid {
        return Err(PipelineCacheRejectReason::UuidMismatch);
    }
    Ok(())
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn valid_pipeline_cache_blob(
    bytes: &[u8],
    vendor_id: u32,
    device_id: u32,
    uuid: [u8; vk::UUID_SIZE],
) -> bool {
    validate_pipeline_cache_blob(bytes, vendor_id, device_id, uuid).is_ok()
}

/// Maximum number of size-query + fill attempts in [`VkHost::pipeline_cache_data`]
/// when the driver returns `VK_INCOMPLETE` because the cache grew between the
/// two calls.
const PIPELINE_CACHE_DATA_MAX_ATTEMPTS: usize = 3;

/// Two-step fallible `vkGetPipelineCacheData` loop.
///
/// Extracted over closures so the `VK_INCOMPLETE` retry, zero-length short
/// circuit, fallible allocation (`try_reserve_exact`), and out-of-bounds
/// written-length guard are unit-testable without a Vulkan device.
///
/// # Safety
///
/// Whenever `fill_data(ptr, written_size)` returns `vk::Result::SUCCESS` with
/// `*written_size <= initial_written_size`, it must have initialized the first
/// `*written_size` bytes at `ptr` and must not have written past
/// `initial_written_size` bytes.
unsafe fn read_pipeline_cache_data(
    mut query_size: impl FnMut(&mut usize) -> vk::Result,
    mut fill_data: impl FnMut(*mut u8, &mut usize) -> vk::Result,
) -> GpuResult<Vec<u8>> {
    for _ in 0..PIPELINE_CACHE_DATA_MAX_ATTEMPTS {
        let mut size: usize = 0;
        let size_result = query_size(&mut size);
        if size_result != vk::Result::SUCCESS {
            return Err(vk_error(size_result));
        }
        if size == 0 {
            return Ok(Vec::new());
        }

        let mut bytes: Vec<u8> = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| GpuError::OutOfMemory)?;

        let mut written_size = size;
        let data_result = fill_data(bytes.as_mut_ptr(), &mut written_size);
        match data_result {
            vk::Result::SUCCESS => {
                if written_size > size || written_size > bytes.capacity() {
                    return Err(GpuError::OutOfRange);
                }
                // SAFETY: `try_reserve_exact(size)` reserved at least `size` bytes,
                // we verified `written_size <= size` and `written_size <= bytes.capacity()`,
                // and `fill_data`'s caller contract guarantees that `0..written_size`
                // bytes were initialized before returning `VK_SUCCESS`.
                unsafe {
                    bytes.set_len(written_size);
                }
                return Ok(bytes);
            }
            vk::Result::INCOMPLETE => {
                drop(bytes);
            }
            other => return Err(vk_error(other)),
        }
    }

    Err(vk_error(vk::Result::INCOMPLETE))
}

/// Probe the serialized byte size of `cache` via `vkGetPipelineCacheData` with
/// a null output pointer so no cache buffer is allocated or copied.
fn query_pipeline_cache_size(device: &ash::Device, cache: vk::PipelineCache) -> Option<usize> {
    let mut size: usize = 0;
    let result = unsafe {
        (device.fp_v1_0().get_pipeline_cache_data)(
            device.handle(),
            cache,
            &mut size,
            std::ptr::null_mut(),
        )
    };
    (result == vk::Result::SUCCESS).then_some(size)
}

/// Probe the serialized byte size of a fresh empty `VkPipelineCache` without
/// allocating or copying any cache bytes, destroying the temporary cache
/// immediately after the query.
fn query_empty_pipeline_cache_size(device: &ash::Device) -> Option<usize> {
    let empty = vk::PipelineCacheCreateInfo::default();
    let cache = unsafe { device.create_pipeline_cache(&empty, None) }.ok()?;
    let size = query_pipeline_cache_size(device, cache);
    unsafe { device.destroy_pipeline_cache(cache, None) };
    size
}

fn create_pipeline_cache(
    device: &ash::Device,
    properties: &vk::PhysicalDeviceProperties,
    initial_data: Option<&[u8]>,
) -> anyhow::Result<(vk::PipelineCache, PipelineCacheInitStatus)> {
    let Some(bytes) = initial_data else {
        let empty = vk::PipelineCacheCreateInfo::default();
        let cache = unsafe { device.create_pipeline_cache(&empty, None) }?;
        return Ok((cache, PipelineCacheInitStatus::NotSupplied));
    };
    if bytes.is_empty() {
        let empty = vk::PipelineCacheCreateInfo::default();
        let cache = unsafe { device.create_pipeline_cache(&empty, None) }?;
        return Ok((cache, PipelineCacheInitStatus::EmptySupplied));
    }
    let supplied_bytes = bytes.len();
    let reject_reason = match validate_pipeline_cache_blob(
        bytes,
        properties.vendor_id,
        properties.device_id,
        properties.pipeline_cache_uuid,
    ) {
        Ok(()) => {
            let info = vk::PipelineCacheCreateInfo::default().initial_data(bytes);
            match unsafe { device.create_pipeline_cache(&info, None) } {
                Ok(cache) => {
                    let post_init_bytes = query_pipeline_cache_size(device, cache);
                    let empty_baseline_bytes = query_empty_pipeline_cache_size(device);
                    return Ok((
                        cache,
                        PipelineCacheInitStatus::Accepted {
                            supplied_bytes,
                            post_init_bytes,
                            empty_baseline_bytes,
                        },
                    ));
                }
                Err(vk_result) => {
                    let empty = vk::PipelineCacheCreateInfo::default();
                    let cache = unsafe { device.create_pipeline_cache(&empty, None) }?;
                    let post_init_bytes = query_pipeline_cache_size(device, cache);
                    return Ok((
                        cache,
                        PipelineCacheInitStatus::DriverRejectedFallback {
                            supplied_bytes,
                            vk_result: vk_result.as_raw(),
                            post_init_bytes,
                        },
                    ));
                }
            }
        }
        Err(reason) => reason,
    };
    let empty = vk::PipelineCacheCreateInfo::default();
    let cache = unsafe { device.create_pipeline_cache(&empty, None) }?;
    let post_init_bytes = query_pipeline_cache_size(device, cache);
    Ok((
        cache,
        PipelineCacheInitStatus::HeaderRejectedFallback {
            supplied_bytes,
            reason: reject_reason,
            post_init_bytes,
        },
    ))
}

fn draw_blend_factor(
    roots: &Roots<SignaturePayload, VkPipeline>,
    bound: Option<&roots::Bound>,
    factor: [f32; 4],
) -> GpuResult<Option<[f32; 4]>> {
    let Some(BoundPipeline::Graphics(id)) = bound.map(|bound| bound.pipeline) else {
        return Ok(None);
    };
    Ok(roots
        .graphics
        .get(id)?
        .payload
        .blend_constants
        .then_some(factor))
}

/// Start a one-time-submit recording in a command buffer in the initial
/// state.
fn begin_recording(device: &ash::Device, cmd: vk::CommandBuffer) -> GpuResult<()> {
    let info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe { device.begin_command_buffer(cmd, &info) }.map_err(vk_error)
}

/// `(major, minor)` of the API this host drives the device at: the instance
/// asks for Vulkan 1.3, so a newer device still runs as 1.3.
fn api_version(raw: u32) -> (u32, u32) {
    let raw = raw.min(vk::API_VERSION_1_3);
    (vk::api_version_major(raw), vk::api_version_minor(raw))
}

/// `(major, minor)` of a `driverVersion`, which each vendor packs its own way.
fn driver_version(vendor_id: u32, raw: u32) -> (u32, u32) {
    match vendor_id {
        // NVIDIA: 10.8.8.6 bits.
        0x10de => ((raw >> 22) & 0x3ff, (raw >> 14) & 0xff),
        // Intel's Windows driver: 18.14 bits.
        0x8086 if cfg!(windows) => (raw >> 14, raw & 0x3fff),
        // AMD, Mesa and the rest: VK_MAKE_VERSION's 10.10.12 bits.
        _ => (raw >> 22, (raw >> 12) & 0x3ff),
    }
}

/// Whether host and device memory are one physical memory.
fn unified_memory(device_type: vk::PhysicalDeviceType) -> bool {
    matches!(
        device_type,
        vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU
    )
}

/// Device-local bytes the process may use, from `VK_EXT_memory_budget` when the
/// device has it, and the documented "cannot report" 0 otherwise.
fn memory_budget(context: &Context, memory: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    let supported = unsafe {
        context
            .instance
            .enumerate_device_extension_properties(context.pd)
    }
    .map(|extensions| {
        extensions.iter().any(|extension| {
            extension.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME)
        })
    })
    .unwrap_or(false);
    if !supported {
        return 0;
    }
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut memory2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    unsafe {
        context
            .instance
            .get_physical_device_memory_properties2(context.pd, &mut memory2)
    };
    device_local_budget(memory, &budget.heap_budget)
}

/// The budget of every device-local heap, summed.
fn device_local_budget(memory: &vk::PhysicalDeviceMemoryProperties, heap_budget: &[u64]) -> u64 {
    memory
        .memory_heaps
        .iter()
        .take(memory.memory_heap_count as usize)
        .zip(heap_budget)
        .filter(|(heap, _)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .fold(0, |total, (_, budget)| total.saturating_add(*budget))
}

/// The largest buffer this host creates. `Allocator` gives a buffer that does
/// not fit a shared block its own allocation, rounded up to 64 KiB, so the
/// limit is `maxBufferSize` or the largest such allocation, whichever is less.
fn max_buffer_bytes(max_buffer_size: u64, max_allocation: u64) -> u64 {
    max_buffer_size.min(max_allocation & !((64 << 10) - 1))
}

/// A full mip chain for the largest 2D edge: `floor(log2(edge)) + 1`.
fn mip_levels(edge: u32) -> u32 {
    u32::BITS - edge.leading_zeros()
}

/// The neutral feature record: the device's limits, and a capability flag
/// only where this host implements the methods. `presentation` says whether
/// the context was opened with a window, which a swapchain needs.
fn timestamp_support(valid_bits: u32, period_ns: f32) -> (bool, u64) {
    if valid_bits == 0 || !period_ns.is_finite() || period_ns <= 0.0 {
        return (false, 0);
    }
    let hz = (1_000_000_000.0_f64 / f64::from(period_ns)).round();
    if !hz.is_finite() || hz < 1.0 || hz > u64::MAX as f64 {
        return (false, 0);
    }
    (true, hz as u64)
}

#[allow(clippy::too_many_arguments)]
fn host_features(
    limits: &vk::PhysicalDeviceLimits,
    max_buffer_bytes: u64,
    presentation: bool,
    a8: A8Support,
    texture_compression_bc: bool,
    queries: bool,
    timestamps: bool,
    timestamp_frequency: u64,
    sampler_mirror_once: bool,
) -> HostFeatures {
    HostFeatures {
        // Every host-visible memory class is HOST_COHERENT.
        coherent_memory: true,
        // A fence is a timeline semaphore (#155).
        timeline_fences: true,
        // A render pass is a dynamic-rendering instance (#161).
        dynamic_rendering: true,
        // (#177) A heap is device-addressable memory holding console records,
        // and a table is a heap address (RFC 0008 section 4); not
        // `VK_EXT_descriptor_buffer`.
        descriptor_buffers: true,
        // A Win32 surface swapchain (#165), which needs the surface and
        // swapchain extensions only a windowed context enables.
        single_plane_swapchain: presentation,
        max_texture_2d: limits.max_image_dimension2_d,
        max_texture_3d: limits.max_image_dimension3_d,
        max_array_layers: limits.max_image_array_layers,
        max_mip_levels: mip_levels(limits.max_image_dimension2_d),
        max_buffer_bytes,
        // RFC 0008 section 2.3: the push-constant block, capped at D3D12's
        // 64-dword root signature.
        max_root_constants_dwords: (limits.max_push_constants_size / 4).min(64),
        // (#177) RFC 0008 heaps are plain memory with no device limit of
        // their own: D3D12's tier-1 heap size, or fewer when 32-byte records
        // would not fit one buffer.
        max_descriptor_heap_size: max_heap_slots(max_buffer_bytes),
        max_vertex_buffers: limits.max_vertex_input_bindings,
        indirect_draws: true,
        queries,
        timestamps,
        timestamp_frequency,
        // (#189) RFC 0010 global barriers: one `vkCmdPipelineBarrier2`.
        global_barriers: true,
        // (RFC 0013 VH1) A heap root is a block field holding a shader-visible
        // heap's own address and size, so it needs no device feature: the
        // heap's buffer already has a device address (RFC 0004). The slot 0
        // sentinels of RFC 0005 are written where the texture set exists.
        descriptor_heap_roots: true,
        // (stencil) The reference is `vkCmdSetStencilReference` before each
        // draw of a pipeline with a stencil test: core Vulkan 1.0.
        stencil_reference: true,
        // (RFC 0011 F2a) The native A8 rule the device reports; `fallback` is
        // F2b's.
        a8,
        texture_compression_bc,
        selective_depth_stencil_clears: true,
        // (#274) `samplerMirrorClampToEdge`, enabled whenever the device has it.
        sampler_mirror_once,
        // (RFC 0012 TV3) Typed buffer views stay V#s in memory; the host
        // validates rows 1-9 and writes the Table 47 format code and DST_SEL
        // into word 3.
        typed_buffer_views: true,
        blend_factor: true,
        sparse_render_targets: true,
        indirect_dispatch_multi: true,
        indirect_dispatch_count: true,
        transfer_clears_and_resolve: true,
        ..HostFeatures::default()
    }
}

/// The Vulkan usage for a neutral one. `Allocator::create_buffer` adds
/// `SHADER_DEVICE_ADDRESS` on top, which is how translated shaders reach every
/// buffer (RFC 0004).
fn buffer_usage(usage: BufferUsage) -> vk::BufferUsageFlags {
    [
        (usage.copy_source, vk::BufferUsageFlags::TRANSFER_SRC),
        (usage.copy_dest, vk::BufferUsageFlags::TRANSFER_DST),
        (usage.vertex, vk::BufferUsageFlags::VERTEX_BUFFER),
        (usage.index, vk::BufferUsageFlags::INDEX_BUFFER),
        (usage.constant, vk::BufferUsageFlags::UNIFORM_BUFFER),
        (usage.shader_read, vk::BufferUsageFlags::STORAGE_BUFFER),
        (usage.unordered_access, vk::BufferUsageFlags::STORAGE_BUFFER),
        (usage.indirect, vk::BufferUsageFlags::INDIRECT_BUFFER),
    ]
    .into_iter()
    .filter(|&(on, _)| on)
    .fold(vk::BufferUsageFlags::empty(), |flags, (_, flag)| {
        flags | flag
    })
}

fn memory_kind(class: MemoryClass) -> MemoryKind {
    match class {
        MemoryClass::Device => MemoryKind::Device,
        MemoryClass::Upload => MemoryKind::Upload,
        MemoryClass::Readback => MemoryKind::Readback,
    }
}

/// The rules a description must meet before any Vulkan object exists, with
/// `MockHost`'s categories so a trace compares equal on both hosts.
fn check_buffer_desc(desc: &BufferDesc, max_bytes: u64) -> GpuResult<()> {
    if desc.size == 0 {
        return Err(GpuError::InvalidArgument("zero-size buffer"));
    }
    if desc.size > max_bytes {
        return Err(GpuError::OutOfMemory);
    }
    if !desc.usage.any() {
        return Err(GpuError::InvalidArgument("buffer has no usage"));
    }
    Ok(())
}

/// What the allocator returned must serve the description: a host-visible
/// class needs a host mapping, and the buffer's GPU base address must be
/// dword-aligned so untyped and dword-granularity V#s never drop low address
/// bits (RFC 0004; sub-4-byte typed views at byte/halfword offsets sit inside
/// a dword-aligned allocation).
fn check_placement(desc: &BufferDesc, address: u64, host_base: Option<u64>) -> GpuResult<()> {
    if desc.memory.is_host_visible() && host_base.is_none() {
        return Err(GpuError::Unsupported("host-visible memory"));
    }
    if address == 0 || address % 4 != 0 {
        return Err(GpuError::Unsupported("dword-aligned buffer address"));
    }
    Ok(())
}

fn vk_error(result: vk::Result) -> GpuError {
    match result {
        vk::Result::ERROR_DEVICE_LOST => GpuError::DeviceLost,
        // `vkWaitSemaphores` ran out of its budget.
        vk::Result::TIMEOUT => GpuError::Timeout,
        // Every other failure the buffer, memory, command, submit and wait
        // calls document is an allocation the driver could not make.
        _ => GpuError::OutOfMemory,
    }
}

/// The category of an `Allocator::create_buffer` failure.
fn allocation_error(error: &anyhow::Error) -> GpuError {
    match error.downcast_ref::<vk::Result>() {
        Some(&result) => vk_error(result),
        // The allocator's own refusal: no memory type on this device has the
        // class's properties.
        None => GpuError::Unsupported("memory class"),
    }
}

/// Generational buffer ids and the mapping state behind them.
///
/// Generic over the payload so the whole lifecycle - stale ids, one window per
/// buffer, the host token on every unmap, deferred release of a buffer
/// destroyed while mapped - is unit-tested without a device. `VkHost` stores
/// [`Buffer`]s; every method that returns a payload hands it back for the
/// caller to release outside the lock.
pub(crate) struct BufferTable<T> {
    token: HostToken,
    slots: Vec<Slot<T>>,
    by_address: BTreeMap<u64, BufferId>,
}

struct Slot<T> {
    generation: u32,
    entry: Option<Entry<T>>,
}

struct Entry<T> {
    desc: BufferDesc,
    payload: T,
    gpu_address: u64,
    /// Host address of byte 0, kept only for a host-visible class.
    host_base: Option<u64>,
    /// The live window as `(offset, len)`.
    mapped: Option<(u64, u64)>,
    /// Set by a destroy while mapped; the unmap releases the payload, so the
    /// window never points at freed memory.
    destroy_on_unmap: bool,
}

impl<T> BufferTable<T> {
    pub(crate) fn new(token: HostToken) -> Self {
        Self {
            token,
            slots: Vec::new(),
            by_address: BTreeMap::new(),
        }
    }

    /// The token every range from [`BufferTable::map`] must carry.
    pub(crate) fn token(&self) -> HostToken {
        self.token
    }

    /// Store a buffer and mint its id. A free slot is reused with the next
    /// generation; a slot whose generation reached `u32::MAX` is never reused,
    /// so a stale id can never alias a later buffer.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn insert(
        &mut self,
        desc: BufferDesc,
        host_base: Option<u64>,
        payload: T,
    ) -> BufferId {
        self.insert_with_address(desc, host_base, 0, payload)
    }

    /// Store a buffer along with its GPU device address and mint its id.
    pub(crate) fn insert_with_address(
        &mut self,
        desc: BufferDesc,
        host_base: Option<u64>,
        gpu_address: u64,
        payload: T,
    ) -> BufferId {
        let entry = Entry {
            desc,
            payload,
            gpu_address,
            host_base: host_base.filter(|_| desc.memory.is_host_visible()),
            mapped: None,
            destroy_on_unmap: false,
        };
        let free = self
            .slots
            .iter()
            .position(|slot| slot.entry.is_none() && slot.generation < u32::MAX);
        let id = match free {
            Some(index) => {
                let slot = &mut self.slots[index];
                slot.generation += 1;
                slot.entry = Some(entry);
                BufferId::new(index as u32, slot.generation)
            }
            None => {
                self.slots.push(Slot {
                    generation: 0,
                    entry: Some(entry),
                });
                BufferId::new((self.slots.len() - 1) as u32, 0)
            }
        };
        if gpu_address != 0 {
            self.by_address.insert(gpu_address, id);
        }
        id
    }

    /// Resolve a GPU device address back to `(id, offset, desc)` when it lies
    /// inside a live buffer.
    pub(crate) fn resolve_address(&self, address: u64) -> Option<(BufferId, u64, BufferDesc)> {
        if address == 0 {
            return None;
        }
        let (&base, &id) = self.by_address.range(..=address).next_back()?;
        let entry = self.entry(id).ok()?;
        let offset = address - base;
        (offset < entry.desc.size).then_some((id, offset, entry.desc))
    }

    fn entry(&self, id: BufferId) -> GpuResult<&Entry<T>> {
        let slot = self
            .slots
            .get(id.index() as usize)
            .filter(|slot| slot.generation == id.generation())
            .ok_or(GpuError::InvalidHandle)?;
        slot.entry.as_ref().ok_or(GpuError::InvalidHandle)
    }

    fn entry_mut(&mut self, id: BufferId) -> GpuResult<&mut Entry<T>> {
        let slot = self
            .slots
            .get_mut(id.index() as usize)
            .filter(|slot| slot.generation == id.generation())
            .ok_or(GpuError::InvalidHandle)?;
        slot.entry.as_mut().ok_or(GpuError::InvalidHandle)
    }

    pub(crate) fn desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        Ok(self.entry(id)?.desc)
    }

    pub(crate) fn payload(&self, id: BufferId) -> GpuResult<&T> {
        Ok(&self.entry(id)?.payload)
    }

    /// Open the one window of a host-visible buffer and return the host
    /// address of its first byte.
    pub(crate) fn map(&mut self, id: BufferId, offset: u64, size: u64) -> GpuResult<u64> {
        if size == 0 {
            return Err(GpuError::InvalidArgument("zero-size mapping"));
        }
        let entry = self.entry_mut(id)?;
        if !entry.desc.memory.is_host_visible() {
            return Err(GpuError::Unsupported("device-local memory is not mappable"));
        }
        let end = offset.checked_add(size).ok_or(GpuError::OutOfRange)?;
        if end > entry.desc.size {
            return Err(GpuError::OutOfRange);
        }
        if entry.mapped.is_some() {
            return Err(GpuError::InvalidArgument("buffer is already mapped"));
        }
        let base = entry
            .host_base
            .ok_or(GpuError::Unsupported("host-visible memory"))?;
        let address = base.checked_add(offset).ok_or(GpuError::OutOfRange)?;
        entry.mapped = Some((offset, size));
        Ok(address)
    }

    /// Close the window `range` names. A range with another host's token, a
    /// stale id or a different window is ignored. Returns the payload when a
    /// destroy was waiting for this unmap.
    pub(crate) fn unmap(&mut self, range: &MappedRange<'_>) -> Option<T> {
        if range.host() != self.token {
            return None;
        }
        let id = range.buffer();
        let entry = self.entry_mut(id).ok()?;
        if entry.mapped != Some((range.offset(), range.len())) {
            return None;
        }
        entry.mapped = None;
        if entry.destroy_on_unmap {
            self.take(id)
        } else {
            None
        }
    }

    /// Destroy `id`: return its payload to release now, or `None` when the id
    /// is unknown, already destroyed, or mapped (the unmap releases it).
    pub(crate) fn destroy(&mut self, id: BufferId) -> Option<T> {
        let entry = self.entry_mut(id).ok()?;
        if entry.mapped.is_some() {
            entry.destroy_on_unmap = true;
            return None;
        }
        self.take(id)
    }

    fn take(&mut self, id: BufferId) -> Option<T> {
        let slot = self.slots.get_mut(id.index() as usize)?;
        slot.entry.take().map(|entry| {
            if entry.gpu_address != 0 {
                self.by_address.remove(&entry.gpu_address);
            }
            entry.payload
        })
    }

    /// Every payload still stored, mapped or not, for the host's teardown.
    pub(crate) fn drain(&mut self) -> Vec<T> {
        self.by_address.clear();
        self.slots
            .iter_mut()
            .filter_map(|slot| slot.entry.take().map(|entry| entry.payload))
            .collect()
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

    // ── buffers ─────────────────────────────────────────────────────────────

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        check_buffer_desc(desc, self.features.max_buffer_bytes)?;
        let buffer = self
            .allocator
            .create_buffer(
                desc.size,
                buffer_usage(desc.usage),
                memory_kind(desc.memory),
            )
            .map_err(|error| allocation_error(&error))?;
        let host_base = buffer.allocation.mapped;
        if let Err(error) = check_placement(desc, buffer.address, host_base) {
            self.allocator.destroy_buffer(buffer);
            return Err(error);
        }
        Ok(self.buffers_write().insert_with_address(
            *desc,
            host_base,
            buffer.address,
            VkBuffer {
                inner: buffer,
                placed_heap: None,
            },
        ))
    }

    fn host_memory_import_alignment(&self) -> Option<u64> {
        self.context.features.external_memory_host_alignment
    }

    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        let Some(align) = self.context.features.external_memory_host_alignment else {
            return Err(GpuError::Unsupported("host memory import"));
        };
        let Some(ext) = self.context.external_memory_host.as_ref() else {
            return Err(GpuError::Unsupported("host memory import"));
        };
        check_buffer_desc(desc, self.features.max_buffer_bytes)?;
        if host_ptr == 0
            || !(host_ptr as u64).is_multiple_of(align)
            || !desc.size.is_multiple_of(align)
        {
            return Err(GpuError::InvalidArgument(
                "host buffer pointer or size is not aligned to minImportedHostPointerAlignment",
            ));
        }
        let buffer = unsafe {
            self.allocator
                .import_host_buffer(ext, desc.size, buffer_usage(desc.usage), host_ptr)
        }
        .map_err(|error| allocation_error(&error))?;
        let host_base = buffer.allocation.mapped;
        if let Err(error) = check_placement(desc, buffer.address, host_base) {
            self.allocator.destroy_buffer(buffer);
            return Err(error);
        }
        Ok(self.buffers_write().insert_with_address(
            *desc,
            host_base,
            buffer.address,
            VkBuffer {
                inner: buffer,
                placed_heap: None,
            },
        ))
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        let released = {
            let mut buffers = self.buffers_write();
            let released = buffers.destroy(buffer);
            self.bump_buf_destroy_epoch();
            released
        };
        if let Some(buffer) = released {
            self.release_buffer(buffer);
        }
    }

    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.buffers_read().desc(buffer)
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        Ok(self.buffers_read().payload(buffer)?.address)
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        let mut table = self.buffers_write();
        let address = table.map(buffer, offset, size)?;
        if let Ok(vk_buf) = table.payload(buffer) {
            if let Some(heap) = vk_buf.placed_heap.as_ref() {
                if !heap.host_coherent {
                    let range = placed::mapped_memory_range(
                        heap.memory,
                        vk_buf.inner.allocation.offset + offset,
                        size,
                        heap.size,
                        self.context.limits.non_coherent_atom_size,
                    );
                    let _ = unsafe {
                        self.context
                            .device
                            .invalidate_mapped_memory_ranges(&[range])
                    };
                }
            }
        }
        let token = table.token();
        // SAFETY: `address` is `offset` bytes into the persistent mapping of
        // the buffer's allocation, which holds at least `desc.size` bytes, and
        // `map` checked `offset + size <= desc.size`. The memory is device
        // memory, not a Rust value. It stays mapped until the matching unmap:
        // a destroy while mapped is deferred to it, and the range borrows the
        // host, which releases buffers only in `Drop`. `map` refuses a second
        // window, so the range is the only one, and it carries this host's
        // token, which `BufferTable::unmap` checks.
        Ok(unsafe { MappedRange::new(buffer, offset, size, address as usize, token) })
    }

    fn unmap_buffer(&self, range: MappedRange<'_>) {
        // Coherent memory: the writes are already visible to the device and
        // device writes to the host, so the unmap is bookkeeping.
        let released = {
            let mut buffers = self.buffers_write();
            if let Ok(vk_buf) = buffers.payload(range.buffer()) {
                if let Some(heap) = vk_buf.placed_heap.as_ref() {
                    if !heap.host_coherent {
                        let flush_range = placed::mapped_memory_range(
                            heap.memory,
                            vk_buf.inner.allocation.offset + range.offset(),
                            range.len(),
                            heap.size,
                            self.context.limits.non_coherent_atom_size,
                        );
                        let _ = unsafe {
                            self.context
                                .device
                                .flush_mapped_memory_ranges(&[flush_range])
                        };
                    }
                }
            }
            let released = buffers.unmap(&range);
            if released.is_some() {
                self.bump_buf_destroy_epoch();
            }
            released
        };
        if let Some(buffer) = released {
            self.release_buffer(buffer);
        }
    }

    // ── textures and views ───────────────────────────────────────────────────

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        let spec = self.prepare_image_spec(desc, vk::ImageCreateFlags::empty())?;
        let mut create_list = image_format_list(spec.view_formats.as_ref());
        let info = vk::ImageCreateInfo::default()
            .flags(spec.flags)
            .image_type(spec.ty)
            .format(spec.format)
            .extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: desc.depth,
            })
            .mip_levels(desc.mip_levels)
            .array_layers(desc.array_layers)
            .samples(vk::SampleCountFlags::from_raw(desc.sample_count))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let info = if spec.view_formats.is_some() {
            info.push_next(&mut create_list)
        } else {
            info
        };
        let device = &self.context.device;
        let image = unsafe { device.create_image(&info, None) }.map_err(vk_error)?;
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let kind = memory_kind(desc.memory);
        let allocation = match self
            .allocator
            .allocate(requirements, kind, Placement::Optimal)
        {
            Ok(allocation) => allocation,
            Err(error) => {
                unsafe { device.destroy_image(image, None) };
                return Err(allocation_error(&error));
            }
        };
        let bound =
            unsafe { device.bind_image_memory(image, allocation.memory, allocation.offset) };
        let texture = VkTexture {
            image,
            allocation: Some(allocation),
            placed_heap: None,
        };
        let state = bound
            .map_err(vk_error)
            .and_then(|()| texture_state(desc.initial_state, desc));
        match state {
            Ok(state) => Ok(self.insert_texture(desc, texture, state)),
            Err(error) => {
                self.release_texture(texture);
                Err(error)
            }
        }
    }

    fn destroy_texture(&self, texture: TextureId) {
        let mut submission = self.submission();
        // (#62) A queued transition of this image must reach the queue before
        // the image goes, or never reach it. When the flush fails, the
        // transition is dropped here instead: the image then retires against
        // its pending `ready` (a leak until the host drops, never a use after
        // free), and no later flush records a barrier on it.
        let _ = self.flush_transitions(&mut submission);
        submission
            .pending_transitions
            .retain(|pending| pending.texture != texture);
        let completed = self.completed(&submission);
        let (image, views) = {
            let mut textures = self.textures_write();
            let out = textures.destroy(texture, completed);
            self.bump_destroy_epoch();
            out
        };
        for view in views.iter().flat_map(VkView::views) {
            unsafe { self.context.device.destroy_image_view(view, None) };
        }
        if let Some(image) = image {
            self.release_texture(image);
        }
        self.release_due(submission, completed);
        // (#168, #210) Each view's image and storage slots go with it, once no
        // submission made so far can read them.
        self.retire_slots(views.iter().flat_map(|view| {
            view.slot
                .map(SetSlot::Image)
                .into_iter()
                .chain(view.storage_slot.map(SetSlot::StorageImage))
                .chain(view.storage_slot_r64.map(SetSlot::StorageImage))
        }));
    }

    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.textures_read().desc(texture)
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        let (view, usage) = {
            let textures = self.textures_read();
            let (view_type, aspect) = check_view(desc, |id| textures.desc(id), self.cube_arrays)?;
            let texture = textures.get(desc.texture)?;
            if texture.swapchain {
                check_swapchain_view(texture.desc.format, desc.format)?;
            }
            // An `A8Unorm` view has the format its texture's path stores, so no
            // image has views of both paths (RFC 0011 section 6.2).
            let format = view_vk_format(&texture.desc, desc.format, &self.features.a8)?;
            // A format different from the image's storage format is format
            // reinterpretation; portability subset drivers may forbid it.
            let storage_format = check_texture_desc_with_portability(
                &texture.desc,
                &self.features,
                &self.context.features.portability_subset,
            )?;
            if format != storage_format
                && !self
                    .context
                    .features
                    .portability_subset
                    .allows_image_view_format_reinterpretation()
            {
                return Err(GpuError::Unsupported("image view format reinterpretation"));
            }
            if texture.desc.format == Format::R32Uint && desc.format == Format::R9G9B9E5Ufloat {
                let rgb9e5_features = self.format_features(vk::Format::E5B9G9R9_UFLOAT_PACK32);
                if !rgb9e5_view_partner_supported(rgb9e5_features) {
                    return Err(rgb9e5_view_partner_refusal(rgb9e5_features));
                }
            }
            // A view of the sRGB/linear partner keeps only the usages its format
            // supports (storage, typically, is linear only); a reinterpreted
            // `R9G9B9E5Ufloat` view over `R32Uint` also strips `STORAGE` and
            // `COLOR_ATTACHMENT` across all drivers.
            let features = self.format_features(format);
            let usage = view_usage_for(
                texture.desc.format,
                desc.format,
                image_usage(texture.desc.usage),
                features,
            );
            if usage.is_empty() {
                return Err(GpuError::Unsupported("view format"));
            }
            let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(usage);
            let range = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: desc.base_mip,
                level_count: desc.mip_count,
                base_array_layer: desc.base_layer,
                layer_count: desc.layer_count,
            };
            let info = vk::ImageViewCreateInfo::default()
                .image(texture.payload.image)
                .view_type(view_type)
                .format(format)
                .subresource_range(range)
                .push_next(&mut usage_info);
            // Hold only the shared read lock across `vkCreateImageView` so concurrent
            // readers are never blocked while the image remains guaranteed live.
            let view =
                unsafe { self.context.device.create_image_view(&info, None) }.map_err(vk_error)?;
            (view, usage)
        };
        let payload = VkView {
            view,
            usage,
            slot: None,
            storage_slot: None,
            slot_view: None,
            r64_view: None,
            storage_slot_r64: None,
        };
        let mut textures = self.textures_write();
        if textures.get(desc.texture).is_err() {
            drop(textures);
            unsafe { self.context.device.destroy_image_view(view, None) };
            return Err(GpuError::InvalidHandle);
        }
        Ok(textures.insert_view(*desc, payload))
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        // The texture lock is released before `retire_slots` takes the
        // submission lock, which comes first in the lock order.
        let destroyed = {
            let mut textures = self.textures_write();
            let out = textures.destroy_view(view);
            self.bump_destroy_epoch();
            out
        };
        if let Some(view) = destroyed {
            for owned in view.views() {
                unsafe { self.context.device.destroy_image_view(owned, None) };
            }
            // (#168, #210) The view's image and storage slots go with it.
            self.retire_slots(
                view.slot
                    .map(SetSlot::Image)
                    .into_iter()
                    .chain(view.storage_slot.map(SetSlot::StorageImage))
                    .chain(view.storage_slot_r64.map(SetSlot::StorageImage)),
            );
        }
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
        // Every row is checked before a sampler or the S# table exists.
        let layout = root_layout(desc, self.max_push_dwords)?;
        let descs: Vec<SamplerDescEx> = desc
            .static_samplers
            .iter()
            .map(|sampler| SamplerDescEx::from_legacy(&sampler.desc))
            .collect();
        self.insert_signature(layout, &descs)
    }

    fn create_root_signature_ex(
        &self,
        desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        if !self.features.extended_samplers {
            return Err(GpuError::Unsupported("extended samplers"));
        }
        let layout = root_layout_ex(desc, self.max_push_dwords)?;
        let descs: Vec<SamplerDescEx> = desc
            .static_samplers
            .iter()
            .map(|sampler| sampler.desc)
            .collect();
        self.insert_signature(layout, &descs)
    }

    fn destroy_root_signature(&self, signature: RootSignatureId) {
        let submission = self.submission();
        let completed = self.completed(&submission);
        let last = submission.timeline.value();
        let released = {
            let mut roots = self.roots_write();
            let out = roots.destroy_signature(signature, last, completed);
            self.bump_destroy_epoch();
            out
        };
        self.release_due(submission, completed);
        if let Some(item) = released {
            self.release_root(item);
        }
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
        let wall_t0 = self.metrics.start_timer();
        let result = (|| {
            let base = &desc.base;
            check_graphics_ex(desc, &self.graphics_caps)?;
            check_graphics_subgroup_size_arg(desc.vertex_subgroup_size)?;
            check_graphics_subgroup_size_arg(desc.fragment_subgroup_size)?;
            let layout = self.signature_layout(base.root_signature)?;
            let (vertex, fragment) = (spirv(&base.vertex)?, spirv(&base.fragment)?);
            let vertex_module =
                self.module_cache
                    .scan_with_metrics(MetricStage::Vertex, vertex, &self.metrics)?;
            let fragment_module = self.module_cache.scan_with_metrics(
                MetricStage::Fragment,
                fragment,
                &self.metrics,
            )?;
            vertex_module.check(
                VERTEX_MODEL,
                base.vertex.entry_point,
                &layout,
                &self.subgroup_caps,
            )?;
            vertex_module.check_image_caps(
                self.cube_arrays,
                self.gather_extended,
                self.min_lod,
                self.context.features.shader_image_int64_atomics,
                self.context
                    .features
                    .shader_storage_image_read_without_format,
            )?;
            vertex_module.check_position_output_caps(
                VERTEX_MODEL,
                base.vertex.entry_point,
                &self.graphics_caps,
            )?;
            let vertex_plan = match desc.vertex_subgroup_size {
                Some(width) => Some(check_graphics_subgroup_size(
                    vk::ShaderStageFlags::VERTEX,
                    width,
                    vertex_module.subgroup_size_ops(),
                    &self.subgroup_caps,
                )?),
                None => None,
            };
            let first = FirstStage::Vertex {
                words: vertex,
                entry_point: base.vertex.entry_point,
                subgroup_size: vertex_plan,
            };
            let payload = self.graphics_payload(
                desc,
                &layout,
                first,
                vertex_module.texture_set,
                &fragment_module,
                fragment,
                desc.fragment_subgroup_size,
            )?;
            Ok(self.roots_write().graphics.insert(Pipeline {
                payload,
                signature: base.root_signature,
                layout,
            }))
        })();
        let wall_ns = u64::try_from(wall_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.metrics
            .record_logical_graphics(result.is_ok(), wall_ns);
        result
    }

    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        let submission = self.submission();
        let completed = self.completed(&submission);
        let last = submission.timeline.value();
        let released = {
            let mut roots = self.roots_write();
            let out = roots.destroy_graphics(pipeline, last, completed);
            self.bump_destroy_epoch();
            out
        };
        self.release_due(submission, completed);
        if let Some(item) = released {
            self.release_root(item);
        }
    }

    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        let wall_t0 = self.metrics.start_timer();
        let result = (|| {
            check_compute(desc)?;
            let layout = self.signature_layout(desc.root_signature)?;
            let words = spirv(&desc.shader)?;
            let module =
                self.module_cache
                    .scan_with_metrics(MetricStage::Compute, words, &self.metrics)?;
            module.check(
                COMPUTE_MODEL,
                desc.shader.entry_point,
                &layout,
                &self.subgroup_caps,
            )?;
            module.check_image_caps(
                self.cube_arrays,
                self.gather_extended,
                self.min_lod,
                self.context.features.shader_image_int64_atomics,
                self.context
                    .features
                    .shader_storage_image_read_without_format,
            )?;
            module.check_position_output_caps(
                COMPUTE_MODEL,
                desc.shader.entry_point,
                &self.graphics_caps,
            )?;
            let subgroup_plan = match desc.subgroup_size {
                Some(width) => {
                    let local_size = module.local_size(COMPUTE_MODEL, desc.shader.entry_point);
                    Some(check_compute_subgroup_size(
                        width,
                        local_size,
                        module.subgroup_size_ops(),
                        &self.subgroup_caps,
                    )?)
                }
                None => None,
            };
            let set = self.set_layout(module.texture_set)?;
            let payload = create_compute(
                &self.context.device,
                self.pipeline_cache,
                &self.pipeline_layouts,
                self.context.features.pipeline_stages(),
                words,
                desc.shader.entry_point,
                4 * layout.push_dwords(),
                set,
                self.context.features.descriptor_buffer,
                subgroup_plan,
                Some(&self.metrics),
                Some(&self.shader_module_cache),
            )?;
            Ok(self.roots_write().compute.insert(Pipeline {
                payload,
                signature: desc.root_signature,
                layout,
            }))
        })();
        let wall_ns = u64::try_from(wall_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.metrics.record_logical_compute(result.is_ok(), wall_ns);
        result
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        let submission = self.submission();
        let completed = self.completed(&submission);
        let last = submission.timeline.value();
        let released = {
            let mut roots = self.roots_write();
            let out = roots.destroy_compute(pipeline, last, completed);
            self.bump_destroy_epoch();
            out
        };
        self.release_due(submission, completed);
        if let Some(item) = released {
            self.release_root(item);
        }
    }

    // ── mesh shaders (RFC 0014 H3) ──────────────────────────────────────────

    fn create_mesh_pipeline(&self, desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        self.create_mesh_pipeline_ex(&MeshPipelineDescEx::new(*desc))
    }

    fn create_mesh_pipeline_ex(
        &self,
        desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let wall_t0 = self.metrics.start_timer();
        let result = (|| {
            // Section 7.3 rows 1 to 8, device-free and in order.
            let (mesh_module, _, mesh_subgroup_plan) = mesh::check_mesh_stage_with_cache(
                desc,
                &self.context.features.mesh,
                &self.subgroup_caps,
                Some(&self.module_cache),
                Some(&self.metrics),
            )?;
            let base = &desc.base;
            // `MockHost`'s rows for a graphics pipeline's remaining description.
            if base.fragment.code.is_empty() {
                return Err(GpuError::InvalidArgument("empty shader"));
            }
            check_render_target_slots(base.render_targets, desc.render_target_slots, true)?;
            let slots = effective_render_targets(base.render_targets, desc.render_target_slots);
            check_pass_shape_slots(base.sample_count, &slots, base.depth_format)?;
            check_stencil_format(base.depth_format, &base.depth)?;
            check_depth_bounds_format(base.depth_format, &base.depth)?;
            check_depth_bias(desc.depth_bias, self.graphics_caps.depth_bias_clamp)?;
            check_graphics_subgroup_size_arg(desc.fragment_subgroup_size)?;
            let layout = self.signature_layout(base.root_signature)?;
            let (words, fragment) = (spirv(&base.mesh)?, spirv(&base.fragment)?);
            mesh_module.check(
                MESH_MODEL,
                base.mesh.entry_point,
                &layout,
                &self.subgroup_caps,
            )?;
            mesh_module.check_image_caps(
                self.cube_arrays,
                self.gather_extended,
                self.min_lod,
                self.context.features.shader_image_int64_atomics,
                self.context
                    .features
                    .shader_storage_image_read_without_format,
            )?;
            mesh_module.check_position_output_caps(
                MESH_MODEL,
                base.mesh.entry_point,
                &self.graphics_caps,
            )?;
            let fragment_module = self.module_cache.scan_with_metrics(
                MetricStage::Fragment,
                fragment,
                &self.metrics,
            )?;
            // Row 9: the fragment stage's own checks, those of a vertex pipeline.
            let first = FirstStage::Mesh {
                words,
                entry_point: base.mesh.entry_point,
                subgroup_size: mesh_subgroup_plan,
            };
            let as_gfx = mesh::as_graphics_ex(desc);
            let payload = self.graphics_payload(
                &as_gfx,
                &layout,
                first,
                mesh_module.texture_set,
                &fragment_module,
                fragment,
                desc.fragment_subgroup_size,
            )?;
            Ok(self.roots_write().graphics.insert(Pipeline {
                payload,
                signature: base.root_signature,
                layout,
            }))
        })();
        let wall_ns = u64::try_from(wall_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.metrics.record_logical_mesh(result.is_ok(), wall_ns);
        result
    }

    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.record_draw(list, Draw::Mesh(args))
    }

    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.record_draw_indirect(list, IndirectDraw::Mesh, args)
    }

    // ── stencil reference ────────────────────────────────────────────────────

    fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
        // Recorded by the draw of a stencil pipeline that reads it, like the
        // vertex and index bindings: it is list state until then, and the
        // draw sets it before every stencil draw because the list owns the value.
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        entry.list.draw.stencil_reference = reference;
        Ok(())
    }

    // ── depth bounds ─────────────────────────────────────────────────────────

    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        // A host without the feature answers the capability's name for
        // every call, as the default method does (RFC 0009 section 2.3):
        // `Features::depth_bounds` is false exactly there.
        if !self.context.features.depth_bounds {
            return Err(GpuError::Unsupported("depth bounds"));
        }
        // Recorded by the draw of a bounds pipeline that reads it, like the
        // stencil reference: it is list state until then, and the draw sets
        // it before every bounds draw because the list owns the value.
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        check_depth_bounds_range(min_depth, max_depth)?;
        entry.list.draw.depth_bounds = (min_depth, max_depth);
        Ok(())
    }

    fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        entry.list.draw.blend_factor = factor;
        Ok(())
    }

    // ── command lists ────────────────────────────────────────────────────────

    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        // Every kind records barriers and copies; the kind decides which
        // pipelines it binds and whether it takes root bindings.
        let vk_list = self.create_vk_list()?;
        let entry = Arc::new(Mutex::new(VkListEntry {
            list: List::new(vk_list, kind),
            staging: Vec::new(),
            destroyed: false,
        }));
        Ok(self.lists_write().insert(entry))
    }

    fn destroy_command_list(&self, list: CommandListId) {
        let mut submission = self.submission();
        let removed = self.lists_write().remove(list);
        let (released, stale) = match removed {
            Some(entry_arc) => {
                let mut entry = lock_list(&entry_arc);
                entry.destroyed = true;
                let stale = std::mem::take(&mut entry.staging);
                let submitted = entry.list.submitted;
                let completed = if submitted == 0 {
                    0
                } else {
                    let cached = self.last_completed.load(Ordering::Acquire);
                    if submitted <= cached {
                        cached
                    } else {
                        self.completed(&submission)
                    }
                };
                let released = if submitted > completed {
                    submission
                        .commands
                        .retire(submitted, Retired::List(entry.list.payload));
                    None
                } else {
                    Some(entry.list.payload)
                };
                (released, stale)
            }
            None => (None, Vec::new()),
        };
        drop(submission);
        for buffer in stale {
            self.allocator.destroy_buffer(buffer);
        }
        if let Some(list) = released {
            self.release(Retired::List(list));
        }
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        // Never blocks: a pool its last submission may still read is neither
        // reset nor destroyed here. Runs outside `self.submission()` so
        // concurrent recording threads never contend with queue submit/present.
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let submitted = entry.list.submitted;
        let completed = if submitted == 0 {
            0
        } else {
            let cached = self.last_completed.load(Ordering::Acquire);
            if submitted <= cached {
                cached
            } else {
                self.poll_timeline_completed()
            }
        };
        let fresh = match entry.list.to_begin(completed)? {
            Begin::Reuse(vk_list) => {
                unsafe {
                    device.reset_command_pool(vk_list.pool, vk::CommandPoolResetFlags::empty())
                }
                .map_err(vk_error)?;
                begin_recording(device, vk_list.cmd)?;
                None
            }
            // `begun` retires the old pool against that submission.
            Begin::Fresh => {
                let vk_list = self.create_vk_list()?;
                if let Err(error) = begin_recording(device, vk_list.cmd) {
                    // Never submitted, so it can go at once.
                    self.release(Retired::List(vk_list));
                    return Err(error);
                }
                Some(vk_list)
            }
        };
        let retire = entry.list.begun(fresh);
        // The new recording discards the old one's, which no submission ran.
        let stale = std::mem::take(&mut entry.staging);
        drop(entry);
        if let Some((submitted, old)) = retire {
            self.submission()
                .commands
                .retire(submitted, Retired::List(old));
        }
        for buffer in stale {
            self.allocator.destroy_buffer(buffer);
        }
        Ok(())
    }

    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.draw.active_query.is_some() {
            return Err(GpuError::InvalidArgument("query is still active"));
        }
        if entry.list.in_pass() {
            return Err(PASS_STILL_OPEN);
        }
        // A fence wait then orders a readback map or the next list with no
        // barrier of the caller's.
        record_visible(device, vk_list.cmd);
        let ended = unsafe { device.end_command_buffer(vk_list.cmd) };
        entry.list.ended(ended.is_ok());
        ended.map_err(vk_error)
    }

    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        entry.list.reset();
        // The discarded recording was never submitted.
        let stale = std::mem::take(&mut entry.staging);
        drop(entry);
        for buffer in stale {
            self.allocator.destroy_buffer(buffer);
        }
        Ok(())
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if barriers.is_empty() {
            return Ok(());
        }
        let has_buf = barriers
            .iter()
            .any(|b| matches!(b.target, gantry_host_api::command::BarrierTarget::Buffer(_)));
        let has_tex = barriers.iter().any(|b| {
            matches!(
                b.target,
                gantry_host_api::command::BarrierTarget::Texture { .. }
            )
        });
        let buffers = has_buf.then(|| self.buffers_read());
        let textures = has_tex.then(|| self.textures_read());
        // The whole batch is checked before any of it is recorded.
        let checked = check_barriers_with_separate(
            barriers,
            |buffer| buffers.as_ref().expect("buffer guard").desc(buffer),
            |texture| textures.as_ref().expect("texture guard").desc(texture),
            self.context.features.separate_depth_stencil_layouts,
        )?;
        // Without dynamic-rendering local read, Vulkan allows no barrier
        // inside a rendering instance; an empty batch records nothing.
        if !checked.is_empty() && entry.list.in_pass() {
            return Err(GpuError::Unsupported("barrier inside a render pass"));
        }
        // One vkCmdPipelineBarrier2 with repeated transitions merged, split
        // only where a texture window overlaps a different queued one, so the
        // batch keeps D3D12's in-order meaning; an empty batch records
        // nothing.
        let mut batch = Barriers::new();
        for barrier in &checked {
            match *barrier {
                Checked::Buffer(buffer, before, after) => {
                    let buffer = buffers
                        .as_ref()
                        .expect("buffer guard")
                        .payload(buffer)?
                        .buffer;
                    batch.transition_buffer(buffer, before, after);
                }
                Checked::Texture(texture) => {
                    let tex_entry = textures
                        .as_ref()
                        .expect("texture guard")
                        .get(texture.texture)?;
                    let image = tex_entry.payload.image;
                    // (#165) `Present` and `Common` name PRESENT_SRC_KHR on a
                    // swapchain image.
                    let texture = if tex_entry.swapchain {
                        presentable(texture)
                    } else {
                        texture
                    };
                    if batch.overlaps_pending_aspect(image, texture.aspect, texture.window) {
                        batch.record(device, vk_list.cmd);
                    }
                    let (window, before) = (texture.window, texture.before);
                    batch.transition_window(image, texture.aspect, window, before, texture.after);
                }
            }
        }
        batch.record(device, vk_list.cmd);
        let used: Vec<Used> = checked.iter().map(Checked::used).collect();
        entry.list.uses(&used);
        Ok(())
    }

    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let buffers = self.buffers_read();
        check_copy(copy, |buffer| buffers.desc(buffer))?;
        let region = vk::BufferCopy {
            src_offset: copy.src.offset,
            dst_offset: copy.dst_offset,
            size: copy.src.size,
        };
        record_buffer_copy(
            &self.context.device,
            vk_list.cmd,
            buffers.payload(copy.src.buffer)?,
            buffers.payload(copy.dst_buffer)?,
            &[region],
        )
        // `check_copy` already applied the recorder's range and overlap rules.
        .map_err(|_| GpuError::InvalidArgument("buffer copy"))?;
        let used = [copy.src.buffer.into(), copy.dst_buffer.into()];
        entry.list.uses(&used);
        Ok(())
    }

    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let textures = self.textures_read();
        let regions = check_texture_copy(copy, |texture| textures.desc(texture))?;
        let (src_desc, dst_desc) = (
            textures.desc(copy.src.texture)?,
            textures.desc(copy.dst.texture)?,
        );
        let src = textures.get(copy.src.texture)?.payload.image;
        let dst = textures.get(copy.dst.texture)?.payload.image;
        let (src_layout, dst_layout) = (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let device = &self.context.device;
        let staging_plan = if a8::crosses_paths(&src_desc, &dst_desc, &self.features.a8) {
            Some(a8::staging_plan(&regions))
        } else {
            block_staging_plan(&src_desc, &dst_desc, &regions)
        };
        if let Some(plan) = staging_plan {
            let staging = self
                .allocator
                .create_buffer(
                    plan.size,
                    vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                    MemoryKind::Device,
                )
                .map_err(|error| allocation_error(&error))?;
            let (out, back): (Vec<_>, Vec<_>) = plan.regions.into_iter().unzip();
            let barrier = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(staging.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            unsafe {
                device.cmd_copy_image_to_buffer(vk_list.cmd, src, src_layout, staging.buffer, &out);
                device.cmd_pipeline_barrier2(
                    vk_list.cmd,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&[barrier]),
                );
                device.cmd_copy_buffer_to_image(
                    vk_list.cmd,
                    staging.buffer,
                    dst,
                    dst_layout,
                    &back,
                );
            }
            entry.staging.push(staging);
        } else {
            unsafe {
                device.cmd_copy_image(vk_list.cmd, src, src_layout, dst, dst_layout, &regions)
            };
        }
        let used = [copy.src.texture.into(), copy.dst.texture.into()];
        entry.list.uses(&used);
        Ok(())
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
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        if entry.list.draw.pass.is_some() {
            return Err(GpuError::InvalidArgument("render pass already active"));
        }
        let textures = self.textures_read();
        let plan = pass_plan_ex(desc, &self.draw_caps, |view| attached(&textures, view))?;
        let mut used = Vec::new();
        let mut color_views: Vec<Option<(vk::ImageView, TextureDesc)>> =
            Vec::with_capacity(desc.colors.len());
        let mut color_descs: Vec<Option<TextureDesc>> = Vec::with_capacity(desc.colors.len());
        for slot in desc.colors {
            let Some(color) = slot else {
                color_views.push(None);
                color_descs.push(None);
                continue;
            };
            let (view_desc, payload) = textures.view(color.view)?;
            let tex_desc = textures.desc(view_desc.texture)?;
            used.extend([Used::View(color.view), Used::Texture(view_desc.texture)]);
            color_views.push(Some((payload.view, tex_desc)));
            color_descs.push(Some(tex_desc));
        }
        let depth_view = match desc.depth {
            Some(depth) => {
                let (view_desc, payload) = textures.view(depth.view)?;
                used.extend([Used::View(depth.view), Used::Texture(view_desc.texture)]);
                Some(payload.view)
            }
            None => None,
        };
        let color_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let colors: Vec<_> = desc
            .colors
            .iter()
            .zip(&plan.colors)
            .zip(&color_views)
            .zip(&plan.pass.colors)
            .map(|(((slot, ops), view_and_desc), &format)| {
                if let (Some(color), Some(ops), Some((view, texture)), Some(format)) =
                    (slot, ops, view_and_desc, format)
                {
                    let value = vk::ClearValue {
                        color: self.color_clear(texture, format, color.clear),
                    };
                    attachment(*view, color_layout, *ops, value)
                } else {
                    vk::RenderingAttachmentInfo::default()
                }
            })
            .collect();
        let (depth_layout, stencil_layout) = if self.context.features.separate_depth_stencil_layouts
        {
            (
                if plan.depth_read_only {
                    vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
                },
                if plan.stencil_read_only {
                    vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL
                },
            )
        } else {
            let layout = if plan.depth_read_only {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            (layout, layout)
        };
        let depth = match (&desc.depth, plan.depth, depth_view) {
            (Some(depth), Some((depth_ops, stencil_ops)), Some(view)) => {
                let value = depth_clear(depth.clear_depth, depth.clear_stencil);
                let stencil = stencil_ops.map(|ops| attachment(view, stencil_layout, ops, value));
                Some((attachment(view, depth_layout, depth_ops, value), stencil))
            }
            _ => None,
        };
        let area = plan.area;
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D {
                    x: area.x as i32,
                    y: area.y as i32,
                },
                extent: vk::Extent2D {
                    width: area.width,
                    height: area.height,
                },
            })
            .layer_count(plan.layers)
            .color_attachments(&colors);
        if let Some((depth, stencil)) = &depth {
            info = info.depth_attachment(depth);
            if let Some(stencil) = stencil {
                info = info.stencil_attachment(stencil);
            }
        }
        begin_rendering(device, vk_list.cmd, &info);
        entry.list.draw.a8_paths =
            a8::pass_paths_slots(color_descs.iter().map(Option::as_ref), &self.features.a8);
        entry.list.draw.pass = Some(plan.pass);
        entry.list.uses(&used);
        Ok(())
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        if entry.list.draw.active_query.is_some_and(|q| q.in_pass) {
            return Err(GpuError::InvalidArgument(
                "query is still active inside render pass",
            ));
        }
        if entry.list.draw.pass.take().is_none() {
            return Err(GpuError::InvalidArgument("no render pass is active"));
        }
        unsafe { self.context.device.cmd_end_rendering(vk_list.cmd) };
        Ok(())
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        let viewports = vk_viewports(viewports, &self.draw_caps)?;
        // No viewport sets nothing: Vulkan's count must be at least one.
        if viewports.is_empty() {
            return Ok(());
        }
        let device = &self.context.device;
        unsafe { device.cmd_set_viewport_with_count(vk_list.cmd, &viewports) };
        entry.list.draw.viewports = viewports.len() as u32;
        Ok(())
    }

    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        let scissors = vk_scissors(scissors, &self.draw_caps)?;
        if scissors.is_empty() {
            return Ok(());
        }
        let device = &self.context.device;
        unsafe { device.cmd_set_scissor_with_count(vk_list.cmd, &scissors) };
        entry.list.draw.scissors = scissors.len() as u32;
        Ok(())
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
        // Recorded by the draw that reads a slot, with its stride.
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        let buffers = self.buffers_read();
        let max_slots = self.features.max_vertex_buffers;
        check_vertex_buffers(
            first_slot,
            views,
            max_slots,
            self.draw_caps.max_vertex_stride,
            self.draw_caps.min_vertex_stride_alignment,
            |buffer| buffers.desc(buffer),
        )?;
        entry
            .list
            .draw
            .set_vertex_buffers(first_slot, views, max_slots)
    }

    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        // Recorded by the indexed draw that reads it.
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        let buffers = self.buffers_read();
        check_index_buffer(&view, |buffer| buffers.desc(buffer))?;
        entry.list.draw.index = Some(view);
        Ok(())
    }

    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.record_draw(list, Draw::Plain(args))
    }

    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.record_draw(list, Draw::Indexed(args))
    }

    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Compute {
            return Err(WRONG_KIND);
        }
        let roots_guard = self.roots_read();
        let roots = &*roots_guard;
        let root = &entry.list.root;
        let reads = check_dispatch(
            root.bound.as_ref(),
            |id| Ok(roots.compute.get(id)?.payload.texture_set),
            args,
            self.draw_caps.max_dispatch,
        )?;
        let set = self.set_binding(reads, roots, root.bound.as_ref())?;
        let device = &self.context.device;
        if let Some((binder, layout)) = set {
            binder.bind(device, vk_list.cmd, vk::PipelineBindPoint::COMPUTE, layout);
        }
        unsafe { device.cmd_dispatch(vk_list.cmd, args.x, args.y, args.z) };
        Ok(())
    }

    // ── fences and submission ────────────────────────────────────────────────

    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        let semaphore =
            timeline_semaphore(&self.context.device, initial_value).map_err(vk_error)?;
        Ok(self.fences_write().create_fence(semaphore, initial_value))
    }

    fn destroy_fence(&self, fence: FenceId) {
        // `submission` first (the lock order), so the retire decision sees
        // every submission made so far.
        let mut submission = self.submission();
        let completed = self.completed(&submission);
        let removed = self.fences_write().destroy_fence(fence);
        let released = submission.commands.release_fence(removed, completed);
        drop(submission);
        if let Some(semaphore) = released {
            self.release(Retired::Fence(semaphore));
        }
    }

    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        // Only the semaphore handle is copied out of the registry; the query
        // runs without it, as `timeline_semaphore`'s lock-free query does.
        let semaphore = self.fences_read().fence(fence)?;
        unsafe { self.context.device.get_semaphore_counter_value(semaphore) }
            .map_err(|e| self.map_vk_error("fence_value", e))
    }

    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        let device = &self.context.device;
        if desc.is_empty() {
            return Err(GpuError::InvalidArgument("empty submission"));
        }
        for (index, list) in desc.command_lists.iter().enumerate() {
            if desc.command_lists[..index].contains(list) {
                // A one-time-submit command buffer runs once per submission.
                return Err(GpuError::InvalidArgument(
                    "duplicate command list in submission",
                ));
            }
        }
        let mut submission = self.submission();
        let arcs: Vec<(CommandListId, Arc<Mutex<VkListEntry>>)> = {
            let lists = self.lists_read();
            desc.command_lists
                .iter()
                .map(|&id| Ok((id, Arc::clone(lists.get(id)?))))
                .collect::<GpuResult<_>>()?
        };
        let mut lock_order: Vec<usize> = (0..arcs.len()).collect();
        lock_order.sort_unstable_by_key(|&i| arcs[i].0.index());
        let mut guards_by_pos: Vec<Option<MutexGuard<'_, VkListEntry>>> =
            (0..arcs.len()).map(|_| None).collect();
        for pos in lock_order {
            guards_by_pos[pos] = Some(lock_list(&arcs[pos].1));
        }
        let mut guards: Vec<MutexGuard<'_, VkListEntry>> = guards_by_pos
            .into_iter()
            .map(|g| g.expect("every list locked"))
            .collect();
        let tables = self.read_tables();
        let mut plan_lists = Vec::with_capacity(guards.len());
        for guard in &guards {
            if guard.list.state != ListState::Ready {
                return Err(GpuError::InvalidArgument("command list is not closed"));
            }
            guard
                .list
                .verify_used(tables.epochs, |used| tables.live(used))?;
            plan_lists.push(guard.list.payload);
        }
        let (wait, signal) = self.fences_read().plan_fences(
            desc,
            |semaphore| unsafe { device.get_semaphore_counter_value(semaphore) }.map_err(vk_error),
            self.max_fence_step,
        )?;
        drop(tables);
        // (#62) Every queued initial transition runs before this submission,
        // which may use any of those textures. A failure aborts the submit
        // before anything is marked submitted.
        self.flush_transitions(&mut submission)?;
        let semaphore_info = |semaphore, value| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(semaphore)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        };
        let waits: Vec<_> = wait
            .iter()
            .map(|&(semaphore, value)| semaphore_info(semaphore, value))
            .collect();
        // The host timeline's value is committed only after the submit
        // succeeds; otherwise a later wait for it would never return.
        let value = submission.timeline.next();
        let mut signals: Vec<_> = signal
            .iter()
            .map(|&(semaphore, value)| semaphore_info(semaphore, value))
            .collect();
        signals.push(semaphore_info(submission.timeline.semaphore(), value));
        let lists: Vec<_> = plan_lists
            .iter()
            .map(|list| vk::CommandBufferSubmitInfo::default().command_buffer(list.cmd))
            .collect();
        let info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(&lists)
            .signal_semaphore_infos(&signals);
        if let Err(err) = self.queue_submit(info) {
            return Err(self.map_vk_error("submit", err));
        }
        submission.timeline.commit(value);
        // (RFC 0011 section 6.7) Mark submitted and retire per-list staging.
        for guard in &mut guards {
            guard.list.mark_submitted(value);
            submission
                .staging_retired
                .extend(guard.staging.drain(..).map(|buffer| (value, buffer)));
        }
        drop(guards);
        self.fences_write().submitted_fences(desc, value);
        let completed = self.completed(&submission);
        self.release_due(submission, completed);
        Ok(())
    }

    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        // The registry lock is released before the wait, so another thread
        // can submit the signal this one waits for.
        let semaphore = self.fences_read().fence(fence)?;
        let semaphores = [semaphore];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        unsafe {
            self.context
                .device
                .wait_semaphores(&info, timeout_ns.unwrap_or(u64::MAX))
        }
        .map_err(|e| self.map_vk_error("wait_fence", e))
    }

    fn wait_idle(&self) -> GpuResult<()> {
        // vkDeviceWaitIdle synchronises every queue of the device, so it runs
        // under the queue lock, and under `submission` so no submission is
        // made meanwhile.
        let mut submission = self.submission();
        // (#62) Queued initial transitions are submitted work the wait covers.
        self.flush_transitions(&mut submission)?;
        if let Err(err) = self.device_idle() {
            return Err(self.map_vk_error("wait_idle", err));
        }
        // Every submission is made under this lock, so the wait covered each
        // one up to the last committed value; a submission made after the
        // lock is dropped is newer, and its objects stay retired.
        let completed = submission.timeline.value();
        self.last_completed.fetch_max(completed, Ordering::AcqRel);
        self.release_due(submission, completed);
        Ok(())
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
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let entry = lock_list_live(&entry_arc)?;
        // Rows 1 and 2: a stale or unknown list, and one not recording.
        let vk_list = self.recording_live(&entry.list)?;
        let in_pass = entry.list.in_pass();
        let kind = entry.list.kind;
        // Rows 3-6, whole slice first: nothing is recorded on a refusal.
        let plan = plan_global_barriers(kind, in_pass, barriers)?;
        // An empty slice and a call of no-ops record nothing. No resource
        // changes state: this is never a layout transition, and the list
        // remembers no resource.
        if plan.is_empty() {
            return Ok(());
        }
        let memory: Vec<_> = plan
            .iter()
            .map(|d| memory_barrier(d.src_stage, d.src_access, d.dst_stage, d.dst_access))
            .collect();
        unsafe {
            device.cmd_pipeline_barrier2(
                vk_list.cmd,
                &vk::DependencyInfo::default().memory_barriers(&memory),
            )
        };
        Ok(())
    }

    // ── indirect draws and dispatches (RFC 0009) ────────────────────────────

    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.record_draw_indirect(list, IndirectDraw::Plain, args)
    }

    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.record_draw_indirect(list, IndirectDraw::Indexed, args)
    }

    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Compute {
            return Err(WRONG_KIND);
        }
        if entry.list.draw.pass.is_some() {
            return Err(GpuError::InvalidArgument("dispatch inside a render pass"));
        }
        let roots_guard = self.roots_read();
        let buffers_guard = self.buffers_read();
        let roots = &*roots_guard;
        let buffers = &*buffers_guard;
        let root = &entry.list.root;
        let plan = check_dispatch_indirect(
            root.bound.as_ref(),
            |id| Ok(roots.compute.get(id)?.payload.texture_set),
            address,
            |addr| buffers.resolve_address(addr),
        )?;
        let buffer = buffers.payload(plan.buffer)?.buffer;
        let device = &self.context.device;
        let set = self.set_binding(plan.texture_set, roots, root.bound.as_ref())?;
        if let Some((binder, layout)) = set {
            binder.bind(device, vk_list.cmd, vk::PipelineBindPoint::COMPUTE, layout);
        }
        unsafe { device.cmd_dispatch_indirect(vk_list.cmd, buffer, plan.offset) };
        entry.list.uses(&[Used::Buffer(plan.buffer)]);
        Ok(())
    }

    fn dispatch_indirect_ex(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Compute {
            return Err(WRONG_KIND);
        }
        if entry.list.draw.pass.is_some() {
            return Err(GpuError::InvalidArgument("dispatch inside a render pass"));
        }
        let roots_guard = self.roots_read();
        let buffers_guard = self.buffers_read();
        let roots = &*roots_guard;
        let buffers = &*buffers_guard;
        let root = &entry.list.root;
        let plan = check_dispatch_indirect_ex(
            root.bound.as_ref(),
            |id| Ok(roots.compute.get(id)?.payload.texture_set),
            args,
            |addr| buffers.resolve_address(addr),
        )?;
        if plan.count == 0 {
            return Ok(());
        }
        let buffer = buffers.payload(plan.buffer)?.buffer;
        let mut used = vec![Used::Buffer(plan.buffer)];
        if let Some((cnt_id, _)) = plan.count_buffer {
            let _ = buffers.payload(cnt_id)?;
            used.push(Used::Buffer(cnt_id));
        }
        let set = self.set_binding(plan.texture_set, roots, root.bound.as_ref())?;
        let device = &self.context.device;
        if let Some(count_addr) = plan.count_address {
            let scratch_bytes =
                u64::from(plan.count) * u64::from(IndirectArgs::DISPATCH_RECORD_BYTES);
            let scratch = self
                .allocator
                .create_buffer(
                    scratch_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
                    MemoryKind::Device,
                )
                .map_err(|error| allocation_error(&error))?;
            let mut clamp_guard = self
                .clamp_dispatch
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if clamp_guard.is_none() {
                match ClampDispatchPipeline::create(
                    device,
                    self.pipeline_cache,
                    self.context.features.descriptor_buffer,
                    Some(&self.metrics),
                    Some(&self.shader_module_cache),
                ) {
                    Ok(pipe) => *clamp_guard = Some(pipe),
                    Err(error) => {
                        self.allocator.destroy_buffer(scratch);
                        return Err(error);
                    }
                }
            }
            let pre_barrier = [memory_barrier(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            )];
            unsafe {
                device.cmd_pipeline_barrier2(
                    vk_list.cmd,
                    &vk::DependencyInfo::default().memory_barriers(&pre_barrier),
                );
            }
            if let Some(clamp) = clamp_guard.as_ref() {
                clamp.record(
                    device,
                    vk_list.cmd,
                    count_addr,
                    args.address,
                    scratch.address,
                    plan.stride,
                    plan.count,
                );
            }
            drop(clamp_guard);
            let post_barrier = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(scratch.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe {
                device.cmd_pipeline_barrier2(
                    vk_list.cmd,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&post_barrier),
                );
            }
            if let Some(bound) = root.bound.as_ref() {
                let caller = &roots.pipeline(bound.pipeline)?.payload;
                unsafe {
                    device.cmd_bind_pipeline(
                        vk_list.cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        caller.pipeline,
                    );
                }
                push(
                    device,
                    vk_list.cmd,
                    caller.layout,
                    self.context.features.pipeline_stages(),
                    0,
                    &root.shadow,
                );
            }
            if let Some((binder, layout)) = set {
                binder.bind(device, vk_list.cmd, vk::PipelineBindPoint::COMPUTE, layout);
            }
            let packed_stride = u64::from(IndirectArgs::DISPATCH_RECORD_BYTES);
            for index in 0..plan.count {
                let offset = u64::from(index) * packed_stride;
                unsafe { device.cmd_dispatch_indirect(vk_list.cmd, scratch.buffer, offset) };
            }
            entry.staging.push(scratch);
        } else {
            if let Some((binder, layout)) = set {
                binder.bind(device, vk_list.cmd, vk::PipelineBindPoint::COMPUTE, layout);
            }
            for index in 0..plan.count {
                let offset = plan.offset + u64::from(index) * u64::from(plan.stride);
                unsafe { device.cmd_dispatch_indirect(vk_list.cmd, buffer, offset) };
            }
        }
        entry.list.uses(&used);
        Ok(())
    }

    // ── queries and timestamps (RFC 0009) ───────────────────────────────────

    fn create_query_heap(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        check_heap_desc(desc, self.features.queries, self.features.timestamps)?;
        let query_type = match desc.kind {
            QueryKind::Occlusion => vk::QueryType::OCCLUSION,
            QueryKind::Timestamp => vk::QueryType::TIMESTAMP,
            _ => return Err(GpuError::Unsupported("query kind")),
        };
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(query_type)
            .query_count(desc.count);
        let pool =
            unsafe { self.context.device.create_query_pool(&info, None) }.map_err(vk_error)?;
        Ok(self.queries_write().insert(*desc, pool))
    }

    fn destroy_query_heap(&self, heap: QueryHeapId) {
        let submission = self.submission();
        let completed = self.completed(&submission);
        let last = submission.timeline.value();
        let released = {
            let mut queries = self.queries_write();
            let out = queries.destroy(heap, last, completed);
            self.bump_destroy_epoch();
            out
        };
        self.release_due(submission, completed);
        if let Some(pool) = released {
            unsafe { self.context.device.destroy_query_pool(pool, None) };
        }
    }

    fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == CommandListKind::Copy {
            return Err(WRONG_KIND);
        }
        let queries = self.queries_read();
        let state = &entry.list.draw;
        let plan = check_reset(
            &queries,
            self.features.queries,
            self.features.timestamps,
            state.pass.is_some(),
            state.active_query,
            range,
        )?;
        if !plan.record {
            return Ok(());
        }
        let pool = queries.get(plan.heap)?.payload;
        unsafe {
            self.context
                .device
                .cmd_reset_query_pool(vk_list.cmd, pool, plan.first, plan.count);
        }
        entry.list.uses(&[Used::QueryHeap(plan.heap)]);
        Ok(())
    }

    fn begin_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        let queries = self.queries_read();
        let active = check_begin_query(
            &queries,
            self.features.queries,
            entry.list.draw.active_query,
            entry.list.draw.pass.is_some(),
            heap,
            index,
        )?;
        let pool = queries.get(heap)?.payload;
        unsafe {
            self.context.device.cmd_begin_query(
                vk_list.cmd,
                pool,
                index,
                vk::QueryControlFlags::PRECISE,
            );
        }
        entry.list.draw.active_query = Some(active);
        entry.list.uses(&[Used::QueryHeap(heap)]);
        Ok(())
    }

    fn end_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        let queries = self.queries_read();
        check_end_query(
            &queries,
            self.features.queries,
            entry.list.draw.active_query,
            entry.list.draw.pass.is_some(),
            heap,
            index,
        )?;
        let pool = queries.get(heap)?.payload;
        unsafe {
            self.context.device.cmd_end_query(vk_list.cmd, pool, index);
        }
        entry.list.draw.active_query = None;
        entry.list.uses(&[Used::QueryHeap(heap)]);
        Ok(())
    }

    fn resolve_queries(
        &self,
        list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == CommandListKind::Copy {
            return Err(WRONG_KIND);
        }
        let queries = self.queries_read();
        let buffers = self.buffers_read();
        let state = &entry.list.draw;
        let plan = check_resolve(
            &queries,
            self.features.queries,
            self.features.timestamps,
            state.pass.is_some(),
            state.active_query,
            range,
            destination,
            |addr| buffers.resolve_address(addr),
        )?;
        if !plan.record {
            return Ok(());
        }
        let pool = queries.get(plan.heap)?.payload;
        let dst_buffer = buffers.payload(plan.dst_buffer)?.buffer;
        unsafe {
            self.context.device.cmd_copy_query_pool_results(
                vk_list.cmd,
                pool,
                plan.first,
                plan.count,
                dst_buffer,
                plan.dst_offset,
                QueryRange::RESULT_BYTES,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
        }
        entry
            .list
            .uses(&[Used::QueryHeap(plan.heap), Used::Buffer(plan.dst_buffer)]);
        Ok(())
    }

    fn write_timestamp(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == CommandListKind::Copy {
            return Err(WRONG_KIND);
        }
        let queries = self.queries_read();
        check_write_timestamp(&queries, self.features.timestamps, heap, index)?;
        let pool = queries.get(heap)?.payload;
        unsafe {
            self.context.device.cmd_write_timestamp2(
                vk_list.cmd,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                pool,
                index,
            );
        }
        entry.list.uses(&[Used::QueryHeap(heap)]);
        Ok(())
    }

    // ── selective depth/stencil clears ──────────────────────────────────────

    fn clear_depth_stencil_planes(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == CommandListKind::Copy {
            return Err(WRONG_KIND);
        }
        let pass = entry.list.draw.pass.clone();
        let textures = self.textures_read();
        let found = attached(&textures, view)?;
        let plan =
            check_clear_depth_planes(&found, pass.as_ref(), depth, stencil, &self.draw_caps)?;
        if !plan.has_depth && !plan.has_stencil {
            return Ok(());
        }
        let image_view = textures.view(view)?.1.view;
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: plan.width,
                height: plan.height,
            },
        };
        let ops = Ops {
            load: vk::AttachmentLoadOp::CLEAR,
            store: vk::AttachmentStoreOp::STORE,
        };
        let (depth_layout, stencil_layout) = if self.context.features.separate_depth_stencil_layouts
        {
            (
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL,
            )
        } else {
            (
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            )
        };
        let clear_val = depth_clear(depth.unwrap_or(0.0), stencil.unwrap_or(0));
        let depth_att = attachment(image_view, depth_layout, ops, clear_val);
        let stencil_att = attachment(image_view, stencil_layout, ops, clear_val);
        let mut info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(plan.layers);
        if plan.has_depth {
            info = info.depth_attachment(&depth_att);
        }
        if plan.has_stencil {
            info = info.stencil_attachment(&stencil_att);
        }
        begin_rendering(device, vk_list.cmd, &info);
        unsafe { device.cmd_end_rendering(vk_list.cmd) };
        let used = [Used::View(view), Used::Texture(found.view.texture)];
        entry.list.uses(&used);
        Ok(())
    }

    // ── placed resources & aliased heaps (RFC 0021) ──────────────────────────

    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        check_buffer_desc(desc, self.features.max_buffer_bytes)?;
        let size = desc.size.max(1);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(buffer_usage(desc.usage) | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let device = &self.context.device;
        let buffer = unsafe { device.create_buffer(&info, None) }.map_err(vk_error)?;
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        unsafe { device.destroy_buffer(buffer, None) };
        let granularity = self.context.limits.buffer_image_granularity.max(1);
        Ok(MemoryRequirements {
            size: req.size,
            alignment: req.alignment.max(granularity).max(1),
        })
    }

    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        let spec = self.prepare_image_spec(desc, vk::ImageCreateFlags::ALIAS)?;
        let mut create_list = image_format_list(spec.view_formats.as_ref());
        let info = vk::ImageCreateInfo::default()
            .flags(spec.flags)
            .image_type(spec.ty)
            .format(spec.format)
            .extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: desc.depth,
            })
            .mip_levels(desc.mip_levels)
            .array_layers(desc.array_layers)
            .samples(vk::SampleCountFlags::from_raw(desc.sample_count))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let info = if spec.view_formats.is_some() {
            info.push_next(&mut create_list)
        } else {
            info
        };
        let device = &self.context.device;
        let image = unsafe { device.create_image(&info, None) }.map_err(vk_error)?;
        let req = unsafe { device.get_image_memory_requirements(image) };
        unsafe { device.destroy_image(image, None) };
        let granularity = self.context.limits.buffer_image_granularity.max(1);
        Ok(MemoryRequirements {
            size: req.size,
            alignment: req.alignment.max(granularity).max(1),
        })
    }

    fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        let mem = unsafe {
            self.context
                .instance
                .get_physical_device_memory_properties(self.context.pd)
        };
        let backing =
            placed::allocate_heap_backing(Arc::clone(&self.context.device), &mem, desc, true)?;
        Ok(self
            .placed_heaps
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .insert(backing))
    }

    fn destroy_heap(&self, heap: HeapId) {
        let _removed = self
            .placed_heaps
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .remove(heap);
    }

    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        let backing = Arc::clone(
            self.placed_heaps
                .read()
                .unwrap_or_else(|poison| poison.into_inner())
                .get(heap)?,
        );
        check_buffer_desc(desc, self.features.max_buffer_bytes)?;
        if desc.memory != backing.memory_class {
            return Err(GpuError::InvalidArgument(
                "placed buffer memory class mismatch",
            ));
        }
        let size = desc.size.max(1);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(buffer_usage(desc.usage) | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let device = &self.context.device;
        let vk_buf = unsafe { device.create_buffer(&info, None) }.map_err(vk_error)?;
        let req = unsafe { device.get_buffer_memory_requirements(vk_buf) };
        if backing.memory_type_index >= 32
            || (req.memory_type_bits >> backing.memory_type_index) & 1 == 0
        {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(GpuError::InvalidArgument(
                "placed buffer is incompatible with heap memory type",
            ));
        }
        let granularity = self.context.limits.buffer_image_granularity.max(1);
        let align = req.alignment.max(granularity).max(1);
        if offset % align != 0 {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(GpuError::InvalidArgument(
                "placed buffer offset is not aligned",
            ));
        }
        let Some(end) = offset.checked_add(req.size) else {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(GpuError::OutOfRange);
        };
        if end > backing.size {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(GpuError::OutOfRange);
        }
        if let Err(err) = unsafe { device.bind_buffer_memory(vk_buf, backing.memory, offset) } {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(vk_error(err));
        }
        let address = unsafe {
            device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(vk_buf))
        };
        let host_base = backing.mapped.map(|base| base + offset);
        if let Err(err) = check_placement(desc, address, host_base) {
            unsafe { device.destroy_buffer(vk_buf, None) };
            return Err(err);
        }
        let buffer = Buffer {
            buffer: vk_buf,
            allocation: Allocation {
                block: u32::MAX,
                offset,
                size: req.size,
                memory: backing.memory,
                mapped: host_base,
            },
            size,
            address,
        };
        Ok(self.buffers_write().insert_with_address(
            *desc,
            host_base,
            address,
            VkBuffer {
                inner: buffer,
                placed_heap: Some(backing),
            },
        ))
    }

    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        let backing = Arc::clone(
            self.placed_heaps
                .read()
                .unwrap_or_else(|poison| poison.into_inner())
                .get(heap)?,
        );
        if desc.memory != backing.memory_class {
            return Err(GpuError::InvalidArgument(
                "placed texture memory class mismatch",
            ));
        }
        let spec = self.prepare_image_spec(desc, vk::ImageCreateFlags::ALIAS)?;
        let mut create_list = image_format_list(spec.view_formats.as_ref());
        let info = vk::ImageCreateInfo::default()
            .flags(spec.flags)
            .image_type(spec.ty)
            .format(spec.format)
            .extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: desc.depth,
            })
            .mip_levels(desc.mip_levels)
            .array_layers(desc.array_layers)
            .samples(vk::SampleCountFlags::from_raw(desc.sample_count))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let info = if spec.view_formats.is_some() {
            info.push_next(&mut create_list)
        } else {
            info
        };
        let device = &self.context.device;
        let image = unsafe { device.create_image(&info, None) }.map_err(vk_error)?;
        let req = unsafe { device.get_image_memory_requirements(image) };
        if backing.memory_type_index >= 32
            || (req.memory_type_bits >> backing.memory_type_index) & 1 == 0
        {
            unsafe { device.destroy_image(image, None) };
            return Err(GpuError::InvalidArgument(
                "placed texture is incompatible with heap memory type",
            ));
        }
        let granularity = self.context.limits.buffer_image_granularity.max(1);
        let align = req.alignment.max(granularity).max(1);
        if offset % align != 0 {
            unsafe { device.destroy_image(image, None) };
            return Err(GpuError::InvalidArgument(
                "placed texture offset is not aligned",
            ));
        }
        let Some(end) = offset.checked_add(req.size) else {
            unsafe { device.destroy_image(image, None) };
            return Err(GpuError::OutOfRange);
        };
        if end > backing.size {
            unsafe { device.destroy_image(image, None) };
            return Err(GpuError::OutOfRange);
        }
        let bound = unsafe { device.bind_image_memory(image, backing.memory, offset) };
        let texture = VkTexture {
            image,
            allocation: None,
            placed_heap: Some(backing),
        };
        let state = bound
            .map_err(vk_error)
            .and_then(|()| texture_state(desc.initial_state, desc));
        match state {
            Ok(state) => Ok(self.insert_texture(desc, texture, state)),
            Err(error) => {
                self.release_texture(texture);
                Err(error)
            }
        }
    }

    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != CommandListKind::Graphics {
            return Err(WRONG_KIND);
        }
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let textures = self.textures_read();
        let region = check_texture_resolve(resolve, &self.features.a8, |id| textures.desc(id))?;
        let src = textures.get(resolve.src.texture)?.payload.image;
        let dst = textures.get(resolve.dst.texture)?.payload.image;
        unsafe {
            self.context.device.cmd_resolve_image(
                vk_list.cmd,
                src,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        let used = [resolve.src.texture.into(), resolve.dst.texture.into()];
        entry.list.uses(&used);
        Ok(())
    }

    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let buffers = self.buffers_read();
        check_fill_buffer(fill, |id| buffers.desc(id))?;
        let buffer = buffers.payload(fill.buffer)?.buffer;
        unsafe {
            self.context.device.cmd_fill_buffer(
                vk_list.cmd,
                buffer,
                fill.offset,
                fill.size,
                fill.data,
            );
        }
        let used = [fill.buffer.into()];
        entry.list.uses(&used);
        Ok(())
    }

    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == CommandListKind::Copy {
            return Err(WRONG_KIND);
        }
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let textures = self.textures_read();
        let (range, vk_color) =
            check_clear_color_texture(texture, subresource, color, &self.features.a8, |id| {
                textures.desc(id)
            })?;
        let image = textures.get(texture)?.payload.image;
        unsafe {
            self.context.device.cmd_clear_color_image(
                vk_list.cmd,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk_color,
                &[range],
            );
        }
        let used = [texture.into()];
        entry.list.uses(&used);
        Ok(())
    }
}
