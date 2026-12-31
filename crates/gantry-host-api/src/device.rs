//! V4: adapter identity, device information and the feature/limit record.
//!
//! These are reports, not negotiation: a host fills them once from the device it
//! opened and callers check them before using an optional path. A `false` flag
//! or a zero limit means "not available", never "unknown"; an implementation
//! that cannot answer must report the conservative value.

use crate::resource::{MemoryClass, TextureDesc, TextureUsage};

/// The API a host implements `HostGpu` over.
///
/// The neutral seam does not care which one, but a caller picking a shader
/// encoding does: [`ShaderFormat::Dxil`](crate::pipeline::ShaderFormat::Dxil) against a
/// Vulkan-backed host is a host-specific translation, not a neutral guarantee.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Api {
    /// A D3D12-family device.
    D3d12,
    /// A Vulkan 1.3 device.
    Vulkan,
}

/// Who the device is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterInfo {
    /// The adapter's human-readable name.
    pub name: String,
    /// The vendor id, in PCI form.
    pub vendor_id: u32,
    /// The device id, in PCI form.
    pub device_id: u32,
    /// The API the host opened it through.
    pub api: Api,
}

impl AdapterInfo {
    /// An adapter report.
    pub fn new(name: impl Into<String>, vendor_id: u32, device_id: u32, api: Api) -> Self {
        Self {
            name: name.into(),
            vendor_id,
            device_id,
            api,
        }
    }
}

/// What the device is and how much memory it has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DeviceInfo {
    /// The API version as `(major, minor)`.
    pub api_version: (u32, u32),
    /// The driver version as `(major, minor)`.
    pub driver_version: (u32, u32),
    /// Whether host and device memory are the same physical memory.
    pub unified_memory: bool,
    /// Bytes of device-local memory the process may use, as reported at
    /// startup; 0 when the host cannot report a budget.
    pub memory_budget: u64,
}

/// Live process-scoped device-local memory usage and budget snapshot.
///
/// Both fields are the process-scoped sums over all `DEVICE_LOCAL` memory heaps
/// reported by the underlying GPU API (for example `VK_EXT_memory_budget`):
/// `device_local_budget` is the operating-system budget for this process rather
/// than total physical VRAM, and
/// `device_local_budget.saturating_sub(device_local_usage)` is an advisory
/// headroom signal rather than a promised free allocation size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MemoryBudgetUsage {
    /// Estimated bytes of `DEVICE_LOCAL` memory currently used by this process.
    pub device_local_usage: u64,
    /// Estimated bytes of `DEVICE_LOCAL` memory budgeted to this process.
    pub device_local_budget: u64,
}

/// The memory heap that imports of host memory count against (see
/// [`HostGpu::import_host_buffer`](crate::HostGpu::import_host_buffer)).
///
/// On an adapter with memory of its own this is a heap of host memory. Where
/// host and device share one heap it is that heap, and `device_local` is set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HostImportBudget {
    /// Estimated bytes of that heap the process uses now, or `None` when the
    /// underlying API gives no live account (no `VK_EXT_memory_budget`).
    pub usage: Option<u64>,
    /// The operating-system budget for this process on that heap, or the
    /// heap's size when there is no live account.
    pub budget: u64,
    /// Whether that heap is also device-local.
    pub device_local: bool,
}

/// Per-memory-class suballocator statistics for one
/// [`MemoryClass`].
///
/// # Subset relationships
///
/// Within each memory class, the three byte totals form a chain of subsets:
///
/// ```text
/// bytes_requested <= used_bytes <= block_bytes
/// ```
///
/// - [`Self::bytes_requested`] sums the raw requested allocation sizes (for
///   example `VkMemoryRequirements::size` on Vulkan) across all
///   [`Self::live_allocations`] currently live in this memory class.
/// - [`Self::used_bytes`] is the subset of [`Self::block_bytes`] currently
///   suballocated inside live backing blocks, including any alignment or
///   `bufferImageGranularity` padding (`used_bytes - bytes_requested` is
///   internal padding overhead).
/// - [`Self::block_bytes`] is the total driver memory reserved across the
///   [`Self::block_count`] live backing blocks (`block_bytes - used_bytes` is
///   free space available inside those blocks for future allocations).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MemoryKindStats {
    /// Number of currently live suballocations in this memory class.
    pub live_allocations: u64,
    /// Sum of requested bytes across all currently live suballocations in this
    /// memory class, before alignment or granularity padding.
    pub bytes_requested: u64,
    /// Number of currently live backing blocks allocated from the driver for
    /// this memory class.
    pub block_count: u64,
    /// Total backing bytes reserved from the driver across all live blocks in
    /// this memory class.
    pub block_bytes: u64,
    /// Bytes currently handed out (suballocated, including alignment and
    /// granularity padding) inside those live blocks.
    pub used_bytes: u64,
}

/// Snapshot of real GPU memory allocations and CPU-side graphics object counts
/// tracked by a [`HostGpu`](crate::HostGpu).
///
/// # Subset and disjointness relationships
///
/// Do not sum every field together; some fields represent disjoint backing
/// pools while others are logical views that overlap those pools:
///
/// 1. **Per-class suballocator pools are mutually disjoint.**
///    [`Self::device`], [`Self::upload`], [`Self::readback`], and
///    [`Self::device_host_coherent`] partition the host's suballocator by
///    [`MemoryClass`]. Within each [`MemoryKindStats`],
///    `bytes_requested <= used_bytes <= block_bytes`.
/// 2. **Dedicated and placed heaps are disjoint from the suballocator.**
///    [`Self::dedicated_or_placed_heap_bytes`] (across
///    [`Self::dedicated_or_placed_heap_count`] live allocations) tracks GPU
///    memory allocated directly outside the suballocator, such as explicit
///    placed/aliased heaps created via
///    [`HostGpu::create_heap`](crate::HostGpu::create_heap) (which remain
///    counted until both the heap handle and every bound placed resource are
///    destroyed). Total host-allocated GPU backing memory without
///    double-counting is:
///    [`Self::total_gpu_allocated_bytes`] `= allocator_block_bytes() + dedicated_or_placed_heap_bytes`.
/// 3. **Live image and buffer requirement sums overlap the backing pools.**
///    [`Self::live_image_requirements_bytes`] and
///    [`Self::live_buffer_requirements_bytes`] sum driver-reported memory
///    requirement sizes (`VkMemoryRequirements::size` on Vulkan) across all
///    live host-owned GPU images and GPU buffers, respectively.
///    - For suballocated resources (including internal host buffers and images
///      such as descriptor heaps, static-sampler tables, fixed texture-set
///      backing images, and transient staging buffers), those bytes are already
///      counted inside the corresponding [`MemoryKindStats::bytes_requested`],
///      [`MemoryKindStats::used_bytes`], and [`MemoryKindStats::block_bytes`].
///    - For placed resources, those bytes reside inside
///      [`Self::dedicated_or_placed_heap_bytes`]. Because multiple aliased
///      placed resources may overlap the same byte range of one heap,
///      `live_image_requirements_bytes + live_buffer_requirements_bytes` can
///      exceed `dedicated_or_placed_heap_bytes` when resources alias.
///    - Swapchain images owned by the presentation engine are excluded.
///    - Never add `live_image_requirements_bytes` or
///      `live_buffer_requirements_bytes` to [`Self::total_gpu_allocated_bytes`].
/// 4. **Staging and upload buffer bytes are a subset of live buffer requirements.**
///    [`Self::staging_and_upload_buffer_bytes`] is a **subset** of
///    [`Self::live_buffer_requirements_bytes`]: it sums
///    `VkMemoryRequirements::size` across live [`MemoryClass::Upload`] buffers
///    (suballocated or placed, including internal descriptor-heap and
///    static-sampler upload buffers) plus internal transient staging/scratch
///    buffers allocated by the host (for cross-path texture copies or
///    GPU-counted indirect dispatch). Never add it to
///    `live_buffer_requirements_bytes` or [`Self::total_gpu_allocated_bytes`].
/// 5. **Imported host memory is strictly separate from all GPU totals.**
///    [`Self::imported_host_bytes`] (across [`Self::imported_host_count`] live
///    imported host buffers, for example `VK_EXT_external_memory_host`)
///    represents caller-owned CPU memory mapped into the GPU address space. It
///    is **never** included in `device`, `upload`, `readback`,
///    `device_host_coherent`, `live_buffer_count`,
///    `live_buffer_requirements_bytes`, `staging_and_upload_buffer_bytes`,
///    `dedicated_or_placed_heap_bytes`, or [`Self::total_gpu_allocated_bytes`].
/// 6. **Driver-internal memory cannot be measured directly.**
///    Drivers allocate additional memory internally that the host cannot
///    observe directly — including compiled pipeline binaries,
///    `VkPipelineCache` storage, driver-retained copies of kept
///    `VkShaderModule`s, command pool and command buffer backing memory,
///    descriptor pool metadata, swapchain images owned by the presentation
///    engine, and hidden compression or scratch buffers. The CPU-side object
///    counts ([`Self::cached_shader_modules`],
///    [`Self::cached_shader_module_spirv_bytes`],
///    [`Self::live_graphics_pipelines`], [`Self::live_compute_pipelines`],
///    [`Self::live_image_views`], [`Self::live_samplers`], and
///    [`Self::live_command_pools`]) are indirect
///    indicators of driver-internal memory pressure; pair them with
///    [`HostGpu::memory_budget_usage`](crate::HostGpu::memory_budget_usage)
///    for OS/driver-reported process residency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HostMemoryStats {
    /// Suballocator statistics for [`MemoryClass::Device`].
    pub device: MemoryKindStats,
    /// Suballocator statistics for [`MemoryClass::Upload`].
    pub upload: MemoryKindStats,
    /// Suballocator statistics for [`MemoryClass::Readback`].
    pub readback: MemoryKindStats,
    /// Suballocator statistics for [`MemoryClass::DeviceHostCoherent`].
    pub device_host_coherent: MemoryKindStats,
    /// Count of live host-owned GPU images contributing to
    /// [`Self::live_image_requirements_bytes`] (suballocated and placed;
    /// excludes swapchain images).
    pub live_image_count: u64,
    /// Sum of driver-reported memory requirement sizes
    /// (`VkMemoryRequirements::size` on Vulkan) across all live host-owned GPU
    /// images. Overlaps suballocator and placed-heap backing memory.
    pub live_image_requirements_bytes: u64,
    /// Count of live host-owned GPU buffers contributing to
    /// [`Self::live_buffer_requirements_bytes`] (suballocated and placed;
    /// excludes imported host memory buffers).
    pub live_buffer_count: u64,
    /// Sum of driver-reported memory requirement sizes
    /// (`VkMemoryRequirements::size` on Vulkan) across all live host-owned GPU
    /// buffers (excludes imported host memory buffers). Overlaps suballocator
    /// and placed-heap backing memory.
    pub live_buffer_requirements_bytes: u64,
    /// Count of live dedicated or explicit placed memory heaps allocated
    /// outside the suballocator.
    pub dedicated_or_placed_heap_count: u64,
    /// Total backing bytes of live dedicated or explicit placed memory heaps
    /// allocated outside the suballocator. Disjoint from suballocator
    /// `block_bytes`.
    pub dedicated_or_placed_heap_bytes: u64,
    /// Count of live imported host memory buffers. Never included in GPU totals.
    pub imported_host_count: u64,
    /// Total bytes of live imported host memory buffers. Never added to any
    /// GPU allocator, placed-heap, live-buffer, or staging/upload total.
    pub imported_host_bytes: u64,
    /// Sum of driver-reported memory requirement sizes across live
    /// [`MemoryClass::Upload`] buffers (suballocated or placed) and internal
    /// transient staging/scratch buffers. Subset of
    /// [`Self::live_buffer_requirements_bytes`]; excludes imported host memory.
    pub staging_and_upload_buffer_bytes: u64,
    /// Number of `VkShaderModule` handles the host keeps between pipeline
    /// creations. A module that lives only during a creation is not counted.
    /// Indirect proxy for unmeasurable driver-internal shader memory.
    pub cached_shader_modules: u64,
    /// Total input SPIR-V bytes from which the kept
    /// `VkShaderModule` handles were created (`words.len() * 4`). Does not
    /// directly measure the driver's internal representation size.
    pub cached_shader_module_spirv_bytes: u64,
    /// Number of live Vulkan graphics pipeline handles (including mesh
    /// pipelines and multi-variant fallback pipelines, and pipelines retired
    /// awaiting GPU completion). Indirect proxy for unmeasurable
    /// driver-internal pipeline memory.
    pub live_graphics_pipelines: u64,
    /// Number of live Vulkan compute pipeline handles (including any internal
    /// helper compute pipelines and pipelines retired awaiting GPU
    /// completion). Indirect proxy for unmeasurable driver-internal pipeline
    /// memory.
    pub live_compute_pipelines: u64,
    /// Number of live Vulkan image view handles (including internal sentinel
    /// views, auxiliary format-fallback views, and views retired awaiting GPU
    /// completion). Indirect proxy for driver-internal descriptor/view state.
    pub live_image_views: u64,
    /// Number of live Vulkan sampler handles (including the sentinel sampler
    /// and retired samplers awaiting GPU completion). Indirect proxy for
    /// driver-internal sampler state.
    pub live_samplers: u64,
    /// Number of live command pools behind command lists:
    /// [`Self::command_pools_held`], [`Self::command_pools_in_flight`] and
    /// [`Self::command_pools_cached`] add up to it. Lists share pools, so
    /// there are about as many as lists were recorded at once, however many
    /// lists exist.
    /// Indirect proxy for driver-internal command memory, which can be
    /// megabytes per pool even for an empty list.
    pub live_command_pools: u64,
    /// Command pools being recorded into: those of the recording lists, and
    /// for a moment one the host borrows while it presents or flushes image
    /// transitions.
    pub command_pools_held: u64,
    /// Command pools that wait for their last buffer to be finished with: to
    /// be handed out again, or to be destroyed.
    pub command_pools_in_flight: u64,
    /// Command pools kept for the next list that begins.
    pub command_pools_cached: u64,
    /// Command pools created since the host was, a running total.
    pub command_pools_created: u64,
    /// Times a list took a pool that existed instead of a new one, a running
    /// total.
    pub command_pools_reused: u64,
    /// The most command pools that were live at once.
    pub command_pools_peak: u64,
    /// Command buffers allocated from live pools: those lists record or may
    /// submit, finished ones waiting for a pool reset, and reset spares ready
    /// for reuse without allocating again.
    pub command_buffers_live: u64,
    /// The most command buffers that were allocated at once.
    pub command_buffers_peak: u64,
    /// The most command lists that were recording at once.
    pub command_lists_recording_peak: u64,
}

impl HostMemoryStats {
    /// Return the suballocator statistics for `class`.
    pub const fn kind_stats(&self, class: MemoryClass) -> MemoryKindStats {
        match class {
            MemoryClass::Device => self.device,
            MemoryClass::Upload => self.upload,
            MemoryClass::Readback => self.readback,
            MemoryClass::DeviceHostCoherent => self.device_host_coherent,
        }
    }

    /// Total live suballocations across all four [`MemoryClass`] suballocator
    /// pools (excludes placed heaps and imported host memory).
    pub const fn allocator_live_allocations(&self) -> u64 {
        self.device
            .live_allocations
            .saturating_add(self.upload.live_allocations)
            .saturating_add(self.readback.live_allocations)
            .saturating_add(self.device_host_coherent.live_allocations)
    }

    /// Total requested bytes across all four [`MemoryClass`] suballocator
    /// pools (subset of [`Self::allocator_used_bytes`]).
    pub const fn allocator_bytes_requested(&self) -> u64 {
        self.device
            .bytes_requested
            .saturating_add(self.upload.bytes_requested)
            .saturating_add(self.readback.bytes_requested)
            .saturating_add(self.device_host_coherent.bytes_requested)
    }

    /// Total live backing blocks across all four [`MemoryClass`] suballocator
    /// pools.
    pub const fn allocator_block_count(&self) -> u64 {
        self.device
            .block_count
            .saturating_add(self.upload.block_count)
            .saturating_add(self.readback.block_count)
            .saturating_add(self.device_host_coherent.block_count)
    }

    /// Total backing block bytes reserved from the driver across all four
    /// [`MemoryClass`] suballocator pools.
    pub const fn allocator_block_bytes(&self) -> u64 {
        self.device
            .block_bytes
            .saturating_add(self.upload.block_bytes)
            .saturating_add(self.readback.block_bytes)
            .saturating_add(self.device_host_coherent.block_bytes)
    }

    /// Total suballocated bytes (including padding) across all four
    /// [`MemoryClass`] suballocator pools (subset of
    /// [`Self::allocator_block_bytes`]).
    pub const fn allocator_used_bytes(&self) -> u64 {
        self.device
            .used_bytes
            .saturating_add(self.upload.used_bytes)
            .saturating_add(self.readback.used_bytes)
            .saturating_add(self.device_host_coherent.used_bytes)
    }

    /// Total host-allocated GPU backing bytes across the suballocator blocks
    /// and dedicated/placed heaps (`allocator_block_bytes() +
    /// dedicated_or_placed_heap_bytes`).
    ///
    /// Never includes [`Self::imported_host_bytes`], and never double-counts
    /// [`Self::live_image_requirements_bytes`],
    /// [`Self::live_buffer_requirements_bytes`], or
    /// [`Self::staging_and_upload_buffer_bytes`].
    pub const fn total_gpu_allocated_bytes(&self) -> u64 {
        self.allocator_block_bytes()
            .saturating_add(self.dedicated_or_placed_heap_bytes)
    }
}

/// Optional features and hard limits.
///
/// The first fields are the ones the boot/menu path asks about. Adding a field
/// is a non-breaking change for a host that uses `..Features::default()`.
///
/// The fields after `max_vertex_buffers` are the growth flags of RFC 0009,
/// one per capability [`HostGpu`](crate::HostGpu) gained after v0. Each one
/// defaults to `false` and is true only on a host that overrides that
/// capability's default methods; a host that leaves them alone answers
/// [`GpuError::Unsupported`](crate::GpuError::Unsupported) with the
/// capability's name. Check the flag before calling the methods. RFC 0010
/// appends `global_barriers`, `memory_commands` and `value_waits` after
/// `sparse_resources` under the same rule, and RFC 0011 appends `a8`, a rule
/// (not a method flag) for the `A8Unorm` format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Features {
    /// Timeline fences and semaphores with 64-bit values.
    pub timeline_fences: bool,
    /// Descriptor heaps may live in buffer memory and be addressed by GPU
    /// address.
    pub descriptor_buffers: bool,
    /// Render passes may be recorded without a pre-created framebuffer object.
    pub dynamic_rendering: bool,
    /// A single-plane swapchain over a window surface.
    pub single_plane_swapchain: bool,
    /// Buffers may be mapped without an explicit invalidation or flush.
    pub coherent_memory: bool,
    /// The largest 2D texture edge, in texels.
    pub max_texture_2d: u32,
    /// The largest 3D texture edge, in texels.
    pub max_texture_3d: u32,
    /// The largest array layer count.
    pub max_array_layers: u32,
    /// The largest mip count.
    pub max_mip_levels: u32,
    /// The largest single buffer, in bytes.
    pub max_buffer_bytes: u64,
    /// The largest inline root-constant block, in dwords.
    pub max_root_constants_dwords: u32,
    /// The largest descriptor heap, in slots.
    pub max_descriptor_heap_size: u32,
    /// The largest number of vertex buffer slots.
    pub max_vertex_buffers: u32,
    /// `draw_indirect`, `draw_indexed_indirect` and `dispatch_indirect`
    /// ("indirect draws").
    pub indirect_draws: bool,
    /// Occlusion query heaps and their reset, begin/end and resolve
    /// ("queries").
    pub queries: bool,
    /// Timestamp query heaps and `write_timestamp` ("timestamps").
    pub timestamps: bool,
    /// Timestamp ticks per second; 0 when `timestamps` is false.
    pub timestamp_frequency: u64,
    /// Mesh pipelines (`create_mesh_pipeline`, `create_mesh_pipeline_ex`) and
    /// mesh draws (`draw_mesh_tasks`, `draw_mesh_tasks_indirect`) ("mesh
    /// shaders").
    pub mesh_shaders: bool,
    /// Reserved buffers ("sparse resources"). With `sparse_textures` alone,
    /// only reserved textures exist.
    pub sparse_resources: bool,
    /// Reserved 2D textures, tile pools and texture tile mappings ("sparse
    /// textures"). Unmapped tiles read zero.
    pub sparse_textures: bool,
    /// Pipelines kept as the driver's binaries
    /// ([`HostGpu::set_pipeline_binary_store`](crate::HostGpu::set_pipeline_binary_store),
    /// "pipeline binaries"). `false` in both presets.
    pub pipeline_binaries: bool,
    /// Sampled views whose channels read a
    /// [`ComponentMapping`](crate::resource::ComponentMapping)
    /// ([`HostGpu::create_texture_view_mapped`](crate::HostGpu::create_texture_view_mapped),
    /// "view component mapping"). `false` in both presets.
    pub view_component_mapping: bool,
    /// `global_barriers` ("global barriers", RFC 0010).
    pub global_barriers: bool,
    /// `copy_memory` and `write_value` ("memory commands", RFC 0010).
    pub memory_commands: bool,
    /// `wait_value` ("value waits", RFC 0010).
    pub value_waits: bool,
    /// The host's [`Format::A8Unorm`](crate::resource::Format::A8Unorm) rule
    /// (RFC 0011): which textures it stores natively and which take the
    /// fallback contract. [`A8Support::NONE`] in both presets.
    pub a8: A8Support,
    /// Whether the host supports BC1-BC7 block-compressed textures
    /// (`VK_KHR_texture_compression_bc` / core `textureCompressionBC`). `false`
    /// in both presets until a host opts in.
    pub texture_compression_bc: bool,
    /// Whether [`HostGpu::clear_depth_stencil_planes`](crate::HostGpu::clear_depth_stencil_planes)
    /// is supported for clearing depth and/or stencil planes independently.
    /// `false` in both presets until a host opts in.
    pub selective_depth_stencil_clears: bool,
    /// Whether a sampler may use [`AddressMode::MirrorOnce`](crate::descriptor::AddressMode::MirrorOnce)
    /// on any axis (Vulkan's `samplerMirrorClampToEdge`; D3D12's
    /// `MIRROR_ONCE` has no such gate). It is a flag with no method of its
    /// own (RFC 0009 section 2.3): a host that reports `false` refuses a
    /// sampler that uses it with `Unsupported("sampler mirror once")`, in a
    /// descriptor write and in a static sampler alike, and records nothing.
    /// `false` in both presets until a host opts in.
    pub sampler_mirror_once: bool,
    /// Whether [`Descriptor::SamplerEx`](crate::descriptor::Descriptor::SamplerEx)
    /// and [`HostGpu::create_root_signature_ex`](crate::HostGpu::create_root_signature_ex)
    /// work (RFC 0012): separate min/mag/mip filters and every field
    /// [`SamplerDesc`](crate::descriptor::SamplerDesc) has. A host that
    /// reports `false` answers `Unsupported("extended samplers")` for both
    /// and records nothing. `false` in both presets, and on `MockHost`, until
    /// a host opts in.
    pub extended_samplers: bool,
    /// Whether a sampler may use a `Min` or `Max`
    /// [`SamplerReduction`](crate::descriptor::SamplerReduction). A host that
    /// reports `false` refuses one with `Unsupported("sampler reduction")`.
    /// `false` in both presets.
    pub sampler_reduction: bool,
    /// Whether a sampler may use a
    /// [`SamplerBorder::CustomFloat`](crate::descriptor::SamplerBorder::CustomFloat)
    /// colour that is not a built-in one. A host that reports `false` refuses
    /// one with `Unsupported("sampler custom border colour")`. `false` in
    /// both presets.
    pub sampler_custom_border_colors: bool,
    /// The most live samplers with a custom border colour; 0 when
    /// `sampler_custom_border_colors` is `false` (RFC 0009 section 2.3: a zero
    /// limit means not available).
    pub max_custom_border_colors: u32,
    /// Whether [`RootParameter::ResourceHeap`](crate::pipeline::RootParameter::ResourceHeap)
    /// and [`RootParameter::SamplerHeap`](crate::pipeline::RootParameter::SamplerHeap)
    /// are accepted and [`HostGpu::set_descriptor_heaps`](crate::HostGpu::set_descriptor_heaps)
    /// works (RFC 0013: SM 6.6 `ResourceDescriptorHeap[i]` and
    /// `SamplerDescriptorHeap[i]`). A host that reports `false` answers
    /// `Unsupported("descriptor heap roots")` for both and records nothing.
    /// It promises no slot count. `false` in both presets, and on
    /// `MockHost`, until a host opts in.
    pub descriptor_heap_roots: bool,
    /// Whether [`HostGpu::set_stencil_reference`](crate::HostGpu::set_stencil_reference)
    /// works: the per-draw reference of a pipeline's
    /// [`DepthState::stencil`](crate::pipeline::DepthState::stencil) test
    /// (D3D12's `OMSetStencilRef`). A host that reports `false` answers
    /// `Unsupported("stencil reference")` and records nothing. The stencil
    /// state itself is part of the required pipeline creation methods; this
    /// flag gates only the reference. `false` in both presets, and on
    /// `MockHost`, which records a pipeline's stencil state but implements no
    /// growth method.
    pub stencil_reference: bool,
    /// Whether [`HostGpu::set_depth_bounds`](crate::HostGpu::set_depth_bounds)
    /// works: the per-draw range of a pipeline's depth bounds test
    /// ([`DepthState::depth_bounds_test`](crate::pipeline::DepthState::depth_bounds_test),
    /// D3D12's `OMSetDepthBounds`). A host that reports `false` answers
    /// `Unsupported("depth bounds")` and records nothing. The bounds-test
    /// enable itself is part of the required pipeline creation methods, as
    /// the stencil state is; this flag gates only the range. `false` in
    /// both presets, and on `MockHost`, which records a pipeline's
    /// bounds-test enable but implements no growth method.
    pub depth_bounds: bool,
    /// Whether a pipeline may ask for
    /// [`ConservativeRaster::Overestimate`](crate::pipeline::ConservativeRaster::Overestimate)
    /// (D3D12's `ConservativeRaster` on). A flag with no method of its own
    /// (RFC 0009 section 2.3): a host that reports `false` refuses the
    /// pipeline that asks for it with
    /// `Unsupported("conservative rasterization")` and records nothing.
    /// `false` in both presets, and on `MockHost`, until a host opts in.
    pub conservative_rasterization: bool,
    /// Whether fragment shaders may read raw perspective-centre barycentrics
    /// (`VK_KHR_fragment_shader_barycentric`, SPIR-V
    /// `FragmentBarycentricKHR` / `BaryCoordKHR`). A flag with no method of
    /// its own (RFC 0009 section 2.3): a host that reports `false` refuses a
    /// fragment module declaring `FragmentBarycentricKHR` with
    /// `Unsupported("fragment shader barycentric")`. `false` in both presets,
    /// and on `MockHost`, until a host opts in.
    pub fragment_shader_barycentric: bool,
    /// Whether `Descriptor::Buffer` with `format: Some(..)` is supported
    /// (RFC 0012). A host that reports `false` refuses a typed buffer view
    /// with `Unsupported("typed buffer view")`. `false` in both presets until
    /// a host opts in.
    pub typed_buffer_views: bool,
    /// Whether [`Descriptor::CountedBuffer`](crate::descriptor::Descriptor::CountedBuffer)
    /// is supported. A host that reports `false` refuses it with
    /// `Unsupported("buffer counter")`. `false` in both presets until a host
    /// opts in.
    pub buffer_counters: bool,
    /// Whether a graphics or mesh pipeline may supply a non-zero
    /// [`DepthBias::clamp`](crate::pipeline::DepthBias::clamp)
    /// (`depthBiasClamp`). `false` in both presets until a host opts in.
    pub depth_bias_clamp: bool,
    /// Whether [`HostGpu::set_blend_factor`](crate::HostGpu::set_blend_factor)
    /// and constant [`BlendFactor`](crate::pipeline::BlendFactor) variants are
    /// supported. `false` in both presets until a host opts in.
    pub blend_factor: bool,
    /// Whether dual-source [`BlendFactor`](crate::pipeline::BlendFactor)
    /// variants (`Src1Color`, `OneMinusSrc1Color`, `Src1Alpha`,
    /// `OneMinusSrc1Alpha`) are supported (`dualSrcBlend`). `false` in both
    /// presets until a host opts in.
    pub dual_source_blend: bool,
    /// Whether [`HostGpu::begin_render_pass_ex`](crate::HostGpu::begin_render_pass_ex)
    /// and `render_target_slots` with `None` colour holes are supported.
    /// `false` in both presets until a host opts in.
    pub sparse_render_targets: bool,
    /// Whether uncounted [`HostGpu::dispatch_indirect_ex`](crate::HostGpu::dispatch_indirect_ex)
    /// (`args.count_address.is_none()`) is supported. `false` in both presets
    /// until a host opts in.
    pub indirect_dispatch_multi: bool,
    /// Whether GPU-counted [`HostGpu::dispatch_indirect_ex`](crate::HostGpu::dispatch_indirect_ex)
    /// (`args.count_address.is_some()`) is supported. `false` in both presets
    /// until a host opts in.
    pub indirect_dispatch_count: bool,
    /// Whether combined depth/stencil formats (`D24UnormS8Uint`, `D32FloatS8Uint`)
    /// support independent per-aspect barrier transitions (`TextureAspect::Depth`
    /// and `TextureAspect::Stencil`) and independent depth/stencil read-only
    /// render-pass attachment layouts (`VK_KHR_separate_depth_stencil_layouts` /
    /// Vulkan 1.2 core `separateDepthStencilLayouts`). `false` in both presets
    /// until a host opts in.
    pub separate_depth_stencil_layouts: bool,
    /// Whether explicit GPU memory heaps and placed/aliased resources
    /// (`create_heap`, `destroy_heap`, `buffer_memory_requirements`,
    /// `texture_memory_requirements`, `create_placed_buffer`,
    /// `create_placed_texture`) are supported (RFC 0021). `false` in both
    /// presets until a host opts in.
    pub placed_resources: bool,
    /// Whether [`HostGpu::resolve_texture`](crate::HostGpu::resolve_texture),
    /// [`HostGpu::fill_buffer`](crate::HostGpu::fill_buffer), and
    /// [`HostGpu::clear_color_texture`](crate::HostGpu::clear_color_texture) are
    /// supported ("transfer clears and resolve"). `false` in both presets and on
    /// `MockHost` until a host opts in.
    pub transfer_clears_and_resolve: bool,
    /// Whether shaders may declare SPIR-V `ExecutionMode
    /// SignedZeroInfNanPreserve` for 32-bit floats
    /// (`VkPhysicalDeviceFloatControlsProperties::shaderSignedZeroInfNanPreserveFloat32`
    /// / Vulkan 1.2 core `VkPhysicalDeviceVulkan12Properties`). A flag with no
    /// method of its own (RFC 0009 section 2.3): callers gate opt-in
    /// `BvhFloatMode::NativeFloatPreserve` (RFC 0017 D7) on this flag, and a
    /// host that reports `false` refuses a SPIR-V module declaring 32-bit
    /// `SignedZeroInfNanPreserve` with
    /// `Unsupported("signed zero inf nan preserve float32")`. `false` in both
    /// presets and on `MockHost` until a host opts in.
    pub shader_signed_zero_inf_nan_preserve_float32: bool,
    /// Whether shaders may declare SPIR-V `ExecutionMode DenormFlushToZero`
    /// for 32-bit floats
    /// (`VkPhysicalDeviceFloatControlsProperties::shaderDenormFlushToZeroFloat32`
    /// / Vulkan 1.2 core `VkPhysicalDeviceVulkan12Properties`, with
    /// `denormBehaviorIndependence != NONE`). A flag with no method of its own
    /// (RFC 0009 section 2.3): callers gate opt-in
    /// `F32DenormMode::HardwareFtz32` on this flag, and a host that reports
    /// `false` refuses a SPIR-V module declaring 32-bit `DenormFlushToZero`
    /// with `Unsupported("denorm flush to zero float32")`. `false` in both
    /// presets and on `MockHost` until a host opts in.
    pub shader_denorm_flush_to_zero_float32: bool,
    /// Whether pipelines may use
    /// [`PrimitiveTopology::RectList`](crate::pipeline::PrimitiveTopology::RectList)
    /// (expanded to a four-vertex triangle strip on hosts with geometry shader
    /// support). A host that reports `false` refuses a `RectList` pipeline with
    /// `Unsupported("rect list")`. `false` in both presets and on `MockHost`
    /// until a host opts in.
    pub rect_list: bool,
    /// Whether [`MemoryClass::DeviceHostCoherent`]
    /// buffers (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`, such as ReBAR
    /// discrete VRAM or unified APU memory) are supported. `false` in both
    /// presets and on `MockHost` until a host opts in.
    pub device_host_coherent_buffers: bool,
    /// Byte size of the largest device-local heap backing a
    /// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory type; `0` when
    /// [`Features::device_host_coherent_buffers`] is `false`.
    pub device_host_coherent_heap_bytes: u64,
    /// Whether [`HostGpu::write_descriptors`](crate::HostGpu::write_descriptors)
    /// and [`HostGpu::copy_descriptors`](crate::HostGpu::copy_descriptors)
    /// into resource heaps run beside each other and beside table binds where
    /// they touch different blocks of slots, so a caller gains by not
    /// serialising them. A promise about speed only: every host is safe to
    /// call from several threads, and the caller orders writes of one slot.
    pub concurrent_descriptor_writes: bool,
}

/// Which [`Format::A8Unorm`](crate::resource::Format::A8Unorm) textures a
/// host stores natively and which take the fallback contract (RFC 0011).
///
/// The path of one texture follows from its declared usage and this rule
/// alone ([`A8Support::path`]), so a caller computes it before it creates the
/// texture. The default is [`A8Support::NONE`]: no `A8Unorm` texture is
/// accepted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct A8Support {
    /// The usages an `A8Unorm` texture may ask for and still be stored as a
    /// native alpha-only format. [`TextureUsage::NONE`] when there is none.
    pub native: TextureUsage,
    /// Whether a texture outside `native` takes the fallback contract when
    /// its usage is within [`A8Support::FALLBACK_USAGE`] and it has one
    /// sample.
    pub fallback: bool,
}

/// The storage one `A8Unorm` texture gets (RFC 0011).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum A8Path {
    /// Every behaviour of `A8Unorm`'s documentation.
    Native,
    /// Reads, clears, render-target writes and copies are exact; blending,
    /// storage, input attachments and multisampling are refused. Sampled
    /// with an opaque-black border, it returns `(0, 0, 0, 0)` where `Native`
    /// returns `(0, 0, 0, 1)`: the caller must not make that pairing (RFC
    /// 0011 section 8.4).
    Fallback,
}

/// Whether every flag set in `usage` is also set in `allowed`.
const fn usage_within(usage: TextureUsage, allowed: TextureUsage) -> bool {
    (!usage.sampled || allowed.sampled)
        && (!usage.render_target || allowed.render_target)
        && (!usage.depth_stencil || allowed.depth_stencil)
        && (!usage.unordered_access || allowed.unordered_access)
        && (!usage.copy_source || allowed.copy_source)
        && (!usage.copy_dest || allowed.copy_dest)
}

impl A8Support {
    /// No `A8Unorm` texture is accepted; both presets.
    pub const NONE: Self = Self {
        native: TextureUsage::NONE,
        fallback: false,
    };

    /// What the fallback contract can carry: `sampled`, `render_target`,
    /// `copy_source` and `copy_dest`; nothing else.
    pub const FALLBACK_USAGE: TextureUsage = TextureUsage {
        sampled: true,
        render_target: true,
        depth_stencil: false,
        unordered_access: false,
        copy_source: true,
        copy_dest: true,
    };

    /// The path `desc` gets, or `None` when the host refuses it.
    ///
    /// `Native` when `desc.usage` is within `native`; else `Fallback` when
    /// `fallback` is set, `desc.usage` is within
    /// [`FALLBACK_USAGE`](Self::FALLBACK_USAGE) and `desc.sample_count` is 1;
    /// else `None`. A description with no usage at all is `None` too: the
    /// rule has nothing to store it for, and every host refuses the
    /// description before it asks.
    ///
    /// It looks at the usage and the sample count only: the format is the
    /// caller's to have chosen, and a device limit the path later meets (an
    /// extent, a native sample count) is that host's refusal, never a switch
    /// to the other path.
    pub const fn path(&self, desc: &TextureDesc) -> Option<A8Path> {
        if !desc.usage.any() {
            return None;
        }
        if usage_within(desc.usage, self.native) {
            return Some(A8Path::Native);
        }
        if self.fallback && usage_within(desc.usage, Self::FALLBACK_USAGE) && desc.sample_count == 1
        {
            return Some(A8Path::Fallback);
        }
        None
    }
}

/// The sample counts v0 can express: single-sampled plus the common
/// multisample counts. A count outside this set is not a resource the API can
/// describe, and a host must refuse it rather than pick a nearby count.
pub const fn is_supported_sample_count(count: u32) -> bool {
    matches!(count, 1 | 2 | 4 | 8 | 16)
}

impl Features {
    /// A conservative device: timeline fences and a single-plane swapchain are
    /// the only optional features assumed, every limit is the smallest one
    /// this API treats as usable, and no RFC 0009 growth capability is
    /// reported.
    pub const fn minimal() -> Self {
        Self {
            timeline_fences: true,
            descriptor_buffers: false,
            dynamic_rendering: false,
            single_plane_swapchain: true,
            coherent_memory: true,
            max_texture_2d: 2048,
            max_texture_3d: 256,
            max_array_layers: 1,
            max_mip_levels: 1,
            max_buffer_bytes: 64 << 20,
            max_root_constants_dwords: 16,
            max_descriptor_heap_size: 64,
            max_vertex_buffers: 4,
            indirect_draws: false,
            queries: false,
            timestamps: false,
            timestamp_frequency: 0,
            mesh_shaders: false,
            sparse_resources: false,
            sparse_textures: false,
            pipeline_binaries: false,
            view_component_mapping: false,
            global_barriers: false,
            memory_commands: false,
            value_waits: false,
            a8: A8Support::NONE,
            texture_compression_bc: false,
            selective_depth_stencil_clears: false,
            sampler_mirror_once: false,
            extended_samplers: false,
            sampler_reduction: false,
            sampler_custom_border_colors: false,
            max_custom_border_colors: 0,
            descriptor_heap_roots: false,
            stencil_reference: false,
            depth_bounds: false,
            conservative_rasterization: false,
            fragment_shader_barycentric: false,
            typed_buffer_views: false,
            buffer_counters: false,
            depth_bias_clamp: false,
            blend_factor: false,
            dual_source_blend: false,
            sparse_render_targets: false,
            indirect_dispatch_multi: false,
            indirect_dispatch_count: false,
            separate_depth_stencil_layouts: false,
            placed_resources: false,
            transfer_clears_and_resolve: false,
            shader_signed_zero_inf_nan_preserve_float32: false,
            shader_denorm_flush_to_zero_float32: false,
            rect_list: false,
            device_host_coherent_buffers: false,
            device_host_coherent_heap_bytes: 0,
            concurrent_descriptor_writes: false,
        }
    }

    /// Whether a texture description fits the reported limits.
    ///
    /// Checks the edge limits for the description's dimension, the array layer
    /// and mip counts, and the sample count. It does not check formats or
    /// usage, which are the host's own validation.
    pub fn accepts_texture(&self, desc: &crate::resource::TextureDesc) -> bool {
        let edge_fits = match desc.dimension {
            crate::resource::TextureDimension::D1 => desc.width <= self.max_texture_2d,
            crate::resource::TextureDimension::D2 => {
                desc.width <= self.max_texture_2d && desc.height <= self.max_texture_2d
            }
            crate::resource::TextureDimension::D3 => {
                desc.width <= self.max_texture_3d
                    && desc.height <= self.max_texture_3d
                    && desc.depth <= self.max_texture_3d
            }
        };
        edge_fits
            && desc.array_layers <= self.max_array_layers
            && desc.mip_levels <= self.max_mip_levels
            && is_supported_sample_count(desc.sample_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{Format, TextureDesc, TextureUsage};

    #[test]
    fn a_minimal_device_reports_usable_limits() {
        let features = Features::minimal();
        assert!(features.timeline_fences);
        assert!(features.single_plane_swapchain);
        assert!(!features.descriptor_buffers);
        assert!(features.max_texture_2d >= 1);
        assert!(features.max_buffer_bytes >= 1);

        // The sample-count set is the expressible one, not every positive
        // number.
        assert!(is_supported_sample_count(1));
        assert!(is_supported_sample_count(8));
        assert!(!is_supported_sample_count(0));
        assert!(!is_supported_sample_count(3));

        // The default is "nothing reported", never a plausible-looking guess.
        assert_eq!(Features::default().max_texture_2d, 0);
        assert!(!Features::default().timeline_fences);
    }

    #[test]
    fn no_growth_capability_is_reported_by_default() {
        // RFC 0009: a growth flag is false until a host overrides the
        // capability's default methods, so neither preset may claim one.
        for features in [Features::default(), Features::minimal()] {
            assert!(!features.indirect_draws);
            assert!(!features.queries);
            assert!(!features.timestamps);
            assert_eq!(features.timestamp_frequency, 0);
            assert!(!features.mesh_shaders);
            assert!(!features.sparse_resources);
            // RFC 0010 appends three more.
            assert!(!features.global_barriers);
            assert!(!features.memory_commands);
            assert!(!features.value_waits);
            // RFC 0011: no A8 texture is accepted until a host says so.
            assert_eq!(features.a8, A8Support::NONE);
            assert!(!features.texture_compression_bc);
            assert!(!features.selective_depth_stencil_clears);
            assert!(!features.sampler_mirror_once);
            // RFC 0012: no extended sampler capability, no custom colour
            // budget.
            assert!(!features.extended_samplers);
            assert!(!features.sampler_reduction);
            assert!(!features.sampler_custom_border_colors);
            assert_eq!(features.max_custom_border_colors, 0);
            // RFC 0013: no heap roots until a host implements them.
            assert!(!features.descriptor_heap_roots);
            // The stencil reference is a growth method: absent until a host
            // implements it.
            assert!(!features.stencil_reference);
            // The depth bounds range likewise, and conservative rasterization
            // is a pipeline value gated by its own flag.
            assert!(!features.depth_bounds);
            assert!(!features.conservative_rasterization);
            assert!(!features.fragment_shader_barycentric);
            assert!(!features.typed_buffer_views);
            assert!(!features.buffer_counters);
            assert!(!features.depth_bias_clamp);
            assert!(!features.blend_factor);
            assert!(!features.dual_source_blend);
            assert!(!features.sparse_render_targets);
            assert!(!features.indirect_dispatch_multi);
            assert!(!features.indirect_dispatch_count);
            assert!(!features.placed_resources);
            assert!(!features.transfer_clears_and_resolve);
            assert!(!features.shader_signed_zero_inf_nan_preserve_float32);
            assert!(!features.shader_denorm_flush_to_zero_float32);
            assert!(!features.rect_list);
            assert!(!features.device_host_coherent_buffers);
            assert_eq!(features.device_host_coherent_heap_bytes, 0);
        }
        assert_eq!(A8Support::default(), A8Support::NONE);
        assert_eq!(A8Support::NONE.native, TextureUsage::NONE);
        assert!(!A8Support::NONE.fallback);
    }

    /// The six usage flags of `bits`, bit 0 = sampled ... bit 5 = copy dest.
    fn usage(bits: u8) -> TextureUsage {
        TextureUsage {
            sampled: bits & 1 != 0,
            render_target: bits & 2 != 0,
            depth_stencil: bits & 4 != 0,
            unordered_access: bits & 8 != 0,
            copy_source: bits & 16 != 0,
            copy_dest: bits & 32 != 0,
        }
    }

    fn a8_desc(bits: u8, samples: u32) -> TextureDesc {
        TextureDesc {
            sample_count: samples,
            ..TextureDesc::texture_2d(8, 8, Format::A8Unorm, usage(bits))
        }
    }

    /// RFC 0011 section 4.5: `path` over every usage, every sample count and
    /// every rule (every native usage set, fallback on and off), against the
    /// rule written out flag by flag.
    #[test]
    fn a8_path_follows_the_usage_the_sample_count_and_the_rule() {
        // The fallback carries exactly sampled, render target and the copies.
        let fallback_bits = 1 | 2 | 16 | 32;
        assert_eq!(A8Support::FALLBACK_USAGE, usage(fallback_bits));

        let mut native_count = 0;
        let mut fallback_count = 0;
        let mut refused_count = 0;
        for native in 0..64u8 {
            for fallback in [false, true] {
                let rule = A8Support {
                    native: usage(native),
                    fallback,
                };
                for bits in 0..64u8 {
                    for samples in [1, 2, 4, 8, 16] {
                        let desc = a8_desc(bits, samples);
                        let expected = if bits == 0 {
                            None
                        } else if bits & !native == 0 {
                            Some(A8Path::Native)
                        } else if fallback && bits & !fallback_bits == 0 && samples == 1 {
                            Some(A8Path::Fallback)
                        } else {
                            None
                        };
                        assert_eq!(
                            rule.path(&desc),
                            expected,
                            "native {native:#08b} fallback {fallback} usage {bits:#08b} x{samples}"
                        );
                        match expected {
                            Some(A8Path::Native) => native_count += 1,
                            Some(A8Path::Fallback) => fallback_count += 1,
                            _ => refused_count += 1,
                        }
                    }
                }
            }
        }
        // Every outcome is reached, so the loop above is not vacuous.
        assert!(native_count > 0 && fallback_count > 0 && refused_count > 0);
    }

    #[test]
    fn a8_none_refuses_every_texture_and_the_two_paths_are_distinct() {
        for bits in 0..64u8 {
            for samples in [1, 2, 4, 8, 16] {
                assert_eq!(A8Support::NONE.path(&a8_desc(bits, samples)), None);
            }
        }
        // A fallback-only host takes a sampled single-sample texture, and a
        // multisampled one is refused rather than taken natively.
        let only_fallback = A8Support {
            native: TextureUsage::NONE,
            fallback: true,
        };
        assert_eq!(only_fallback.path(&a8_desc(1, 1)), Some(A8Path::Fallback));
        assert_eq!(only_fallback.path(&a8_desc(1, 4)), None);
        // Storage and depth are never the fallback's.
        assert_eq!(only_fallback.path(&a8_desc(1 | 8, 1)), None);
        assert_eq!(only_fallback.path(&a8_desc(4, 1)), None);
        // A native rule that covers a usage wins over the fallback flag, and
        // it carries the multisampled texture the fallback cannot.
        let both = A8Support {
            native: usage(1 | 2 | 8 | 16 | 32),
            fallback: true,
        };
        assert_eq!(both.path(&a8_desc(1 | 8, 1)), Some(A8Path::Native));
        assert_eq!(both.path(&a8_desc(2, 4)), Some(A8Path::Native));
        // A mixed host: render target and copies native, sampled falls back.
        let mixed = A8Support {
            native: usage(2 | 16 | 32),
            fallback: true,
        };
        assert_eq!(mixed.path(&a8_desc(2 | 16, 1)), Some(A8Path::Native));
        assert_eq!(mixed.path(&a8_desc(1 | 16, 1)), Some(A8Path::Fallback));
        assert_eq!(mixed.path(&a8_desc(1 | 16, 2)), None);
        // `path` is a `const fn`, so a caller can fix a path in a constant.
        const SAMPLED: TextureDesc = TextureDesc::texture_2d(
            4,
            4,
            Format::A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        );
        const PATH: Option<A8Path> = A8Support {
            native: TextureUsage::NONE,
            fallback: true,
        }
        .path(&SAMPLED);
        assert_eq!(PATH, Some(A8Path::Fallback));
    }

    #[test]
    fn texture_limits_check_every_axis_of_the_dimension() {
        let features = Features::minimal();
        let fits = TextureDesc::texture_2d(64, 64, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
        assert!(features.accepts_texture(&fits));

        let too_wide = TextureDesc::texture_2d(
            features.max_texture_2d + 1,
            1,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        );
        assert!(!features.accepts_texture(&too_wide));

        let too_deep = TextureDesc::texture_3d(
            4,
            4,
            features.max_texture_3d + 1,
            Format::R32Float,
            TextureUsage::SAMPLED,
        );
        assert!(!features.accepts_texture(&too_deep));

        let too_many_layers = TextureDesc::texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED)
            .with_layers(features.max_array_layers + 1);
        assert!(!features.accepts_texture(&too_many_layers));

        let too_many_mips = TextureDesc::texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED)
            .with_mips(features.max_mip_levels + 1);
        assert!(!features.accepts_texture(&too_many_mips));

        // A 1D or 2D description is not limited by the 3D edge.
        let wide_1d = TextureDesc::texture_1d(
            features.max_texture_3d + 1,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        );
        assert!(features.accepts_texture(&wide_1d));
        let too_wide_1d = TextureDesc::texture_1d(
            features.max_texture_2d + 1,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        );
        assert!(!features.accepts_texture(&too_wide_1d));
        let wide_2d = TextureDesc::texture_2d(
            features.max_texture_3d + 1,
            1,
            Format::R8Unorm,
            TextureUsage::SAMPLED,
        );
        assert!(features.accepts_texture(&wide_2d));
    }

    #[test]
    fn adapter_identity_is_readable_without_a_device() {
        let adapter = AdapterInfo::new("Neutral Adapter", 0x10de, 0x2684, Api::Vulkan);
        assert_eq!(adapter.name, "Neutral Adapter");
        assert_eq!(adapter.vendor_id, 0x10de);
        assert_eq!(adapter.api, Api::Vulkan);

        let info = DeviceInfo {
            api_version: (1, 3),
            driver_version: (24, 1),
            unified_memory: false,
            memory_budget: 8 << 30,
        };
        assert_eq!(info.api_version, (1, 3));
        assert!(!info.unified_memory);
    }
}
