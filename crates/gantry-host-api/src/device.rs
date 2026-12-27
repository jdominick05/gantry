//! V4: adapter identity, device information and the feature/limit record.
//!
//! These are reports, not negotiation: a host fills them once from the device it
//! opened and callers check them before using an optional path. A `false` flag
//! or a zero limit means "not available", never "unknown"; an implementation
//! that cannot answer must report the conservative value.

use crate::resource::{TextureDesc, TextureUsage};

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
    /// Reserved resources, tile pools and tile mappings ("sparse
    /// resources").
    pub sparse_resources: bool,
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
    /// Whether [`MemoryClass::DeviceHostCoherent`](crate::resource::MemoryClass::DeviceHostCoherent)
    /// buffers (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`, such as ReBAR
    /// discrete VRAM or unified APU memory) are supported. `false` in both
    /// presets and on `MockHost` until a host opts in.
    pub device_host_coherent_buffers: bool,
    /// Byte size of the largest device-local heap backing a
    /// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory type; `0` when
    /// [`Features::device_host_coherent_buffers`] is `false`.
    pub device_host_coherent_heap_bytes: u64,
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
