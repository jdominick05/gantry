//! Shared Vulkan context (V2a): instance, validation, device selection,
//! device, queue and surface. One setup for every host tool (M4/M6).

use crate::diagnostics::{Capability, RequiredCapabilities};
use crate::platform;
use anyhow::{anyhow, Result};
use ash::{vk, Entry};
use std::ffi::CStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
#[cfg(windows)]
use windows_sys::Win32::Foundation::{HINSTANCE, HWND};

/// The window a surface is created from.
///
/// Win32 uses the window and module instance handles. macOS borrows a
/// `CAMetalLayer` pointer; the layer must outlive this context and every
/// surface and swapchain created from it (RFC 0022 section 6.1). The type
/// exists on every platform so `Context` and every headless demo compile
/// everywhere.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub struct WindowTarget {
    pub hwnd: HWND,
    pub hinstance: HINSTANCE,
}

/// A borrowed `CAMetalLayer` pointer, owned by the caller's
/// [`crate::macos::Window`]. `Context` never retains or releases AppKit
/// objects; the layer must outlive the context and every surface/swapchain
/// created from it.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
pub struct WindowTarget {
    /// Borrowed `CAMetalLayer` pointer bits; owned by the caller's window.
    pub layer: usize,
}

#[cfg(target_os = "macos")]
impl WindowTarget {
    /// A window target borrowing the raw `CAMetalLayer` pointer bits.
    pub const fn from_layer(layer: usize) -> Self {
        Self { layer }
    }
}

/// No window backend is implemented on this platform yet.
#[cfg(not(any(windows, target_os = "macos")))]
#[derive(Clone, Copy, Debug)]
pub struct WindowTarget;

/// Validation errors the layer reported, across all contexts in the process.
static VALIDATION_ERRORS: AtomicUsize = AtomicUsize::new(0);

/// Errors the validation layer counted so far.
pub fn validation_errors() -> usize {
    VALIDATION_ERRORS.load(Ordering::Relaxed)
}

/// Features `Context` enabled, so later code never assumes one is present.
#[derive(Clone, Copy, Debug, Default)]
pub struct Features {
    pub robust_buffer_access: bool,
    pub descriptor_buffer: bool,
    pub descriptor_indexing: bool,
    /// `VkPhysicalDeviceVulkan12Features::runtimeDescriptorArray`, needed by
    /// RFC 0005's image and sampler runtime arrays.
    pub runtime_descriptor_array: bool,
    /// `descriptorBindingPartiallyBound`, so an unwritten slot reads as zero.
    pub descriptor_binding_partially_bound: bool,
    /// `descriptorBindingSampledImageUpdateAfterBind`: gates
    /// `UPDATE_AFTER_BIND` bindings of `SAMPLED_IMAGE`, `SAMPLER` and
    /// `COMBINED_IMAGE_SAMPLER` descriptors (VUID 03006). Enabled only where
    /// `VK_EXT_descriptor_buffer` is not available (RFC 0023).
    pub descriptor_binding_sampled_image_update_after_bind: bool,
    /// `descriptorBindingStorageImageUpdateAfterBind`: gates update-after-bind
    /// bindings of `STORAGE_IMAGE` descriptors (VUID 03007). Enabled only
    /// where `VK_EXT_descriptor_buffer` is not available (RFC 0023).
    pub descriptor_binding_storage_image_update_after_bind: bool,
    /// `shaderSampledImageArrayNonUniformIndexing`, so a T# slot may differ
    /// per invocation.
    pub shader_sampled_image_array_non_uniform_indexing: bool,
    /// `shaderStorageImageArrayNonUniformIndexing`, so a UAV T# slot may
    /// differ per invocation.
    pub shader_storage_image_array_non_uniform_indexing: bool,
    /// `shaderStorageImageReadWithoutFormat`, so an `OpTypeImage` with
    /// `Unknown` format may read storage images (RFC 0005 binding 2).
    pub shader_storage_image_read_without_format: bool,
    /// `shaderStorageImageWriteWithoutFormat`, so an `OpTypeImage` with
    /// `Unknown` format may write storage images (RFC 0005 binding 2).
    pub shader_storage_image_write_without_format: bool,
    pub draw_indirect_count: bool,
    pub subgroup_size_control: bool,
    pub compute_full_subgroups: bool,
    /// `VkPhysicalDeviceMaintenance5Features::maintenance5`: the feature that
    /// exposes `VK_FORMAT_A8_UNORM` to a Vulkan 1.3 device through
    /// `VK_KHR_maintenance5` (RFC 0011 section 5.1).
    pub maintenance5: bool,
    /// `subgroupBroadcastDynamicId`: a mask-relative `OpGroupNonUniformBroadcast`
    /// id (the first active lane, or a computed `v_readlane` index) needs it.
    pub subgroup_broadcast_dynamic_id: bool,
    /// `shaderSubgroupExtendedTypes`: allows 8/16/64-bit integer and 16-bit
    /// float types in Vulkan `OpGroupNonUniform*` subgroup operations.
    pub shader_subgroup_extended_types: bool,
    /// `VkPhysicalDeviceSubgroupProperties::supportedStages` and
    /// `supportedOperations`: the stages that may use group operations and
    /// whether BALLOT is available (RFC 0006 section 4.6).
    pub subgroup_supported_stages: vk::ShaderStageFlags,
    pub subgroup_supported_operations: vk::SubgroupFeatureFlags,
    /// `VkPhysicalDeviceSubgroupProperties::quadOperationsInAllStages`: allows
    /// `QUAD` subgroup operations outside fragment and compute stages.
    pub quad_operations_in_all_stages: bool,
    /// `VkPhysicalDeviceSubgroupProperties::subgroupSize`: the device's default
    /// subgroup width.
    pub subgroup_size: u32,
    /// `VkPhysicalDeviceSubgroupSizeControlProperties`: the exact widths a
    /// wave-state pipeline may request and the stages that accept them.
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_workgroup_subgroups: u32,
    pub required_subgroup_size_stages: vk::ShaderStageFlags,
    /// `VkPhysicalDeviceLimits::maxComputeSharedMemorySize`: the Workgroup
    /// bytes a pipeline may declare (RFC 0007 section 5.2).
    pub max_compute_shared_memory_size: u32,
    /// `VkPhysicalDeviceFeatures::samplerAnisotropy`: enables anisotropic
    /// texture filtering up to `limits.maxSamplerAnisotropy`.
    pub sampler_anisotropy: bool,
    /// `VkPhysicalDeviceVulkan13Features::shaderDemoteToHelperInvocation`: allows
    /// `Capability DemoteToHelperInvocation` in fragment shaders.
    pub shader_demote_to_helper_invocation: bool,
    /// `VkPhysicalDeviceFeatures::imageCubeArray`: enables `TYPE_CUBE_ARRAY`
    /// image views.
    pub image_cube_array: bool,
    /// `VkPhysicalDeviceFeatures::shaderImageGatherExtended`: enables runtime
    /// `Offset` on `OpImageGather` / `OpImageDrefGather`.
    pub shader_image_gather_extended: bool,
    /// `VkPhysicalDeviceFeatures::shaderResourceMinLod`: enables `Capability MinLod`.
    pub shader_resource_min_lod: bool,
    /// `VkPhysicalDeviceFeatures::textureCompressionBC`: enables BC1-BC7 formats.
    pub texture_compression_bc: bool,
    /// `VkPhysicalDeviceFeatures::multiDrawIndirect`: enables multi-draw
    /// indirect calls (`draw_count > 1`).
    pub multi_draw_indirect: bool,
    /// `VkPhysicalDeviceFeatures::occlusionQueryPrecise`: enables precise
    /// occlusion queries (`VK_QUERY_CONTROL_PRECISE_BIT`).
    pub occlusion_query_precise: bool,
    /// `VkQueueFamilyProperties::timestampValidBits` for the chosen queue
    /// family (`0` when timestamps are unsupported on the queue).
    pub timestamp_valid_bits: u32,
    /// `VkPhysicalDeviceVulkan12Features::samplerMirrorClampToEdge`: enables
    /// `VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE` ("mirror once").
    pub sampler_mirror_clamp_to_edge: bool,
    /// `VkPhysicalDeviceVulkan12Features::samplerFilterMinmax`: enables
    /// `VkSamplerReductionModeCreateInfo` with `MIN` or `MAX` (RFC 0012 SX2).
    pub sampler_filter_minmax: bool,
    /// `VkPhysicalDeviceSamplerFilterMinmaxProperties::filterMinmaxImageComponentMapping`:
    /// whether min/max filtering reads every component of a view whose
    /// component mapping is not the identity. Without it only `r` is defined
    /// for such a view, and an `A8Unorm` fallback view (RFC 0011 section 5.2)
    /// is one.
    pub filter_minmax_image_component_mapping: bool,
    /// `VkPhysicalDeviceCustomBorderColorFeaturesEXT::customBorderColors`
    /// (`VK_EXT_custom_border_color`, RFC 0012 SX3): enables
    /// `VK_BORDER_COLOR_FLOAT_CUSTOM_EXT`.
    pub custom_border_colors: bool,
    /// `customBorderColorWithoutFormat`: a custom colour that names no format
    /// (`VK_FORMAT_UNDEFINED`), which a sampler needs because it meets its
    /// image at run time (`VUID-VkSamplerCustomBorderColorCreateInfoEXT-format-04014`).
    pub custom_border_color_without_format: bool,
    /// `VkPhysicalDeviceCustomBorderColorPropertiesEXT::maxCustomBorderColorSamplers`:
    /// the most samplers with a custom border colour alive at once
    /// (`VUID-VkSamplerCreateInfo-None-04012`); 0 without the extension.
    pub max_custom_border_color_samplers: u32,
    /// `VkPhysicalDeviceBorderColorSwizzleFeaturesEXT::borderColorSwizzle`
    /// (`VK_EXT_border_color_swizzle`): a sampler may name the component
    /// mapping its border colour is read with.
    pub border_color_swizzle: bool,
    /// `borderColorSwizzleFromImage`: the border colour is swizzled by the
    /// view's own component mapping, so the A8 fallback view (RFC 0011
    /// section 5.2) reads a defined border (RFC 0012 section 14.3).
    pub border_color_swizzle_from_image: bool,
    /// What the device reports for `VK_EXT_mesh_shader` (RFC 0014 section
    /// 7.2): the extension, `meshShader` and the limits, whether or not the
    /// device was created with them. All zero or false where the extension is
    /// not offered.
    pub mesh: MeshLimits,
    /// `VK_EXT_mesh_shader` and its `meshShader` feature are enabled on the
    /// device: [`MeshLimits::meets_floor`] held when it was created. Only
    /// `meshShader` is enabled, never `taskShader`, `multiviewMeshShader`,
    /// `primitiveFragmentShadingRateMeshShader` or `meshShaderQueries`
    /// (RFC 0014 D12).
    pub mesh_shader: bool,
    /// `VkPhysicalDeviceFeatures::depthBounds`: the depth bounds test is
    /// supported and enabled (from the fresh core struct, like every core
    /// flag). A pipeline that enables the bounds test needs it
    /// (`Features::depth_bounds` on the neutral host).
    pub depth_bounds: bool,
    /// `VK_EXT_conservative_rasterization` is enabled on the device: the
    /// extension was offered, so it is enabled. The extension has no
    /// feature struct to enable from a fresh one; offering it is the whole
    /// gate, and [`Self::conservative_raster_limits`] carries its
    /// properties. A pipeline that asks for conservative rasterization
    /// needs it (`Features::conservative_rasterization` on the neutral
    /// host).
    pub conservative_rasterization: bool,
    /// What [`Self::conservative_rasterization`]'s device reports for
    /// `VK_EXT_conservative_rasterization` when it is not enabled: every
    /// size 0 and every flag false.
    pub conservative_raster_limits: ConservativeRasterLimits,
    /// `VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR::fragmentShaderBarycentric`
    /// (`VK_KHR_fragment_shader_barycentric`): fragment shaders may declare
    /// `Capability FragmentBarycentricKHR` / `BuiltIn BaryCoordKHR` (issue #373).
    pub fragment_shader_barycentric: bool,
    /// `VkPhysicalDeviceFragmentShaderBarycentricPropertiesKHR::triStripVertexOrderIndependentOfProvokingVertex`:
    /// when `true`, `BaryCoordKHR` on triangle strips does not follow
    /// provoking-vertex order, so `TriangleStrip` pipelines using it are refused.
    pub barycentric_tri_strip_independent: bool,
    /// `VkPhysicalDeviceFeatures::shaderClipDistance`: allows `Capability ClipDistance`
    /// and `BuiltIn ClipDistance` in shader modules.
    pub shader_clip_distance: bool,
    /// `VkPhysicalDeviceFeatures::shaderCullDistance`: allows `Capability CullDistance`
    /// and `BuiltIn CullDistance` in shader modules.
    pub shader_cull_distance: bool,
    /// `VkPhysicalDeviceLimits::maxClipDistances`.
    pub max_clip_distances: u32,
    /// `VkPhysicalDeviceLimits::maxCullDistances`.
    pub max_cull_distances: u32,
    /// `VkPhysicalDeviceLimits::maxCombinedClipAndCullDistances`.
    pub max_combined_clip_and_cull_distances: u32,
    /// `VkPhysicalDeviceVulkan12Features::shaderOutputLayer`: allows
    /// `Capability ShaderLayer` (`BuiltIn Layer`) in vertex and mesh modules.
    pub shader_output_layer: bool,
    /// `VkPhysicalDeviceVulkan12Features::shaderOutputViewportIndex`: allows
    /// `Capability ShaderViewportIndex` (`BuiltIn ViewportIndex`); gated on
    /// `multiViewport` (`VUID-VkPhysicalDeviceVulkan12Features-shaderOutputViewportIndex-02819`).
    pub shader_output_viewport_index: bool,
    /// `VkPhysicalDeviceFeatures::multiViewport`: allows multiple viewports and
    /// `Capability MultiViewport`, and is required to enable `shaderOutputViewportIndex`.
    pub multi_viewport: bool,
    /// `VkPhysicalDeviceFeatures::largePoints`: allows point sizes larger than
    /// `1.0` (up to `point_size_range[1]`).
    pub large_points: bool,
    /// `VkPhysicalDeviceLimits::pointSizeRange`.
    pub point_size_range: [f32; 2],
    /// `VkPhysicalDeviceFeatures::depthBiasClamp`: allows non-zero `DepthBias::clamp`.
    pub depth_bias_clamp: bool,
    /// `VkPhysicalDeviceFeatures::dualSrcBlend`: allows dual-source `BlendFactor::Src1*` variants.
    pub dual_src_blend: bool,
    /// `VkPhysicalDeviceExternalMemoryHostPropertiesEXT::minImportedHostPointerAlignment`
    /// when `VK_EXT_external_memory_host` is enabled on the device.
    pub external_memory_host_alignment: Option<u64>,
    /// `VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT::shaderImageInt64Atomics`.
    pub shader_image_int64_atomics: bool,
    /// `VkPhysicalDeviceVulkan12Features::separateDepthStencilLayouts`: allows
    /// independent image layouts for the depth and stencil aspects of a
    /// combined depth/stencil image.
    pub separate_depth_stencil_layouts: bool,
    /// `VK_KHR_portability_subset` as advertised and enabled, with the
    /// portability features the device supports. All false on drivers that do
    /// not advertise the extension (Windows/Linux), where no portability
    /// restriction applies.
    pub portability_subset: PortabilitySubset,
}

/// Update-after-bind descriptor limits from
/// `VkPhysicalDeviceVulkan12Properties` and the per-set total from
/// `VkPhysicalDeviceMaintenance3Properties` (RFC 0023).
///
/// The fixed texture set's legacy descriptor-set backend is created with
/// `VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT`, so its slot
/// counts are fitted against these limits rather than
/// `VkPhysicalDeviceLimits::maxPerStageDescriptor*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpdateAfterBindLimits {
    pub max_per_stage_descriptor_samplers: u32,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_per_stage_descriptor_storage_images: u32,
    /// `VkPhysicalDeviceDescriptorIndexingProperties::maxPerStageUpdateAfterBindResources`.
    pub max_per_stage_resources: u32,
    pub max_descriptor_set_samplers: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptors_in_all_pools: u32,
    /// `VkPhysicalDeviceMaintenance3Properties::maxPerSetDescriptors`: the
    /// maximum total number of descriptors in one descriptor set. This is a
    /// Maintenance3 limit rather than an update-after-bind limit, stored here
    /// because it bounds the legacy fixed set's total
    /// (`images + samplers + storage_images`) together with
    /// `max_descriptors_in_all_pools`.
    pub max_per_set_descriptors: u32,
}

impl UpdateAfterBindLimits {
    pub fn from_vulkan(
        properties: &vk::PhysicalDeviceVulkan12Properties<'_>,
        maintenance3: &vk::PhysicalDeviceMaintenance3Properties<'_>,
    ) -> Self {
        Self {
            max_per_stage_descriptor_samplers: properties
                .max_per_stage_descriptor_update_after_bind_samplers,
            max_per_stage_descriptor_sampled_images: properties
                .max_per_stage_descriptor_update_after_bind_sampled_images,
            max_per_stage_descriptor_storage_images: properties
                .max_per_stage_descriptor_update_after_bind_storage_images,
            max_per_stage_resources: properties.max_per_stage_update_after_bind_resources,
            max_descriptor_set_samplers: properties.max_descriptor_set_update_after_bind_samplers,
            max_descriptor_set_sampled_images: properties
                .max_descriptor_set_update_after_bind_sampled_images,
            max_descriptor_set_storage_images: properties
                .max_descriptor_set_update_after_bind_storage_images,
            max_descriptors_in_all_pools: properties.max_update_after_bind_descriptors_in_all_pools,
            max_per_set_descriptors: maintenance3.max_per_set_descriptors,
        }
    }
}

/// `VK_KHR_portability_subset` on a portability driver such as MoltenVK
/// (RFC 0019).
///
/// The extension is mandatory whenever the device advertises it, and its
/// feature struct names optional behaviour the implementation may lack. The
/// host queries `VkPhysicalDevicePortabilitySubsetFeaturesKHR` once, enables
/// only the bits the device reports, records the result here, and treats an
/// unsupported bit as a named refusal rather than assuming the capability.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PortabilitySubset {
    /// The device advertised and enabled `VK_KHR_portability_subset`.
    pub extension: bool,
    /// `constantAlphaColorBlendFactors`: `CONSTANT_ALPHA` /
    /// `ONE_MINUS_CONSTANT_ALPHA` as colour source or destination factors.
    pub constant_alpha_color_blend_factors: bool,
    /// `events`: Vulkan event objects.
    pub events: bool,
    /// `imageViewFormatReinterpretation`: views whose format differs from the image.
    pub image_view_format_reinterpretation: bool,
    /// `imageViewFormatSwizzle`: image view component swizzles.
    pub image_view_format_swizzle: bool,
    /// `imageView2DOn3DImage`: a 2D view of a 3D image.
    pub image_view_2d_on_3d_image: bool,
    /// `multisampleArrayImage`: multisampled array images.
    pub multisample_array_image: bool,
    /// `mutableComparisonSamplers`: comparison state toggled on a sampler.
    pub mutable_comparison_samplers: bool,
    /// `pointPolygons`: point polygon rasterization mode.
    pub point_polygons: bool,
    /// `samplerMipLodBias`: non-zero sampler mipmap LOD bias.
    pub sampler_mip_lod_bias: bool,
    /// `separateStencilMaskRef`: different front and back stencil masks.
    pub separate_stencil_mask_ref: bool,
    /// `shaderSampleRateInterpolationFunctions`: sample-rate interpolation.
    pub shader_sample_rate_interpolation_functions: bool,
    /// `tessellationIsolines`: isoline tessellation.
    pub tessellation_isolines: bool,
    /// `tessellationPointMode`: point tessellation mode.
    pub tessellation_point_mode: bool,
    /// `triangleFans`: triangle fan primitive topology.
    pub triangle_fans: bool,
    /// `vertexAttributeAccessBeyondStride`: vertex attribute reads past stride.
    pub vertex_attribute_access_beyond_stride: bool,
    /// `VkPhysicalDevicePortabilitySubsetPropertiesKHR::minVertexInputBindingStrideAlignment`
    /// (0 without the extension).
    pub min_vertex_input_binding_stride_alignment: u32,
}

impl PortabilitySubset {
    /// Read the feature bits the device reports. Without the extension every
    /// field is false and no portability restriction is claimed.
    pub fn from_vulkan(
        extension: bool,
        features: &vk::PhysicalDevicePortabilitySubsetFeaturesKHR<'_>,
    ) -> Self {
        if !extension {
            return Self::default();
        }
        let bit = |value: vk::Bool32| value == vk::TRUE;
        Self {
            extension: true,
            constant_alpha_color_blend_factors: bit(features.constant_alpha_color_blend_factors),
            events: bit(features.events),
            image_view_format_reinterpretation: bit(features.image_view_format_reinterpretation),
            image_view_format_swizzle: bit(features.image_view_format_swizzle),
            image_view_2d_on_3d_image: bit(features.image_view2_d_on3_d_image),
            multisample_array_image: bit(features.multisample_array_image),
            mutable_comparison_samplers: bit(features.mutable_comparison_samplers),
            point_polygons: bit(features.point_polygons),
            sampler_mip_lod_bias: bit(features.sampler_mip_lod_bias),
            separate_stencil_mask_ref: bit(features.separate_stencil_mask_ref),
            shader_sample_rate_interpolation_functions: bit(
                features.shader_sample_rate_interpolation_functions
            ),
            tessellation_isolines: bit(features.tessellation_isolines),
            tessellation_point_mode: bit(features.tessellation_point_mode),
            triangle_fans: bit(features.triangle_fans),
            vertex_attribute_access_beyond_stride: bit(
                features.vertex_attribute_access_beyond_stride
            ),
            min_vertex_input_binding_stride_alignment: 0,
        }
    }

    /// A fresh `VkPhysicalDevicePortabilitySubsetFeaturesKHR` enabling exactly
    /// the bits this value records as supported; unsupported bits stay false.
    pub fn enable_info(&self) -> vk::PhysicalDevicePortabilitySubsetFeaturesKHR<'static> {
        let enabled = |value: bool| {
            if self.extension && value {
                vk::TRUE
            } else {
                vk::FALSE
            }
        };
        let mut info = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
        info.constant_alpha_color_blend_factors = enabled(self.constant_alpha_color_blend_factors);
        info.events = enabled(self.events);
        info.image_view_format_reinterpretation = enabled(self.image_view_format_reinterpretation);
        info.image_view_format_swizzle = enabled(self.image_view_format_swizzle);
        info.image_view2_d_on3_d_image = enabled(self.image_view_2d_on_3d_image);
        info.multisample_array_image = enabled(self.multisample_array_image);
        info.mutable_comparison_samplers = enabled(self.mutable_comparison_samplers);
        info.point_polygons = enabled(self.point_polygons);
        info.sampler_mip_lod_bias = enabled(self.sampler_mip_lod_bias);
        info.separate_stencil_mask_ref = enabled(self.separate_stencil_mask_ref);
        info.shader_sample_rate_interpolation_functions =
            enabled(self.shader_sample_rate_interpolation_functions);
        info.tessellation_isolines = enabled(self.tessellation_isolines);
        info.tessellation_point_mode = enabled(self.tessellation_point_mode);
        info.triangle_fans = enabled(self.triangle_fans);
        info.vertex_attribute_access_beyond_stride =
            enabled(self.vertex_attribute_access_beyond_stride);
        info
    }

    fn effective(&self, supported: bool) -> bool {
        !self.extension || supported
    }

    /// Constant-alpha colour blend factors are usable (VUIDs 04454/04455).
    pub fn allows_constant_alpha_color_blend_factors(&self) -> bool {
        self.effective(self.constant_alpha_color_blend_factors)
    }

    /// Views may use a format different from the image (sRGB/linear partner,
    /// `R64_UINT` over `R32G32_UINT`).
    pub fn allows_image_view_format_reinterpretation(&self) -> bool {
        self.effective(self.image_view_format_reinterpretation)
    }

    /// Views may swizzle components (the A8 fallback slot view relies on it).
    pub fn allows_image_view_format_swizzle(&self) -> bool {
        self.effective(self.image_view_format_swizzle)
    }

    /// Samplers may request a non-zero mipmap LOD bias.
    pub fn allows_sampler_mip_lod_bias(&self) -> bool {
        self.effective(self.sampler_mip_lod_bias)
    }

    /// Multisampled array images (`sampleCount > 1` and `arrayLayers > 1`).
    pub fn allows_multisample_array_image(&self) -> bool {
        self.effective(self.multisample_array_image)
    }

    /// Samplers may carry comparison state (`compareEnable = VK_TRUE`).
    pub fn allows_mutable_comparison_samplers(&self) -> bool {
        self.effective(self.mutable_comparison_samplers)
    }

    /// The effective `maxSamplerLodBias`: zero where the portability subset
    /// is enabled and `samplerMipLodBias` is not supported.
    pub fn effective_max_sampler_lod_bias(&self, max_lod_bias: f32) -> f32 {
        if self.allows_sampler_mip_lod_bias() {
            max_lod_bias
        } else {
            0.0
        }
    }

    /// Vertex binding stride alignment the device requires (1 when the
    /// extension is not advertised or reports no restriction).
    pub fn min_vertex_stride_alignment(&self) -> u32 {
        if self.extension {
            self.min_vertex_input_binding_stride_alignment.max(1)
        } else {
            1
        }
    }

    /// One probe row per portability subset flag; no flag rows are emitted
    /// when the extension is not advertised.
    pub fn capability_rows(&self) -> Vec<Capability> {
        let mut rows = vec![Capability::optional("portabilitySubset", self.extension)];
        if !self.extension {
            return rows;
        }
        let flags = [
            (
                "portabilitySubset.constantAlphaColorBlendFactors",
                self.constant_alpha_color_blend_factors,
            ),
            ("portabilitySubset.events", self.events),
            (
                "portabilitySubset.imageViewFormatReinterpretation",
                self.image_view_format_reinterpretation,
            ),
            (
                "portabilitySubset.imageViewFormatSwizzle",
                self.image_view_format_swizzle,
            ),
            (
                "portabilitySubset.imageView2DOn3DImage",
                self.image_view_2d_on_3d_image,
            ),
            (
                "portabilitySubset.multisampleArrayImage",
                self.multisample_array_image,
            ),
            (
                "portabilitySubset.mutableComparisonSamplers",
                self.mutable_comparison_samplers,
            ),
            ("portabilitySubset.pointPolygons", self.point_polygons),
            (
                "portabilitySubset.samplerMipLodBias",
                self.sampler_mip_lod_bias,
            ),
            (
                "portabilitySubset.separateStencilMaskRef",
                self.separate_stencil_mask_ref,
            ),
            (
                "portabilitySubset.shaderSampleRateInterpolationFunctions",
                self.shader_sample_rate_interpolation_functions,
            ),
            (
                "portabilitySubset.tessellationIsolines",
                self.tessellation_isolines,
            ),
            (
                "portabilitySubset.tessellationPointMode",
                self.tessellation_point_mode,
            ),
            ("portabilitySubset.triangleFans", self.triangle_fans),
            (
                "portabilitySubset.vertexAttributeAccessBeyondStride",
                self.vertex_attribute_access_beyond_stride,
            ),
        ];
        rows.extend(
            flags
                .into_iter()
                .map(|(name, supported)| Capability::optional(name, supported)),
        );
        rows.push(
            Capability::optional(
                "portabilitySubset.minVertexInputBindingStrideAlignment",
                self.min_vertex_input_binding_stride_alignment >= 1,
            )
            .detail(format!(
                "{} byte(s)",
                self.min_vertex_input_binding_stride_alignment
            )),
        );
        rows
    }
}

impl Features {
    /// The shader stages a pipeline layout or push-constant range of this
    /// device may name: every stage the host builds a pipeline for, plus the
    /// mesh stage where the device enabled it (RFC 0014 section 7.2). A stage
    /// bit the device did not enable is invalid in a layout, so the mesh bit
    /// follows [`Self::mesh_shader`] and nothing else.
    pub fn pipeline_stages(&self) -> vk::ShaderStageFlags {
        if self.mesh_shader {
            crate::texture::STAGES | vk::ShaderStageFlags::MESH_EXT
        } else {
            crate::texture::STAGES
        }
    }

    /// RFC 0012 section 13.2: the device proves custom border colours exactly
    /// when it enables `customBorderColors` **and**
    /// `customBorderColorWithoutFormat`, because a sampler meets its image at
    /// run time and so cannot name a format, and it allows at least one such
    /// sampler.
    pub fn sampler_custom_border_colors(&self) -> bool {
        self.custom_border_colors
            && self.custom_border_color_without_format
            && self.max_custom_border_color_samplers > 0
    }

    /// RFC 0012 section 13.2: the device proves min/max reduction exactly when
    /// it enables `samplerFilterMinmax` **and** reports
    /// `filterMinmaxImageComponentMapping`, because the host cannot see which
    /// view a sampler will meet and a fallback A8 view has a non-identity
    /// component mapping.
    pub fn sampler_reduction(&self) -> bool {
        self.sampler_filter_minmax && self.filter_minmax_image_component_mapping
    }
}

/// What a device reports for `VK_EXT_mesh_shader` (RFC 0014 section 7.2): the
/// extension, the `meshShader` feature and the limits the host checks a mesh
/// pipeline against. One value serves `Context`, `VkHost::mesh_limits()` and
/// `probe`, so the two programs print and decide from the same numbers.
///
/// Every field is zero or false where the extension is not offered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshLimits {
    /// `VK_EXT_mesh_shader` is among the device's extensions.
    pub extension: bool,
    /// `VkPhysicalDeviceMeshShaderFeaturesEXT::meshShader` as the device
    /// reports it.
    pub mesh_shader: bool,
    /// `maxMeshWorkGroupInvocations`.
    pub max_work_group_invocations: u32,
    /// `maxMeshWorkGroupSize`.
    pub max_work_group_size: [u32; 3],
    /// `maxMeshWorkGroupCount`.
    pub max_work_group_count: [u32; 3],
    /// `maxMeshWorkGroupTotalCount`.
    pub max_work_group_total_count: u32,
    /// `maxMeshOutputVertices`.
    pub max_output_vertices: u32,
    /// `maxMeshOutputPrimitives`.
    pub max_output_primitives: u32,
    /// `maxMeshOutputMemorySize`, in bytes.
    pub max_output_memory_size: u32,
    /// `maxMeshSharedMemorySize`, in bytes: the `Workgroup` storage of a mesh
    /// module (RFC 0014 section 5.9).
    pub max_shared_memory_size: u32,
    /// `maxMeshPayloadAndSharedMemorySize`, in bytes. A pipeline without a task
    /// stage has no payload, so it is a second bound on the shared memory.
    pub max_payload_and_shared_memory_size: u32,
    /// `meshOutputPerVertexGranularity`.
    pub output_per_vertex_granularity: u32,
    /// `meshOutputPerPrimitiveGranularity`.
    pub output_per_primitive_granularity: u32,
    /// `maxPreferredMeshWorkGroupInvocations`: a performance hint, never a
    /// limit (RFC 0014 section 7.2 and risk R6).
    pub max_preferred_work_group_invocations: u32,
}

impl MeshLimits {
    /// The group size, output vertex count and output primitive count the
    /// evidence needs (RFC 0014 D1): 128 invocations, 128 vertices, 128
    /// primitives. Vulkan's own floors are 128 invocations and 256 vertices
    /// and primitives, so the check can only fail on a non-conformant report.
    pub const FLOOR: u32 = 128;

    /// The limits from the two structures the driver filled in. `extension`
    /// says whether the device offers `VK_EXT_mesh_shader` at all; without it
    /// the structures are not read and every limit is zero.
    pub fn from_vulkan(
        extension: bool,
        features: &vk::PhysicalDeviceMeshShaderFeaturesEXT<'_>,
        properties: &vk::PhysicalDeviceMeshShaderPropertiesEXT<'_>,
    ) -> Self {
        if !extension {
            return Self::default();
        }
        Self {
            extension,
            mesh_shader: features.mesh_shader == vk::TRUE,
            max_work_group_invocations: properties.max_mesh_work_group_invocations,
            max_work_group_size: properties.max_mesh_work_group_size,
            max_work_group_count: properties.max_mesh_work_group_count,
            max_work_group_total_count: properties.max_mesh_work_group_total_count,
            max_output_vertices: properties.max_mesh_output_vertices,
            max_output_primitives: properties.max_mesh_output_primitives,
            max_output_memory_size: properties.max_mesh_output_memory_size,
            max_shared_memory_size: properties.max_mesh_shared_memory_size,
            max_payload_and_shared_memory_size: properties.max_mesh_payload_and_shared_memory_size,
            output_per_vertex_granularity: properties.mesh_output_per_vertex_granularity,
            output_per_primitive_granularity: properties.mesh_output_per_primitive_granularity,
            max_preferred_work_group_invocations: properties
                .max_preferred_mesh_work_group_invocations,
        }
    }

    /// Ask `pd` (RFC 0014 section 7.2): the extension from `extensions`, then
    /// `meshShader` and the limits through the physical-device queries, which
    /// are asked only where the extension is offered.
    pub fn query(instance: &ash::Instance, pd: vk::PhysicalDevice, extensions: &[String]) -> Self {
        let extension = extensions
            .iter()
            .any(|name| name.as_str() == "VK_EXT_mesh_shader");
        if !extension {
            return Self::default();
        }
        let mut features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut supported = vk::PhysicalDeviceFeatures2::default().push_next(&mut features);
        unsafe { instance.get_physical_device_features2(pd, &mut supported) };
        let mut properties = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut properties);
        unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
        Self::from_vulkan(extension, &features, &properties)
    }

    /// RFC 0014 D10: the device can run the mesh pipelines this host builds
    /// when the extension is offered, `meshShader` is reported and the floor
    /// of [`Self::FLOOR`] invocations, group width, vertices and primitives
    /// holds. This is the condition `Features::mesh_shaders` takes in H3, and
    /// the one `Context` enables the extension on.
    pub fn meets_floor(&self) -> bool {
        self.extension
            && self.mesh_shader
            && self.max_work_group_invocations >= Self::FLOOR
            && self.max_work_group_size[0] >= Self::FLOOR
            && self.max_output_vertices >= Self::FLOOR
            && self.max_output_primitives >= Self::FLOOR
    }

    /// The line `probe` prints for a device, in the form RFC 0014 section
    /// 12.1 gives for slice H2. A device without the extension prints
    /// `mesh_extension=false` and zeros.
    pub fn summary(&self) -> String {
        format!(
            "mesh_extension={} maxMeshWorkGroupInvocations={} maxMeshOutputVertices={} maxMeshOutputPrimitives={} maxPreferredMeshWorkGroupInvocations={}",
            self.extension,
            self.max_work_group_invocations,
            self.max_output_vertices,
            self.max_output_primitives,
            self.max_preferred_work_group_invocations,
        )
    }
}

/// What a device reports for `VK_EXT_conservative_rasterization`: the
/// extension and its properties, whether or not the device was created with
/// it. One value serves `Context` and `probe`, so the two agree by
/// construction. Every field is zero or false where the extension is not
/// offered. The extension carries no feature struct: it is enabled by being
/// listed, and the properties below are all a pipeline can ask about.
///
/// The base overestimation size is the growth a conservative primitive may
/// take at each edge beyond the exact coverage rule, in pixels; even at
/// 0.0 the overestimate rule itself (a fragment wherever any part of the
/// pixel rectangle is covered) still applies, so a size of 0 does not mean
/// conservative rasterization does nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConservativeRasterLimits {
    /// `VK_EXT_conservative_rasterization` is among the device's extensions.
    pub extension: bool,
    /// `primitiveOverestimationSize`, in pixels: the base growth at each
    /// edge in overestimate mode.
    pub primitive_overestimation_size: f32,
    /// `maxExtraPrimitiveOverestimationSize`, in pixels: the most extra
    /// growth a pipeline may ask for past the base size. This host never
    /// asks for extra.
    pub max_extra_primitive_overestimation_size: f32,
    /// `extraPrimitiveOverestimationSizeGranularity`, in pixels.
    pub extra_primitive_overestimation_size_granularity: f32,
    /// `primitiveUnderestimation`: the underestimate mode is supported in
    /// addition to overestimate. This host never asks for it.
    pub primitive_underestimation: bool,
    /// `conservativePointAndLineRasterization`: conservative rasterization
    /// may be applied to point and line primitives, not only triangles.
    /// Without it a conservative point or line pipeline is refused.
    pub conservative_point_and_line_rasterization: bool,
    /// `degenerateTrianglesRasterized`: zero-area triangles are rasterized
    /// in conservative mode.
    pub degenerate_triangles_rasterized: bool,
}

impl ConservativeRasterLimits {
    /// The limits from the structure the driver filled in. `extension`
    /// says whether the device offers `VK_EXT_conservative_rasterization`
    /// at all; without it the structure is not read and every field is
    /// zero or false.
    pub fn from_vulkan(
        extension: bool,
        properties: &vk::PhysicalDeviceConservativeRasterizationPropertiesEXT<'_>,
    ) -> Self {
        if !extension {
            return Self::default();
        }
        Self {
            extension,
            primitive_overestimation_size: properties.primitive_overestimation_size,
            max_extra_primitive_overestimation_size: properties
                .max_extra_primitive_overestimation_size,
            extra_primitive_overestimation_size_granularity: properties
                .extra_primitive_overestimation_size_granularity,
            primitive_underestimation: properties.primitive_underestimation == vk::TRUE,
            conservative_point_and_line_rasterization: properties
                .conservative_point_and_line_rasterization
                == vk::TRUE,
            degenerate_triangles_rasterized: properties.degenerate_triangles_rasterized == vk::TRUE,
        }
    }

    /// Ask `pd`: the extension from `extensions`, then the properties
    /// through the physical-device query, asked only where the extension
    /// is offered.
    pub fn query(instance: &ash::Instance, pd: vk::PhysicalDevice, extensions: &[String]) -> Self {
        let extension = extensions
            .iter()
            .any(|name| name.as_str() == "VK_EXT_conservative_rasterization");
        if !extension {
            return Self::default();
        }
        let mut properties = vk::PhysicalDeviceConservativeRasterizationPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut properties);
        unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
        Self::from_vulkan(extension, &properties)
    }

    /// The line `probe` prints for a device. A device without the extension
    /// prints `extension=false` and zeros.
    pub fn summary(&self) -> String {
        format!(
            "conservative_extension={} primitiveOverestimationSize={} maxExtraPrimitiveOverestimationSize={} conservativePointAndLineRasterization={}",
            self.extension,
            self.primitive_overestimation_size,
            self.max_extra_primitive_overestimation_size,
            self.conservative_point_and_line_rasterization,
        )
    }
}

/// The subgroup operations a module actually emits. RFC 0006's wave decisions
/// need the ballot, S6b's broadcasts need `subgroupBroadcastDynamicId`, and S7c's
/// DPP needs SHUFFLE (plus the ballot for a `fi = 0` DPP).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubgroupOps {
    pub ballot: bool,
    pub shuffle: bool,
    pub arithmetic: bool,
    pub broadcast_dynamic_id: bool,
}

impl SubgroupOps {
    /// An S6 wave-state module: the lane ballot and mask-relative broadcasts.
    pub const WAVE: Self = Self {
        ballot: true,
        shuffle: false,
        arithmetic: false,
        broadcast_dynamic_id: true,
    };

    /// An S7c DPP module: the shuffle and, for `fi = 0`, the EXEC ballot.
    pub const DPP: Self = Self {
        ballot: true,
        shuffle: true,
        arithmetic: false,
        broadcast_dynamic_id: false,
    };
}

/// How an exact subgroup-width request is provided to a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupSizeMode {
    /// Chain `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` carrying
    /// the requested width.
    Explicit,
    /// Omit the required-size structure. The device's reported default
    /// subgroup width equals the requested width.
    DefaultWidthFallback,
}

/// The subgroup-size strategy selected for a requested width.
///
/// `width` is always the requested width. Callers chain the required-size
/// structure only when [`Self::required_size_width`] returns `Some`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubgroupSizePlan {
    pub width: u32,
    pub mode: SubgroupSizeMode,
}

impl SubgroupSizePlan {
    /// The width to chain in `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`,
    /// or `None` when the pipeline is created without that structure.
    ///
    /// `Explicit` chains the requested width; `DefaultWidthFallback` omits the
    /// structure so the implementation uses its default width. Gantry never
    /// sets `ALLOW_VARYING_SUBGROUP_SIZE_BIT`.
    pub fn required_size_width(self) -> Option<u32> {
        match self.mode {
            SubgroupSizeMode::Explicit => Some(self.width),
            SubgroupSizeMode::DefaultWidthFallback => None,
        }
    }
}

/// Why a requested exact subgroup width cannot be provided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupSizeRefusal {
    /// The width is zero or not a power of two.
    InvalidWidth,
    /// Explicit stage size control is available, but the width is outside
    /// `minSubgroupSize..=maxSubgroupSize`.
    UnsupportedWidth,
    /// `subgroupSizeControl` is unavailable and the width is not the device's
    /// reported default subgroup width.
    MissingSizeControl,
    /// The stage is not in the device's `supportedStages`.
    MissingStage,
    /// `subgroupSizeControl` is enabled, but the stage is absent from
    /// `requiredSubgroupSizeStages` and the width is not the device's reported
    /// default subgroup width.
    MissingStageControl,
    /// A required subgroup operation or `subgroupBroadcastDynamicId` is
    /// unsupported.
    MissingOperations,
    /// `REQUIRE_FULL_SUBGROUPS_BIT` needs `computeFullSubgroups`.
    MissingFullSubgroups,
    /// The workgroup size violates the subgroup-size workgroup constraints
    /// (`VUID-VkPipelineShaderStageCreateInfo-pNext-02756`,
    /// `-pNext-02757`, or `-flags-02759`), or the workgroup size is unknown.
    WorkgroupSize,
}

impl SubgroupSizeRefusal {
    /// A short stable description of the refusal reason.
    pub fn reason(self) -> &'static str {
        match self {
            Self::InvalidWidth => "subgroup width is zero or not a power of two",
            Self::UnsupportedWidth => {
                "subgroup width is outside the device's minSubgroupSize..=maxSubgroupSize range"
            }
            Self::MissingSizeControl => {
                "device lacks subgroupSizeControl and the width is not its default subgroup size"
            }
            Self::MissingStage => "shader stage lacks subgroup operations support",
            Self::MissingStageControl => {
                "stage lacks requiredSubgroupSizeStages support and the width is not the device's default subgroup size"
            }
            Self::MissingOperations => "required subgroup operations are not supported",
            Self::MissingFullSubgroups => "computeFullSubgroups is not supported",
            Self::WorkgroupSize => "workgroup size violates the subgroup-size constraints",
        }
    }
}

impl std::fmt::Display for SubgroupSizeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.reason())
    }
}

impl std::error::Error for SubgroupSizeRefusal {}

/// The capability snapshot the pure subgroup-size decision reads.
///
/// Copied from [`Features`] for [`Context`] callers, or from
/// `vkhost::shaders::SubgroupCaps` for `VkHost` callers, so both share one
/// predicate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SubgroupSizeCapabilities {
    pub(crate) subgroup_size_control: bool,
    pub(crate) compute_full_subgroups: bool,
    pub(crate) min_subgroup_size: u32,
    pub(crate) max_subgroup_size: u32,
    pub(crate) max_compute_workgroup_subgroups: u32,
    pub(crate) required_subgroup_size_stages: vk::ShaderStageFlags,
    pub(crate) default_subgroup_size: u32,
    pub(crate) supported_stages: vk::ShaderStageFlags,
    pub(crate) supported_operations: vk::SubgroupFeatureFlags,
    pub(crate) subgroup_broadcast_dynamic_id: bool,
}

impl SubgroupSizeCapabilities {
    pub(crate) fn from_features(features: &Features) -> Self {
        Self {
            subgroup_size_control: features.subgroup_size_control,
            compute_full_subgroups: features.compute_full_subgroups,
            min_subgroup_size: features.min_subgroup_size,
            max_subgroup_size: features.max_subgroup_size,
            max_compute_workgroup_subgroups: features.max_compute_workgroup_subgroups,
            required_subgroup_size_stages: features.required_subgroup_size_stages,
            default_subgroup_size: features.subgroup_size,
            supported_stages: features.subgroup_supported_stages,
            supported_operations: features.subgroup_supported_operations,
            subgroup_broadcast_dynamic_id: features.subgroup_broadcast_dynamic_id,
        }
    }
}

/// The subgroup operations one request requires: exact feature flags plus
/// whether a mask-relative broadcast needs `subgroupBroadcastDynamicId`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SubgroupSizeOps {
    pub(crate) operations: vk::SubgroupFeatureFlags,
    pub(crate) broadcast_dynamic_id: bool,
}

impl SubgroupOps {
    /// The capability requirement this operation set asks of the device.
    /// `BASIC` is always required, matching `Context`'s compute wave-state
    /// contract. `VkHost` instead passes the exact flags its SPIR-V scan
    /// found, which may be empty when a pinned module performs no subgroup
    /// operations.
    pub(crate) fn requirements(self) -> SubgroupSizeOps {
        let mut operations = vk::SubgroupFeatureFlags::BASIC;
        if self.ballot {
            operations |= vk::SubgroupFeatureFlags::BALLOT;
        }
        if self.shuffle {
            operations |= vk::SubgroupFeatureFlags::SHUFFLE;
        }
        if self.arithmetic {
            operations |= vk::SubgroupFeatureFlags::ARITHMETIC;
        }
        SubgroupSizeOps {
            operations,
            broadcast_dynamic_id: self.broadcast_dynamic_id,
        }
    }
}

impl Features {
    /// Decide how an exact subgroup width `width` for `stage` is satisfied.
    ///
    /// This is the shared pure capability decision behind
    /// [`Context::compute_subgroup_size_plan_ops`] and `VkHost`. It never
    /// silently accepts a different width:
    ///
    /// 1. **Explicit**: when `subgroupSizeControl` is enabled and `stage` is in
    ///    `requiredSubgroupSizeStages`, the width must be a power of two inside
    ///    `minSubgroupSize..=maxSubgroupSize`, the stage and `operations` must
    ///    be supported, `require_full_subgroups` needs `computeFullSubgroups`,
    ///    and the workgroup must satisfy the explicit-chain VUIDs
    ///    (`02756`/`02757`). The returned plan chains
    ///    `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`.
    /// 2. **Exact default-width fallback**: otherwise the request is accepted
    ///    only when `width` is a power of two equal to the reported default
    ///    `subgroupSize`, `stage`, `operations` and `subgroupBroadcastDynamicId`
    ///    are supported, and for `require_full_subgroups` `computeFullSubgroups`
    ///    is supported and the mesh X size is a multiple of `width` (`02759`).
    ///    The plan omits the required-size structure and never sets
    ///    `ALLOW_VARYING_SUBGROUP_SIZE_BIT`.
    /// 3. Otherwise a specific [`SubgroupSizeRefusal`] names the missing
    ///    capability or constraint.
    ///
    /// Workgroup constraints are checked only when `local_size` is `Some`;
    /// `None` skips them, matching [`Context::compute_subgroup_size_plan_ops`]
    /// (which has no module `LocalSize`). `VkHost` and the mesh checks always
    /// enforce them with a resolved `LocalSize`.
    ///
    /// **Spec caveat:** Gantry emits SPIR-V 1.6, so a stage created without
    /// the required-size structure still permits varying subgroup sizes in
    /// `[minSubgroupSize, maxSubgroupSize]` (Shaders "Varying Subgroup Size").
    /// The fallback is guaranteed exact when the range is a singleton; on a
    /// wider range such as MoltenVK's `4..=32` with default `32`, it relies on
    /// the implementation honoring its advertised default width. Hardware
    /// validation on Apple Silicon is the evidence; this is not general
    /// Vulkan subgroup-size pinning.
    pub fn subgroup_size_plan(
        &self,
        width: u32,
        stage: vk::ShaderStageFlags,
        operations: SubgroupOps,
        require_full_subgroups: bool,
        local_size: Option<[u32; 3]>,
    ) -> std::result::Result<SubgroupSizePlan, SubgroupSizeRefusal> {
        plan_subgroup_size(
            &SubgroupSizeCapabilities::from_features(self),
            width,
            stage,
            operations.requirements(),
            require_full_subgroups,
            local_size,
            local_size.is_some(),
        )
    }
}

/// The shared pure subgroup-size decision.
///
/// `check_workgroup` is false only when the caller has no module `LocalSize`
/// ([`Context`]'s compute-side capability check and
/// [`Features::subgroup_size_plan`] with `local_size: None`); `VkHost` and the
/// mesh checks always enforce the workgroup constraints.
pub(crate) fn plan_subgroup_size(
    caps: &SubgroupSizeCapabilities,
    requested: u32,
    stage: vk::ShaderStageFlags,
    ops: SubgroupSizeOps,
    require_full_subgroups: bool,
    local_size: Option<[u32; 3]>,
    check_workgroup: bool,
) -> std::result::Result<SubgroupSizePlan, SubgroupSizeRefusal> {
    if requested == 0 || !requested.is_power_of_two() {
        return Err(SubgroupSizeRefusal::InvalidWidth);
    }
    let operations_supported = caps.supported_operations.contains(ops.operations)
        && (!ops.broadcast_dynamic_id || caps.subgroup_broadcast_dynamic_id);
    let ops_used = !ops.operations.is_empty() || ops.broadcast_dynamic_id;
    let explicit_stage_control =
        caps.subgroup_size_control && caps.required_subgroup_size_stages.contains(stage);
    if explicit_stage_control {
        if requested < caps.min_subgroup_size || requested > caps.max_subgroup_size {
            return Err(SubgroupSizeRefusal::UnsupportedWidth);
        }
        // Preserve VkHost's existing explicit behavior: a module that
        // declares no subgroup operations does not gain a subgroup-stage gate
        // (Module::check only gates stage/ops when the module uses them).
        if ops_used && !caps.supported_stages.contains(stage) {
            return Err(SubgroupSizeRefusal::MissingStage);
        }
        if !operations_supported {
            return Err(SubgroupSizeRefusal::MissingOperations);
        }
        if require_full_subgroups && !caps.compute_full_subgroups {
            return Err(SubgroupSizeRefusal::MissingFullSubgroups);
        }
        if check_workgroup {
            check_explicit_subgroup_workgroup(caps, requested, stage, local_size)?;
        }
        return Ok(SubgroupSizePlan {
            width: requested,
            mode: SubgroupSizeMode::Explicit,
        });
    }
    // Explicit stage size control is unavailable. Accept only the exact
    // device-reported default width; never a different width.
    if requested != caps.default_subgroup_size {
        return Err(if caps.subgroup_size_control {
            SubgroupSizeRefusal::MissingStageControl
        } else {
            SubgroupSizeRefusal::MissingSizeControl
        });
    }
    if !caps.supported_stages.contains(stage) {
        return Err(SubgroupSizeRefusal::MissingStage);
    }
    if !operations_supported {
        return Err(SubgroupSizeRefusal::MissingOperations);
    }
    if require_full_subgroups {
        if !caps.compute_full_subgroups {
            return Err(SubgroupSizeRefusal::MissingFullSubgroups);
        }
        if check_workgroup {
            let Some([lx, _, _]) = local_size else {
                return Err(SubgroupSizeRefusal::WorkgroupSize);
            };
            // Without the required-size structure, REQUIRE_FULL_SUBGROUPS
            // requires X to be a multiple of the default subgroup size
            // (VUID-VkPipelineShaderStageCreateInfo-flags-02759). The
            // explicit-only 02756 product bound does not apply.
            if lx % requested != 0 {
                return Err(SubgroupSizeRefusal::WorkgroupSize);
            }
        }
    }
    Ok(SubgroupSizePlan {
        width: requested,
        mode: SubgroupSizeMode::DefaultWidthFallback,
    })
}

fn check_explicit_subgroup_workgroup(
    caps: &SubgroupSizeCapabilities,
    width: u32,
    stage: vk::ShaderStageFlags,
    local_size: Option<[u32; 3]>,
) -> std::result::Result<(), SubgroupSizeRefusal> {
    if stage == vk::ShaderStageFlags::COMPUTE {
        let Some([lx, ly, lz]) = local_size else {
            return Err(SubgroupSizeRefusal::WorkgroupSize);
        };
        let threads = u128::from(lx) * u128::from(ly) * u128::from(lz);
        let max_threads = u128::from(width) * u128::from(caps.max_compute_workgroup_subgroups);
        if threads > max_threads {
            return Err(SubgroupSizeRefusal::WorkgroupSize);
        }
    } else if stage == vk::ShaderStageFlags::MESH_EXT {
        let Some([lx, ly, lz]) = local_size else {
            return Err(SubgroupSizeRefusal::WorkgroupSize);
        };
        if lx % width != 0 {
            return Err(SubgroupSizeRefusal::WorkgroupSize);
        }
        let invocations = u128::from(lx) * u128::from(ly) * u128::from(lz);
        let max_invocations = u128::from(width) * u128::from(caps.max_compute_workgroup_subgroups);
        if invocations > max_invocations {
            return Err(SubgroupSizeRefusal::WorkgroupSize);
        }
    }
    Ok(())
}

pub struct Context {
    pub entry: Entry,
    pub instance: ash::Instance,
    pub device: Arc<ash::Device>,
    pub pd: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pub family: u32,
    pub name: String,
    pub limits: vk::PhysicalDeviceLimits,
    /// Update-after-bind descriptor limits (RFC 0023).
    pub update_after_bind: UpdateAfterBindLimits,
    pub features: Features,
    pub surface: Option<vk::SurfaceKHR>,
    pub external_memory_host: Option<ash::ext::external_memory_host::Device>,
    get_device_fault_info: Option<vk::PFN_vkGetDeviceFaultInfoEXT>,
    debug: Option<DebugUtils>,
}

struct DebugUtils {
    loader: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if !data.is_null() {
        let message = CStr::from_ptr((*data).p_message).to_string_lossy();
        eprintln!("[validation] {severity:?} {types:?}: {message}");
        // Loader noise is typed GENERAL; a VALIDATION error is a real API
        // error and must fail the run.
        if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
            && types.contains(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
        {
            VALIDATION_ERRORS.fetch_add(1, Ordering::Relaxed);
        }
    }
    vk::FALSE
}

/// A fresh `VkDebugUtilsMessengerCreateInfoEXT`; never reused, because
/// `push_next` mutates the `pNext` of the struct it extends.
fn debug_messenger_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(debug_callback))
}

impl Context {
    pub fn new(
        validation: bool,
        device: Option<usize>,
        window: Option<WindowTarget>,
    ) -> Result<Self> {
        let entry = platform::load_entry()?;
        let instance_portability = platform::portability_enumeration(&entry);
        let app = vk::ApplicationInfo::default()
            .application_name(c"vulkan-backend")
            .api_version(vk::make_api_version(0, 1, 3, 0));

        let layers = unsafe { entry.enumerate_instance_layer_properties()? };
        let has_validation = layers.iter().any(|layer| {
            unsafe { CStr::from_ptr(layer.layer_name.as_ptr()) }.to_string_lossy()
                == "VK_LAYER_KHRONOS_validation"
        });
        let enable = validation && has_validation;
        if validation && !has_validation {
            eprintln!("validation requested, but VK_LAYER_KHRONOS_validation is not installed");
        }

        let mut extensions: Vec<*const std::ffi::c_char> = Vec::new();
        if let Some(name) = instance_portability.extension_name() {
            extensions.push(name.as_ptr());
        }
        if window.is_some() {
            extensions.push(ash::khr::surface::NAME.as_ptr());
            #[cfg(windows)]
            extensions.push(ash::khr::win32_surface::NAME.as_ptr());
            #[cfg(target_os = "macos")]
            {
                let offered = unsafe { entry.enumerate_instance_extension_properties(None)? };
                let has_metal = offered.iter().any(|extension| {
                    unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) }.to_string_lossy()
                        == "VK_EXT_metal_surface"
                });
                if !has_metal {
                    return Err(anyhow!(
                        "VK_EXT_metal_surface is not offered by the Vulkan loader/ICD; macOS window presentation requires MoltenVK with VK_EXT_metal_surface"
                    ));
                }
                extensions.push(ash::ext::metal_surface::NAME.as_ptr());
            }
        }
        if enable {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let layer_names: Vec<*const i8> = if enable {
            vec![c"VK_LAYER_KHRONOS_validation".as_ptr()]
        } else {
            Vec::new()
        };
        let mut validation_features = vk::ValidationFeaturesEXT::default()
            .enabled_validation_features(&[
                vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION,
            ]);
        // Two independent infos: `push_next` writes the chain pointer into the
        // struct it extends, so the instance chain and the messenger call must
        // not share one.
        let mut instance_messenger = debug_messenger_info();
        let instance_debug_messenger = debug_messenger_info();
        let mut instance_info = vk::InstanceCreateInfo::default()
            .flags(instance_portability.flags())
            .application_info(&app)
            .enabled_extension_names(&extensions)
            .enabled_layer_names(&layer_names);
        if enable {
            instance_info = instance_info.push_next(&mut validation_features);
            instance_info = instance_info.push_next(&mut instance_messenger);
        }
        let instance = unsafe { entry.create_instance(&instance_info, None)? };

        let debug = if enable {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let messenger =
                unsafe { loader.create_debug_utils_messenger(&instance_debug_messenger, None)? };
            Some(DebugUtils { loader, messenger })
        } else {
            None
        };

        let surface_fn = ash::khr::surface::Instance::new(&entry, &instance);
        let surface = if let Some(target) = window {
            #[cfg(windows)]
            {
                let win32_fn = ash::khr::win32_surface::Instance::new(&entry, &instance);
                Some(unsafe {
                    win32_fn.create_win32_surface(
                        &vk::Win32SurfaceCreateInfoKHR::default()
                            .hwnd(target.hwnd as vk::HWND)
                            .hinstance(target.hinstance as vk::HINSTANCE),
                        None,
                    )?
                })
            }
            #[cfg(target_os = "macos")]
            {
                if target.layer == 0 {
                    return Err(anyhow!("window target has no CAMetalLayer"));
                }
                let metal = ash::ext::metal_surface::Instance::new(&entry, &instance);
                let info = vk::MetalSurfaceCreateInfoEXT::default()
                    .layer(target.layer as *const vk::CAMetalLayer);
                let surface = unsafe { metal.create_metal_surface(&info, None) }
                    .map_err(|error| anyhow!("vkCreateMetalSurfaceEXT failed: {error}"))?;
                Some(surface)
            }
            #[cfg(not(any(windows, target_os = "macos")))]
            {
                let _ = target;
                return Err(anyhow!(
                    "a window was requested, but no surface backend exists on this platform"
                ));
            }
        } else {
            None
        };

        let mut candidates: Vec<(i32, vk::PhysicalDevice, u32, String)> = Vec::new();
        let mut rejected: Vec<String> = Vec::new();
        for (index, pd) in unsafe { instance.enumerate_physical_devices()? }
            .iter()
            .enumerate()
        {
            if device.is_some_and(|wanted| wanted != index) {
                continue;
            }
            let props = unsafe { instance.get_physical_device_properties(*pd) };
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if props.api_version < vk::make_api_version(0, 1, 3, 0) {
                let major = vk::api_version_major(props.api_version);
                let minor = vk::api_version_minor(props.api_version);
                rejected.push(format!(
                    "device {index} ({name}): API {major}.{minor} below Vulkan 1.3"
                ));
                continue;
            }
            let extensions: Vec<String> = unsafe {
                instance
                    .enumerate_device_extension_properties(*pd)?
                    .iter()
                    .map(|e| {
                        CStr::from_ptr(e.extension_name.as_ptr())
                            .to_string_lossy()
                            .into_owned()
                    })
                    .collect()
            };
            // A surface needs VK_KHR_swapchain; a headless context does not.
            if surface.is_some() && !extensions.iter().any(|name| name == "VK_KHR_swapchain") {
                rejected.push(format!(
                    "device {index} ({name}): missing VK_KHR_swapchain for the window surface"
                ));
                continue;
            }
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut v12)
                .push_next(&mut v13);
            unsafe { instance.get_physical_device_features2(*pd, &mut features) };
            let required = RequiredCapabilities::from_vulkan(props.api_version, &v12, &v13);
            let missing = required.missing();
            if !missing.is_empty() {
                rejected.push(format!(
                    "device {index} ({name}): missing required {}",
                    missing.join(", ")
                ));
                continue;
            }
            let family = unsafe { instance.get_physical_device_queue_family_properties(*pd) }
                .iter()
                .enumerate()
                .find_map(|(i, family)| {
                    if !family
                        .queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                    {
                        return None;
                    }
                    if let Some(surface) = surface {
                        if !unsafe {
                            surface_fn
                                .get_physical_device_surface_support(*pd, i as u32, surface)
                                .unwrap_or(false)
                        } {
                            return None;
                        }
                    }
                    Some(i as u32)
                });
            let Some(family) = family else {
                rejected.push(format!(
                    "device {index} ({name}): no graphics/compute queue{}",
                    if surface.is_some() {
                        " with presentation support"
                    } else {
                        ""
                    }
                ));
                continue;
            };
            let score = if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                1
            } else {
                0
            };
            candidates.push((score, *pd, family, name));
        }
        let mut best: Option<(i32, vk::PhysicalDevice, u32, String)> = None;
        for candidate in candidates {
            if best.as_ref().is_none_or(|current| candidate.0 > current.0) {
                best = Some(candidate);
            }
        }
        let (_, pd, family, name) = best.ok_or_else(|| {
            let detail = if rejected.is_empty() {
                String::new()
            } else {
                format!("; rejected: {}", rejected.join(" | "))
            };
            anyhow!(
                "no Vulkan 1.3 device with the required features and a graphics/compute queue{}{detail}",
                if surface.is_some() {
                    " + swapchain"
                } else {
                    ""
                }
            )
        })?;
        let timestamp_valid_bits =
            unsafe { instance.get_physical_device_queue_family_properties(pd) }[family as usize]
                .timestamp_valid_bits;

        // Query first, then build the enable structs from scratch: the query
        // marks every supported flag, and handing that back enables features
        // we never asked for (which stalls vkCreateDevice on this driver).
        let device_extensions: Vec<String> = unsafe {
            instance
                .enumerate_device_extension_properties(pd)?
                .iter()
                .map(|extension| {
                    CStr::from_ptr(extension.extension_name.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                })
                .collect()
        };
        let maintenance5_extension = device_extensions
            .iter()
            .any(|name| name == "VK_KHR_maintenance5");
        // RFC 0012 SX3: `VK_EXT_border_color_swizzle` depends on
        // `VK_EXT_custom_border_color`, so it is considered only where the
        // device has both.
        let custom_border_extension = device_extensions
            .iter()
            .any(|name| name == "VK_EXT_custom_border_color");
        let border_swizzle_extension = custom_border_extension
            && device_extensions
                .iter()
                .any(|name| name == "VK_EXT_border_color_swizzle");
        let barycentric_extension = device_extensions
            .iter()
            .any(|name| name == "VK_KHR_fragment_shader_barycentric");
        let device_fault_extension = device_extensions
            .iter()
            .any(|name| name == "VK_EXT_device_fault");
        let image_atomic_int64_extension = device_extensions
            .iter()
            .any(|name| name == "VK_EXT_shader_image_atomic_int64");
        let portability_subset_extension = device_extensions
            .iter()
            .any(|name| name == "VK_KHR_portability_subset");
        let mut query12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut query13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut query_m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        let mut query_cb = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        let mut query_swizzle = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default();
        let mut query_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut query_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let mut query_img64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut query_portability = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
        let mut supported = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut query12)
            .push_next(&mut query13);
        if maintenance5_extension {
            supported = supported.push_next(&mut query_m5);
        }
        if custom_border_extension {
            supported = supported.push_next(&mut query_cb);
        }
        if border_swizzle_extension {
            supported = supported.push_next(&mut query_swizzle);
        }
        if barycentric_extension {
            supported = supported.push_next(&mut query_bary);
        }
        if device_fault_extension {
            supported = supported.push_next(&mut query_fault);
        }
        if image_atomic_int64_extension {
            supported = supported.push_next(&mut query_img64);
        }
        if portability_subset_extension {
            supported = supported.push_next(&mut query_portability);
        }
        unsafe { instance.get_physical_device_features2(pd, &mut supported) };
        let s = supported.features;
        let s12 = query12;
        let s13 = query13;
        let portability_subset =
            PortabilitySubset::from_vulkan(portability_subset_extension, &query_portability);
        let mut enabled_portability = portability_subset.enable_info();
        let maintenance5 = maintenance5_extension && query_m5.maintenance5 == vk::TRUE;
        let barycentric_enabled =
            barycentric_extension && query_bary.fragment_shader_barycentric == vk::TRUE;
        let device_fault_enabled = device_fault_extension && query_fault.device_fault == vk::TRUE;
        // The R64 view over an R32G32 image is format reinterpretation: do
        // not enable the 64-bit image atomic path where portability subset
        // says the view format cannot change.
        let image_atomic_int64_enabled = image_atomic_int64_extension
            && query_img64.shader_image_int64_atomics == vk::TRUE
            && portability_subset.allows_image_view_format_reinterpretation();
        let mut enabled_img64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        if image_atomic_int64_enabled {
            enabled_img64.shader_image_int64_atomics = vk::TRUE;
        }
        let mut enabled_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        if device_fault_enabled {
            enabled_fault.device_fault = vk::TRUE;
        }
        let mut enabled_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        if barycentric_enabled {
            enabled_bary.fragment_shader_barycentric = vk::TRUE;
        }
        // RFC 0014 section 7.2: `VK_EXT_mesh_shader` is enabled where the
        // device offers it, reports `meshShader` and meets the floor the host
        // builds mesh pipelines for. Only `meshShader` is enabled, from a
        // fresh struct: the query struct marks `taskShader`, multiview, the
        // fragment-shading-rate and the query features too, and handing them
        // back would enable features nothing here uses.
        let mesh = MeshLimits::query(&instance, pd, &device_extensions);
        let mesh_enabled = mesh.meets_floor();
        let mut enabled_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        enabled_mesh.mesh_shader = if mesh_enabled { vk::TRUE } else { vk::FALSE };
        // RFC 0012 SX3: each extension is enabled where the device has it, and
        // each feature is enabled from a fresh struct, flag by flag, from its
        // own query bit, like every optional feature. The host proves custom
        // border colours only when both of the first extension's features hold
        // (`Features::sampler_custom_border_colors`); the swizzle extension
        // matters on its own, because the A8 fallback view's border is defined
        // only with `borderColorSwizzleFromImage` (RFC 0012 section 14.3).
        let mut enabled_cb = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        if custom_border_extension {
            enabled_cb.custom_border_colors = query_cb.custom_border_colors;
            enabled_cb.custom_border_color_without_format =
                query_cb.custom_border_color_without_format;
        }
        let mut enabled_swizzle = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default();
        if border_swizzle_extension {
            enabled_swizzle.border_color_swizzle = query_swizzle.border_color_swizzle;
            enabled_swizzle.border_color_swizzle_from_image =
                query_swizzle.border_color_swizzle_from_image;
        }
        let mut core = vk::PhysicalDeviceFeatures::default();
        core.robust_buffer_access = s.robust_buffer_access;
        core.image_cube_array = s.image_cube_array;
        core.independent_blend = s.independent_blend;
        core.geometry_shader = s.geometry_shader;
        core.tessellation_shader = s.tessellation_shader;
        core.sample_rate_shading = s.sample_rate_shading;
        core.dual_src_blend = s.dual_src_blend;
        core.logic_op = s.logic_op;
        core.multi_draw_indirect = s.multi_draw_indirect;
        core.draw_indirect_first_instance = s.draw_indirect_first_instance;
        core.depth_clamp = s.depth_clamp;
        core.depth_bias_clamp = s.depth_bias_clamp;
        core.fill_mode_non_solid = s.fill_mode_non_solid;
        core.depth_bounds = s.depth_bounds;
        core.multi_viewport = s.multi_viewport;
        core.sampler_anisotropy = s.sampler_anisotropy;
        core.texture_compression_bc = s.texture_compression_bc;
        core.occlusion_query_precise = s.occlusion_query_precise;
        core.pipeline_statistics_query = s.pipeline_statistics_query;
        core.vertex_pipeline_stores_and_atomics = s.vertex_pipeline_stores_and_atomics;
        core.fragment_stores_and_atomics = s.fragment_stores_and_atomics;
        core.shader_image_gather_extended = s.shader_image_gather_extended;
        core.shader_storage_image_extended_formats = s.shader_storage_image_extended_formats;
        core.shader_storage_image_read_without_format = s.shader_storage_image_read_without_format;
        core.shader_storage_image_write_without_format =
            s.shader_storage_image_write_without_format;
        core.shader_uniform_buffer_array_dynamic_indexing =
            s.shader_uniform_buffer_array_dynamic_indexing;
        core.shader_sampled_image_array_dynamic_indexing =
            s.shader_sampled_image_array_dynamic_indexing;
        core.shader_storage_buffer_array_dynamic_indexing =
            s.shader_storage_buffer_array_dynamic_indexing;
        core.shader_storage_image_array_dynamic_indexing =
            s.shader_storage_image_array_dynamic_indexing;
        core.shader_clip_distance = s.shader_clip_distance;
        core.shader_cull_distance = s.shader_cull_distance;
        core.shader_float64 = s.shader_float64;
        core.shader_int64 = s.shader_int64;
        core.shader_int16 = s.shader_int16;
        core.shader_resource_residency = s.shader_resource_residency;
        core.shader_resource_min_lod = s.shader_resource_min_lod;
        core.large_points = s.large_points;
        core.variable_multisample_rate = s.variable_multisample_rate;
        core.inherited_queries = s.inherited_queries;

        let mut enabled12 = vk::PhysicalDeviceVulkan12Features::default();
        enabled12.timeline_semaphore = vk::TRUE;
        enabled12.buffer_device_address = vk::TRUE;
        enabled12.descriptor_indexing = s12.descriptor_indexing;
        enabled12.shader_sampled_image_array_non_uniform_indexing =
            s12.shader_sampled_image_array_non_uniform_indexing;
        enabled12.shader_storage_buffer_array_non_uniform_indexing =
            s12.shader_storage_buffer_array_non_uniform_indexing;
        enabled12.shader_storage_image_array_non_uniform_indexing =
            s12.shader_storage_image_array_non_uniform_indexing;
        enabled12.descriptor_binding_partially_bound = s12.descriptor_binding_partially_bound;
        enabled12.descriptor_binding_variable_descriptor_count =
            s12.descriptor_binding_variable_descriptor_count;
        enabled12.runtime_descriptor_array = s12.runtime_descriptor_array;
        enabled12.draw_indirect_count = s12.draw_indirect_count;
        enabled12.subgroup_broadcast_dynamic_id = s12.subgroup_broadcast_dynamic_id;
        enabled12.shader_subgroup_extended_types = s12.shader_subgroup_extended_types;
        enabled12.sampler_mirror_clamp_to_edge = s12.sampler_mirror_clamp_to_edge;
        // RFC 0012 SX2: min/max sampler reduction, core in Vulkan 1.2.
        enabled12.sampler_filter_minmax = s12.sampler_filter_minmax;
        enabled12.shader_output_layer = s12.shader_output_layer;
        enabled12.shader_output_viewport_index = enable_shader_output_viewport_index(
            core.multi_viewport,
            s12.shader_output_viewport_index,
        );
        enabled12.separate_depth_stencil_layouts = s12.separate_depth_stencil_layouts;
        let mut enabled13 = vk::PhysicalDeviceVulkan13Features::default();
        enabled13.dynamic_rendering = vk::TRUE;
        enabled13.synchronization2 = vk::TRUE;
        enabled13.maintenance4 = s13.maintenance4;
        enabled13.subgroup_size_control = s13.subgroup_size_control;
        enabled13.compute_full_subgroups = s13.compute_full_subgroups;
        enabled13.shader_demote_to_helper_invocation = s13.shader_demote_to_helper_invocation;
        // RFC 0011 section 5.1: `VK_FORMAT_A8_UNORM` needs the maintenance5
        // feature, enabled from a fresh struct like every optional feature.
        let mut enabled_m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        enabled_m5.maintenance5 = if maintenance5 { vk::TRUE } else { vk::FALSE };

        // Optional: descriptor buffers. Enabled only if the device has both the
        // extension and the feature.
        let mut query_db = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut db_supported = {
            let names: Vec<String> = unsafe {
                instance
                    .enumerate_device_extension_properties(pd)?
                    .iter()
                    .map(|extension| {
                        CStr::from_ptr(extension.extension_name.as_ptr())
                            .to_string_lossy()
                            .into_owned()
                    })
                    .collect()
            };
            names.iter().any(|name| name == "VK_EXT_descriptor_buffer")
        };
        if db_supported {
            let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut query_db);
            unsafe { instance.get_physical_device_features2(pd, &mut query) };
            db_supported = query_db.descriptor_buffer == vk::TRUE;
        }
        let mut enabled_db = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        enabled_db.descriptor_buffer = if db_supported { vk::TRUE } else { vk::FALSE };
        // RFC 0023: the update-after-bind layout/pool only exists on the
        // legacy backend. Enable the two feature bits only where descriptor
        // buffers are unavailable, so device creation on DB devices (Windows /
        // Linux / lavapipe) is unchanged.
        enabled12.descriptor_binding_sampled_image_update_after_bind = if !db_supported {
            s12.descriptor_binding_sampled_image_update_after_bind
        } else {
            vk::FALSE
        };
        enabled12.descriptor_binding_storage_image_update_after_bind = if !db_supported {
            s12.descriptor_binding_storage_image_update_after_bind
        } else {
            vk::FALSE
        };

        // RFC 0006 section 4.6: a wave-state module requests its exact wave
        // width. Record the subgroup properties so `ComputePipeline::new` can
        // refuse a device that cannot provide it instead of splitting the
        // wave into two 32-lane subgroups.
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut size_control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut minmax = vk::PhysicalDeviceSamplerFilterMinmaxProperties::default();
        let mut custom_border_properties =
            vk::PhysicalDeviceCustomBorderColorPropertiesEXT::default();
        // Conservative rasterization's properties, asked only where the
        // extension is offered, like the mesh limits.
        let conservative_extension = device_extensions
            .iter()
            .any(|name| name == "VK_EXT_conservative_rasterization");
        let ext_host_mem_extension = device_extensions
            .iter()
            .any(|name| name == "VK_EXT_external_memory_host");
        let mut ext_host_mem_properties =
            vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut conservative_properties =
            vk::PhysicalDeviceConservativeRasterizationPropertiesEXT::default();
        let mut barycentric_properties =
            vk::PhysicalDeviceFragmentShaderBarycentricPropertiesKHR::default();
        let mut portability_properties =
            vk::PhysicalDevicePortabilitySubsetPropertiesKHR::default();
        let mut vulkan12_properties = vk::PhysicalDeviceVulkan12Properties::default();
        let mut maintenance3_properties = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut subgroup_properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup)
            .push_next(&mut size_control)
            .push_next(&mut minmax)
            .push_next(&mut vulkan12_properties)
            .push_next(&mut maintenance3_properties);
        if custom_border_extension {
            subgroup_properties = subgroup_properties.push_next(&mut custom_border_properties);
        }
        if conservative_extension {
            subgroup_properties = subgroup_properties.push_next(&mut conservative_properties);
        }
        if barycentric_extension {
            subgroup_properties = subgroup_properties.push_next(&mut barycentric_properties);
        }
        if ext_host_mem_extension {
            subgroup_properties = subgroup_properties.push_next(&mut ext_host_mem_properties);
        }
        if portability_subset_extension {
            subgroup_properties = subgroup_properties.push_next(&mut portability_properties);
        }
        unsafe {
            instance.get_physical_device_properties2(pd, &mut subgroup_properties);
        }
        let limits = unsafe { instance.get_physical_device_properties(pd) }.limits;
        let mut portability_subset = portability_subset;
        if portability_subset_extension {
            portability_subset.min_vertex_input_binding_stride_alignment =
                portability_properties.min_vertex_input_binding_stride_alignment;
        }
        let enabled = Features {
            robust_buffer_access: core.robust_buffer_access == vk::TRUE,
            descriptor_indexing: s12.descriptor_indexing == vk::TRUE,
            runtime_descriptor_array: s12.runtime_descriptor_array == vk::TRUE,
            descriptor_binding_partially_bound: s12.descriptor_binding_partially_bound == vk::TRUE,
            descriptor_binding_sampled_image_update_after_bind: enabled12
                .descriptor_binding_sampled_image_update_after_bind
                == vk::TRUE,
            descriptor_binding_storage_image_update_after_bind: enabled12
                .descriptor_binding_storage_image_update_after_bind
                == vk::TRUE,
            shader_sampled_image_array_non_uniform_indexing: s12
                .shader_sampled_image_array_non_uniform_indexing
                == vk::TRUE,
            shader_storage_image_array_non_uniform_indexing: s12
                .shader_storage_image_array_non_uniform_indexing
                == vk::TRUE,
            shader_storage_image_read_without_format: core.shader_storage_image_read_without_format
                == vk::TRUE,
            shader_storage_image_write_without_format: core
                .shader_storage_image_write_without_format
                == vk::TRUE,
            draw_indirect_count: s12.draw_indirect_count == vk::TRUE,
            subgroup_size_control: s13.subgroup_size_control == vk::TRUE,
            compute_full_subgroups: s13.compute_full_subgroups == vk::TRUE,
            maintenance5: enabled_m5.maintenance5 == vk::TRUE,
            subgroup_broadcast_dynamic_id: s12.subgroup_broadcast_dynamic_id == vk::TRUE,
            shader_subgroup_extended_types: s12.shader_subgroup_extended_types == vk::TRUE,
            subgroup_supported_stages: subgroup.supported_stages,
            subgroup_supported_operations: subgroup.supported_operations,
            quad_operations_in_all_stages: subgroup.quad_operations_in_all_stages == vk::TRUE,
            subgroup_size: subgroup.subgroup_size,
            min_subgroup_size: size_control.min_subgroup_size,
            max_subgroup_size: size_control.max_subgroup_size,
            max_compute_workgroup_subgroups: size_control.max_compute_workgroup_subgroups,
            required_subgroup_size_stages: size_control.required_subgroup_size_stages,
            descriptor_buffer: db_supported,
            max_compute_shared_memory_size: limits.max_compute_shared_memory_size,
            sampler_anisotropy: core.sampler_anisotropy == vk::TRUE,
            shader_demote_to_helper_invocation: s13.shader_demote_to_helper_invocation == vk::TRUE,
            image_cube_array: core.image_cube_array == vk::TRUE,
            shader_image_gather_extended: core.shader_image_gather_extended == vk::TRUE,
            shader_resource_min_lod: core.shader_resource_min_lod == vk::TRUE,
            texture_compression_bc: core.texture_compression_bc == vk::TRUE,
            multi_draw_indirect: core.multi_draw_indirect == vk::TRUE,
            occlusion_query_precise: core.occlusion_query_precise == vk::TRUE,
            timestamp_valid_bits,
            sampler_mirror_clamp_to_edge: s12.sampler_mirror_clamp_to_edge == vk::TRUE,
            sampler_filter_minmax: s12.sampler_filter_minmax == vk::TRUE,
            filter_minmax_image_component_mapping: minmax.filter_minmax_image_component_mapping
                == vk::TRUE,
            custom_border_colors: enabled_cb.custom_border_colors == vk::TRUE,
            custom_border_color_without_format: enabled_cb.custom_border_color_without_format
                == vk::TRUE,
            max_custom_border_color_samplers: if custom_border_extension {
                custom_border_properties.max_custom_border_color_samplers
            } else {
                0
            },
            border_color_swizzle: enabled_swizzle.border_color_swizzle == vk::TRUE,
            border_color_swizzle_from_image: enabled_swizzle.border_color_swizzle_from_image
                == vk::TRUE,
            mesh,
            mesh_shader: mesh_enabled,
            // The core `depthBounds` flag, enabled from the fresh core
            // struct above; recorded so a bounds pipeline can be refused by
            // name where the device does not have it.
            depth_bounds: core.depth_bounds == vk::TRUE,
            // The extension has no feature struct, so offering it is the
            // gate: it is enabled below exactly where it is listed.
            conservative_rasterization: conservative_extension,
            conservative_raster_limits: ConservativeRasterLimits::from_vulkan(
                conservative_extension,
                &conservative_properties,
            ),
            fragment_shader_barycentric: barycentric_enabled,
            barycentric_tri_strip_independent: barycentric_enabled
                && barycentric_properties.tri_strip_vertex_order_independent_of_provoking_vertex
                    == vk::TRUE,
            shader_clip_distance: core.shader_clip_distance == vk::TRUE,
            shader_cull_distance: core.shader_cull_distance == vk::TRUE,
            max_clip_distances: limits.max_clip_distances,
            max_cull_distances: limits.max_cull_distances,
            max_combined_clip_and_cull_distances: limits.max_combined_clip_and_cull_distances,
            shader_output_layer: enabled12.shader_output_layer == vk::TRUE,
            shader_output_viewport_index: enabled12.shader_output_viewport_index == vk::TRUE,
            multi_viewport: core.multi_viewport == vk::TRUE,
            large_points: core.large_points == vk::TRUE,
            point_size_range: limits.point_size_range,
            depth_bias_clamp: core.depth_bias_clamp == vk::TRUE,
            dual_src_blend: core.dual_src_blend == vk::TRUE,
            external_memory_host_alignment: (ext_host_mem_extension
                && ext_host_mem_properties.min_imported_host_pointer_alignment > 0)
                .then_some(ext_host_mem_properties.min_imported_host_pointer_alignment),
            shader_image_int64_atomics: image_atomic_int64_enabled,
            separate_depth_stencil_layouts: enabled12.separate_depth_stencil_layouts == vk::TRUE,
            portability_subset,
        };

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let mut device_extensions: Vec<*const std::ffi::c_char> = Vec::new();
        if surface.is_some() {
            device_extensions.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if db_supported {
            device_extensions.push(ash::ext::descriptor_buffer::NAME.as_ptr());
        }
        if maintenance5 {
            device_extensions.push(ash::khr::maintenance5::NAME.as_ptr());
        }
        if custom_border_extension {
            device_extensions.push(vk::EXT_CUSTOM_BORDER_COLOR_NAME.as_ptr());
        }
        if border_swizzle_extension {
            device_extensions.push(vk::EXT_BORDER_COLOR_SWIZZLE_NAME.as_ptr());
        }
        if mesh_enabled {
            device_extensions.push(ash::ext::mesh_shader::NAME.as_ptr());
        }
        if conservative_extension {
            device_extensions.push(vk::EXT_CONSERVATIVE_RASTERIZATION_NAME.as_ptr());
        }
        if barycentric_enabled {
            device_extensions.push(vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME.as_ptr());
        }
        if device_fault_enabled {
            device_extensions.push(vk::EXT_DEVICE_FAULT_NAME.as_ptr());
        }
        if image_atomic_int64_enabled {
            device_extensions.push(vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME.as_ptr());
        }
        if enabled.external_memory_host_alignment.is_some() {
            device_extensions.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        if portability_subset_extension {
            device_extensions.push(vk::KHR_PORTABILITY_SUBSET_NAME.as_ptr());
        }
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .features(core)
            .push_next(&mut enabled12)
            .push_next(&mut enabled13);
        if db_supported {
            features = features.push_next(&mut enabled_db);
        }
        if maintenance5 {
            features = features.push_next(&mut enabled_m5);
        }
        if custom_border_extension {
            features = features.push_next(&mut enabled_cb);
        }
        if border_swizzle_extension {
            features = features.push_next(&mut enabled_swizzle);
        }
        if mesh_enabled {
            features = features.push_next(&mut enabled_mesh);
        }
        if barycentric_enabled {
            features = features.push_next(&mut enabled_bary);
        }
        if device_fault_enabled {
            features = features.push_next(&mut enabled_fault);
        }
        if image_atomic_int64_enabled {
            features = features.push_next(&mut enabled_img64);
        }
        if portability_subset_extension {
            features = features.push_next(&mut enabled_portability);
        }
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&device_extensions);
        device_info = device_info.push_next(&mut features);
        let device = unsafe { instance.create_device(pd, &device_info, None) }
            .map_err(|error| anyhow!("creating Vulkan device '{name}' failed: {error}"))?;
        let get_device_fault_info: Option<vk::PFN_vkGetDeviceFaultInfoEXT> = if device_fault_enabled
        {
            let proc = unsafe {
                instance.get_device_proc_addr(device.handle(), c"vkGetDeviceFaultInfoEXT".as_ptr())
            };
            proc.map(|f| unsafe {
                std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetDeviceFaultInfoEXT>(
                    f,
                )
            })
        } else {
            None
        };
        let external_memory_host = enabled
            .external_memory_host_alignment
            .is_some()
            .then(|| ash::ext::external_memory_host::Device::new(&instance, &device));
        let queue = unsafe { device.get_device_queue(family, 0) };
        Ok(Self {
            entry,
            instance,
            device: Arc::new(device),
            pd,
            queue,
            family,
            name,
            limits,
            update_after_bind: UpdateAfterBindLimits::from_vulkan(
                &vulkan12_properties,
                &maintenance3_properties,
            ),
            features: enabled,
            surface,
            external_memory_host,
            get_device_fault_info,
            debug,
        })
    }

    /// Fail when the validation layer reported errors during this process.
    ///
    /// The callback also prints them; this is what makes a demo's exit status
    /// agree with "validation-clean". Loader noise (typed GENERAL) is ignored.
    pub fn finish(&self) -> Result<()> {
        let errors = validation_errors();
        if errors > 0 {
            return Err(anyhow!("{errors} Vulkan validation error(s)"));
        }
        Ok(())
    }

    /// Query `VK_EXT_device_fault` after `VK_ERROR_DEVICE_LOST` and log all
    /// driver fault descriptions, GPU fault addresses, and vendor fault codes.
    pub fn query_device_fault(&self, site: &str) -> Vec<vk::DeviceFaultAddressInfoEXT> {
        let Some(f) = self.get_device_fault_info else {
            eprintln!("[vk-fault] site={site}: VK_EXT_device_fault not enabled");
            return Vec::new();
        };
        let mut counts = vk::DeviceFaultCountsEXT::default();
        let res = unsafe { f(self.device.handle(), &mut counts, std::ptr::null_mut()) };
        if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
            eprintln!("[vk-fault] site={site}: count query returned {res:?}");
            return Vec::new();
        }
        let mut addrs =
            vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendors =
            vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        let mut binary = vec![0u8; counts.vendor_binary_size as usize];
        let mut info = vk::DeviceFaultInfoEXT::default();
        if !addrs.is_empty() {
            info.p_address_infos = addrs.as_mut_ptr();
        }
        if !vendors.is_empty() {
            info.p_vendor_infos = vendors.as_mut_ptr();
        }
        if !binary.is_empty() {
            info.p_vendor_binary_data = binary.as_mut_ptr().cast();
        }
        let res2 = unsafe { f(self.device.handle(), &mut counts, &mut info) };
        let desc = unsafe { CStr::from_ptr(info.description.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        eprintln!(
            "[vk-fault] site={site} res={res2:?} desc={desc:?} addrs={} vendors={} vendor_bin={}",
            counts.address_info_count, counts.vendor_info_count, counts.vendor_binary_size
        );
        addrs.truncate(counts.address_info_count as usize);
        vendors.truncate(counts.vendor_info_count as usize);
        for (i, a) in addrs.iter().enumerate() {
            eprintln!(
                "[vk-fault]   addr[{i}]: type={:?} reported={:#018x} precision={:#x}",
                a.address_type, a.reported_address, a.address_precision
            );
        }
        for (i, v) in vendors.iter().enumerate() {
            let vdesc = unsafe { CStr::from_ptr(v.description.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            eprintln!(
                "[vk-fault]   vendor[{i}]: desc={vdesc:?} code={:#x} data={:#x}",
                v.vendor_fault_code, v.vendor_fault_data
            );
        }
        addrs
    }

    /// Check that this device can run a compute shader with exactly `size`
    /// invocations per subgroup and the subgroup operations a wave-state
    /// module emits (RFC 0006 section 4.6, RFC 0024).
    ///
    /// A wave-state module needs the exact console wave width: a 64-lane wave
    /// split into two 32-lane subgroups takes different branches. The device
    /// either accepts an explicit required subgroup size for the compute
    /// stage, or its reported default subgroup size already equals `size` and
    /// the fallback predicate passes. Any other width or missing capability is
    /// refused by name. This entry point requires the S6 wave operations;
    /// [`Self::require_compute_subgroup_size_ops`] checks only what a module
    /// actually emits.
    ///
    /// Use [`Self::compute_subgroup_size_plan`] when the caller must know
    /// whether to chain `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`
    /// (`Explicit`) or omit it (`DefaultWidthFallback`).
    pub fn require_compute_subgroup_size(&self, size: u32) -> Result<()> {
        self.require_compute_subgroup_size_ops(size, SubgroupOps::WAVE)
    }

    /// [`Self::require_compute_subgroup_size`] with the module's own subgroup
    /// operations. A DPP module passes SHUFFLE and, when a `fi = 0` DPP emits
    /// the EXEC ballot, BALLOT; it does not need the broadcast id an S6b
    /// reduction does (RFC 0007 section 7.4).
    pub fn require_compute_subgroup_size_ops(
        &self,
        size: u32,
        operations: SubgroupOps,
    ) -> Result<()> {
        self.compute_subgroup_size_plan_ops(size, operations)
            .map(|_| ())
    }

    /// Decide how a compute pipeline requesting exactly `size` invocations
    /// per subgroup is provided, using the S6 wave operations.
    ///
    /// Returns [`SubgroupSizePlan`] reporting `Explicit` (chain
    /// `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`) or
    /// `DefaultWidthFallback` (omit it; the device's reported default subgroup
    /// width equals `size`). A non-default width or missing capability is a
    /// named error (RFC 0024, RFC 0006 section 4.6).
    pub fn compute_subgroup_size_plan(&self, size: u32) -> Result<SubgroupSizePlan> {
        self.compute_subgroup_size_plan_ops(size, SubgroupOps::WAVE)
    }

    /// [`Self::compute_subgroup_size_plan`] with the module's own subgroup
    /// operations (RFC 0007 section 7.4).
    pub fn compute_subgroup_size_plan_ops(
        &self,
        size: u32,
        operations: SubgroupOps,
    ) -> Result<SubgroupSizePlan> {
        let plan = self
            .features
            .subgroup_size_plan(size, vk::ShaderStageFlags::COMPUTE, operations, false, None)
            .map_err(|refusal| {
                anyhow!(
                    "{}",
                    subgroup_size_error_message(
                        &self.name,
                        &self.features,
                        size,
                        refusal,
                        operations
                    )
                )
            })?;
        Ok(plan)
    }

    /// Check that a module's Workgroup array fits this device's compute shared
    /// memory (RFC 0007 section 5.2).
    ///
    /// `bytes` is [`gfx10_spv::spirv::SpirvModule::lds_array_bytes`], already
    /// rounded up to a whole dword by the emitter. The pipeline constructor
    /// calls this so a console allocation the device cannot host is a named
    /// error rather than a Vulkan pipeline-creation failure.
    pub fn require_compute_shared_memory(&self, bytes: u32) -> Result<()> {
        check_compute_shared_memory(
            &self.name,
            bytes,
            self.features.max_compute_shared_memory_size,
        )
    }
}

/// The pure part of [`Context::require_compute_shared_memory`], so the limit
/// and its error are unit-testable without a device.
fn check_compute_shared_memory(name: &str, bytes: u32, limit: u32) -> Result<()> {
    if bytes > limit {
        return Err(anyhow!(
            "module needs {bytes} bytes of compute shared memory, but device '{name}' offers {limit}"
        ));
    }
    Ok(())
}

/// Map a subgroup-size refusal to the compute-side error message, naming the
/// device and the specific reason. Existing refusal cases keep their wording.
fn subgroup_size_error_message(
    name: &str,
    features: &Features,
    size: u32,
    refusal: SubgroupSizeRefusal,
    operations: SubgroupOps,
) -> String {
    match refusal {
        SubgroupSizeRefusal::InvalidWidth | SubgroupSizeRefusal::UnsupportedWidth => format!(
            "device '{name}' supports subgroup sizes {}..={}, not the exact {size} a wave-state compute shader requests",
            features.min_subgroup_size, features.max_subgroup_size
        ),
        SubgroupSizeRefusal::MissingSizeControl => format!(
            "device '{name}' does not support subgroupSizeControl, needed for the exact {size}-lane subgroup a wave-state compute shader requests"
        ),
        SubgroupSizeRefusal::MissingStageControl => format!(
            "device '{name}' does not accept a required subgroup size for the compute stage"
        ),
        SubgroupSizeRefusal::MissingStage => format!(
            "device '{name}' does not support subgroup operations in compute"
        ),
        SubgroupSizeRefusal::MissingOperations => {
            match check_subgroup_operations(
                name,
                operations,
                features.subgroup_supported_operations,
                features.subgroup_broadcast_dynamic_id,
            ) {
                Err(error) => error.to_string(),
                Ok(()) => format!("device '{name}' {}", refusal.reason()),
            }
        }
        SubgroupSizeRefusal::MissingFullSubgroups => format!(
            "device '{name}' does not support computeFullSubgroups, needed for the requested {size}-lane subgroup"
        ),
        SubgroupSizeRefusal::WorkgroupSize => format!(
            "device '{name}' cannot run the requested {size}-lane subgroup with the pipeline's workgroup size"
        ),
    }
}

/// The pure part of [`Context::require_compute_subgroup_size_ops`], so the
/// operation set is unit-testable without a device.
fn check_subgroup_operations(
    name: &str,
    required: SubgroupOps,
    supported: vk::SubgroupFeatureFlags,
    broadcast_dynamic_id: bool,
) -> Result<()> {
    if !supported.contains(vk::SubgroupFeatureFlags::BASIC) {
        return Err(anyhow!(
            "device '{name}' does not support the BASIC subgroup operation a wave-state compute shader needs"
        ));
    }
    if required.ballot && !supported.contains(vk::SubgroupFeatureFlags::BALLOT) {
        return Err(anyhow!(
            "device '{name}' does not support the BALLOT subgroup operation a wave-state compute shader needs"
        ));
    }
    if required.shuffle && !supported.contains(vk::SubgroupFeatureFlags::SHUFFLE) {
        return Err(anyhow!(
            "device '{name}' does not support the SHUFFLE subgroup operation a DPP cross-lane move needs"
        ));
    }
    if required.arithmetic && !supported.contains(vk::SubgroupFeatureFlags::ARITHMETIC) {
        return Err(anyhow!(
            "device '{name}' does not support the ARITHMETIC subgroup operation a whole-wave reduction needs"
        ));
    }
    if required.broadcast_dynamic_id && !broadcast_dynamic_id {
        return Err(anyhow!(
            "device '{name}' does not support subgroupBroadcastDynamicId, needed for a mask-relative lane broadcast in a wave-state compute shader"
        ));
    }
    Ok(())
}

/// `VUID-VkPhysicalDeviceVulkan12Features-shaderOutputViewportIndex-02819`:
/// `shaderOutputViewportIndex` requires `multiViewport` to be enabled too.
fn enable_shader_output_viewport_index(
    multi_viewport: vk::Bool32,
    supported: vk::Bool32,
) -> vk::Bool32 {
    if multi_viewport == vk::TRUE {
        supported
    } else {
        vk::FALSE
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            if let Some(surface) = self.surface.take() {
                let surface_fn = ash::khr::surface::Instance::new(&self.entry, &self.instance);
                surface_fn.destroy_surface(surface, None);
            }
            if let Some(debug) = self.debug.take() {
                debug
                    .loader
                    .destroy_debug_utils_messenger(debug.messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn validation_errors_are_counted_but_loader_noise_is_not() {
        let before = validation_errors();
        let mut data: vk::DebugUtilsMessengerCallbackDataEXT = Default::default();
        let message = c"test error";
        data.p_message = message.as_ptr();
        unsafe {
            debug_callback(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                &data,
                ptr::null_mut(),
            );
            debug_callback(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                &data,
                ptr::null_mut(),
            );
        }
        // Only the VALIDATION-typed error counts; GENERAL is loader noise.
        assert_eq!(validation_errors(), before + 1);
    }

    #[test]
    fn sampler_reduction_needs_the_feature_and_the_component_mapping_property() {
        // RFC 0012 section 13.2: both halves, each alone is not enough.
        for (minmax, mapping, want) in [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (true, true, true),
        ] {
            let features = Features {
                sampler_filter_minmax: minmax,
                filter_minmax_image_component_mapping: mapping,
                ..Features::default()
            };
            assert_eq!(features.sampler_reduction(), want, "{minmax} {mapping}");
        }
    }

    #[test]
    fn update_after_bind_limits_read_the_vulkan12_properties() {
        let mut properties = vk::PhysicalDeviceVulkan12Properties::default();
        properties.max_per_stage_descriptor_update_after_bind_samplers = 500_000;
        properties.max_per_stage_descriptor_update_after_bind_sampled_images = 1_000_000;
        properties.max_per_stage_descriptor_update_after_bind_storage_images = 1_000_000;
        properties.max_per_stage_update_after_bind_resources = 500_000;
        properties.max_descriptor_set_update_after_bind_samplers = 500_000;
        properties.max_descriptor_set_update_after_bind_sampled_images = 1_000_000;
        properties.max_descriptor_set_update_after_bind_storage_images = 1_000_000;
        properties.max_update_after_bind_descriptors_in_all_pools = 1_073_741_824;
        let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
        maintenance3.max_per_set_descriptors = 1212;
        let limits = UpdateAfterBindLimits::from_vulkan(&properties, &maintenance3);
        assert_eq!(
            limits,
            UpdateAfterBindLimits {
                max_per_stage_descriptor_samplers: 500_000,
                max_per_stage_descriptor_sampled_images: 1_000_000,
                max_per_stage_descriptor_storage_images: 1_000_000,
                max_per_stage_resources: 500_000,
                max_descriptor_set_samplers: 500_000,
                max_descriptor_set_sampled_images: 1_000_000,
                max_descriptor_set_storage_images: 1_000_000,
                max_descriptors_in_all_pools: 1_073_741_824,
                max_per_set_descriptors: 1212,
            }
        );
    }

    #[test]
    fn custom_border_colors_need_both_features_and_a_sampler_budget() {
        // RFC 0012 section 13.2: `customBorderColors` alone is not enough,
        // because a sampler cannot name the format of an image it meets at run
        // time; and a device that allows no such sampler offers none.
        for (colors, without_format, budget, want) in [
            (false, false, 0, false),
            (true, false, 32, false),
            (false, true, 32, false),
            (true, true, 0, false),
            (true, true, 1, true),
            (true, true, 32, true),
        ] {
            let features = Features {
                custom_border_colors: colors,
                custom_border_color_without_format: without_format,
                max_custom_border_color_samplers: budget,
                ..Features::default()
            };
            assert_eq!(
                features.sampler_custom_border_colors(),
                want,
                "{colors} {without_format} {budget}"
            );
        }
    }

    #[test]
    fn portability_subset_enables_only_bits_the_device_supports() {
        let mut queried = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
        queried.constant_alpha_color_blend_factors = vk::TRUE;
        queried.image_view_format_reinterpretation = vk::TRUE;
        queried.image_view_format_swizzle = vk::TRUE;
        queried.sampler_mip_lod_bias = vk::TRUE;
        queried.vertex_attribute_access_beyond_stride = vk::TRUE;

        // Without the extension every bit is discarded and the enabled struct
        // enables nothing, even if a caller filled a query struct.
        let absent = PortabilitySubset::from_vulkan(false, &queried);
        assert_eq!(absent, PortabilitySubset::default());
        let absent_enable = absent.enable_info();
        assert_eq!(absent_enable.constant_alpha_color_blend_factors, vk::FALSE);
        assert_eq!(absent_enable.image_view_format_reinterpretation, vk::FALSE);
        assert_eq!(absent_enable.image_view_format_swizzle, vk::FALSE);
        assert_eq!(absent_enable.sampler_mip_lod_bias, vk::FALSE);
        assert_eq!(
            absent_enable.vertex_attribute_access_beyond_stride,
            vk::FALSE
        );
        assert!(absent.allows_constant_alpha_color_blend_factors());
        assert!(absent.allows_image_view_format_reinterpretation());
        assert!(absent.allows_image_view_format_swizzle());
        assert!(absent.allows_sampler_mip_lod_bias());
        assert!(absent.allows_multisample_array_image());
        assert!(absent.allows_mutable_comparison_samplers());
        assert_eq!(absent.effective_max_sampler_lod_bias(16.0), 16.0);
        assert_eq!(absent.min_vertex_stride_alignment(), 1);

        // Offered: supported bits are recorded and enabled; unsupported bits
        // stay false and effective checks fail closed.
        let offered = PortabilitySubset::from_vulkan(true, &queried);
        assert!(offered.extension);
        assert!(offered.constant_alpha_color_blend_factors);
        assert!(offered.image_view_format_reinterpretation);
        assert!(offered.image_view_format_swizzle);
        assert!(offered.sampler_mip_lod_bias);
        assert!(!offered.events);
        assert!(!offered.separate_stencil_mask_ref);
        assert!(!offered.triangle_fans);
        assert!(offered.allows_constant_alpha_color_blend_factors());
        assert!(offered.allows_image_view_format_reinterpretation());
        assert!(offered.allows_image_view_format_swizzle());
        assert!(offered.allows_sampler_mip_lod_bias());
        assert!(!offered.allows_multisample_array_image());
        assert!(!offered.allows_mutable_comparison_samplers());
        assert_eq!(offered.effective_max_sampler_lod_bias(16.0), 16.0);
        let enabled = offered.enable_info();
        assert_eq!(enabled.constant_alpha_color_blend_factors, vk::TRUE);
        assert_eq!(enabled.image_view_format_reinterpretation, vk::TRUE);
        assert_eq!(enabled.image_view_format_swizzle, vk::TRUE);
        assert_eq!(enabled.sampler_mip_lod_bias, vk::TRUE);
        assert_eq!(enabled.events, vk::FALSE);
        assert_eq!(enabled.separate_stencil_mask_ref, vk::FALSE);
        assert_eq!(enabled.triangle_fans, vk::FALSE);
        assert_eq!(enabled.multisample_array_image, vk::FALSE);
        assert_eq!(enabled.mutable_comparison_samplers, vk::FALSE);

        let mut restricted = offered;
        restricted.constant_alpha_color_blend_factors = false;
        restricted.image_view_format_reinterpretation = false;
        restricted.image_view_format_swizzle = false;
        restricted.sampler_mip_lod_bias = false;
        restricted.min_vertex_input_binding_stride_alignment = 4;
        assert!(!restricted.allows_constant_alpha_color_blend_factors());
        assert!(!restricted.allows_image_view_format_reinterpretation());
        assert!(!restricted.allows_image_view_format_swizzle());
        assert!(!restricted.allows_sampler_mip_lod_bias());
        assert_eq!(restricted.effective_max_sampler_lod_bias(16.0), 0.0);
        assert_eq!(restricted.min_vertex_stride_alignment(), 4);
        assert_eq!(
            restricted.enable_info().constant_alpha_color_blend_factors,
            vk::FALSE
        );
    }

    #[test]
    fn portability_subset_capability_rows_name_each_flag() {
        let mut queried = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
        queried.constant_alpha_color_blend_factors = vk::TRUE;
        queried.image_view_format_swizzle = vk::TRUE;
        let mut subset = PortabilitySubset::from_vulkan(true, &queried);
        subset.min_vertex_input_binding_stride_alignment = 4;
        let rows = subset.capability_rows();
        let line = |name: &str| {
            rows.iter()
                .find(|row| row.name == name)
                .map(|row| row.line())
                .unwrap_or_else(|| panic!("missing row {name}"))
        };
        assert_eq!(
            line("portabilitySubset.constantAlphaColorBlendFactors"),
            "   capability portabilitySubset.constantAlphaColorBlendFactors optional: supported"
        );
        assert_eq!(
            line("portabilitySubset.events"),
            "   capability portabilitySubset.events optional: unsupported"
        );
        assert_eq!(
            line("portabilitySubset.triangleFans"),
            "   capability portabilitySubset.triangleFans optional: unsupported"
        );
        assert!(
            line("portabilitySubset.minVertexInputBindingStrideAlignment").contains("4 byte(s)")
        );
        assert_eq!(rows.len(), 1 + 15 + 1);

        // Without the extension the report keeps only the extension row.
        let absent = PortabilitySubset::default().capability_rows();
        assert_eq!(absent.len(), 1);
        assert_eq!(
            absent[0].line(),
            "   capability portabilitySubset optional: unsupported"
        );
    }

    #[test]
    fn shader_output_viewport_index_requires_multi_viewport() {
        assert_eq!(
            enable_shader_output_viewport_index(vk::FALSE, vk::TRUE),
            vk::FALSE
        );
        assert_eq!(
            enable_shader_output_viewport_index(vk::TRUE, vk::FALSE),
            vk::FALSE
        );
        assert_eq!(
            enable_shader_output_viewport_index(vk::TRUE, vk::TRUE),
            vk::TRUE
        );
    }

    #[test]
    fn conservative_raster_limits_follow_the_extension() {
        let mut properties = vk::PhysicalDeviceConservativeRasterizationPropertiesEXT::default();
        properties.primitive_overestimation_size = 0.5;
        properties.max_extra_primitive_overestimation_size = 2.0;
        properties.extra_primitive_overestimation_size_granularity = 0.25;
        properties.primitive_underestimation = vk::TRUE;
        properties.conservative_point_and_line_rasterization = vk::TRUE;
        properties.degenerate_triangles_rasterized = vk::TRUE;

        // Offered: every reported value is kept, sizes included.
        let on = ConservativeRasterLimits::from_vulkan(true, &properties);
        assert!(on.extension);
        assert_eq!(on.primitive_overestimation_size, 0.5);
        assert_eq!(on.max_extra_primitive_overestimation_size, 2.0);
        assert_eq!(on.extra_primitive_overestimation_size_granularity, 0.25);
        assert!(on.primitive_underestimation);
        assert!(on.conservative_point_and_line_rasterization);
        assert!(on.degenerate_triangles_rasterized);
        assert!(on.summary().contains("conservative_extension=true"));

        // Not offered: the structure is not read, and every field is the
        // zero value a pipeline refuses against.
        let off = ConservativeRasterLimits::from_vulkan(false, &properties);
        assert_eq!(off, ConservativeRasterLimits::default());
        assert!(off.summary().contains("conservative_extension=false"));
    }

    #[test]
    fn compute_shared_memory_is_checked_against_the_device_limit() {
        // RFC 0007 section 5.2: an allocation up to the device limit is
        // accepted, and one byte above it is refused with the device's name,
        // the module's size and the limit.
        assert!(check_compute_shared_memory("dev", 0, 16_384).is_ok());
        assert!(check_compute_shared_memory("dev", 16_384, 16_384).is_ok());
        let error = check_compute_shared_memory("dev", 16_385, 16_384)
            .unwrap_err()
            .to_string();
        for part in ["dev", "16385", "16384"] {
            assert!(error.contains(part), "{error}");
        }
    }

    #[test]
    fn subgroup_operations_are_checked_against_what_the_module_emits() {
        // RFC 0007 section 7.4: a DPP module needs SHUFFLE and, for `fi = 0`,
        // BALLOT; it does not need the S6b broadcast id. The error names the
        // missing feature.
        let dpp = SubgroupOps {
            ballot: true,
            shuffle: true,
            arithmetic: false,
            broadcast_dynamic_id: false,
        };
        let basic = vk::SubgroupFeatureFlags::BASIC;
        let error =
            check_subgroup_operations("dev", dpp, basic | vk::SubgroupFeatureFlags::BALLOT, false)
                .unwrap_err()
                .to_string();
        assert!(error.contains("SHUFFLE"), "{error}");
        assert!(check_subgroup_operations(
            "dev",
            dpp,
            basic | vk::SubgroupFeatureFlags::BALLOT | vk::SubgroupFeatureFlags::SHUFFLE,
            false
        )
        .is_ok());
        // A `fi = 1`-only module needs no ballot.
        let shuffle_only = SubgroupOps {
            ballot: false,
            shuffle: true,
            arithmetic: false,
            broadcast_dynamic_id: false,
        };
        assert!(check_subgroup_operations(
            "dev",
            shuffle_only,
            basic | vk::SubgroupFeatureFlags::SHUFFLE,
            false
        )
        .is_ok());
        // A whole-wave reduction needs ARITHMETIC (and no SHUFFLE/BALLOT).
        let arith_only = SubgroupOps {
            ballot: false,
            shuffle: false,
            arithmetic: true,
            broadcast_dynamic_id: false,
        };
        let error = check_subgroup_operations("dev", arith_only, basic, false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("ARITHMETIC"), "{error}");
        assert!(check_subgroup_operations(
            "dev",
            arith_only,
            basic | vk::SubgroupFeatureFlags::ARITHMETIC,
            false
        )
        .is_ok());
        // S6's wave decisions still need BALLOT and subgroupBroadcastDynamicId.
        let error = check_subgroup_operations("dev", SubgroupOps::WAVE, basic, false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("BALLOT"), "{error}");
        let error = check_subgroup_operations(
            "dev",
            SubgroupOps::WAVE,
            basic | vk::SubgroupFeatureFlags::BALLOT,
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("subgroupBroadcastDynamicId"), "{error}");
    }

    fn moltenvk_features() -> Features {
        Features {
            subgroup_size_control: true,
            compute_full_subgroups: true,
            subgroup_size: 32,
            min_subgroup_size: 4,
            max_subgroup_size: 32,
            max_compute_workgroup_subgroups: 256,
            required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
            subgroup_supported_stages: vk::ShaderStageFlags::COMPUTE
                | vk::ShaderStageFlags::FRAGMENT
                | vk::ShaderStageFlags::TESSELLATION_CONTROL,
            subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC
                | vk::SubgroupFeatureFlags::VOTE
                | vk::SubgroupFeatureFlags::ARITHMETIC
                | vk::SubgroupFeatureFlags::BALLOT
                | vk::SubgroupFeatureFlags::SHUFFLE
                | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
                | vk::SubgroupFeatureFlags::CLUSTERED
                | vk::SubgroupFeatureFlags::QUAD,
            subgroup_broadcast_dynamic_id: true,
            ..Features::default()
        }
    }

    fn explicit_features() -> Features {
        Features {
            subgroup_size_control: true,
            compute_full_subgroups: true,
            subgroup_size: 64,
            min_subgroup_size: 16,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 16,
            required_subgroup_size_stages: vk::ShaderStageFlags::VERTEX
                | vk::ShaderStageFlags::FRAGMENT
                | vk::ShaderStageFlags::COMPUTE
                | vk::ShaderStageFlags::MESH_EXT,
            subgroup_supported_stages: vk::ShaderStageFlags::VERTEX
                | vk::ShaderStageFlags::FRAGMENT
                | vk::ShaderStageFlags::COMPUTE
                | vk::ShaderStageFlags::MESH_EXT,
            subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC
                | vk::SubgroupFeatureFlags::ARITHMETIC
                | vk::SubgroupFeatureFlags::BALLOT
                | vk::SubgroupFeatureFlags::SHUFFLE,
            subgroup_broadcast_dynamic_id: true,
            ..Features::default()
        }
    }

    #[test]
    fn explicit_subgroup_size_plan_is_unchanged_for_every_stage() {
        let f = explicit_features();
        let stages = [
            (vk::ShaderStageFlags::COMPUTE, Some([8, 8, 1]), 64),
            (vk::ShaderStageFlags::VERTEX, None, 32),
            (vk::ShaderStageFlags::FRAGMENT, None, 32),
            (vk::ShaderStageFlags::MESH_EXT, Some([128, 1, 1]), 64),
        ];
        for (stage, local, width) in stages {
            let plan = f
                .subgroup_size_plan(
                    width,
                    stage,
                    SubgroupOps::WAVE,
                    stage == vk::ShaderStageFlags::MESH_EXT,
                    local,
                )
                .unwrap();
            assert_eq!(plan.width, width);
            assert_eq!(plan.mode, SubgroupSizeMode::Explicit);
            assert_eq!(plan.required_size_width(), Some(width));
        }
        // Invalid width: zero or not a power of two.
        for bad in [0, 3, 6] {
            let err = f
                .subgroup_size_plan(
                    bad,
                    vk::ShaderStageFlags::COMPUTE,
                    SubgroupOps::WAVE,
                    false,
                    Some([8, 8, 1]),
                )
                .unwrap_err();
            assert_eq!(err, SubgroupSizeRefusal::InvalidWidth);
        }
        // Explicit range refusal.
        assert_eq!(
            f.subgroup_size_plan(
                8,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 1])
            ),
            Err(SubgroupSizeRefusal::UnsupportedWidth)
        );
        // Missing stage support on the explicit path.
        let no_vertex = Features {
            subgroup_supported_stages: vk::ShaderStageFlags::COMPUTE,
            ..f
        };
        assert_eq!(
            no_vertex.subgroup_size_plan(
                32,
                vk::ShaderStageFlags::VERTEX,
                SubgroupOps::default(),
                false,
                None
            ),
            Err(SubgroupSizeRefusal::MissingStage)
        );
        // Missing operations and missing dynamic broadcast id.
        let basic_only = Features {
            subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC,
            ..f
        };
        assert_eq!(
            basic_only.subgroup_size_plan(
                64,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 1])
            ),
            Err(SubgroupSizeRefusal::MissingOperations)
        );
        let no_broadcast = Features {
            subgroup_broadcast_dynamic_id: false,
            ..f
        };
        assert_eq!(
            no_broadcast.subgroup_size_plan(
                64,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 1])
            ),
            Err(SubgroupSizeRefusal::MissingOperations)
        );
        // Full subgroups and workgroup constraints on the explicit path.
        let no_full = Features {
            compute_full_subgroups: false,
            ..f
        };
        assert_eq!(
            no_full.subgroup_size_plan(
                64,
                vk::ShaderStageFlags::MESH_EXT,
                SubgroupOps::WAVE,
                true,
                Some([128, 1, 1])
            ),
            Err(SubgroupSizeRefusal::MissingFullSubgroups)
        );
        // With local_size None (the Context path) workgroup constraints are
        // skipped; with a local size the explicit product bound applies.
        assert_eq!(
            f.subgroup_size_plan(
                64,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                None
            ),
            Ok(SubgroupSizePlan {
                width: 64,
                mode: SubgroupSizeMode::Explicit
            })
        );
        let one_subgroup = Features {
            max_compute_workgroup_subgroups: 1,
            ..f
        };
        assert_eq!(
            one_subgroup.subgroup_size_plan(
                64,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 2])
            ),
            Err(SubgroupSizeRefusal::WorkgroupSize)
        );
        assert_eq!(
            f.subgroup_size_plan(
                64,
                vk::ShaderStageFlags::MESH_EXT,
                SubgroupOps::WAVE,
                true,
                Some([48, 1, 1])
            ),
            Err(SubgroupSizeRefusal::WorkgroupSize)
        );
    }

    #[test]
    fn explicit_no_ops_module_keeps_old_stage_gate_and_none_local_size_skips_workgroup() {
        let f = explicit_features();
        let caps = SubgroupSizeCapabilities::from_features(&f);
        let basic = SubgroupOps::default().requirements();
        // A pinned module that declares no subgroup operations (VkHost's
        // scanned module ops are empty) must not gain a new explicit
        // stage-support gate it did not have before RFC 0024.
        let empty_ops = SubgroupSizeOps::default();
        assert_eq!(
            plan_subgroup_size(
                &caps,
                64,
                vk::ShaderStageFlags::COMPUTE,
                empty_ops,
                false,
                Some([8, 8, 1]),
                true
            ),
            Ok(SubgroupSizePlan {
                width: 64,
                mode: SubgroupSizeMode::Explicit
            })
        );
        // Context's SubgroupOps requirement always includes BASIC, so it still
        // requires the stage to support subgroup operations.
        assert_eq!(
            plan_subgroup_size(
                &caps,
                64,
                vk::ShaderStageFlags::COMPUTE,
                basic,
                false,
                Some([8, 8, 1]),
                true
            ),
            Ok(SubgroupSizePlan {
                width: 64,
                mode: SubgroupSizeMode::Explicit
            })
        );
        let no_stage_caps = Features {
            subgroup_supported_stages: vk::ShaderStageFlags::empty(),
            ..f
        };
        let no_stage = SubgroupSizeCapabilities::from_features(&no_stage_caps);
        assert_eq!(
            plan_subgroup_size(
                &no_stage,
                64,
                vk::ShaderStageFlags::COMPUTE,
                empty_ops,
                false,
                Some([8, 8, 1]),
                true
            )
            .unwrap()
            .mode,
            SubgroupSizeMode::Explicit
        );
        assert_eq!(
            plan_subgroup_size(
                &no_stage,
                64,
                vk::ShaderStageFlags::COMPUTE,
                basic,
                false,
                Some([8, 8, 1]),
                true
            ),
            Err(SubgroupSizeRefusal::MissingStage)
        );
        // The fallback still requires the stage to support subgroup
        // operations, even for a module with no declared operations.
        let fallback_caps = Features {
            required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
            subgroup_size: 32,
            subgroup_supported_stages: vk::ShaderStageFlags::empty(),
            ..f
        };
        let fallback = SubgroupSizeCapabilities::from_features(&fallback_caps);
        assert_eq!(
            plan_subgroup_size(
                &fallback,
                32,
                vk::ShaderStageFlags::COMPUTE,
                empty_ops,
                false,
                Some([8, 8, 1]),
                true
            ),
            Err(SubgroupSizeRefusal::MissingStage)
        );
        // Features::subgroup_size_plan with local_size None matches Context's
        // workgroup-less capability check (no WorkgroupSize refusal).
        assert_eq!(
            f.subgroup_size_plan(
                64,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                None
            ),
            Ok(SubgroupSizePlan {
                width: 64,
                mode: SubgroupSizeMode::Explicit
            })
        );
        // With a local size, the explicit compute product bound is enforced.
        let one_subgroup = Features {
            max_compute_workgroup_subgroups: 1,
            ..f
        };
        assert_eq!(
            one_subgroup.subgroup_size_plan(
                64,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 2])
            ),
            Err(SubgroupSizeRefusal::WorkgroupSize)
        );
    }

    #[test]
    fn fallback_accepts_only_the_exact_reported_default_width() {
        // MoltenVK reports subgroupSizeControl=true, min 4/max 32, default 32
        // and requiredSubgroupSizeStages empty.
        let f = moltenvk_features();
        let compute = f
            .subgroup_size_plan(
                32,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 1]),
            )
            .unwrap();
        assert_eq!(
            compute,
            SubgroupSizePlan {
                width: 32,
                mode: SubgroupSizeMode::DefaultWidthFallback
            }
        );
        assert_eq!(compute.required_size_width(), None);
        let fragment = f
            .subgroup_size_plan(
                32,
                vk::ShaderStageFlags::FRAGMENT,
                SubgroupOps::default(),
                false,
                None,
            )
            .unwrap();
        assert_eq!(fragment.mode, SubgroupSizeMode::DefaultWidthFallback);
        // Widths other than the reported default are refused by name.
        for bad in [8u32, 16, 64] {
            assert_eq!(
                f.subgroup_size_plan(
                    bad,
                    vk::ShaderStageFlags::COMPUTE,
                    SubgroupOps::WAVE,
                    false,
                    Some([8, 8, 1])
                ),
                Err(SubgroupSizeRefusal::MissingStageControl),
                "{bad}"
            );
        }
        // Default 64 device with explicit stage control absent accepts only 64.
        let default64 = Features {
            required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
            subgroup_size: 64,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            ..f
        };
        let plan = default64
            .subgroup_size_plan(
                64,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 1]),
            )
            .unwrap();
        assert_eq!(plan.mode, SubgroupSizeMode::DefaultWidthFallback);
        assert_eq!(
            default64.subgroup_size_plan(
                32,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 1])
            ),
            Err(SubgroupSizeRefusal::MissingStageControl)
        );
        // subgroupSizeControl=false still allows the exact default-width fallback.
        let no_control = Features {
            subgroup_size_control: false,
            ..f
        };
        let plan = no_control
            .subgroup_size_plan(
                32,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 1]),
            )
            .unwrap();
        assert_eq!(plan.mode, SubgroupSizeMode::DefaultWidthFallback);
        assert_eq!(
            no_control.subgroup_size_plan(
                16,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 1])
            ),
            Err(SubgroupSizeRefusal::MissingSizeControl)
        );
        // A default subgroup size of 0 never matches a valid request.
        let unknown_default = Features {
            subgroup_size: 0,
            ..f
        };
        for width in [16u32, 32, 64] {
            let err = unknown_default
                .subgroup_size_plan(
                    width,
                    vk::ShaderStageFlags::COMPUTE,
                    SubgroupOps::WAVE,
                    false,
                    Some([8, 8, 1]),
                )
                .unwrap_err();
            assert_eq!(err, SubgroupSizeRefusal::MissingStageControl, "{width}");
        }
        let unknown_default_no_control = Features {
            subgroup_size: 0,
            subgroup_size_control: false,
            ..f
        };
        assert_eq!(
            unknown_default_no_control.subgroup_size_plan(
                32,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 1])
            ),
            Err(SubgroupSizeRefusal::MissingSizeControl)
        );
    }

    #[test]
    fn fallback_chaining_is_absent_for_compute_vertex_fragment_and_mesh() {
        let f = Features {
            subgroup_size_control: true,
            compute_full_subgroups: true,
            subgroup_size: 32,
            min_subgroup_size: 4,
            max_subgroup_size: 32,
            max_compute_workgroup_subgroups: 256,
            required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
            subgroup_supported_stages: vk::ShaderStageFlags::VERTEX
                | vk::ShaderStageFlags::FRAGMENT
                | vk::ShaderStageFlags::COMPUTE
                | vk::ShaderStageFlags::MESH_EXT,
            subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC
                | vk::SubgroupFeatureFlags::BALLOT,
            subgroup_broadcast_dynamic_id: true,
            ..Features::default()
        };
        for (stage, local, full_subgroups) in [
            (vk::ShaderStageFlags::COMPUTE, Some([32, 1, 1]), false),
            (vk::ShaderStageFlags::VERTEX, None, false),
            (vk::ShaderStageFlags::FRAGMENT, None, false),
            (vk::ShaderStageFlags::MESH_EXT, Some([64, 1, 1]), true),
        ] {
            let plan = f
                .subgroup_size_plan(32, stage, SubgroupOps::WAVE, full_subgroups, local)
                .unwrap();
            assert_eq!(plan.width, 32);
            assert_eq!(
                plan.mode,
                SubgroupSizeMode::DefaultWidthFallback,
                "{stage:?}"
            );
            assert_eq!(plan.required_size_width(), None, "{stage:?}");
        }
    }

    #[test]
    fn fallback_stage_ops_and_mesh_constraints_are_specific_refusals() {
        let f = moltenvk_features();
        // Vertex is not in MoltenVK's supportedStages.
        assert_eq!(
            f.subgroup_size_plan(
                32,
                vk::ShaderStageFlags::VERTEX,
                SubgroupOps::default(),
                false,
                None
            ),
            Err(SubgroupSizeRefusal::MissingStage)
        );
        // Missing BALLOT, SHUFFLE, ARITHMETIC or subgroupBroadcastDynamicId.
        for ops in [
            SubgroupOps::WAVE,
            SubgroupOps::DPP,
            SubgroupOps {
                ballot: false,
                shuffle: false,
                arithmetic: true,
                broadcast_dynamic_id: false,
            },
        ] {
            let basic_only = Features {
                subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC,
                ..f
            };
            assert_eq!(
                basic_only.subgroup_size_plan(
                    32,
                    vk::ShaderStageFlags::COMPUTE,
                    ops,
                    false,
                    Some([8, 8, 1])
                ),
                Err(SubgroupSizeRefusal::MissingOperations)
            );
        }
        let no_broadcast = Features {
            subgroup_broadcast_dynamic_id: false,
            ..f
        };
        assert_eq!(
            no_broadcast.subgroup_size_plan(
                32,
                vk::ShaderStageFlags::COMPUTE,
                SubgroupOps::WAVE,
                false,
                Some([8, 8, 1])
            ),
            Err(SubgroupSizeRefusal::MissingOperations)
        );
        // Mesh fallback needs computeFullSubgroups and X divisible by the
        // default width (VUID-...-flags-02759).
        let mesh = Features {
            subgroup_supported_stages: vk::ShaderStageFlags::MESH_EXT,
            ..f
        };
        let plan = mesh
            .subgroup_size_plan(
                32,
                vk::ShaderStageFlags::MESH_EXT,
                SubgroupOps::WAVE,
                true,
                Some([64, 1, 1]),
            )
            .unwrap();
        assert_eq!(plan.mode, SubgroupSizeMode::DefaultWidthFallback);
        assert_eq!(
            mesh.subgroup_size_plan(
                32,
                vk::ShaderStageFlags::MESH_EXT,
                SubgroupOps::WAVE,
                true,
                Some([48, 1, 1])
            ),
            Err(SubgroupSizeRefusal::WorkgroupSize)
        );
        // local_size None skips workgroup constraints, matching Context's
        // workgroup-less capability check.
        assert_eq!(
            mesh.subgroup_size_plan(
                32,
                vk::ShaderStageFlags::MESH_EXT,
                SubgroupOps::WAVE,
                true,
                None
            ),
            Ok(SubgroupSizePlan {
                width: 32,
                mode: SubgroupSizeMode::DefaultWidthFallback
            })
        );
        let no_full = Features {
            compute_full_subgroups: false,
            ..mesh
        };
        assert_eq!(
            no_full.subgroup_size_plan(
                32,
                vk::ShaderStageFlags::MESH_EXT,
                SubgroupOps::WAVE,
                true,
                Some([64, 1, 1])
            ),
            Err(SubgroupSizeRefusal::MissingFullSubgroups)
        );
        // Mesh stage missing from supportedStages.
        let no_mesh_stage = Features {
            subgroup_supported_stages: vk::ShaderStageFlags::COMPUTE,
            ..f
        };
        assert_eq!(
            no_mesh_stage.subgroup_size_plan(
                32,
                vk::ShaderStageFlags::MESH_EXT,
                SubgroupOps::WAVE,
                true,
                Some([64, 1, 1])
            ),
            Err(SubgroupSizeRefusal::MissingStage)
        );
    }

    #[test]
    fn subgroup_size_refusal_display_and_error_mapping_name_device_and_reason() {
        assert!(SubgroupSizeRefusal::InvalidWidth
            .to_string()
            .contains("power of two"));
        assert!(SubgroupSizeRefusal::MissingStageControl
            .to_string()
            .contains("requiredSubgroupSizeStages"));
        let features = moltenvk_features();
        let cases = [
            (
                SubgroupSizeRefusal::MissingSizeControl,
                "subgroupSizeControl",
            ),
            (
                SubgroupSizeRefusal::MissingStageControl,
                "does not accept a required subgroup size",
            ),
            (SubgroupSizeRefusal::MissingStage, "compute"),
            (
                SubgroupSizeRefusal::MissingFullSubgroups,
                "computeFullSubgroups",
            ),
            (SubgroupSizeRefusal::WorkgroupSize, "workgroup"),
        ];
        for (refusal, needle) in cases {
            let message =
                subgroup_size_error_message("dev", &features, 32, refusal, SubgroupOps::WAVE);
            assert!(message.contains("dev"), "{message}");
            assert!(message.contains(needle), "{message}");
        }
        let missing_ops = subgroup_size_error_message(
            "dev",
            &Features {
                subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC,
                ..features
            },
            32,
            SubgroupSizeRefusal::MissingOperations,
            SubgroupOps::WAVE,
        );
        assert!(missing_ops.contains("dev"), "{missing_ops}");
        assert!(missing_ops.contains("BALLOT"), "{missing_ops}");
        let missing_broadcast = subgroup_size_error_message(
            "dev",
            &Features {
                subgroup_broadcast_dynamic_id: false,
                ..features
            },
            32,
            SubgroupSizeRefusal::MissingOperations,
            SubgroupOps::WAVE,
        );
        assert!(
            missing_broadcast.contains("subgroupBroadcastDynamicId"),
            "{missing_broadcast}"
        );
    }
}
