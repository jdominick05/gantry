use super::{ConservativeRasterLimits, MeshLimits};
use crate::diagnostics::Capability;
use ash::vk;

/// Features `Context` enabled, so later code never assumes one is present.
#[derive(Clone, Copy, Debug, Default)]
pub struct Features {
    pub robust_buffer_access: bool,
    /// `sparseBinding` and `sparseResidencyImage2D` are enabled and the host's
    /// queue family binds sparse memory: sparse 2D images work.
    pub sparse_textures: bool,
    /// `sparseResidencyBuffer` is enabled: sparse buffers may have parts without memory.
    pub sparse_buffers: bool,
    /// `residencyNonResidentStrict`: unbound sparse memory reads zero. The
    /// host reports reserved textures only with both.
    pub residency_non_resident_strict: bool,
    pub descriptor_buffer: bool,
    /// `VK_KHR_pipeline_binary` is enabled, and what the device reports about
    /// it. `None` where the extension, its feature or maintenance5 is missing.
    pub pipeline_binaries: Option<crate::pipeline_binary::Properties>,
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
    /// `VkPhysicalDeviceFeatures::geometryShader`: enables geometry shaders
    /// (used for `PrimitiveTopology::RectList` expansion).
    pub geometry_shader: bool,
    /// `VkPhysicalDeviceVulkan12Features::separateDepthStencilLayouts`: allows
    /// independent image layouts for the depth and stencil aspects of a
    /// combined depth/stencil image.
    pub separate_depth_stencil_layouts: bool,
    /// `VkPhysicalDeviceRobustness2FeaturesEXT::nullDescriptor`
    /// (`VK_EXT_robustness2` or `VK_KHR_robustness2`): allows null image views
    /// (`VK_NULL_HANDLE`) in `vkGetDescriptorEXT` and `vkUpdateDescriptorSets`
    /// for unwritten and freed bindless image slots. Optional, never required.
    pub null_descriptor: bool,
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
    /// Whether pipelines should be kept as binaries on this device: it has the
    /// extension and does not ask applications to leave them in its own cache.
    pub fn pipeline_binaries_usable(&self) -> bool {
        self.pipeline_binaries
            .is_some_and(|properties| !properties.prefers_internal_cache)
    }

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
