//! Probe: subgroup size and subgroup-size control per physical device, and
//! (RFC 0011 F2a) whether `VK_KHR_maintenance5` and `VK_FORMAT_A8_UNORM` are
//! available.
//!
//! The gfx10 translator needs to know whether a shader compiled for wave64 can
//! run as one 64-wide subgroup, or must be split into two wave32 halves. F2a
//! also needs the device's own answer for A8, not an assumption: the rule
//! printed here is the one `VkHost` reports.
//!
//! RFC 0013 VH2 (A-9) adds the texture-slot readback: the limits that bound
//! RFC 0005's three arrays (per-stage sampled images, samplers and storage
//! images, `maxSamplerAllocationCount`), the descriptor-buffer sizes and ranges
//! when the device has the extension, and the budget `VkHost` asks them for
//! (`texture::SlotCounts::BINDLESS`: 16,384 images, 2,049 samplers, 16,384
//! storage images) lowered by those limits, before binding offsets. A device
//! that falls short prints the refusal name of each array that did.
//!
//! RFC 0014 H2 adds the mesh-shader line: `VK_EXT_mesh_shader`, its limits and
//! the preferred group size, read through `context::MeshLimits`, the value
//! `VkHost::mesh_limits()` returns, so the two agree by construction. It also
//! says whether the device meets the floor `Context` enables the extension on.
//!
//! RFC 0015 F4 adds the 16-bit interface line: the two device features a native
//! `Float16` + `StorageInputOutput16` vertex/pixel interface needs
//! (`storageInputOutput16`, `shaderFloat16`), read from the device's own
//! feature structs. Nothing in this repository enables them outside
//! `gfxstage --f16io --native`, which measures the path.
//!
//! (#360) The depth-bounds and conservative-rasterization line: the core
//! `depthBounds` feature and `VK_EXT_conservative_rasterization`'s
//! properties, read through `context::ConservativeRasterLimits`, the value
//! `Context` enables from.
//!
//! (#454) The `vertex outputs:` line: `shaderClipDistance`,
//! `shaderCullDistance`, `maxClipDistances`, `maxCullDistances`,
//! `maxCombinedClipAndCullDistances`, `shaderOutputLayer`,
//! `shaderOutputViewportIndex` (gated on `multiViewport`), `largePoints`, and
//! `pointSizeRange`.
//!
//! (#12) Per-capability diagnostic lines: every required and optional
//! capability is printed on its own `supported`/`unsupported` line with its
//! measured detail, and `VK_KHR_portability_subset` flags are reported one by
//! one so MoltenVK validation failures are attributable. The loader discovery
//! and instance portability enumeration helpers are shared with `Context`.
//!
//! `cargo run --release --bin probe`

use anyhow::Result;
use ash::vk;
use gantry_host::context::{
    ConservativeRasterLimits, MeshLimits, PortabilitySubset, UpdateAfterBindLimits,
};
use gantry_host::descriptors::DescriptorSizes;
use gantry_host::diagnostics::{sampler_lod_bias_capability, Capability, RequiredCapabilities};
use gantry_host::platform;
use gantry_host::texture::{
    fit_counts, fit_counts_legacy, select_binding, BindingOffsets, SlotCounts, TextureBindingCaps,
    TextureBindingPath,
};
use gantry_host::vkhost::a8_support;

fn main() -> Result<()> {
    let entry = platform::load_entry()?;
    let instance_portability = platform::portability_enumeration(&entry);
    println!(
        "instance: portability_enumeration={}",
        instance_portability.extension
    );
    let instance =
        platform::create_instance(&entry, c"vulkan-probe", vk::make_api_version(0, 1, 3, 0))?;

    for (index, pd) in unsafe { instance.enumerate_physical_devices()? }
        .iter()
        .enumerate()
    {
        let props = unsafe { instance.get_physical_device_properties(*pd) };
        let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let extensions: Vec<String> = unsafe {
            instance
                .enumerate_device_extension_properties(*pd)?
                .iter()
                .map(|extension| {
                    std::ffi::CStr::from_ptr(extension.extension_name.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                })
                .collect()
        };
        let has_extension = |wanted: &str| extensions.iter().any(|name| name == wanted);
        let maintenance5_extension = has_extension("VK_KHR_maintenance5");
        let barycentric_extension = has_extension("VK_KHR_fragment_shader_barycentric");
        let conservative_extension = has_extension("VK_EXT_conservative_rasterization");
        let custom_border_extension = has_extension("VK_EXT_custom_border_color");
        let border_swizzle_extension =
            custom_border_extension && has_extension("VK_EXT_border_color_swizzle");
        let portability_subset_extension = has_extension("VK_KHR_portability_subset");
        let image_atomic_int64_extension = has_extension("VK_EXT_shader_image_atomic_int64");
        let image_format_list_extension = has_extension("VK_KHR_image_format_list");
        let descriptor_buffer = has_extension("VK_EXT_descriptor_buffer");

        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut minmax = vk::PhysicalDeviceSamplerFilterMinmaxProperties::default();
        let mut custom_border_properties =
            vk::PhysicalDeviceCustomBorderColorPropertiesEXT::default();
        let mut portability_properties =
            vk::PhysicalDevicePortabilitySubsetPropertiesKHR::default();
        let mut v12_properties = vk::PhysicalDeviceVulkan12Properties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup)
            .push_next(&mut control)
            .push_next(&mut minmax)
            .push_next(&mut v12_properties);
        if custom_border_extension {
            props2 = props2.push_next(&mut custom_border_properties);
        }
        if portability_subset_extension {
            props2 = props2.push_next(&mut portability_properties);
        }
        unsafe { instance.get_physical_device_properties2(*pd, &mut props2) };

        let mut maintenance5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        let mut barycentric_features =
            vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut supported = vk::PhysicalDeviceFeatures2::default();
        if maintenance5_extension {
            supported = supported.push_next(&mut maintenance5);
        }
        if barycentric_extension {
            supported = supported.push_next(&mut barycentric_features);
        }
        unsafe { instance.get_physical_device_features2(*pd, &mut supported) };
        let core_features = supported.features;
        let depth_bounds = core_features.depth_bounds == vk::TRUE;
        let maintenance5 = maintenance5_extension && maintenance5.maintenance5 == vk::TRUE;
        let barycentric_supported =
            barycentric_extension && barycentric_features.fragment_shader_barycentric == vk::TRUE;
        let mut barycentric_props =
            vk::PhysicalDeviceFragmentShaderBarycentricPropertiesKHR::default();
        if barycentric_extension {
            let mut props2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut barycentric_props);
            unsafe { instance.get_physical_device_properties2(*pd, &mut props2) };
        }
        // The format belongs to the extension: ask only when it is enabled
        // (VkHost does the same), else it has no features.
        let a8 = if maintenance5 {
            unsafe { instance.get_physical_device_format_properties(*pd, vk::Format::A8_UNORM_KHR) }
                .optimal_tiling_features
        } else {
            vk::FormatFeatureFlags::empty()
        };

        // The descriptor buffer's sizes and ranges, when the device has it.
        let mut buffer_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        if descriptor_buffer {
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut buffer_props);
            unsafe { instance.get_physical_device_properties2(*pd, &mut props2) };
        }

        println!("{index}: {name} ({:?})", props.device_type);
        println!(
            "   subgroup size {} | stages {:?} | ops {:?}",
            subgroup.subgroup_size, subgroup.supported_stages, subgroup.supported_operations
        );
        println!(
            "   control: min {} max {} | required stages {:?} | max workgroup subgroups {}",
            control.min_subgroup_size,
            control.max_subgroup_size,
            control.required_subgroup_size_stages,
            control.max_compute_workgroup_subgroups,
        );

        // RFC 0015 F4 / (#12): one query supplies the 16-bit interface line
        // and the per-capability diagnostic rows below.
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut cap_portability = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
        let mut cap_custom_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        let mut cap_swizzle = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default();
        let mut cap_descriptor_buffer = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut cap_img64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut diagnostic_features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut v11)
            .push_next(&mut v12);
        if props.api_version >= RequiredCapabilities::MIN_API_VERSION {
            diagnostic_features = diagnostic_features.push_next(&mut v13);
        }
        if portability_subset_extension {
            diagnostic_features = diagnostic_features.push_next(&mut cap_portability);
        }
        if custom_border_extension {
            diagnostic_features = diagnostic_features.push_next(&mut cap_custom_border);
        }
        if border_swizzle_extension {
            diagnostic_features = diagnostic_features.push_next(&mut cap_swizzle);
        }
        if descriptor_buffer {
            diagnostic_features = diagnostic_features.push_next(&mut cap_descriptor_buffer);
        }
        if image_atomic_int64_extension {
            diagnostic_features = diagnostic_features.push_next(&mut cap_img64);
        }
        unsafe { instance.get_physical_device_features2(*pd, &mut diagnostic_features) };
        println!(
            "   16-bit io: storageInputOutput16={} shaderFloat16={}",
            v11.storage_input_output16 == vk::TRUE,
            v12.shader_float16 == vk::TRUE,
        );
        println!("   maintenance5: extension {maintenance5_extension} | feature {maintenance5}");
        println!("   A8_UNORM optimal: {a8:?}");
        println!("   A8Support: {:?}", a8_support(maintenance5, a8));
        let mesh = MeshLimits::query(&instance, *pd, &extensions);
        println!("   {}", mesh.summary());
        println!(
            "   mesh: meshShader {} | group size {:?} | group count {:?} (total {}) | output memory {} B | granularity {} / {} | floor {}",
            mesh.mesh_shader,
            mesh.max_work_group_size,
            mesh.max_work_group_count,
            mesh.max_work_group_total_count,
            mesh.max_output_memory_size,
            mesh.output_per_vertex_granularity,
            mesh.output_per_primitive_granularity,
            if mesh.meets_floor() {
                "met (Context enables the extension; Features::mesh_shaders is true)"
            } else {
                "not met (Context does not enable the extension)"
            },
        );
        let conservative = ConservativeRasterLimits::query(&instance, *pd, &extensions);
        println!(
            "   {} | depthBounds {} (Context enables the core feature and the extension where offered)",
            conservative.summary(),
            depth_bounds,
        );
        println!(
            "   barycentric: extension {barycentric_extension} | fragmentShaderBarycentric={barycentric_supported} | triStripVertexOrderIndependentOfProvokingVertex={}",
            barycentric_extension
                && barycentric_props.tri_strip_vertex_order_independent_of_provoking_vertex
                    == vk::TRUE,
        );
        let limits = &props.limits;
        println!(
            "   vertex outputs: shaderClipDistance={} shaderCullDistance={} | maxClipDistances={} maxCullDistances={} maxCombinedClipAndCullDistances={} | shaderOutputLayer={} shaderOutputViewportIndex={} multiViewport={} | largePoints={} pointSizeRange={:?}",
            core_features.shader_clip_distance == vk::TRUE,
            core_features.shader_cull_distance == vk::TRUE,
            limits.max_clip_distances,
            limits.max_cull_distances,
            limits.max_combined_clip_and_cull_distances,
            v12.shader_output_layer == vk::TRUE,
            v12.shader_output_viewport_index == vk::TRUE
                && core_features.multi_viewport == vk::TRUE,
            core_features.multi_viewport == vk::TRUE,
            core_features.large_points == vk::TRUE,
            limits.point_size_range,
        );
        println!(
            "   fixed function: depthBiasClamp={} | dualSrcBlend={} | maxFragmentDualSrcAttachments={}",
            core_features.depth_bias_clamp == vk::TRUE,
            core_features.dual_src_blend == vk::TRUE,
            limits.max_fragment_dual_src_attachments,
        );
        println!(
            "   texture slots: per-stage sampled images {} | samplers {} | storage images {} | maxSamplerAllocationCount {}",
            limits.max_per_stage_descriptor_sampled_images,
            limits.max_per_stage_descriptor_samplers,
            limits.max_per_stage_descriptor_storage_images,
            limits.max_sampler_allocation_count,
        );
        let uab_limits = UpdateAfterBindLimits::from_vulkan(&v12_properties);
        let boolean = |value: vk::Bool32| value == vk::TRUE;
        let binding_caps = TextureBindingCaps {
            descriptor_buffer: descriptor_buffer
                && boolean(cap_descriptor_buffer.descriptor_buffer),
            descriptor_indexing: boolean(v12.descriptor_indexing),
            runtime_descriptor_array: boolean(v12.runtime_descriptor_array),
            descriptor_binding_partially_bound: boolean(v12.descriptor_binding_partially_bound),
            shader_sampled_image_array_non_uniform_indexing: boolean(
                v12.shader_sampled_image_array_non_uniform_indexing,
            ),
            shader_storage_image_array_non_uniform_indexing: boolean(
                v12.shader_storage_image_array_non_uniform_indexing,
            ),
            shader_storage_image_write_without_format: boolean(
                core_features.shader_storage_image_write_without_format,
            ),
            descriptor_binding_sampled_image_update_after_bind: boolean(
                v12.descriptor_binding_sampled_image_update_after_bind,
            ),
            descriptor_binding_storage_image_update_after_bind: boolean(
                v12.descriptor_binding_storage_image_update_after_bind,
            ),
        };
        println!(
            "   texture indexing: descriptorIndexing={} runtimeDescriptorArray={} partiallyBound={} nonUniformSampled={} nonUniformStorage={} writeWithoutFormat={} sampledImageUpdateAfterBind={} storageImageUpdateAfterBind={}",
            binding_caps.descriptor_indexing,
            binding_caps.runtime_descriptor_array,
            binding_caps.descriptor_binding_partially_bound,
            binding_caps.shader_sampled_image_array_non_uniform_indexing,
            binding_caps.shader_storage_image_array_non_uniform_indexing,
            binding_caps.shader_storage_image_write_without_format,
            binding_caps.descriptor_binding_sampled_image_update_after_bind,
            binding_caps.descriptor_binding_storage_image_update_after_bind,
        );
        println!(
            "   update-after-bind limits: per-stage samplers {} | sampled images {} | storage images {} | resources {} | per-set samplers {} | sampled {} | storage {} | all pools {}",
            uab_limits.max_per_stage_descriptor_samplers,
            uab_limits.max_per_stage_descriptor_sampled_images,
            uab_limits.max_per_stage_descriptor_storage_images,
            uab_limits.max_per_stage_resources,
            uab_limits.max_descriptor_set_samplers,
            uab_limits.max_descriptor_set_sampled_images,
            uab_limits.max_descriptor_set_storage_images,
            uab_limits.max_descriptors_in_all_pools,
        );
        match select_binding(&binding_caps, limits, &uab_limits, SlotCounts::BINDLESS) {
            Ok((TextureBindingPath::DescriptorBuffer, _)) => {
                println!("   texture binding: DescriptorBuffer");
            }
            Ok((TextureBindingPath::LegacyUpdateAfterBind, fit)) => {
                let short = fit.shortfalls(SlotCounts::BINDLESS);
                println!(
                    "   texture binding: LegacyUpdateAfterBind | slot budget: {} images / {} samplers / {} storage images (proposal {} / {} / {}): {}",
                    fit.images,
                    fit.samplers,
                    fit.storage_images,
                    SlotCounts::BINDLESS.images,
                    SlotCounts::BINDLESS.samplers,
                    SlotCounts::BINDLESS.storage_images,
                    if short.is_empty() {
                        "reached".to_string()
                    } else {
                        format!("NOT reached ({short:?})")
                    },
                );
            }
            Err(why) => println!("   texture binding: none ({why})"),
        }
        if descriptor_buffer {
            let sizes = DescriptorSizes {
                alignment: buffer_props.descriptor_buffer_offset_alignment.max(1),
                storage_buffer: buffer_props.storage_buffer_descriptor_size as u64,
                uniform_buffer: buffer_props.uniform_buffer_descriptor_size as u64,
                sampled_image: buffer_props.sampled_image_descriptor_size as u64,
                storage_image: buffer_props.storage_image_descriptor_size as u64,
                combined_image_sampler: buffer_props.combined_image_sampler_descriptor_size as u64,
                sampler: buffer_props.sampler_descriptor_size as u64,
                max_bindings: buffer_props.max_descriptor_buffer_bindings,
                max_resource_range: buffer_props.max_resource_descriptor_buffer_range,
                max_sampler_range: buffer_props.max_sampler_descriptor_buffer_range,
            };
            println!(
                "   descriptor buffer: sampled image {} B | sampler {} B | storage image {} B | resource range {} | sampler range {}",
                sizes.sampled_image,
                sizes.sampler,
                sizes.storage_image,
                sizes.max_resource_range,
                sizes.max_sampler_range,
            );
            let fit = fit_counts(
                limits,
                sizes,
                SlotCounts::BINDLESS,
                BindingOffsets::default(),
            );
            let short = fit.shortfalls(SlotCounts::BINDLESS);
            println!(
                "   slot budget before binding offsets: {} images / {} samplers / {} storage images (proposal {} / {} / {}): {}",
                fit.images,
                fit.samplers,
                fit.storage_images,
                SlotCounts::BINDLESS.images,
                SlotCounts::BINDLESS.samplers,
                SlotCounts::BINDLESS.storage_images,
                if short.is_empty() {
                    "reached".to_string()
                } else {
                    format!("NOT reached ({short:?})")
                },
            );
        } else {
            let fit = fit_counts_legacy(limits, &uab_limits, SlotCounts::BINDLESS);
            let short = fit.shortfalls(SlotCounts::BINDLESS);
            println!(
                "   slot budget: no VK_EXT_descriptor_buffer; legacy update-after-bind fit {} images / {} samplers / {} storage images (proposal {} / {} / {}): {}",
                fit.images,
                fit.samplers,
                fit.storage_images,
                SlotCounts::BINDLESS.images,
                SlotCounts::BINDLESS.samplers,
                SlotCounts::BINDLESS.storage_images,
                if short.is_empty() {
                    "reached".to_string()
                } else {
                    format!("NOT reached ({short:?})")
                },
            );
        }
        if props.api_version < vk::make_api_version(0, 1, 3, 0) {
            println!("   (below Vulkan 1.3: size control is an extension here)");
        }

        // (#12) Detailed per-capability diagnostics: one stable line per
        // capability so a hardware validation failure names the exact bit.
        let mut portability_subset =
            PortabilitySubset::from_vulkan(portability_subset_extension, &cap_portability);
        if portability_subset_extension {
            portability_subset.min_vertex_input_binding_stride_alignment =
                portability_properties.min_vertex_input_binding_stride_alignment;
        }
        let required = RequiredCapabilities::from_vulkan(props.api_version, &v12, &v13);
        let mut rows = required.rows();
        rows.push(Capability::optional(
            "descriptorIndexing",
            boolean(v12.descriptor_indexing),
        ));
        rows.push(Capability::optional(
            "shaderSampledImageArrayNonUniformIndexing",
            boolean(v12.shader_sampled_image_array_non_uniform_indexing),
        ));
        rows.push(Capability::optional(
            "shaderStorageImageArrayNonUniformIndexing",
            boolean(v12.shader_storage_image_array_non_uniform_indexing),
        ));
        rows.push(Capability::optional(
            "runtimeDescriptorArray",
            boolean(v12.runtime_descriptor_array),
        ));
        rows.push(Capability::optional(
            "descriptorBindingPartiallyBound",
            boolean(v12.descriptor_binding_partially_bound),
        ));
        rows.push(Capability::optional(
            "descriptorBindingSampledImageUpdateAfterBind",
            boolean(v12.descriptor_binding_sampled_image_update_after_bind),
        ));
        rows.push(Capability::optional(
            "descriptorBindingStorageImageUpdateAfterBind",
            boolean(v12.descriptor_binding_storage_image_update_after_bind),
        ));
        let selected = select_binding(&binding_caps, limits, &uab_limits, SlotCounts::BINDLESS);
        rows.push(
            Capability::optional("textureBindingPath", selected.is_ok()).detail(match selected {
                Ok((TextureBindingPath::DescriptorBuffer, _)) => "DescriptorBuffer".to_string(),
                Ok((TextureBindingPath::LegacyUpdateAfterBind, _)) => {
                    "LegacyUpdateAfterBind".to_string()
                }
                Err(why) => format!("none: {why}"),
            }),
        );
        rows.push(
            Capability::optional(
                "descriptorBuffer",
                descriptor_buffer && boolean(cap_descriptor_buffer.descriptor_buffer),
            )
            .detail(format!(
                "extension={descriptor_buffer} feature={}",
                boolean(cap_descriptor_buffer.descriptor_buffer)
            )),
        );
        rows.push(Capability::optional(
            "shaderInt64",
            boolean(core_features.shader_int64),
        ));
        rows.push(
            Capability::optional("subgroupSize", subgroup.subgroup_size > 0)
                .detail(format!("{} lanes", subgroup.subgroup_size)),
        );
        rows.push(
            Capability::optional("subgroupSizeControl", boolean(v13.subgroup_size_control)).detail(
                format!(
                    "min {} max {}",
                    control.min_subgroup_size, control.max_subgroup_size
                ),
            ),
        );
        rows.push(Capability::optional(
            "computeFullSubgroups",
            boolean(v13.compute_full_subgroups),
        ));
        rows.push(
            Capability::optional(
                "subgroupSupportedStages",
                !subgroup.supported_stages.is_empty(),
            )
            .detail(format!("{:?}", subgroup.supported_stages)),
        );
        rows.push(
            Capability::optional(
                "subgroupSupportedOperations",
                subgroup
                    .supported_operations
                    .contains(vk::SubgroupFeatureFlags::BASIC),
            )
            .detail(format!("{:?}", subgroup.supported_operations)),
        );
        rows.push(Capability::optional(
            "quadOperationsInAllStages",
            boolean(subgroup.quad_operations_in_all_stages),
        ));
        rows.push(
            Capability::optional("meshShader", mesh.extension && mesh.mesh_shader).detail(format!(
                "extension={} meshShader={} floor={}",
                mesh.extension,
                mesh.mesh_shader,
                mesh.meets_floor()
            )),
        );
        rows.push(Capability::optional(
            "textureCompressionBC",
            boolean(core_features.texture_compression_bc),
        ));
        rows.push(Capability::optional(
            "maintenance5",
            maintenance5_extension && maintenance5,
        ));
        rows.push(
            Capability::optional("a8Unorm", maintenance5 && !a8.is_empty())
                .detail(format!("optimal features {a8:?}")),
        );
        rows.push(
            Capability::optional(
                "samplerAnisotropy",
                boolean(core_features.sampler_anisotropy),
            )
            .detail(format!(
                "maxSamplerAnisotropy={}",
                limits.max_sampler_anisotropy
            )),
        );
        rows.push(Capability::optional(
            "samplerMirrorClampToEdge",
            boolean(v12.sampler_mirror_clamp_to_edge),
        ));
        rows.push(Capability::optional(
            "samplerFilterMinmax",
            boolean(v12.sampler_filter_minmax),
        ));
        rows.push(Capability::optional(
            "filterMinmaxImageComponentMapping",
            boolean(minmax.filter_minmax_image_component_mapping),
        ));
        rows.push(Capability::optional(
            "customBorderColors",
            boolean(cap_custom_border.custom_border_colors),
        ));
        rows.push(Capability::optional(
            "customBorderColorWithoutFormat",
            boolean(cap_custom_border.custom_border_color_without_format),
        ));
        rows.push(
            Capability::optional(
                "maxCustomBorderColorSamplers",
                custom_border_properties.max_custom_border_color_samplers > 0,
            )
            .detail(format!(
                "{}",
                custom_border_properties.max_custom_border_color_samplers
            )),
        );
        rows.push(Capability::optional(
            "borderColorSwizzle",
            boolean(cap_swizzle.border_color_swizzle),
        ));
        rows.push(Capability::optional(
            "borderColorSwizzleFromImage",
            boolean(cap_swizzle.border_color_swizzle_from_image),
        ));
        rows.push(sampler_lod_bias_capability(
            limits.max_sampler_lod_bias,
            portability_subset.allows_sampler_mip_lod_bias(),
        ));
        rows.push(Capability::optional("depthBounds", depth_bounds));
        rows.push(Capability::optional(
            "depthClamp",
            boolean(core_features.depth_clamp),
        ));
        rows.push(Capability::optional(
            "depthBiasClamp",
            boolean(core_features.depth_bias_clamp),
        ));
        rows.push(Capability::optional(
            "separateDepthStencilLayouts",
            boolean(v12.separate_depth_stencil_layouts),
        ));
        rows.push(
            Capability::optional("dualSrcBlend", boolean(core_features.dual_src_blend)).detail(
                format!(
                    "maxFragmentDualSrcAttachments={}",
                    limits.max_fragment_dual_src_attachments
                ),
            ),
        );
        rows.push(Capability::optional(
            "independentBlend",
            boolean(core_features.independent_blend),
        ));
        rows.push(Capability::optional(
            "fillModeNonSolid",
            boolean(core_features.fill_mode_non_solid),
        ));
        rows.push(Capability::optional(
            "shaderDemoteToHelperInvocation",
            boolean(v13.shader_demote_to_helper_invocation),
        ));
        rows.push(Capability::optional(
            "fragmentShaderBarycentric",
            barycentric_supported,
        ));
        rows.push(
            Capability::optional("conservativeRasterization", conservative.extension).detail(
                format!(
                    "extension={conservative_extension} conservativePointAndLineRasterization={}",
                    conservative.conservative_point_and_line_rasterization
                ),
            ),
        );
        rows.push(Capability::optional(
            "shaderClipDistance",
            boolean(core_features.shader_clip_distance),
        ));
        rows.push(Capability::optional(
            "shaderCullDistance",
            boolean(core_features.shader_cull_distance),
        ));
        rows.push(Capability::optional(
            "shaderOutputLayer",
            boolean(v12.shader_output_layer),
        ));
        rows.push(Capability::optional(
            "shaderOutputViewportIndex",
            boolean(v12.shader_output_viewport_index) && boolean(core_features.multi_viewport),
        ));
        rows.push(Capability::optional(
            "multiViewport",
            boolean(core_features.multi_viewport),
        ));
        rows.push(Capability::optional(
            "largePoints",
            boolean(core_features.large_points),
        ));
        rows.push(
            Capability::optional("multiview", boolean(v11.multiview))
                .detail("reported; this host does not enable multiview"),
        );
        rows.push(
            Capability::optional(
                "imageFormatListCreateInfo",
                props.api_version >= vk::make_api_version(0, 1, 2, 0)
                    || image_format_list_extension,
            )
            .detail(format!(
                "core API>=1.2={} extension={image_format_list_extension}",
                props.api_version >= vk::make_api_version(0, 1, 2, 0)
            )),
        );
        rows.push(
            Capability::optional(
                "shaderImageInt64Atomics",
                image_atomic_int64_extension && boolean(cap_img64.shader_image_int64_atomics),
            )
            .detail(format!(
                "extension={image_atomic_int64_extension} feature={}",
                boolean(cap_img64.shader_image_int64_atomics)
            )),
        );
        rows.push(
            Capability::optional(
                "maxComputeSharedMemorySize",
                limits.max_compute_shared_memory_size
                    >= RequiredCapabilities::MIN_COMPUTE_SHARED_MEMORY,
            )
            .detail(format!("{} B", limits.max_compute_shared_memory_size)),
        );
        rows.push(
            Capability::optional(
                "maxUniformBufferRange",
                limits.max_uniform_buffer_range >= RequiredCapabilities::MIN_UNIFORM_BUFFER_RANGE,
            )
            .detail(format!("{} B", limits.max_uniform_buffer_range)),
        );
        rows.push(
            Capability::optional(
                "maxStorageBufferRange",
                limits.max_storage_buffer_range >= RequiredCapabilities::MIN_STORAGE_BUFFER_RANGE,
            )
            .detail(format!("{} B", limits.max_storage_buffer_range)),
        );
        rows.push(
            Capability::optional("maxPushConstantsSize", limits.max_push_constants_size > 0)
                .detail(format!("{} B", limits.max_push_constants_size)),
        );

        rows.extend(portability_subset.capability_rows());
        for row in &rows {
            println!("{}", row.line());
        }
    }

    unsafe { instance.destroy_instance(None) };
    Ok(())
}
