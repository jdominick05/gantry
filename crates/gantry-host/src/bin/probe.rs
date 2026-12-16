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
//! `cargo run --release --bin probe`

use anyhow::Result;
use ash::vk;
use gantry_host::context::{ConservativeRasterLimits, MeshLimits};
use gantry_host::descriptors::DescriptorSizes;
use gantry_host::texture::{fit_counts, BindingOffsets, SlotCounts};
use gantry_host::vkhost::a8_support;

fn main() -> Result<()> {
    let entry = unsafe { ash::Entry::load()? };
    let app = vk::ApplicationInfo::default()
        .application_name(c"vulkan-probe")
        .api_version(vk::make_api_version(0, 1, 3, 0));
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )?
    };

    for (index, pd) in unsafe { instance.enumerate_physical_devices()? }
        .iter()
        .enumerate()
    {
        let props = unsafe { instance.get_physical_device_properties(*pd) };
        let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup)
            .push_next(&mut control);
        unsafe { instance.get_physical_device_properties2(*pd, &mut props2) };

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
        let maintenance5_extension = extensions.iter().any(|name| name == "VK_KHR_maintenance5");
        let barycentric_extension = extensions
            .iter()
            .any(|name| name == "VK_KHR_fragment_shader_barycentric");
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
        let descriptor_buffer = extensions
            .iter()
            .any(|name| name == "VK_EXT_descriptor_buffer");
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
        // RFC 0015 F4: the features a native 16-bit shader interface needs.
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f16_features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut v11)
            .push_next(&mut v12);
        unsafe { instance.get_physical_device_features2(*pd, &mut f16_features) };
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
            println!("   slot budget: no VK_EXT_descriptor_buffer, RFC 0005's set is not built");
        }
        if props.api_version < vk::make_api_version(0, 1, 3, 0) {
            println!("   (below Vulkan 1.3: size control is an extension here)");
        }
    }

    unsafe { instance.destroy_instance(None) };
    Ok(())
}
