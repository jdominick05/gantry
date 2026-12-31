use super::device::{
    check_compute_shared_memory, check_subgroup_operations, debug_callback, enable_null_descriptor,
    enable_shader_output_viewport_index, robustness2_extension, subgroup_size_error_message,
};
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
    assert!(line("portabilitySubset.minVertexInputBindingStrideAlignment").contains("4 byte(s)"));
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
fn null_descriptor_enables_only_its_own_bit_when_robustness2_is_offered() {
    assert_eq!(robustness2_extension(&[]), None);
    assert_eq!(
        robustness2_extension(&["VK_KHR_robustness2".to_string()]),
        Some(c"VK_KHR_robustness2")
    );
    assert_eq!(
        robustness2_extension(&[
            "VK_KHR_robustness2".to_string(),
            "VK_EXT_robustness2".to_string(),
        ]),
        Some(vk::EXT_ROBUSTNESS2_NAME)
    );

    let queried = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
        .robust_buffer_access2(true)
        .robust_image_access2(true)
        .null_descriptor(true);
    let (off, off_info) = enable_null_descriptor(false, &queried);
    assert!(!off);
    assert_eq!(off_info.null_descriptor, vk::FALSE);
    assert_eq!(off_info.robust_buffer_access2, vk::FALSE);
    assert_eq!(off_info.robust_image_access2, vk::FALSE);

    let (on, on_info) = enable_null_descriptor(true, &queried);
    assert!(on);
    assert_eq!(on_info.null_descriptor, vk::TRUE);
    assert_eq!(on_info.robust_buffer_access2, vk::FALSE);
    assert_eq!(on_info.robust_image_access2, vk::FALSE);

    let unsupported = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
        .robust_buffer_access2(true)
        .robust_image_access2(true)
        .null_descriptor(false);
    let (no_null, no_null_info) = enable_null_descriptor(true, &unsupported);
    assert!(!no_null);
    assert_eq!(no_null_info.null_descriptor, vk::FALSE);
    assert_eq!(no_null_info.robust_buffer_access2, vk::FALSE);
    assert_eq!(no_null_info.robust_image_access2, vk::FALSE);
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
        vote: false,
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
        vote: false,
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
        vote: false,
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
    // S6's wave decisions still need BALLOT, VOTE and subgroupBroadcastDynamicId.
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
    assert!(error.contains("VOTE"), "{error}");
    let error = check_subgroup_operations(
        "dev",
        SubgroupOps::WAVE,
        basic | vk::SubgroupFeatureFlags::BALLOT | vk::SubgroupFeatureFlags::VOTE,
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
            | vk::SubgroupFeatureFlags::VOTE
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
            | vk::SubgroupFeatureFlags::VOTE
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
            vote: false,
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
        let message = subgroup_size_error_message("dev", &features, 32, refusal, SubgroupOps::WAVE);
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
