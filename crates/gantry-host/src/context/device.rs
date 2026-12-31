use super::{
    address_report, validation_errors, ConservativeRasterLimits, Context, Features, MeshLimits,
    PortabilitySubset, SparseQueue, SubgroupOps, SubgroupSizePlan, SubgroupSizeRefusal,
    UpdateAfterBindLimits, WindowTarget, VALIDATION_ERRORS,
};
use crate::diagnostics::RequiredCapabilities;
use crate::pipeline_binary;
use crate::platform;
use anyhow::{anyhow, Result};
use ash::vk;
use std::ffi::CStr;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// One vendor-specific entry returned by `vkGetDeviceFaultInfoEXT`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeviceFaultVendorEntry {
    pub(crate) description: String,
    pub(crate) fault_code: u64,
    pub(crate) fault_data: u64,
}

/// Structured result of querying `VK_EXT_device_fault` after `VK_ERROR_DEVICE_LOST`.
#[derive(Clone, Debug)]
pub(crate) enum DeviceFaultQuery {
    /// `VK_EXT_device_fault` was not enabled on this device.
    ExtensionUnavailable,
    /// The initial count query failed with a non-success Vulkan error.
    CountQueryFailed(vk::Result),
    /// The driver answered the info query (which may still be empty or an error).
    Info {
        result: vk::Result,
        description: String,
        addresses: Vec<vk::DeviceFaultAddressInfoEXT>,
        vendors: Vec<DeviceFaultVendorEntry>,
        vendor_binary_size: u64,
    },
}

/// Whether the driver answered a fault query. On any other result what it wrote is not to be
/// read.
fn fault_answered(result: vk::Result) -> bool {
    result == vk::Result::SUCCESS || result == vk::Result::INCOMPLETE
}

impl DeviceFaultQuery {
    /// The fault addresses the driver answered with: none where it did not.
    pub(crate) fn addresses(&self) -> &[vk::DeviceFaultAddressInfoEXT] {
        match self {
            Self::Info {
                result, addresses, ..
            } if fault_answered(*result) => addresses,
            _ => &[],
        }
    }
}

/// Decode a fixed-size Vulkan `c_char` description array safely up to the first
/// NUL byte (never reading past the array if a driver omits the terminator).
fn c_char_array_to_string(buf: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&ch| ch != 0)
        .map(|&ch| ch as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(super) struct DebugUtils {
    loader: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
}

pub(super) unsafe extern "system" fn debug_callback(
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
        Self::with_sparse_queue(validation, device, window, SparseQueue::Own)
    }

    /// [`Context::new`], with a choice of the queue that binds reserved
    /// textures. A device without the asked-for queue gives the next best.
    pub fn with_sparse_queue(
        validation: bool,
        device: Option<usize>,
        window: Option<WindowTarget>,
        sparse_queue: SparseQueue,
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
        // The report of bound address ranges needs the extension for its messenger.
        let address_report_wanted = address_report::wanted()
            && unsafe { entry.enumerate_instance_extension_properties(None) }
                .unwrap_or_default()
                .iter()
                .any(|extension| {
                    let name = unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) };
                    name == ash::ext::debug_utils::NAME
                });
        if enable || address_report_wanted {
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
        let address_binding = address_report_wanted
            && device_extensions
                .iter()
                .any(|name| name.as_bytes() == address_report::EXTENSION.to_bytes())
            && {
                let mut query = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default();
                let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut query);
                unsafe { instance.get_physical_device_features2(pd, &mut features) };
                query.report_address_binding == vk::TRUE
            };
        let (submit_markers_off, submit_markers_per_list, submit_markers_calls) =
            parse_submit_markers_env(std::env::var("GANTRY_SUBMIT_MARKERS").ok().as_deref());
        let buffer_marker_enabled = !submit_markers_off
            && device_extensions
                .iter()
                .any(|name| name == "VK_AMD_buffer_marker");
        let image_atomic_int64_extension = device_extensions
            .iter()
            .any(|name| name == "VK_EXT_shader_image_atomic_int64");
        let portability_subset_extension = device_extensions
            .iter()
            .any(|name| name == "VK_KHR_portability_subset");
        let robustness2_ext = robustness2_extension(&device_extensions);
        let mut query12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut query13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut query_m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        let mut query_cb = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        let mut query_swizzle = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default();
        let mut query_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut query_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let mut query_img64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut query_portability = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
        let mut query_robustness2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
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
        if robustness2_ext.is_some() {
            supported = supported.push_next(&mut query_robustness2);
        }
        unsafe { instance.get_physical_device_features2(pd, &mut supported) };
        let s = supported.features;
        let s12 = query12;
        let s13 = query13;
        let portability_subset =
            PortabilitySubset::from_vulkan(portability_subset_extension, &query_portability);
        let mut enabled_portability = portability_subset.enable_info();
        let (null_descriptor_enabled, mut enabled_robustness2) =
            enable_null_descriptor(robustness2_ext.is_some(), &query_robustness2);
        let maintenance5 = maintenance5_extension && query_m5.maintenance5 == vk::TRUE;
        // `VK_KHR_pipeline_binary` creates through maintenance5's flags, and a
        // pipeline key is asked with the SPIR-V chained into its stage, so it
        // is enabled only beside it.
        let pipeline_binaries = (maintenance5
            && device_extensions
                .iter()
                .any(|name| name.as_bytes() == pipeline_binary::EXTENSION_NAME.to_bytes()))
        .then(|| pipeline_binary::query(&instance, pd))
        .flatten();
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
        // Reserved textures (RFC 0009): sparse 2D images, and a queue that
        // can bind them, as family and index.
        let bind_queue = if s.sparse_binding == vk::TRUE && s.sparse_residency_image2_d == vk::TRUE
        {
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let binds = |index: u32| {
                let family = &families[index as usize];
                family.queue_count > 0
                    && family.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
            };
            let shared = binds(family).then_some((family, 0));
            let second =
                (binds(family) && families[family as usize].queue_count > 1).then_some((family, 1));
            let other = (0..families.len() as u32)
                .find(|&index| index != family && binds(index))
                .map(|index| (index, 0));
            match sparse_queue {
                SparseQueue::Own => second.or(other).or(shared),
                SparseQueue::OtherFamily => other.or(second).or(shared),
                SparseQueue::Shared => shared,
            }
        } else {
            None
        };
        let sparse_textures = bind_queue.is_some();
        core.sparse_binding = vk::Bool32::from(sparse_textures);
        core.sparse_residency_image2_d = vk::Bool32::from(sparse_textures);
        core.sparse_residency_buffer =
            vk::Bool32::from(sparse_textures && s.sparse_residency_buffer == vk::TRUE);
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
        // Required of every Vulkan 1.3 device; the translator emits `OpSDot`.
        enabled13.shader_integer_dot_product = vk::TRUE;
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
            sparse_textures: core.sparse_residency_image2_d == vk::TRUE,
            sparse_buffers: core.sparse_residency_buffer == vk::TRUE,
            residency_non_resident_strict: unsafe { instance.get_physical_device_properties(pd) }
                .sparse_properties
                .residency_non_resident_strict
                == vk::TRUE,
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
            pipeline_binaries,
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
            geometry_shader: core.geometry_shader == vk::TRUE,
            separate_depth_stencil_layouts: enabled12.separate_depth_stencil_layouts == vk::TRUE,
            null_descriptor: null_descriptor_enabled,
            portability_subset,
        };

        let priorities = [1.0f32, 1.0];
        let submitting = if bind_queue == Some((family, 1)) {
            2
        } else {
            1
        };
        let mut queue_info = vec![vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities[..submitting])];
        if let Some((other, _)) = bind_queue.filter(|&(other, _)| other != family) {
            queue_info.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(other)
                    .queue_priorities(&priorities[..1]),
            );
        }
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
        if buffer_marker_enabled {
            device_extensions.push(ash::amd::buffer_marker::NAME.as_ptr());
        }
        if enabled.external_memory_host_alignment.is_some() {
            device_extensions.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        if portability_subset_extension {
            device_extensions.push(vk::KHR_PORTABILITY_SUBSET_NAME.as_ptr());
        }
        if let Some(ext) = robustness2_ext.filter(|_| null_descriptor_enabled) {
            device_extensions.push(ext.as_ptr());
        }
        if address_binding {
            device_extensions.push(address_report::EXTENSION.as_ptr());
        }
        if pipeline_binaries.is_some() {
            device_extensions.push(pipeline_binary::EXTENSION_NAME.as_ptr());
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
        if null_descriptor_enabled {
            features = features.push_next(&mut enabled_robustness2);
        }
        let mut enabled_address_report =
            vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default()
                .report_address_binding(true);
        if address_binding {
            features = features.push_next(&mut enabled_address_report);
        }
        let mut enabled_binary = pipeline_binary::EnableFeature::new();
        if pipeline_binaries.is_some() {
            enabled_binary.chain(&mut features);
        }
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&device_extensions);
        device_info = device_info.push_next(&mut features);
        // Listening before the device is made, so that its own ranges are kept too.
        let address_report = address_binding
            .then(|| address_report::AddressReport::new(&entry, &instance))
            .and_then(|made| match made {
                Ok(report) => Some(report),
                Err(error) => {
                    eprintln!("[gantry] address ranges are not reported: {error}");
                    None
                }
            });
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
        let buffer_marker =
            buffer_marker_enabled.then(|| ash::amd::buffer_marker::Device::new(&instance, &device));
        let external_memory_host = enabled
            .external_memory_host_alignment
            .is_some()
            .then(|| ash::ext::external_memory_host::Device::new(&instance, &device));
        let queue = unsafe { device.get_device_queue(family, 0) };
        let bind_family = bind_queue.map_or(family, |(family, _)| family);
        let bind_queue =
            bind_queue.map(|(family, index)| unsafe { device.get_device_queue(family, index) });
        Ok(Self {
            entry,
            instance,
            device: Arc::new(device),
            pd,
            queue,
            family,
            bind_queue,
            bind_family,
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
            buffer_marker,
            submit_markers_off,
            submit_markers_per_list,
            submit_markers_calls,
            debug,
            address_report_wanted,
            address_report,
        })
    }

    /// Whether `VK_EXT_device_fault` was enabled on this device.
    pub(crate) fn has_device_fault(&self) -> bool {
        self.get_device_fault_info.is_some()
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

    /// Query `VK_EXT_device_fault` after `VK_ERROR_DEVICE_LOST` and return the
    /// structured result without printing, so callers can combine it with
    /// timeline and buffer diagnostics.
    pub(crate) fn query_device_fault_report(&self) -> DeviceFaultQuery {
        let Some(f) = self.get_device_fault_info else {
            return DeviceFaultQuery::ExtensionUnavailable;
        };
        let mut counts = vk::DeviceFaultCountsEXT::default();
        let res = unsafe { f(self.device.handle(), &mut counts, std::ptr::null_mut()) };
        if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
            return DeviceFaultQuery::CountQueryFailed(res);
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
        let description = c_char_array_to_string(&info.description);
        addrs.truncate(counts.address_info_count as usize);
        vendors.truncate(counts.vendor_info_count as usize);
        let vendor_entries = vendors
            .iter()
            .map(|v| DeviceFaultVendorEntry {
                description: c_char_array_to_string(&v.description),
                fault_code: v.vendor_fault_code,
                fault_data: v.vendor_fault_data,
            })
            .collect();
        DeviceFaultQuery::Info {
            result: res2,
            description,
            addresses: addrs,
            vendors: vendor_entries,
            vendor_binary_size: counts.vendor_binary_size,
        }
    }

    /// Query `VK_EXT_device_fault` after `VK_ERROR_DEVICE_LOST` and log all
    /// driver fault descriptions, GPU fault addresses, and vendor fault codes.
    pub fn query_device_fault(&self, site: &str) -> Vec<vk::DeviceFaultAddressInfoEXT> {
        match self.query_device_fault_report() {
            DeviceFaultQuery::ExtensionUnavailable => {
                eprintln!("[vk-fault] site={site}: VK_EXT_device_fault not enabled");
                Vec::new()
            }
            DeviceFaultQuery::CountQueryFailed(res) => {
                eprintln!("[vk-fault] site={site}: count query returned {res:?}");
                Vec::new()
            }
            DeviceFaultQuery::Info {
                result,
                description,
                addresses,
                vendors,
                vendor_binary_size,
            } => {
                let addresses = if fault_answered(result) {
                    addresses
                } else {
                    Vec::new()
                };
                eprintln!(
                    "[vk-fault] site={site} res={result:?} desc={description:?} addrs={} vendors={} vendor_bin={vendor_binary_size}",
                    addresses.len(),
                    vendors.len()
                );
                for (i, a) in addresses.iter().enumerate() {
                    eprintln!(
                        "[vk-fault]   addr[{i}]: type={:?} reported={:#018x} precision={:#x}",
                        a.address_type, a.reported_address, a.address_precision
                    );
                }
                for (i, v) in vendors.iter().enumerate() {
                    eprintln!(
                        "[vk-fault]   vendor[{i}]: desc={:?} code={:#x} data={:#x}",
                        v.description, v.fault_code, v.fault_data
                    );
                }
                addresses
            }
        }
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
pub(super) fn check_compute_shared_memory(name: &str, bytes: u32, limit: u32) -> Result<()> {
    if bytes > limit {
        return Err(anyhow!(
            "module needs {bytes} bytes of compute shared memory, but device '{name}' offers {limit}"
        ));
    }
    Ok(())
}

/// Map a subgroup-size refusal to the compute-side error message, naming the
/// device and the specific reason. Existing refusal cases keep their wording.
pub(super) fn subgroup_size_error_message(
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
pub(super) fn check_subgroup_operations(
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
    if required.vote && !supported.contains(vk::SubgroupFeatureFlags::VOTE) {
        return Err(anyhow!(
            "device '{name}' does not support the VOTE subgroup operation a wave zero test needs"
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
/// Parse `GANTRY_SUBMIT_MARKERS` into `(off, per_list, calls)`.
///
/// Default (unset) keeps submission and between-list marks on and per-call marks off.
pub(crate) fn parse_submit_markers_env(value: Option<&str>) -> (bool, bool, bool) {
    match value {
        Some("0" | "off") => (true, false, false),
        Some("submits") => (false, false, false),
        Some("calls") => (false, true, true),
        _ => (false, true, false),
    }
}

/// `shaderOutputViewportIndex` requires `multiViewport` to be enabled too.
pub(super) fn enable_shader_output_viewport_index(
    multi_viewport: vk::Bool32,
    supported: vk::Bool32,
) -> vk::Bool32 {
    if multi_viewport == vk::TRUE {
        supported
    } else {
        vk::FALSE
    }
}

/// Choose the robustness2 device extension name when advertised, preferring
/// `VK_EXT_robustness2` over `VK_KHR_robustness2` when both are offered.
pub(super) fn robustness2_extension(extensions: &[String]) -> Option<&'static CStr> {
    if extensions.iter().any(|name| name == "VK_EXT_robustness2") {
        Some(vk::EXT_ROBUSTNESS2_NAME)
    } else if extensions.iter().any(|name| name == "VK_KHR_robustness2") {
        Some(c"VK_KHR_robustness2")
    } else {
        None
    }
}

/// Build a fresh `VkPhysicalDeviceRobustness2FeaturesEXT` enabling only
/// `nullDescriptor` when supported; `robustBufferAccess2` and
/// `robustImageAccess2` stay disabled.
pub(super) fn enable_null_descriptor(
    has_extension: bool,
    queried: &vk::PhysicalDeviceRobustness2FeaturesEXT<'_>,
) -> (bool, vk::PhysicalDeviceRobustness2FeaturesEXT<'static>) {
    let enabled = has_extension && queried.null_descriptor == vk::TRUE;
    let mut info = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    info.null_descriptor = vk::Bool32::from(enabled);
    (enabled, info)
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
            drop(self.address_report.take());
            self.instance.destroy_instance(None);
        }
    }
}
