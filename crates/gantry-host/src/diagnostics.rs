//! Device capability diagnostics shared by `Context` and `probe`.
//!
//! The types here make no Vulkan calls and hold no handles: required
//! capabilities are decided from plain versions and booleans, so device
//! selection and probe formatting are unit-testable without a GPU.

use ash::vk;

/// One capability row of a device diagnostic report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capability {
    /// Stable feature name used in errors and probe output.
    pub name: &'static str,
    /// Whether the host requires this capability to accept a device.
    pub required: bool,
    /// Whether the device reported / the host enabled the capability.
    pub supported: bool,
    /// Optional version, limit or extension detail.
    pub detail: Option<String>,
}

impl Capability {
    /// A capability the host will refuse the device without.
    pub fn required(name: &'static str, supported: bool) -> Self {
        Self {
            name,
            required: true,
            supported,
            detail: None,
        }
    }

    /// A capability the host diagnoses but does not require.
    pub fn optional(name: &'static str, supported: bool) -> Self {
        Self {
            name,
            required: false,
            supported,
            detail: None,
        }
    }

    /// Attach a detail string (version, limit, extension status).
    pub fn detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    /// Whether this row names a capability the device lacks but the host needs.
    pub fn is_missing_required(&self) -> bool {
        self.required && !self.supported
    }

    /// One probe line: `   capability <name> <required|optional>: <status>[ (<detail>)]`.
    pub fn line(&self) -> String {
        let requirement = if self.required {
            "required"
        } else {
            "optional"
        };
        let status = if self.supported {
            "supported"
        } else {
            "unsupported"
        };
        match &self.detail {
            Some(detail) => format!(
                "   capability {} {}: {} ({detail})",
                self.name, requirement, status
            ),
            None => format!("   capability {} {}: {}", self.name, requirement, status),
        }
    }
}

/// The strict Vulkan 1.3 floor every `Context::new` device must report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RequiredCapabilities {
    /// The physical device's Vulkan API version.
    pub api_version: u32,
    /// `VkPhysicalDeviceVulkan13Features::dynamicRendering`.
    pub dynamic_rendering: bool,
    /// `VkPhysicalDeviceVulkan13Features::synchronization2`.
    pub synchronization2: bool,
    /// `VkPhysicalDeviceVulkan13Features::shaderIntegerDotProduct`.
    pub shader_integer_dot_product: bool,
    /// `VkPhysicalDeviceVulkan12Features::timelineSemaphore`.
    pub timeline_semaphore: bool,
    /// `VkPhysicalDeviceVulkan12Features::bufferDeviceAddress`.
    pub buffer_device_address: bool,
}

impl RequiredCapabilities {
    /// The minimum API version required for Vulkan 1.3 and SPIR-V 1.6.
    pub const MIN_API_VERSION: u32 = vk::make_api_version(0, 1, 3, 0);
    /// The minimum `maxComputeSharedMemorySize` (Vulkan 1.3 floor), in bytes.
    pub const MIN_COMPUTE_SHARED_MEMORY: u32 = 16 * 1024;
    /// The minimum `maxUniformBufferRange` (Vulkan 1.3 floor), in bytes.
    pub const MIN_UNIFORM_BUFFER_RANGE: u32 = 16 * 1024;
    /// The minimum `maxStorageBufferRange` (Vulkan 1.3 floor), in bytes.
    pub const MIN_STORAGE_BUFFER_RANGE: u32 = 128 * 1024 * 1024;

    /// Read the strict floor from the queried device feature structs.
    pub fn from_vulkan(
        api_version: u32,
        vulkan12: &vk::PhysicalDeviceVulkan12Features<'_>,
        vulkan13: &vk::PhysicalDeviceVulkan13Features<'_>,
    ) -> Self {
        Self {
            api_version,
            dynamic_rendering: vulkan13.dynamic_rendering == vk::TRUE,
            synchronization2: vulkan13.synchronization2 == vk::TRUE,
            shader_integer_dot_product: vulkan13.shader_integer_dot_product == vk::TRUE,
            timeline_semaphore: vulkan12.timeline_semaphore == vk::TRUE,
            buffer_device_address: vulkan12.buffer_device_address == vk::TRUE,
        }
    }

    /// Whether the device's API version meets Vulkan 1.3.
    pub fn api_supported(&self) -> bool {
        self.api_version >= Self::MIN_API_VERSION
    }

    /// Whether the device can consume SPIR-V 1.6 (part of Vulkan 1.3).
    pub fn spirv_1_6_supported(&self) -> bool {
        self.api_supported()
    }

    /// One required row per strict capability, in report order.
    pub fn rows(&self) -> Vec<Capability> {
        let major = vk::api_version_major(self.api_version);
        let minor = vk::api_version_minor(self.api_version);
        let patch = vk::api_version_patch(self.api_version);
        vec![
            Capability::required("api_version", self.api_supported())
                .detail(format!("Vulkan {major}.{minor}.{patch}")),
            Capability::required("spirv_1_6", self.spirv_1_6_supported())
                .detail("SPIR-V 1.6 requires Vulkan 1.3"),
            Capability::required("dynamicRendering", self.dynamic_rendering),
            Capability::required("synchronization2", self.synchronization2),
            Capability::required("shaderIntegerDotProduct", self.shader_integer_dot_product),
            Capability::required("timelineSemaphore", self.timeline_semaphore),
            Capability::required("bufferDeviceAddress", self.buffer_device_address),
        ]
    }

    /// The names of every missing required capability, in report order.
    pub fn missing(&self) -> Vec<&'static str> {
        self.rows()
            .into_iter()
            .filter(Capability::is_missing_required)
            .map(|row| row.name)
            .collect()
    }
}

/// The probe's effective `maxSamplerLodBias` capability row: supported only
/// when the device's raw limit is positive and `VK_KHR_portability_subset`
/// permits `samplerMipLodBias` (otherwise the effective limit is zero).
pub fn sampler_lod_bias_capability(
    raw_limit: f32,
    allows_sampler_mip_lod_bias: bool,
) -> Capability {
    let effective = if allows_sampler_mip_lod_bias {
        raw_limit
    } else {
        0.0
    };
    Capability::optional(
        "maxSamplerLodBias",
        raw_limit > 0.0 && allows_sampler_mip_lod_bias,
    )
    .detail(format!("raw {raw_limit}, effective {effective}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_sampler_lod_bias_row_requires_raw_limit_and_portability_permission() {
        let allowed = sampler_lod_bias_capability(16.0, true);
        assert!(allowed.supported);
        assert_eq!(
            allowed.line(),
            "   capability maxSamplerLodBias optional: supported (raw 16, effective 16)"
        );

        let portability_blocked = sampler_lod_bias_capability(16.0, false);
        assert!(!portability_blocked.supported);
        assert_eq!(
            portability_blocked.line(),
            "   capability maxSamplerLodBias optional: unsupported (raw 16, effective 0)"
        );

        let raw_zero = sampler_lod_bias_capability(0.0, true);
        assert!(!raw_zero.supported);
        assert!(raw_zero.line().contains("unsupported"));
        let both_false = sampler_lod_bias_capability(0.0, false);
        assert!(!both_false.supported);
    }

    #[test]
    fn capability_lines_state_each_status_and_optional_detail() {
        assert_eq!(
            Capability::required("dynamicRendering", true).line(),
            "   capability dynamicRendering required: supported"
        );
        assert_eq!(
            Capability::optional("descriptorBuffer", false).line(),
            "   capability descriptorBuffer optional: unsupported"
        );
        assert_eq!(
            Capability::optional("maxComputeSharedMemorySize", true)
                .detail("65536 B")
                .line(),
            "   capability maxComputeSharedMemorySize optional: supported (65536 B)"
        );
        assert!(Capability::required("synchronization2", false).is_missing_required());
        assert!(!Capability::optional("synchronization2", false).is_missing_required());
    }

    #[test]
    fn required_capabilities_report_each_missing_feature_by_name() {
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let api = vk::make_api_version(0, 1, 3, 0);
        assert_eq!(
            RequiredCapabilities::from_vulkan(api, &v12, &v13).missing(),
            vec![
                "dynamicRendering",
                "synchronization2",
                "shaderIntegerDotProduct",
                "timelineSemaphore",
                "bufferDeviceAddress",
            ]
        );

        v12.timeline_semaphore = vk::TRUE;
        v12.buffer_device_address = vk::TRUE;
        v13.dynamic_rendering = vk::TRUE;
        v13.shader_integer_dot_product = vk::TRUE;
        assert_eq!(
            RequiredCapabilities::from_vulkan(api, &v12, &v13).missing(),
            vec!["synchronization2"]
        );

        v13.synchronization2 = vk::TRUE;
        assert!(RequiredCapabilities::from_vulkan(api, &v12, &v13)
            .missing()
            .is_empty());

        // An older API fails both API and SPIR-V 1.6 rows even when every
        // feature bit is set; neither is silently assumed from the other.
        let old = vk::make_api_version(0, 1, 2, 0);
        assert_eq!(
            RequiredCapabilities::from_vulkan(old, &v12, &v13).missing(),
            vec!["api_version", "spirv_1_6"]
        );
        let rows = RequiredCapabilities::from_vulkan(api, &v12, &v13).rows();
        let names: Vec<&str> = rows.iter().map(|row| row.name).collect();
        assert_eq!(
            names,
            vec![
                "api_version",
                "spirv_1_6",
                "dynamicRendering",
                "synchronization2",
                "shaderIntegerDotProduct",
                "timelineSemaphore",
                "bufferDeviceAddress",
            ]
        );
        assert!(rows.iter().any(|row| row.line().contains("Vulkan 1.3.0")));
    }
}
