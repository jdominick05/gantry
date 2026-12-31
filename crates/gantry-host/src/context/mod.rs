//! Shared Vulkan context (V2a): instance, validation, device selection,
//! device, queue and surface. One setup for every host tool (M4/M6).

mod address_report;
mod device;
mod features;
mod limits;
mod subgroup;
#[cfg(test)]
mod tests;

pub(crate) use device::{parse_submit_markers_env, DeviceFaultQuery, DeviceFaultVendorEntry};
pub use features::{Features, PortabilitySubset, UpdateAfterBindLimits};
pub use limits::{ConservativeRasterLimits, MeshLimits};
pub(crate) use subgroup::{plan_subgroup_size, SubgroupSizeCapabilities, SubgroupSizeOps};
pub use subgroup::{SubgroupOps, SubgroupSizeMode, SubgroupSizePlan, SubgroupSizeRefusal};

use ash::{vk, Entry};
use device::DebugUtils;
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

/// Which queue a context asks for to bind reserved textures on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SparseQueue {
    /// A queue of its own where the device has one: a second queue of the
    /// family work is submitted on, else one of another family, else the
    /// submission queue.
    #[default]
    Own,
    /// A queue of another family than the submission queue's, where one can
    /// bind.
    OtherFamily,
    /// The submission queue, as on a device with one queue.
    Shared,
}

/// Validation errors the layer reported, across all contexts in the process.
static VALIDATION_ERRORS: AtomicUsize = AtomicUsize::new(0);

/// Errors the validation layer counted so far.
pub fn validation_errors() -> usize {
    VALIDATION_ERRORS.load(Ordering::Relaxed)
}

pub struct Context {
    pub entry: Entry,
    pub instance: ash::Instance,
    pub device: Arc<ash::Device>,
    pub pd: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pub family: u32,
    /// The queue that binds reserved textures, `queue` itself where the
    /// device has no other; `None` without reserved textures.
    pub bind_queue: Option<vk::Queue>,
    /// The family of `bind_queue`.
    pub bind_family: u32,
    pub name: String,
    pub limits: vk::PhysicalDeviceLimits,
    /// Update-after-bind descriptor limits (RFC 0023).
    pub update_after_bind: UpdateAfterBindLimits,
    pub features: Features,
    pub surface: Option<vk::SurfaceKHR>,
    pub external_memory_host: Option<ash::ext::external_memory_host::Device>,
    get_device_fault_info: Option<vk::PFN_vkGetDeviceFaultInfoEXT>,
    /// `VK_AMD_buffer_marker`, where the device has it and submission markers were not turned
    /// off.
    pub buffer_marker: Option<ash::amd::buffer_marker::Device>,
    /// `GANTRY_SUBMIT_MARKERS` turned the markers off.
    pub submit_markers_off: bool,
    /// Whether marks are also written between a submission's lists: unless
    /// `GANTRY_SUBMIT_MARKERS` is `submits`.
    pub submit_markers_per_list: bool,
    /// Whether marks are also written around each shader-running call inside a
    /// command list: only when `GANTRY_SUBMIT_MARKERS` is `calls`.
    pub submit_markers_calls: bool,
    debug: Option<DebugUtils>,
    /// Whether `GANTRY_ADDRESS_REPORT` did not opt out of address binding
    /// diagnostics.
    pub(crate) address_report_wanted: bool,
    /// The driver's reports of bound device address ranges, where it gives them.
    pub(crate) address_report: Option<address_report::AddressReport>,
}
