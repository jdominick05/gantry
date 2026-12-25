//! Shared Vulkan context (V2a): instance, validation, device selection,
//! device, queue and surface. One setup for every host tool (M4/M6).

mod device;
mod features;
mod limits;
mod subgroup;
#[cfg(test)]
mod tests;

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
