//! V4: the single-plane presentation swapchain.
//!
//! v0 is deliberately one plane, one window surface, one acquired image at a
//! time. That is the whole of the boot/menu path: acquire an image, render to a
//! view of it, present it, resize on the next window size.
//!
//! [`SurfaceTarget::Win32`] and [`SurfaceTarget::MetalLayer`] carry `usize`
//! fields rather than platform handle types, so this crate never names a
//! window system. A host converts them to its own handles; a host on another
//! platform answers [`GpuError::Unsupported`](crate::GpuError::Unsupported)
//! for a target it cannot present to, or reports a dead target
//! ([`GpuError::SurfaceLost`](crate::GpuError::SurfaceLost)).

use crate::handle::TextureId;
use crate::resource::Format;

/// Where a swapchain presents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SurfaceTarget {
    /// A Win32 window: the window handle and the instance handle, both as
    /// integers so the crate has no platform dependency.
    Win32 {
        /// The platform's window handle.
        hwnd: usize,
        /// The platform's module instance handle.
        hinstance: usize,
    },
    /// A Metal layer (`CAMetalLayer`): the layer pointer as an integer so the
    /// crate has no platform dependency.
    MetalLayer {
        /// The platform's `CAMetalLayer` pointer.
        layer: usize,
    },
}

impl SurfaceTarget {
    /// A Win32 target from the two raw handles.
    pub const fn win32(hwnd: usize, hinstance: usize) -> Self {
        SurfaceTarget::Win32 { hwnd, hinstance }
    }

    /// A Metal-layer target from the raw `CAMetalLayer` pointer.
    pub const fn metal_layer(layer: usize) -> Self {
        SurfaceTarget::MetalLayer { layer }
    }
}

/// How a presented image reaches the screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PresentMode {
    /// Fifo: one queued image, vsync-limited. Always supported.
    #[default]
    Fifo,
    /// Immediate: no queuing, tearing allowed.
    Immediate,
    /// Mailbox: replace the queued image; no tearing, no long queue.
    Mailbox,
}

/// A swapchain to create.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SwapchainDesc {
    /// The surface to present to.
    pub target: SurfaceTarget,
    /// Back-buffer width in pixels; must be non-zero.
    pub width: u32,
    /// Back-buffer height in pixels; must be non-zero.
    pub height: u32,
    /// Back-buffer format; a colour format with a known texel size.
    pub format: Format,
    /// Number of back buffers, including the one being presented; at least 2.
    pub image_count: u32,
    /// How presentation is paced.
    pub present_mode: PresentMode,
}

impl SwapchainDesc {
    /// A fifo, two-image swapchain of `format` over `target`.
    pub const fn new(target: SurfaceTarget, width: u32, height: u32, format: Format) -> Self {
        Self {
            target,
            width,
            height,
            format,
            image_count: 2,
            present_mode: PresentMode::Fifo,
        }
    }

    /// The same description with another image count.
    pub const fn with_images(mut self, image_count: u32) -> Self {
        self.image_count = image_count;
        self
    }

    /// The same description with another present mode.
    pub const fn with_present_mode(mut self, present_mode: PresentMode) -> Self {
        self.present_mode = present_mode;
        self
    }
}

/// One acquired back buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AcquiredImage {
    /// The back-buffer index, in `0..image_count`.
    pub index: u32,
    /// The image as a texture; create a view over it to render.
    pub texture: TextureId,
    /// Whether the swapchain no longer matches its surface and must be
    /// resized before the image can be trusted.
    pub suboptimal: bool,
}

/// The result of presenting an image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PresentResult {
    /// The surface changed size or format; resize before the next acquire.
    pub out_of_date: bool,
    /// The image was presented but no longer matches its surface; recreate at
    /// the next convenient point.
    pub suboptimal: bool,
}

/// What a swapchain currently is.
///
/// `generation` starts at 0 and increments on every successful
/// [`HostGpu::resize_swapchain`](crate::HostGpu::resize_swapchain), so a caller
/// that cached an image's texture id can tell a resize from a re-present.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SwapchainInfo {
    /// Back-buffer width in pixels.
    pub width: u32,
    /// Back-buffer height in pixels.
    pub height: u32,
    /// The actual back-buffer format, which may differ from the requested one.
    pub format: Format,
    /// Number of back buffers.
    pub image_count: u32,
    /// The resize generation.
    pub generation: u32,
}

impl SwapchainInfo {
    /// Whether the swapchain is a usable size at all.
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0 || self.image_count == 0
    }

    /// Whether an image index is inside the swapchain.
    pub const fn contains(&self, index: u32) -> bool {
        index < self.image_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_win32_target_is_two_integers_and_no_platform_type() {
        let target = SurfaceTarget::win32(0x1234, 0x5678);
        assert_eq!(
            target,
            SurfaceTarget::Win32 {
                hwnd: 0x1234,
                hinstance: 0x5678
            }
        );
        // Two `usize` payload fields plus the shared enum discriminant/tag
        // (24 bytes on a 64-bit target, 12 on a 32-bit target).
        assert_eq!(
            core::mem::size_of::<SurfaceTarget>(),
            3 * core::mem::size_of::<usize>()
        );
    }

    #[test]
    fn the_metal_layer_target_is_one_integer_and_no_platform_type() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let target = SurfaceTarget::metal_layer(0xABCD);
        assert_eq!(target, SurfaceTarget::MetalLayer { layer: 0xABCD });
        assert_ne!(target, SurfaceTarget::metal_layer(0xABCE));
        assert_eq!(
            core::mem::size_of::<SurfaceTarget>(),
            3 * core::mem::size_of::<usize>()
        );
        match target {
            SurfaceTarget::MetalLayer { layer } => assert_eq!(layer, 0xABCD),
            other => panic!("unexpected target {other:?}"),
        }

        let hash = |value: SurfaceTarget| {
            let mut hasher = DefaultHasher::new();
            value.hash(&mut hasher);
            hasher.finish()
        };
        assert_eq!(
            hash(target),
            hash(SurfaceTarget::MetalLayer { layer: 0xABCD })
        );
    }

    #[test]
    fn a_swapchain_description_defaults_to_fifo_two_images() {
        let target = SurfaceTarget::win32(1, 2);
        let desc = SwapchainDesc::new(target, 1280, 720, Format::B8G8R8A8UnormSrgb);
        assert_eq!(desc.image_count, 2);
        assert_eq!(desc.present_mode, PresentMode::Fifo);
        assert_eq!(desc.width, 1280);

        let mailbox = desc.with_images(3).with_present_mode(PresentMode::Mailbox);
        assert_eq!(mailbox.image_count, 3);
        assert_eq!(mailbox.present_mode, PresentMode::Mailbox);
        assert_eq!(mailbox.target, target);
    }

    #[test]
    fn swapchain_info_reports_emptiness_and_containment() {
        let info = SwapchainInfo {
            width: 640,
            height: 480,
            format: Format::B8G8R8A8Unorm,
            image_count: 3,
            generation: 2,
        };
        assert!(!info.is_empty());
        assert!(info.contains(0));
        assert!(info.contains(2));
        assert!(!info.contains(3));

        let zero = SwapchainInfo { width: 0, ..info };
        assert!(zero.is_empty());
        assert_eq!(info.generation, 2);
    }

    #[test]
    fn present_results_are_plain_flags() {
        let clean = PresentResult::default();
        assert!(!clean.out_of_date);
        assert!(!clean.suboptimal);
        let stale = PresentResult {
            out_of_date: true,
            ..PresentResult::default()
        };
        assert!(stale.out_of_date);
        assert_ne!(clean, stale);

        let image = AcquiredImage {
            index: 1,
            texture: TextureId::new(4, 0),
            suboptimal: false,
        };
        assert_eq!(image.index, 1);
    }
}
