//! V5 (#165): the bookkeeping and the neutral rules behind `VkHost`'s
//! single-plane swapchain. Nothing here calls Vulkan, so every rule is
//! unit-tested without a device.
//!
//! - [`check_swapchain_desc`] runs `MockHost`'s rows in its order and words
//!   (zero extent, fewer than two images, a format that is not colour), then
//!   refuses a colour format with no Vulkan mapping.
//! - [`plan`] picks what `vkCreateSwapchainKHR` gets from the surface's
//!   capabilities, formats and present modes. The format is the requested one
//!   or the closest of its 8-bit four-channel family (same transfer function
//!   first, then the same channel order) in the sRGB colour space. The extent
//!   is the requested one clamped to the surface's range, which on Win32 is
//!   the window's client area. The image count is at least the surface's
//!   minimum. The present mode is the requested one, and composite alpha is
//!   opaque when the surface offers it. Usage is the colour attachment plus
//!   whichever copy usages the surface and format allow. A count above the
//!   surface's maximum, an unavailable format or present mode are refused by
//!   name. A surface with no area (a minimised window) is
//!   [`GpuError::OutOfDate`].
//! - [`Swapchain`] keeps one swapchain's info, its image ids, the one
//!   acquired image and whether each image has left `UNDEFINED` yet. Acquire
//!   and present are answered in `MockHost`'s order and words. Sometimes
//!   Vulkan hands out an image but the host submission that waits on its
//!   semaphore fails. That image is kept [`Pending`], and the next acquire
//!   finishes it rather than taking another ([`Next`]). So Vulkan never holds
//!   an image the caller has no id for when it asks for more.
//! - [`Pool`] recycles the binary semaphores `vkAcquireNextImageKHR`
//!   signals. One can be reused once the host submission that waited on it
//!   has completed.
//! - [`Rendered`] holds each image's present semaphore. One whose present
//!   never enqueued is spent, signalled with no wait to come. Its slot stays
//!   empty until a replacement exists, so no retry signals it twice.
//!
//! A swapchain image is a texture whose image the swapchain owns. Its
//! description starts in `Present`. A barrier on it names
//! `PRESENT_SRC_KHR` for both `Present` and `Common`, which are one state in
//! D3D12 ([`presentable`]). Its views must use its exact format, because the
//! swapchain is not created mutable.

use ash::vk;
use gantry_host_api::handle::SwapchainTag;
use gantry_host_api::resource::{Format, ResourceState, TextureDesc, TextureUsage};
use gantry_host_api::swapchain::{
    AcquiredImage, PresentMode, PresentResult, SwapchainDesc, SwapchainInfo,
};
use gantry_host_api::{GpuError, GpuResult, TextureId};

use super::commands::Registry;
use super::textures::{srgb_partner, vk_format, TextureBarrier};
use crate::barriers::ResourceState as VkState;

/// What every swapchain method answers on a host whose context was opened
/// without a window. Such a context has no surface extensions and no
/// `VK_KHR_swapchain`.
pub(crate) const SWAPCHAIN: GpuError = GpuError::Unsupported("swapchain");

/// `MockHost`'s rows, in its order and words, then a colour format this host
/// has no Vulkan format for.
pub(crate) fn check_swapchain_desc(desc: &SwapchainDesc) -> GpuResult<()> {
    if desc.width == 0 || desc.height == 0 {
        return Err(GpuError::InvalidArgument("zero swapchain extent"));
    }
    if desc.image_count < 2 {
        return Err(GpuError::InvalidArgument("swapchain needs two images"));
    }
    if desc.format.is_depth() || desc.format.bytes_per_pixel().is_none() {
        return Err(GpuError::InvalidArgument("swapchain format is not colour"));
    }
    if vk_format(desc.format).is_none() {
        return Err(GpuError::Unsupported("swapchain format"));
    }
    Ok(())
}

/// The other channel order of an 8-bit four-channel layout, with the same
/// transfer function.
fn swapped_order(format: Format) -> Option<Format> {
    match format {
        Format::R8G8B8A8Unorm => Some(Format::B8G8R8A8Unorm),
        Format::B8G8R8A8Unorm => Some(Format::R8G8B8A8Unorm),
        Format::R8G8B8A8UnormSrgb => Some(Format::B8G8R8A8UnormSrgb),
        Format::B8G8R8A8UnormSrgb => Some(Format::R8G8B8A8UnormSrgb),
        _ => None,
    }
}

/// The formats a request accepts, best first: itself, the other channel
/// order with the same transfer function, its own order with the other
/// transfer function, and the remaining member of the family. A format
/// outside the 8-bit four-channel family accepts only itself.
fn format_candidates(format: Format) -> Vec<Format> {
    let swapped = swapped_order(format);
    [
        Some(format),
        swapped,
        srgb_partner(format),
        swapped.and_then(srgb_partner),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The first candidate the surface offers in the sRGB colour space, with the
/// surface format to create it with.
pub(crate) fn choose_format(
    requested: Format,
    offered: &[vk::SurfaceFormatKHR],
) -> GpuResult<(Format, vk::SurfaceFormatKHR)> {
    for candidate in format_candidates(requested) {
        let Some(format) = vk_format(candidate) else {
            continue;
        };
        let found = offered.iter().find(|surface| {
            surface.format == format && surface.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        });
        if let Some(&surface) = found {
            return Ok((candidate, surface));
        }
    }
    Err(GpuError::Unsupported("swapchain format"))
}

pub(crate) fn vk_present_mode(mode: PresentMode) -> vk::PresentModeKHR {
    match mode {
        PresentMode::Fifo => vk::PresentModeKHR::FIFO,
        PresentMode::Immediate => vk::PresentModeKHR::IMMEDIATE,
        PresentMode::Mailbox => vk::PresentModeKHR::MAILBOX,
    }
}

/// The requested mode when the surface offers it. Fifo is always available,
/// because Vulkan requires every surface to support it.
pub(crate) fn choose_present_mode(
    mode: PresentMode,
    offered: &[vk::PresentModeKHR],
) -> GpuResult<vk::PresentModeKHR> {
    let wanted = vk_present_mode(mode);
    if wanted == vk::PresentModeKHR::FIFO || offered.contains(&wanted) {
        Ok(wanted)
    } else {
        Err(GpuError::Unsupported("present mode"))
    }
}

/// At least the surface's minimum, and never above its maximum (0 means no
/// maximum).
pub(crate) fn choose_image_count(
    requested: u32,
    caps: &vk::SurfaceCapabilitiesKHR,
) -> GpuResult<u32> {
    if caps.max_image_count != 0 && requested > caps.max_image_count {
        return Err(GpuError::Unsupported("swapchain image count"));
    }
    Ok(requested.max(caps.min_image_count))
}

/// The requested extent clamped to the surface's range. A surface with no
/// area, such as a minimised window, cannot have a swapchain yet.
pub(crate) fn choose_extent(
    width: u32,
    height: u32,
    caps: &vk::SurfaceCapabilitiesKHR,
) -> GpuResult<vk::Extent2D> {
    let (min, max) = (caps.min_image_extent, caps.max_image_extent);
    if max.width == 0 || max.height == 0 {
        return Err(GpuError::OutOfDate);
    }
    // Not `clamp`: a surface that reports min above max must not panic.
    let fit = |value: u32, low: u32, high: u32| value.max(low).min(high);
    let extent = vk::Extent2D {
        width: fit(width, min.width, max.width),
        height: fit(height, min.height, max.height),
    };
    if extent.width == 0 || extent.height == 0 {
        return Err(GpuError::OutOfDate);
    }
    Ok(extent)
}

/// Opaque when the surface has it, else the first mode it does have. A
/// single-plane window never asks for blending with what is behind it.
pub(crate) fn choose_alpha(
    supported: vk::CompositeAlphaFlagsKHR,
) -> GpuResult<vk::CompositeAlphaFlagsKHR> {
    use vk::CompositeAlphaFlagsKHR as A;
    [A::OPAQUE, A::INHERIT, A::PRE_MULTIPLIED, A::POST_MULTIPLIED]
        .into_iter()
        .find(|&alpha| supported.contains(alpha))
        .ok_or(GpuError::Unsupported("composite alpha"))
}

/// The colour-attachment usage every frame renders through, plus each copy
/// usage that both the surface and the format allow. A copy source lets a
/// caller read a frame back.
pub(crate) fn choose_usage(
    supported: vk::ImageUsageFlags,
    features: vk::FormatFeatureFlags,
) -> GpuResult<(vk::ImageUsageFlags, TextureUsage)> {
    use vk::FormatFeatureFlags as F;
    use vk::ImageUsageFlags as U;
    if !supported.contains(U::COLOR_ATTACHMENT) || !features.contains(F::COLOR_ATTACHMENT) {
        return Err(GpuError::Unsupported("swapchain usage"));
    }
    let copy_source = supported.contains(U::TRANSFER_SRC) && features.contains(F::TRANSFER_SRC);
    let copy_dest = supported.contains(U::TRANSFER_DST) && features.contains(F::TRANSFER_DST);
    let mut usage = U::COLOR_ATTACHMENT;
    if copy_source {
        usage |= U::TRANSFER_SRC;
    }
    if copy_dest {
        usage |= U::TRANSFER_DST;
    }
    let texture = TextureUsage {
        render_target: true,
        copy_source,
        copy_dest,
        ..TextureUsage::NONE
    };
    Ok((usage, texture))
}

/// What a surface reports about itself.
pub(crate) struct Surface<'a> {
    pub(crate) caps: vk::SurfaceCapabilitiesKHR,
    pub(crate) formats: &'a [vk::SurfaceFormatKHR],
    pub(crate) modes: &'a [vk::PresentModeKHR],
}

/// Everything `vkCreateSwapchainKHR` needs, chosen from a description and a
/// surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The neutral format the images report.
    pub(crate) format: Format,
    pub(crate) surface_format: vk::SurfaceFormatKHR,
    pub(crate) extent: vk::Extent2D,
    pub(crate) min_images: u32,
    pub(crate) present_mode: vk::PresentModeKHR,
    pub(crate) alpha: vk::CompositeAlphaFlagsKHR,
    pub(crate) transform: vk::SurfaceTransformFlagsKHR,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) texture_usage: TextureUsage,
}

/// Plan a swapchain of `width` x `height` for `desc` on `surface`, in this
/// order: format, present mode, image count, extent, composite alpha and
/// usage. `features` reads a format's optimal-tiling features.
pub(crate) fn plan(
    desc: &SwapchainDesc,
    width: u32,
    height: u32,
    surface: &Surface<'_>,
    features: impl Fn(vk::Format) -> vk::FormatFeatureFlags,
) -> GpuResult<Plan> {
    let (format, surface_format) = choose_format(desc.format, surface.formats)?;
    let present_mode = choose_present_mode(desc.present_mode, surface.modes)?;
    let caps = &surface.caps;
    let min_images = choose_image_count(desc.image_count, caps)?;
    let extent = choose_extent(width, height, caps)?;
    let alpha = choose_alpha(caps.supported_composite_alpha)?;
    let (usage, texture_usage) =
        choose_usage(caps.supported_usage_flags, features(surface_format.format))?;
    Ok(Plan {
        format,
        surface_format,
        extent,
        min_images,
        present_mode,
        alpha,
        transform: caps.current_transform,
        usage,
        texture_usage,
    })
}

/// The description every image of a swapchain answers with: one 2D mip and
/// layer of the swapchain's extent and format, starting in `Present`, as
/// D3D12's back buffers do.
pub(crate) fn image_desc(info: &SwapchainInfo, usage: TextureUsage) -> TextureDesc {
    TextureDesc {
        initial_state: ResourceState::Present,
        ..TextureDesc::texture_2d(info.width, info.height, info.format, usage)
    }
}

/// A checked barrier on a swapchain image. D3D12's `PRESENT` is `COMMON`, so
/// both mean the presentable layout here; every other state keeps its own.
pub(crate) fn presentable(barrier: TextureBarrier) -> TextureBarrier {
    let present = |state| match state {
        VkState::Common => VkState::Present,
        other => other,
    };
    TextureBarrier {
        before: barrier.before.map(present),
        after: present(barrier.after),
        ..barrier
    }
}

/// A swapchain image is not created mutable (`VK_KHR_swapchain_mutable_format`
/// is not enabled), so a view must use the image's own format.
pub(crate) fn check_swapchain_view(image: Format, view: Format) -> GpuResult<()> {
    if image == view {
        Ok(())
    } else {
        Err(GpuError::Unsupported("swapchain view format"))
    }
}

/// What a `vkAcquireNextImageKHR` result means: the index and whether the
/// swapchain is suboptimal, or the neutral error.
pub(crate) fn acquire_outcome(result: Result<(u32, bool), vk::Result>) -> GpuResult<(u32, bool)> {
    match result {
        Ok(acquired) => Ok(acquired),
        Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Err(GpuError::OutOfDate),
        Err(vk::Result::ERROR_SURFACE_LOST_KHR) => Err(GpuError::SurfaceLost),
        // No image was ready within the caller's timeout.
        Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => Err(GpuError::Timeout),
        Err(vk::Result::ERROR_DEVICE_LOST) => Err(GpuError::DeviceLost),
        Err(_) => Err(GpuError::OutOfMemory),
    }
}

/// What a `vkQueuePresentKHR` result means, and whether the image went back
/// to the presentation engine. An out-of-date or lost surface still consumes
/// the present and its semaphore wait. Only a failure to enqueue, an
/// allocation the driver could not make, leaves the image acquired.
pub(crate) fn present_outcome(
    result: Result<bool, vk::Result>,
) -> (GpuResult<PresentResult>, bool) {
    match result {
        Ok(suboptimal) => (
            Ok(PresentResult {
                out_of_date: false,
                suboptimal,
            }),
            true,
        ),
        Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => (
            Ok(PresentResult {
                out_of_date: true,
                suboptimal: false,
            }),
            true,
        ),
        Err(vk::Result::ERROR_SURFACE_LOST_KHR) => (Err(GpuError::SurfaceLost), true),
        Err(vk::Result::ERROR_DEVICE_LOST) => (Err(GpuError::DeviceLost), true),
        Err(_) => (Err(GpuError::OutOfMemory), false),
    }
}

/// Decision after waiting for the device to go idle during `destroy_swapchain`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SwapchainIdleOutcome {
    /// Wait succeeded: every submission up to `last` and every present has
    /// completed, so views/slots and the swapchain itself can be destroyed now.
    Idle { completed: u64 },
    /// Wait failed: do not advance `completed` to `last`, release only what
    /// the timeline already completed, and defer swapchain destruction until
    /// host teardown.
    Failed { completed: u64 },
}

/// Decide how `destroy_swapchain` proceeds after `vkDeviceWaitIdle` returns.
///
/// On failure, `on_error` runs before `poll_completed` so device-loss fault
/// reporting queries the driver before any timeline counter query runs.
pub(crate) fn swapchain_destroy_plan(
    last: u64,
    waited: Result<(), vk::Result>,
    on_error: impl FnOnce(vk::Result),
    poll_completed: impl FnOnce() -> u64,
) -> SwapchainIdleOutcome {
    match waited {
        Ok(()) => SwapchainIdleOutcome::Idle { completed: last },
        Err(error) => {
            on_error(error);
            SwapchainIdleOutcome::Failed {
                completed: poll_completed(),
            }
        }
    }
}

/// An image Vulkan handed out whose host submission then failed. Vulkan
/// counts it as acquired, but the caller never got its id. The next acquire
/// finishes this one instead of taking another image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pending<S> {
    pub(crate) index: u32,
    /// Signalled by the acquire and not yet waited on.
    pub(crate) semaphore: S,
    pub(crate) suboptimal: bool,
}

/// What the next acquire does once `MockHost`'s rows pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Next<S> {
    /// Ask Vulkan for an image.
    Acquire,
    /// Finish the image Vulkan already handed out.
    Finish(Pending<S>),
}

/// One swapchain: the Vulkan payload and the neutral state around it. `S` is
/// the binary semaphore's type.
pub(crate) struct Swapchain<P, S> {
    pub(crate) payload: P,
    /// The description it was created with. A resize keeps its format, image
    /// count and present mode.
    pub(crate) desc: SwapchainDesc,
    pub(crate) info: SwapchainInfo,
    /// The image ids, by index.
    pub(crate) images: Vec<TextureId>,
    /// Whether each image has been moved out of `UNDEFINED`, which happens
    /// at its first acquire: an image cannot be used before it is acquired.
    pub(crate) ready: Vec<bool>,
    /// The one image the caller holds (v0 acquires one at a time).
    pub(crate) acquired: Option<u32>,
    /// An image Vulkan handed out that the caller does not hold yet.
    pub(crate) pending: Option<Pending<S>>,
    /// Each image's present semaphore.
    pub(crate) rendered: Rendered<S>,
    /// Semaphores signalled with nothing left to wait on them: a present that
    /// never enqueued, or a pending acquire's when a resize drops it. They are
    /// released with the swapchain, once the device is idle.
    pub(crate) orphans: Vec<S>,
}

impl<P, S: Copy> Swapchain<P, S> {
    /// A new swapchain at generation 0 with nothing acquired; `rendered` has
    /// one present semaphore per image.
    pub(crate) fn new(
        payload: P,
        desc: SwapchainDesc,
        info: SwapchainInfo,
        images: Vec<TextureId>,
        rendered: Vec<S>,
    ) -> Self {
        let ready = vec![false; images.len()];
        Self {
            payload,
            desc,
            info,
            images,
            ready,
            acquired: None,
            pending: None,
            rendered: Rendered::new(rendered),
            orphans: Vec::new(),
        }
    }

    /// Every semaphore the swapchain still holds (present semaphores in
    /// service, orphans and a pending acquire's), for its teardown once the
    /// device is idle.
    pub(crate) fn take_semaphores(&mut self) -> Vec<S> {
        let mut all = self.rendered.drain();
        all.append(&mut self.orphans);
        all.extend(self.pending.take().map(|pending| pending.semaphore));
        all
    }

    /// `MockHost`'s acquire rows: a minimised swapchain, then an image still
    /// held. Then what to do: finish a pending image, so Vulkan's count of
    /// acquired images never runs ahead of the ids handed out, or acquire.
    pub(crate) fn check_acquire(&self) -> GpuResult<Next<S>> {
        if self.info.is_empty() {
            return Err(GpuError::OutOfDate);
        }
        if self.acquired.is_some() {
            return Err(GpuError::InvalidArgument("an image is still acquired"));
        }
        Ok(match self.pending {
            Some(pending) => Next::Finish(pending),
            None => Next::Acquire,
        })
    }

    /// Vulkan handed out `pending`, but the host submission that waits on its
    /// semaphore failed. The next acquire finishes it.
    pub(crate) fn stranded(&mut self, pending: Pending<S>) {
        self.pending = Some(pending);
    }

    /// The image Vulkan handed out at `index`, and whether it still has to
    /// leave `UNDEFINED`. Nothing changes until [`Swapchain::acquired`].
    pub(crate) fn image(&self, index: u32) -> GpuResult<(TextureId, bool)> {
        let texture = *self
            .images
            .get(index as usize)
            .ok_or(GpuError::OutOfRange)?;
        Ok((texture, !self.ready[index as usize]))
    }

    /// The caller now holds image `index`, which has left `UNDEFINED`;
    /// nothing is pending any more.
    pub(crate) fn acquired(&mut self, index: u32, suboptimal: bool) -> GpuResult<AcquiredImage> {
        let (texture, _) = self.image(index)?;
        self.ready[index as usize] = true;
        self.acquired = Some(index);
        self.pending = None;
        Ok(AcquiredImage {
            index,
            texture,
            suboptimal,
        })
    }

    /// `MockHost`'s present rows: a minimised swapchain, an image this
    /// swapchain did not hand out, then one the caller does not hold.
    pub(crate) fn check_present(&self, image: AcquiredImage) -> GpuResult<()> {
        if self.info.is_empty() {
            return Err(GpuError::OutOfDate);
        }
        let ours = self.images.get(image.index as usize) == Some(&image.texture);
        if !self.info.contains(image.index) || !ours {
            return Err(GpuError::InvalidArgument("image was not acquired here"));
        }
        if self.acquired != Some(image.index) {
            return Err(GpuError::InvalidArgument("image is not currently acquired"));
        }
        Ok(())
    }

    /// The image went back to the presentation engine.
    pub(crate) fn presented(&mut self) {
        self.acquired = None;
    }

    /// Minimised: an empty extent with the generation and image ids kept, so
    /// acquire and present answer `OutOfDate` until a real size arrives.
    pub(crate) fn minimise(&mut self) -> SwapchainInfo {
        self.info.width = 0;
        self.info.height = 0;
        self.info
    }

    /// Recreated with `images` and their present semaphores `rendered` at
    /// `extent` in `format`: the generation moves on, nothing is acquired or
    /// pending and every image starts in `UNDEFINED`. A pending image's
    /// semaphore, which nothing will wait on now, joins the orphans. The
    /// caller swaps the payload's chain. Returns the old image ids, which name
    /// nothing once the caller releases them, and the old present semaphores
    /// still in service.
    pub(crate) fn replace(
        &mut self,
        extent: (u32, u32),
        format: Format,
        images: Vec<TextureId>,
        rendered: Vec<S>,
    ) -> (Vec<TextureId>, Vec<S>) {
        self.info = SwapchainInfo {
            width: extent.0,
            height: extent.1,
            format,
            image_count: images.len() as u32,
            generation: self.info.generation.wrapping_add(1),
        };
        self.ready = vec![false; images.len()];
        self.acquired = None;
        if let Some(pending) = self.pending.take() {
            self.orphans.push(pending.semaphore);
        }
        let old_rendered = self.rendered.replace(rendered);
        (std::mem::replace(&mut self.images, images), old_rendered)
    }
}

/// The acquire path with Vulkan behind two calls. `vk_acquire` asks the
/// driver for an image and the semaphore it will signal. `wait` makes the
/// host submission that waits on that semaphore; `fresh` says the
/// submission must also move the image out of `UNDEFINED`. Once the driver
/// has handed out an image, every failure keeps it [`Pending`]. The next call
/// then finishes that image without asking the driver again, so the driver
/// never holds more images than the caller has ids for.
pub(crate) fn acquire<P, S: Copy>(
    chain: &mut Swapchain<P, S>,
    vk_acquire: impl FnOnce(&mut P) -> GpuResult<Pending<S>>,
    wait: impl FnOnce(&mut P, &Pending<S>, bool) -> GpuResult<()>,
) -> GpuResult<AcquiredImage> {
    let pending = match chain.check_acquire()? {
        Next::Finish(pending) => pending,
        Next::Acquire => vk_acquire(&mut chain.payload)?,
    };
    let fresh = match chain.image(pending.index) {
        Ok((_, fresh)) => fresh,
        Err(error) => {
            chain.stranded(pending);
            return Err(error);
        }
    };
    match wait(&mut chain.payload, &pending, fresh) {
        Ok(()) => chain.acquired(pending.index, pending.suboptimal),
        Err(error) => {
            chain.stranded(pending);
            Err(error)
        }
    }
}

/// The present path with Vulkan behind two calls. `signal` submits the
/// signal of the image's present semaphore; nothing is signalled if it
/// fails. `present` presents with a wait on that semaphore. `create`
/// replaces a spent semaphore before anything is signalled, so a present
/// that never enqueued is never followed by a second signal of the same
/// semaphore.
pub(crate) fn present<P, S: Copy>(
    chain: &mut Swapchain<P, S>,
    image: AcquiredImage,
    create: impl FnOnce() -> GpuResult<S>,
    signal: impl FnOnce(&mut P, S) -> GpuResult<()>,
    present: impl FnOnce(&mut P, S) -> Result<bool, vk::Result>,
) -> GpuResult<PresentResult> {
    chain.check_present(image)?;
    let index = image.index as usize;
    let semaphore = chain.rendered.ready(index, create)?;
    signal(&mut chain.payload, semaphore)?;
    let (outcome, released) = present_outcome(present(&mut chain.payload, semaphore));
    if released {
        chain.presented();
    } else if let Some(spent) = chain.rendered.spent(index) {
        // Never enqueued, so nothing waits on the signal it got.
        chain.orphans.push(spent);
    }
    outcome
}

/// Generational swapchain ids.
pub(crate) type Swapchains<P, S> = Registry<SwapchainTag, Swapchain<P, S>>;

/// One binary semaphore per image, which the host submission at present
/// signals and the present waits on. A present that never enqueued leaves
/// its semaphore signalled with nothing to wait on it. That semaphore is
/// spent: its slot stays empty until a replacement exists, so no later
/// present signals it again.
pub(crate) struct Rendered<S> {
    slots: Vec<Option<S>>,
}

impl<S: Copy> Rendered<S> {
    pub(crate) fn new(semaphores: Vec<S>) -> Self {
        Self {
            slots: semaphores.into_iter().map(Some).collect(),
        }
    }

    /// The semaphore the next present of image `index` signals. If the last
    /// one was spent, this is a new one from `create`; if that fails, the
    /// slot stays empty and nothing is signalled.
    pub(crate) fn ready(
        &mut self,
        index: usize,
        create: impl FnOnce() -> GpuResult<S>,
    ) -> GpuResult<S> {
        let slot = self.slots.get_mut(index).ok_or(GpuError::OutOfRange)?;
        if let Some(semaphore) = *slot {
            return Ok(semaphore);
        }
        let semaphore = create()?;
        *slot = Some(semaphore);
        Ok(semaphore)
    }

    /// The present of image `index` never enqueued: take its signalled
    /// semaphore out of service and hand it back for release with the
    /// swapchain.
    pub(crate) fn spent(&mut self, index: usize) -> Option<S> {
        self.slots.get_mut(index)?.take()
    }

    /// The semaphores of a recreated chain; returns the old ones still in
    /// service.
    pub(crate) fn replace(&mut self, semaphores: Vec<S>) -> Vec<S> {
        let old = std::mem::replace(self, Self::new(semaphores));
        old.slots.into_iter().flatten().collect()
    }

    /// Every semaphore still in service, for the swapchain's teardown.
    pub(crate) fn drain(&mut self) -> Vec<S> {
        self.slots.drain(..).flatten().collect()
    }
}

/// The swapchain's info as created: the plan's extent and format, the number
/// of images Vulkan made, generation 0.
pub(crate) fn created_info(plan: &Plan, image_count: u32) -> SwapchainInfo {
    SwapchainInfo {
        width: plan.extent.width,
        height: plan.extent.height,
        format: plan.format,
        image_count,
        generation: 0,
    }
}

/// Binary semaphores for `vkAcquireNextImageKHR`. Each is tagged with the
/// host-timeline value of the submission that waited on it. It is free again
/// once that value completes, because only then is its wait done.
pub(crate) struct Pool<S> {
    semaphores: Vec<(S, u64)>,
}

impl<S: Copy> Pool<S> {
    pub(crate) fn new() -> Self {
        Self {
            semaphores: Vec::new(),
        }
    }

    /// A semaphore whose wait has completed by `completed`, taken out of the
    /// pool; `None` when the caller must create one.
    pub(crate) fn take(&mut self, completed: u64) -> Option<S> {
        let index = self
            .semaphores
            .iter()
            .position(|&(_, waited)| waited <= completed)?;
        Some(self.semaphores.swap_remove(index).0)
    }

    /// `semaphore` is waited on by host-timeline submission `value`, or by
    /// nothing when `value` is 0 (an acquire that failed never signalled it).
    pub(crate) fn give(&mut self, semaphore: S, value: u64) {
        self.semaphores.push((semaphore, value));
    }

    /// Every semaphore, for the swapchain's teardown once the queue is idle.
    pub(crate) fn drain(&mut self) -> Vec<S> {
        self.semaphores
            .drain(..)
            .map(|(semaphore, _)| semaphore)
            .collect()
    }
}
