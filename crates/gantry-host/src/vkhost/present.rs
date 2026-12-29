//! V5 (#165): the Vulkan half of `VkHost`'s swapchain: Win32 and MetalLayer
//! surfaces, swapchains, acquire, present, resize and destroy.
//! [`super::swapchain`] holds the rules.
//!
//! - A swapchain is a `VkSurfaceKHR` made from the caller's
//!   `SurfaceTarget::Win32` (via `VK_KHR_win32_surface`) or
//!   `SurfaceTarget::MetalLayer` (via `VK_EXT_metal_surface` on macOS), plus
//!   the chain. The context's queue must accept presents to that surface. Its
//!   images become texture ids that the swapchain owns.
//! - A target of another platform is refused with
//!   [`GpuError::Unsupported`]`("surface target")`; a dead target (a destroyed
//!   Win32 window or a null Metal layer) is [`GpuError::SurfaceLost`]. One
//!   live swapchain per window/layer is the contract: MoltenVK tracks one
//!   active swapchain per surface and the caller drops the host/context before
//!   the `CAMetalLayer` owner.
//! - `acquire` calls `vkAcquireNextImageKHR` with a pooled binary semaphore,
//!   then makes one host submission that waits on it. A `vkQueueSubmit2` wait
//!   covers every later command in submission order, so the caller's next
//!   submission follows the acquire without naming it. An image's first
//!   acquire also moves it out of `UNDEFINED` into `PRESENT_SRC_KHR`, the
//!   layout its `Present` state names. If that submission fails, the image
//!   stays pending, and the next acquire retries the submission for the same
//!   image instead of acquiring another.
//! - `present` makes one host submission that signals the image's semaphore.
//!   A signal covers every earlier command, so the present waits for the
//!   frame's render submission. Then it presents. Each image has its own
//!   semaphore, and the next signal only comes after that image is acquired
//!   again, when its last present wait is done. A present that never
//!   enqueued spends its semaphore, which is replaced before the next signal.
//!   The move to `PRESENT_SRC_KHR` is the caller's `RenderTarget -> Present`
//!   barrier, as on D3D12.
//! - Presentation has no fence, so `resize` and `destroy` wait for the device
//!   to go idle before they release images, semaphores or the chain. A resize
//!   passes the old chain to the new one and then destroys it.
//!
//! (#62) Each call holds the swapchain registry's write lock, which gives
//! its swapchain the external synchronisation acquire and present need. The
//! submission lock is taken only for timeline and retire bookkeeping around
//! a submit, never across `vkAcquireNextImageKHR`, `vkQueuePresentKHR` or
//! `vkDeviceWaitIdle`; the last two take the queue lock instead, which
//! `vkQueueSubmit2` takes too. An acquire with no timeout can wait in the
//! driver under the registry lock. It returns once the presentation engine
//! releases an image, and that does not depend on this host. Neither
//! `fence_value`, `wait_fence` nor `submit` waits on it.

use ash::vk;
use gantry_host_api::swapchain::{
    AcquiredImage, PresentResult, SurfaceTarget, SwapchainDesc, SwapchainInfo,
};
use gantry_host_api::{GpuError, GpuResult, SwapchainId, TextureId};

use super::pool_cache::{PoolKey, CMD_BARRIER_BYTES};
use super::swapchain::{
    acquire, acquire_outcome, check_swapchain_desc, created_info, image_desc, plan, present,
    Pending, Plan, Pool, Surface, Swapchain, SWAPCHAIN,
};
use super::{begin_recording, vk_error, VkHost, VkList, VkTexture};
use crate::barriers::{Barriers, ImageWindow, ResourceState as VkState};
use crate::context::Context;

/// The presentation entry points. They are loaded only when the context was
/// opened with a window, because `Context` enables `VK_KHR_surface`,
/// `VK_KHR_win32_surface` (Windows) or `VK_EXT_metal_surface` (macOS), and
/// `VK_KHR_swapchain` exactly then.
pub(super) struct Presenter {
    surface: ash::khr::surface::Instance,
    #[cfg(windows)]
    win32: ash::khr::win32_surface::Instance,
    #[cfg(target_os = "macos")]
    metal: ash::ext::metal_surface::Instance,
    swapchain: ash::khr::swapchain::Device,
}

impl Presenter {
    pub(super) fn new(context: &Context) -> Option<Self> {
        context.surface?;
        Some(Self {
            surface: ash::khr::surface::Instance::new(&context.entry, &context.instance),
            #[cfg(windows)]
            win32: ash::khr::win32_surface::Instance::new(&context.entry, &context.instance),
            #[cfg(target_os = "macos")]
            metal: ash::ext::metal_surface::Instance::new(&context.entry, &context.instance),
            swapchain: ash::khr::swapchain::Device::new(&context.instance, &context.device),
        })
    }
}

/// One swapchain's Vulkan objects.
pub(super) struct VkSwapchain {
    surface: vk::SurfaceKHR,
    chain: vk::SwapchainKHR,
    /// The chain's images, by index.
    images: Vec<vk::Image>,
    /// The acquire semaphores. The present semaphores and the orphans are the
    /// neutral [`Swapchain`]'s.
    acquire: Pool<vk::Semaphore>,
    /// A failed recreate retired the chain: it can no longer acquire or be
    /// handed to the next one.
    retired: bool,
}

/// What `vkCreateSwapchainKHR` made.
struct Built {
    chain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    rendered: Vec<vk::Semaphore>,
    plan: Plan,
}

/// Whether `hwnd` names a window that still exists.
#[cfg(windows)]
fn window_alive(hwnd: usize) -> bool {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::IsWindow;
    // SAFETY: `IsWindow` takes any value and only answers whether it names
    // a window.
    unsafe { IsWindow(hwnd as HWND) != 0 }
}

/// Whether `target` still names a live surface target on this platform.
///
/// On Windows a Win32 window is alive while `IsWindow` says so. On macOS a
/// Metal layer is alive while its pointer bits are non-zero: a null layer is
/// the only safely detectable dead target, because a freed `CAMetalLayer`
/// pointer cannot be dereferenced (RFC 0022 section 7.3). A target of another
/// platform is not alive here.
fn target_alive(target: SurfaceTarget) -> bool {
    match target {
        #[cfg(windows)]
        SurfaceTarget::Win32 { hwnd, .. } => window_alive(hwnd),
        #[cfg(target_os = "macos")]
        SurfaceTarget::MetalLayer { layer } => layer != 0,
        _ => false,
    }
}

/// The category of a surface or swapchain call's failure.
fn surface_error(result: vk::Result) -> GpuError {
    match result {
        vk::Result::ERROR_SURFACE_LOST_KHR => GpuError::SurfaceLost,
        vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR => {
            GpuError::InvalidArgument("window already has a swapchain")
        }
        other => vk_error(other),
    }
}

impl VkHost {
    fn presenter(&self) -> GpuResult<&Presenter> {
        self.presenter.as_ref().ok_or(SWAPCHAIN)
    }

    fn binary_semaphore(&self) -> GpuResult<vk::Semaphore> {
        let info = vk::SemaphoreCreateInfo::default();
        unsafe { self.context.device.create_semaphore(&info, None) }.map_err(vk_error)
    }

    /// A surface for a live window that the context's queue can present to.
    fn create_surface(
        &self,
        presenter: &Presenter,
        target: SurfaceTarget,
    ) -> GpuResult<vk::SurfaceKHR> {
        let surface = match target {
            #[cfg(windows)]
            SurfaceTarget::Win32 { hwnd, hinstance } => {
                if !window_alive(hwnd) {
                    return Err(GpuError::SurfaceLost);
                }
                if hinstance == 0 {
                    return Err(GpuError::InvalidArgument(
                        "surface target has no instance handle",
                    ));
                }
                let info = vk::Win32SurfaceCreateInfoKHR::default()
                    .hwnd(hwnd as vk::HWND)
                    .hinstance(hinstance as vk::HINSTANCE);
                unsafe { presenter.win32.create_win32_surface(&info, None) }
                    .map_err(surface_error)?
            }
            #[cfg(target_os = "macos")]
            SurfaceTarget::MetalLayer { layer } => {
                if !target_alive(target) {
                    return Err(GpuError::SurfaceLost);
                }
                let info = vk::MetalSurfaceCreateInfoEXT::default()
                    .layer(layer as *const vk::CAMetalLayer);
                unsafe { presenter.metal.create_metal_surface(&info, None) }
                    .map_err(surface_error)?
            }
            _ => return Err(GpuError::Unsupported("surface target")),
        };
        // The queue was chosen for the context's own window.
        let (pd, family) = (self.context.pd, self.context.family);
        let supported = unsafe {
            presenter
                .surface
                .get_physical_device_surface_support(pd, family, surface)
        };
        if supported != Ok(true) {
            unsafe { presenter.surface.destroy_surface(surface, None) };
            return Err(match supported {
                Err(result) => surface_error(result),
                Ok(_) => GpuError::Unsupported("presentation from this queue"),
            });
        }
        Ok(surface)
    }

    /// Query `surface` and plan `desc` at `width` x `height` on it.
    fn plan_on(
        &self,
        presenter: &Presenter,
        surface: vk::SurfaceKHR,
        desc: &SwapchainDesc,
        (width, height): (u32, u32),
    ) -> GpuResult<Plan> {
        let (instance, pd) = (&self.context.instance, self.context.pd);
        let report = &presenter.surface;
        let (caps, formats, modes) = unsafe {
            (
                report.get_physical_device_surface_capabilities(pd, surface),
                report.get_physical_device_surface_formats(pd, surface),
                report.get_physical_device_surface_present_modes(pd, surface),
            )
        };
        let (formats, modes) = (
            formats.map_err(surface_error)?,
            modes.map_err(surface_error)?,
        );
        let surface_report = Surface {
            caps: caps.map_err(surface_error)?,
            formats: &formats,
            modes: &modes,
        };
        plan(desc, width, height, &surface_report, |format| {
            unsafe { instance.get_physical_device_format_properties(pd, format) }
                .optimal_tiling_features
        })
    }

    /// Create the chain `plan` describes, handing over `old` when it is not
    /// null. Vulkan retires `old` even when the creation fails.
    fn build(
        &self,
        presenter: &Presenter,
        surface: vk::SurfaceKHR,
        plan: Plan,
        old: vk::SwapchainKHR,
    ) -> GpuResult<Built> {
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(plan.min_images)
            .image_format(plan.surface_format.format)
            .image_color_space(plan.surface_format.color_space)
            .image_extent(plan.extent)
            .image_array_layers(1)
            .image_usage(plan.usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(plan.transform)
            .composite_alpha(plan.alpha)
            .present_mode(plan.present_mode)
            .clipped(true)
            .old_swapchain(old);
        let chains = &presenter.swapchain;
        let chain = unsafe { chains.create_swapchain(&info, None) }.map_err(surface_error)?;
        let images = match unsafe { chains.get_swapchain_images(chain) } {
            Ok(images) => images,
            Err(result) => {
                unsafe { chains.destroy_swapchain(chain, None) };
                return Err(vk_error(result));
            }
        };
        let mut rendered = Vec::with_capacity(images.len());
        for _ in &images {
            match self.binary_semaphore() {
                Ok(semaphore) => rendered.push(semaphore),
                Err(error) => {
                    self.destroy_semaphores(rendered);
                    unsafe { chains.destroy_swapchain(chain, None) };
                    return Err(error);
                }
            }
        }
        Ok(Built {
            chain,
            images,
            rendered,
            plan,
        })
    }

    fn destroy_semaphores(&self, semaphores: impl IntoIterator<Item = vk::Semaphore>) {
        for semaphore in semaphores {
            unsafe { self.context.device.destroy_semaphore(semaphore, None) };
        }
    }

    /// Texture ids for `built`'s images, owned by the swapchain.
    fn image_ids(&self, built: &Built) -> Vec<TextureId> {
        let info = created_info(&built.plan, built.images.len() as u32);
        let desc = image_desc(&info, built.plan.texture_usage);
        let mut textures = self.textures_write();
        built
            .images
            .iter()
            .map(|&image| {
                let payload = VkTexture {
                    sparse: None,
                    image,
                    allocation: None,
                    placed_heap: None,
                    req_size: None,
                };
                textures.insert_swapchain_image(desc, payload)
            })
            .collect()
    }

    /// Release image ids of a swapchain whose queue is idle, and the views
    /// over them.
    pub(super) fn release_images(&self, images: &[TextureId]) {
        let mut released_views = Vec::new();
        {
            let mut textures = self.textures_write();
            for &image in images {
                let (_, views) = textures.release_swapchain_image(image);
                released_views.extend(views);
            }
            self.bump_destroy_epoch();
        }
        let mut slots = Vec::new();
        let mut destroyed_views = 0u64;
        for view in &released_views {
            for owned in view.views() {
                unsafe { self.context.device.destroy_image_view(owned, None) };
                destroyed_views += 1;
            }
            slots.extend(view.slots());
        }
        if destroyed_views > 0 {
            self.allocator
                .ledger()
                .record_image_views_destroyed(destroyed_views);
        }
        self.retire_slots(slots);
    }

    /// Destroy a swapchain's semaphores (a pending acquire's too), chain and
    /// surface once the queue is idle and its images are released.
    pub(super) fn destroy_vk_swapchain(
        &self,
        presenter: &Presenter,
        mut swapchain: Swapchain<VkSwapchain, vk::Semaphore>,
    ) {
        let semaphores = swapchain.take_semaphores();
        let mut payload = swapchain.payload;
        self.destroy_semaphores(semaphores.into_iter().chain(payload.acquire.drain()));
        unsafe {
            presenter.swapchain.destroy_swapchain(payload.chain, None);
            presenter.surface.destroy_surface(payload.surface, None);
        }
    }

    pub(super) fn create_swapchain_now(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        let presenter = self.presenter()?;
        check_swapchain_desc(desc)?;
        let surface = self.create_surface(presenter, desc.target)?;
        let extent = (desc.width, desc.height);
        let built = self
            .plan_on(presenter, surface, desc, extent)
            .and_then(|plan| self.build(presenter, surface, plan, vk::SwapchainKHR::null()));
        let built = match built {
            Ok(built) => built,
            Err(error) => {
                unsafe { presenter.surface.destroy_surface(surface, None) };
                return Err(error);
            }
        };
        let images = self.image_ids(&built);
        let info = created_info(&built.plan, built.images.len() as u32);
        let payload = VkSwapchain {
            surface,
            chain: built.chain,
            images: built.images,
            acquire: Pool::new(),
            retired: false,
        };
        let swapchain = Swapchain::new(payload, *desc, info, images, built.rendered);
        Ok(self.swapchains_write().insert(swapchain))
    }

    pub(super) fn swapchain_info_now(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.presenter()?;
        Ok(self.swapchains_read().get(swapchain)?.info)
    }

    /// One host submission that waits on an acquire's semaphore and, for an
    /// image's first acquire, moves `fresh` out of `UNDEFINED`. Returns its
    /// host-timeline value. The command list is recorded without the
    /// submission lock, which is taken only for the submit and the retire.
    fn wait_for_acquire(
        &self,
        semaphore: vk::Semaphore,
        fresh: Option<vk::Image>,
    ) -> GpuResult<u64> {
        let device = &self.context.device;
        let list = match fresh {
            Some(image) => {
                let mut list = self.acquire_vk_list(PoolKey::Internal {
                    family: self.context.family,
                })?;
                list.needs_reset = true;
                list.peak_bytes = list.peak_bytes.max(CMD_BARRIER_BYTES);
                let mut batch = Barriers::new();
                let aspect = vk::ImageAspectFlags::COLOR;
                batch.transition_window(image, aspect, ImageWindow::FIRST, None, VkState::Present);
                let recorded = begin_recording(device, list.cmd).and_then(|()| {
                    batch.record(device, list.cmd);
                    unsafe { device.end_command_buffer(list.cmd) }.map_err(vk_error)
                });
                if let Err(error) = recorded {
                    self.destroy_vk_list(list);
                    return Err(error);
                }
                Some(list)
            }
            None => None,
        };
        let mut submission = self.submission();
        let value = submission.timeline.next();
        let stage = vk::PipelineStageFlags2::ALL_COMMANDS;
        let waits = [vk::SemaphoreSubmitInfo::default()
            .semaphore(semaphore)
            .stage_mask(stage)];
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(submission.timeline.semaphore())
            .value(value)
            .stage_mask(stage)];
        let lists: Vec<_> = list
            .iter()
            .map(|list: &VkList| vk::CommandBufferSubmitInfo::default().command_buffer(list.cmd))
            .collect();
        let info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(&lists)
            .signal_semaphore_infos(&signals);
        if let Err(result) = self.queue_submit(info) {
            drop(submission);
            if let Some(list) = list {
                // Never submitted, so it can go at once.
                self.destroy_vk_list(list);
            }
            return Err(self.map_vk_error("wait_for_acquire", result));
        }
        submission.timeline.commit(value);
        if let Some(list) = list {
            self.retire_vk_list_deferred(value, list);
        }
        Ok(value)
    }

    pub(super) fn acquire_now(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        let presenter = self.presenter()?;
        // The registry's write lock is the swapchain's external
        // synchronisation. It is held across the blocking acquire, but
        // `submission` is not: only `wait_for_acquire` takes that, for its
        // submit, and nothing but swapchain calls waits on this lock.
        let mut swapchains = self.swapchains_write();
        let completed = self.poll_timeline_completed();
        let entry = swapchains.get_mut(swapchain)?;
        // `swapchain::acquire` decides; these two calls are the driver.
        let vk_acquire = |payload: &mut VkSwapchain| {
            // Vulkan forbids acquiring from a retired chain; a resize
            // replaces it.
            if payload.retired {
                return Err(GpuError::OutOfDate);
            }
            let semaphore = match payload.acquire.take(completed) {
                Some(semaphore) => semaphore,
                None => self.binary_semaphore()?,
            };
            let result = unsafe {
                presenter.swapchain.acquire_next_image(
                    payload.chain,
                    timeout_ns.unwrap_or(u64::MAX),
                    semaphore,
                    vk::Fence::null(),
                )
            };
            match acquire_outcome(result) {
                Ok((index, suboptimal)) => Ok(Pending {
                    index,
                    semaphore,
                    suboptimal,
                }),
                Err(error) => {
                    // A failed acquire does not signal the semaphore.
                    payload.acquire.give(semaphore, 0);
                    Err(error)
                }
            }
        };
        let wait = |payload: &mut VkSwapchain, pending: &Pending<vk::Semaphore>, fresh: bool| {
            let image = fresh.then(|| payload.images[pending.index as usize]);
            let value = self.wait_for_acquire(pending.semaphore, image)?;
            payload.acquire.give(pending.semaphore, value);
            Ok(())
        };
        acquire(entry, vk_acquire, wait)
    }

    pub(super) fn present_now(
        &self,
        swapchain: SwapchainId,
        image: AcquiredImage,
    ) -> GpuResult<PresentResult> {
        let presenter = self.presenter()?;
        let mut swapchains = self.swapchains_write();
        let entry = swapchains.get_mut(swapchain)?;
        // `swapchain::present` decides; these calls are the driver.
        let signal = |_: &mut VkSwapchain, rendered: vk::Semaphore| {
            // The submission lock covers the host-timeline value and its
            // submit only.
            let mut submission = self.submission();
            let value = submission.timeline.next();
            let stage = vk::PipelineStageFlags2::ALL_COMMANDS;
            let signals = [
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(rendered)
                    .stage_mask(stage),
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(submission.timeline.semaphore())
                    .value(value)
                    .stage_mask(stage),
            ];
            let info = vk::SubmitInfo2::default().signal_semaphore_infos(&signals);
            if let Err(result) = self.queue_submit(info) {
                drop(submission);
                return Err(self.map_vk_error("present_signal", result));
            }
            submission.timeline.commit(value);
            Ok(())
        };
        let vk_present = |payload: &mut VkSwapchain, rendered: vk::Semaphore| {
            let (waits, chains, indices) = ([rendered], [payload.chain], [image.index]);
            let info = vk::PresentInfoKHR::default()
                .wait_semaphores(&waits)
                .swapchains(&chains)
                .image_indices(&indices);
            // Without `submission`: only the queue itself is needed.
            let _queue = self
                .queue_lock
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            unsafe { presenter.swapchain.queue_present(self.context.queue, &info) }
        };
        let create = || self.binary_semaphore();
        present(entry, image, create, signal, vk_present)
    }

    /// Wait for the device to go idle without `submission`. Returns the
    /// host-timeline value of the last submission made before the wait began,
    /// which the wait covered whether or not it succeeded (the caller
    /// treats a failed wait like the host's other idle waits).
    fn idle_without_submission(&self) -> (u64, Result<(), vk::Result>) {
        let last = self.submission().timeline.value();
        let waited = self.device_idle();
        if waited.is_ok() {
            self.last_completed
                .fetch_max(last, std::sync::atomic::Ordering::AcqRel);
        }
        (last, waited)
    }

    pub(super) fn resize_now(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        let presenter = self.presenter()?;
        let mut swapchains = self.swapchains_write();
        let entry = swapchains.get_mut(swapchain)?;
        if width == 0 || height == 0 {
            return Ok(entry.minimise());
        }
        if !target_alive(entry.desc.target) {
            return Err(GpuError::SurfaceLost);
        }
        // Presentation has no fence: only an idle device has finished with
        // the old images and their semaphores. The wait holds the swapchain
        // registry but not `submission`.
        let (completed, waited) = self.idle_without_submission();
        waited.map_err(|result| self.map_vk_error("resize_idle", result))?;
        let entry = swapchains.get_mut(swapchain)?;
        let (surface, desc) = (entry.payload.surface, entry.desc);
        let plan = self.plan_on(presenter, surface, &desc, (width, height))?;
        let old = entry.payload.chain;
        let handed = if entry.payload.retired {
            vk::SwapchainKHR::null()
        } else {
            old
        };
        let built = match self.build(presenter, surface, plan, handed) {
            Ok(built) => built,
            Err(error) => {
                entry.payload.retired = true;
                return Err(error);
            }
        };
        let images = self.image_ids(&built);
        let extent = (built.plan.extent.width, built.plan.extent.height);
        // A pending image goes with the old chain; its semaphore joins the
        // orphans.
        let (old_images, old_rendered) =
            entry.replace(extent, built.plan.format, images, built.rendered);
        let payload = &mut entry.payload;
        payload.chain = built.chain;
        payload.images = built.images;
        payload.retired = false;
        let info = entry.info;
        drop(swapchains);
        self.release_images(&old_images);
        self.destroy_semaphores(old_rendered);
        unsafe { presenter.swapchain.destroy_swapchain(old, None) };
        self.release_due(self.submission(), completed);
        Ok(info)
    }

    pub(super) fn destroy_swapchain_now(&self, swapchain: SwapchainId) {
        let Some(presenter) = &self.presenter else {
            return;
        };
        let mut swapchains = self.swapchains_write();
        let Some(entry) = swapchains.remove(swapchain) else {
            return;
        };
        drop(swapchains);
        // As for a resize: wait until nothing can still use the images.
        let (completed, _) = self.idle_without_submission();
        self.release_images(&entry.images);
        self.destroy_vk_swapchain(presenter, entry);
        self.release_due(self.submission(), completed);
    }
}
