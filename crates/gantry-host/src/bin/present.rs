//! V1.1: window, Vulkan surface, swapchain, dynamic-rendering clear, present.
//!
//! On Windows the plain path is a Win32 window drawing through its own raw
//! `ash` swapchain loop. On macOS (RFC 0022) both plain `present` and
//! `--vkhost` open a native `CAMetalLayer` window (`gantry_host::macos`) and
//! present through `VkHost`'s swapchain (`VK_EXT_metal_surface`), with window
//! sizes and `--frames` measured in backing pixels.
//!
//! `cargo run --release --bin present -- [--frames N] [--present fifo|mailbox|immediate]`
//! ESC, Cmd+Q or closing the window exits.
//!
//! Review fixes: acquire barrier stage, per-image render-finished semaphores,
//! swapchain re-query on resize, minimized window, present error classification,
//! old-swapchain handoff, window teardown order, explicit present mode.
//!
//! V5 (#165): `--vkhost` runs the same window through `VkHost`'s swapchain,
//! boxed as `Box<dyn HostGpu>`, on a 320x200 client area (backing pixels on
//! macOS):
//!
//! - `single_plane_swapchain` is reported, and the named refusals hold: zero
//!   extent, one image, a depth format, a colour format the surface does not
//!   offer, and a destroyed window (`SurfaceLost`). Mailbox and immediate
//!   each either create a swapchain or answer `Unsupported("present mode")`;
//! - a fifo swapchain of two `B8G8R8A8Unorm` images is created at
//!   generation 0;
//! - each of `--frames` frames (default 4, at least 2) acquires one image,
//!   which is refused a second acquire, gets a view, is moved
//!   `Present -> RenderTarget`, cleared to a per-frame colour through
//!   `clear_render_target`, moved to `CopySource`, copied to a readback
//!   buffer and back to `Present`. The frame is submitted with a fence
//!   signal and read back exactly, every texel, before it is presented.
//!   A second present of it is refused. The first frame also checks that
//!   `destroy_texture` leaves a swapchain image alive and that an sRGB view
//!   of it is refused by name;
//! - halfway, the window is resized to a 400x250 client area and the
//!   swapchain resized to match: generation 1, the new extent, and the old
//!   image id rejected with `InvalidHandle`;
//! - a minimise (`resize_swapchain(0, 0)`) reports an empty swapchain, keeps
//!   the generation, and acquire answers `OutOfDate`. The destroyed
//!   swapchain's id and images are then rejected.
//!
//! The host is dropped before the window, and before the validation count is
//! read. On macOS the same check runs through a `gantry_host::macos::Window`:
//! the stale target is a null Metal layer (`SurfaceLost`), the resize asks for
//! 400x250 backing pixels, and the window evidence line prints the drawable
//! pixels, logical points and backing scale.
//!
//! `cargo run --release --bin present -- --vkhost [--device N] [--validation] [--frames N]`

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::time::Instant;

    use anyhow::{anyhow, Result};
    use ash::vk;
    use gantry_host::context::{Context, WindowTarget};
    use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::COLOR_WINDOW;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AdjustWindowRectEx, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
        GetClientRect, IsIconic, LoadCursorW, PeekMessageW, PostQuitMessage, RegisterClassW,
        ShowWindow, TranslateMessage, WaitMessage, CS_HREDRAW, CS_VREDRAW, IDC_ARROW, MSG,
        PM_REMOVE, SW_SHOW, WM_CLOSE, WM_DESTROY, WM_KEYDOWN, WM_QUIT, WNDCLASSW,
        WS_OVERLAPPEDWINDOW, WS_VISIBLE,
    };

    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;
    /// `--vkhost`'s client area.
    const VKHOST_CLIENT: (u32, u32) = (320, 200);

    /// The outer size of a window whose client area is `client`.
    unsafe fn outer_size((width, height): (u32, u32)) -> (i32, i32) {
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRectEx(&mut rect, WS_OVERLAPPEDWINDOW, 0, 0);
        (rect.right - rect.left, rect.bottom - rect.top)
    }

    /// Dispatch every queued message; `false` once the window asked to quit.
    unsafe fn pump() -> bool {
        let mut message = std::mem::zeroed::<MSG>();
        while PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            if message.message == WM_QUIT {
                return false;
            }
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        true
    }

    /// The window's client area in pixels.
    unsafe fn client_size(hwnd: HWND) -> (u32, u32) {
        let mut rect = std::mem::zeroed::<RECT>();
        GetClientRect(hwnd, &mut rect);
        (
            (rect.right - rect.left).max(0) as u32,
            (rect.bottom - rect.top).max(0) as u32,
        )
    }

    unsafe extern "system" fn wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            // Only quit; the window stays alive until Vulkan has released the
            // surface and swapchain (M5).
            WM_CLOSE | WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            WM_KEYDOWN if wparam == 0x1B => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    struct Swap {
        chain: vk::SwapchainKHR,
        images: Vec<vk::Image>,
        views: Vec<vk::ImageView>,
        finished: Vec<vk::Semaphore>,
        extent: vk::Extent2D,
        format: vk::SurfaceFormatKHR,
    }

    unsafe fn create_swapchain(
        device: &ash::Device,
        surface_fn: &ash::khr::surface::Instance,
        swapchain_fn: &ash::khr::swapchain::Device,
        pd: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
        hwnd: HWND,
        preferred: vk::SurfaceFormatKHR,
        requested_mode: vk::PresentModeKHR,
        old: vk::SwapchainKHR,
    ) -> Result<Option<Swap>> {
        // B3: re-query every time; Windows requires imageExtent to match the
        // window's current size after a resize.
        let caps = surface_fn.get_physical_device_surface_capabilities(pd, surface)?;
        let formats = surface_fn.get_physical_device_surface_formats(pd, surface)?;
        let modes = surface_fn.get_physical_device_surface_present_modes(pd, surface)?;
        let format = formats
            .iter()
            .find(|f| f.format == preferred.format && f.color_space == preferred.color_space)
            .or_else(|| {
                formats
                    .iter()
                    .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
            })
            .or_else(|| formats.first())
            .copied()
            .ok_or_else(|| anyhow!("no surface format"))?;
        let mode = if modes.contains(&requested_mode) {
            requested_mode
        } else {
            vk::PresentModeKHR::FIFO
        };

        let mut rect = std::mem::zeroed::<RECT>();
        GetClientRect(hwnd, &mut rect);
        let client_w = (rect.right - rect.left).max(0) as u32;
        let client_h = (rect.bottom - rect.top).max(0) as u32;
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: client_w.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: client_h.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        if extent.width == 0 || extent.height == 0 {
            return Ok(None);
        }
        let max_count = if caps.max_image_count == 0 {
            u32::MAX
        } else {
            caps.max_image_count
        };
        let image_count = (caps.min_image_count + 1).min(max_count);
        // Windows supports OPAQUE; other composite modes are not needed for V1.
        let alpha = vk::CompositeAlphaFlagsKHR::OPAQUE;
        // V1 only clears and presents; V5 adds TRANSFER_DST for blits/compute.
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;

        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(alpha)
            .present_mode(mode)
            .clipped(true)
            .old_swapchain(old);
        let chain = swapchain_fn.create_swapchain(&info, None)?;
        let images = swapchain_fn.get_swapchain_images(chain)?;
        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(1);
        let mut views = Vec::with_capacity(images.len());
        let mut finished = Vec::with_capacity(images.len());
        for image in &images {
            // The driver may create swapchain images with extra usages (storage,
            // transfer); the view only needs COLOR_ATTACHMENT. Restrict the view
            // usage so it does not inherit one the format cannot support.
            let mut view_usage = vk::ImageViewUsageCreateInfo::default()
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT);
            let view_info = vk::ImageViewCreateInfo::default()
                .image(*image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format.format)
                .subresource_range(subresource);
            let view_info = view_info.push_next(&mut view_usage);
            views.push(device.create_image_view(&view_info, None)?);
            // B2: one render-finished semaphore per image; a single one can be
            // re-signalled while the previous present is still waiting.
            finished.push(device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?);
        }
        println!(
            "swapchain: {:?}, {:?}, {}x{} x{}",
            format.format,
            mode,
            extent.width,
            extent.height,
            images.len()
        );
        Ok(Some(Swap {
            chain,
            images,
            views,
            finished,
            extent,
            format,
        }))
    }

    impl Swap {
        unsafe fn recreate(
            &mut self,
            device: &ash::Device,
            surface_fn: &ash::khr::surface::Instance,
            swapchain_fn: &ash::khr::swapchain::Device,
            pd: vk::PhysicalDevice,
            surface: vk::SurfaceKHR,
            hwnd: HWND,
            requested_mode: vk::PresentModeKHR,
        ) -> Result<bool> {
            // R1: a zero-size/minimized window during recreate is not fatal; the
            // old swapchain stays valid and the next frame retries.
            let mut rect = std::mem::zeroed::<RECT>();
            GetClientRect(hwnd, &mut rect);
            if rect.right <= rect.left || rect.bottom <= rect.top || IsIconic(hwnd) != 0 {
                return Ok(false);
            }
            // V1 simplicity: wait for the GPU, then hand the old chain to the new
            // one and retire the old resources. V2 replaces this with per-frame
            // timeline values.
            device.device_wait_idle()?;
            let Some(next) = create_swapchain(
                device,
                surface_fn,
                swapchain_fn,
                pd,
                surface,
                hwnd,
                self.format,
                requested_mode,
                self.chain,
            )?
            else {
                return Ok(false);
            };
            for view in self.views.drain(..) {
                device.destroy_image_view(view, None);
            }
            for semaphore in self.finished.drain(..) {
                device.destroy_semaphore(semaphore, None);
            }
            swapchain_fn.destroy_swapchain(self.chain, None);
            *self = next;
            Ok(true)
        }
    }

    pub fn main() -> Result<()> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let on_vkhost = args.iter().any(|a| a == "--vkhost");
        let frames = value(&args, "--frames")
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(if on_vkhost { 4 } else { 600 });
        let mode = match value(&args, "--present").as_deref() {
            Some("mailbox") => vk::PresentModeKHR::MAILBOX,
            Some("immediate") => vk::PresentModeKHR::IMMEDIATE,
            _ => vk::PresentModeKHR::FIFO,
        };
        let validation = args.iter().any(|a| a == "--validation");
        let device = value(&args, "--device").and_then(|v| v.parse::<usize>().ok());

        unsafe {
            let hinstance = GetModuleHandleW(std::ptr::null());
            if hinstance.is_null() {
                return Err(anyhow!("GetModuleHandleW failed"));
            }
            let class: Vec<u16> = "vulkan-backend-v1\0".encode_utf16().collect();
            let title: Vec<u16> = "vulkan-backend - V1 swapchain\0".encode_utf16().collect();
            let wc = WNDCLASSW {
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: std::ptr::null_mut(),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                hbrBackground: (COLOR_WINDOW as isize + 1) as *mut c_void,
                lpszMenuName: std::ptr::null(),
                lpszClassName: class.as_ptr(),
            };
            if RegisterClassW(&wc) == 0 {
                return Err(anyhow!("RegisterClassW failed"));
            }
            let window = |(width, height): (i32, i32), style| {
                let hwnd = CreateWindowExW(
                    0,
                    class.as_ptr(),
                    title.as_ptr(),
                    style,
                    120,
                    120,
                    width,
                    height,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    hinstance,
                    std::ptr::null(),
                );
                if hwnd.is_null() {
                    Err(anyhow!("CreateWindowExW failed"))
                } else {
                    Ok(hwnd)
                }
            };
            let size = if on_vkhost {
                outer_size(VKHOST_CLIENT)
            } else {
                (WIDTH as i32, HEIGHT as i32)
            };
            let hwnd = window(size, WS_OVERLAPPEDWINDOW | WS_VISIBLE)?;
            ShowWindow(hwnd, SW_SHOW);
            let result = if on_vkhost {
                // A window that is gone before the swapchain asks for it. Its
                // WM_DESTROY posts the quit message, which is drained here.
                let stale = window(size, WS_OVERLAPPEDWINDOW);
                let stale = stale.inspect(|&hwnd| {
                    DestroyWindow(hwnd);
                    pump();
                });
                stale.and_then(|stale| {
                    vkhost::run(hwnd, stale, hinstance, frames, validation, device)
                })
            } else {
                run(hwnd, hinstance, frames, mode, validation, device)
            };
            DestroyWindow(hwnd);
            result
        }
    }

    unsafe fn run(
        hwnd: HWND,
        hinstance: HINSTANCE,
        frames: u32,
        requested_mode: vk::PresentModeKHR,
        validation: bool,
        device_index: Option<usize>,
    ) -> Result<()> {
        let context = Context::new(
            validation,
            device_index,
            Some(WindowTarget { hwnd, hinstance }),
        )?;
        let entry = &context.entry;
        let instance = &context.instance;
        let pd = context.pd;
        let family = context.family;
        let queue = context.queue;
        let surface = context
            .surface
            .ok_or_else(|| anyhow!("context has no surface"))?;
        let device = &context.device;
        let surface_fn = ash::khr::surface::Instance::new(entry, instance);
        let swapchain_fn = ash::khr::swapchain::Device::new(instance, device);

        let preferred = vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let mut swap = create_swapchain(
            device,
            &surface_fn,
            &swapchain_fn,
            pd,
            surface,
            hwnd,
            preferred,
            requested_mode,
            vk::SwapchainKHR::null(),
        )?
        .ok_or_else(|| anyhow!("zero-size swapchain at startup"))?;

        let pool = device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?;
        let cmd = device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0];
        let image_available = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
        let fence = device.create_fence(
            &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
            None,
        )?;

        let start = Instant::now();
        let mut last = Instant::now();
        let mut shown = 0u32;
        let mut done = 0u32;
        while done < frames {
            let mut message = std::mem::zeroed::<MSG>();
            let mut quit = false;
            while PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                if message.message == WM_QUIT {
                    quit = true;
                    break;
                }
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
            if quit {
                break;
            }

            // M1: minimized or zero-size windows cannot have a swapchain.
            let mut rect = std::mem::zeroed::<RECT>();
            GetClientRect(hwnd, &mut rect);
            if rect.right <= rect.left || rect.bottom <= rect.top || IsIconic(hwnd) != 0 {
                WaitMessage();
                continue;
            }

            // R7: catch a resize before the driver reports OUT_OF_DATE. The
            // surface's currentExtent on Win32 tracks the client area.
            let client = vk::Extent2D {
                width: (rect.right - rect.left) as u32,
                height: (rect.bottom - rect.top) as u32,
            };
            if client.width != swap.extent.width || client.height != swap.extent.height {
                swap.recreate(
                    device,
                    &surface_fn,
                    &swapchain_fn,
                    pd,
                    surface,
                    hwnd,
                    requested_mode,
                )?;
                continue;
            }

            device.wait_for_fences(&[fence], true, u64::MAX)?;
            let (index, suboptimal) = match swapchain_fn.acquire_next_image(
                swap.chain,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            ) {
                Ok(value) => value,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    swap.recreate(
                        device,
                        &surface_fn,
                        &swapchain_fn,
                        pd,
                        surface,
                        hwnd,
                        requested_mode,
                    )?;
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            device.reset_fences(&[fence])?;
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;

            let t = start.elapsed().as_secs_f32();
            let clear = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [
                        0.5 + 0.5 * (t * 0.8).sin(),
                        0.25,
                        0.5 + 0.25 * (t * 0.5).cos(),
                        1.0,
                    ],
                },
            };
            let image = swap.images[index as usize];
            let view = swap.views[index as usize];
            let subresource = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1);

            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            // B1: the wait stage of the acquire semaphore is
            // COLOR_ATTACHMENT_OUTPUT; the layout transition must use the same
            // stage so it is chained to the acquire.
            let to_attachment = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(subresource)
                .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_attachment],
            );
            let attachment = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear);
            let attachments = [attachment];
            let rendering = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: swap.extent,
                })
                .layer_count(1)
                .color_attachments(&attachments);
            device.cmd_begin_rendering(cmd, &rendering);
            device.cmd_end_rendering(cmd);
            let to_present = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(subresource)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
            device.end_command_buffer(cmd)?;

            let wait_semaphores = [image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let signal_semaphores = [swap.finished[index as usize]];
            let command_buffers = [cmd];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&command_buffers)
                .signal_semaphores(&signal_semaphores);
            device.queue_submit(queue, &[submit], fence)?;

            let chains = [swap.chain];
            let indices = [index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal_semaphores)
                .swapchains(&chains)
                .image_indices(&indices);
            let present_result = swapchain_fn.queue_present(queue, &present);
            let recreate = match present_result {
                Ok(false) => suboptimal,
                Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => true,
                Err(vk::Result::ERROR_SURFACE_LOST_KHR) | Err(vk::Result::ERROR_DEVICE_LOST) => {
                    return Err(anyhow!("present lost the surface or device"));
                }
                Err(error) => return Err(error.into()),
            };
            if recreate {
                swap.recreate(
                    device,
                    &surface_fn,
                    &swapchain_fn,
                    pd,
                    surface,
                    hwnd,
                    requested_mode,
                )?;
            }

            done += 1;
            shown += 1;
            let elapsed = last.elapsed().as_secs_f32();
            if elapsed >= 1.0 {
                println!("{shown} frames, {:.1} fps", shown as f32 / elapsed);
                shown = 0;
                last = Instant::now();
            }
        }

        device.device_wait_idle()?;
        for semaphore in swap.finished {
            device.destroy_semaphore(semaphore, None);
        }
        for view in swap.views {
            device.destroy_image_view(view, None);
        }
        swapchain_fn.destroy_swapchain(swap.chain, None);
        device.destroy_fence(fence, None);
        device.destroy_semaphore(image_available, None);
        device.destroy_command_pool(pool, None);
        // Device, surface and instance are owned by Context and drop with it.
        println!("presented {done} frames");
        context.finish()?;
        Ok(())
    }

    fn value(args: &[String], key: &str) -> Option<String> {
        args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
    }

    /// `--vkhost`: the V5 checks shared with macOS (see `crate::vkhost_check`).
    mod vkhost {
        use anyhow::{anyhow, ensure, Result};
        use gantry_host::context::{validation_errors, Context, WindowTarget};
        use gantry_host::vkhost::VkHost;
        use gantry_host_api::swapchain::SurfaceTarget;
        use gantry_host_api::HostGpu;
        use windows_sys::Win32::Foundation::{HINSTANCE, HWND};
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            SetWindowPos, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOZORDER,
        };

        use super::{client_size, outer_size, pump};
        use crate::vkhost_check::{self, WindowOps};

        struct Win32Ops {
            hwnd: HWND,
            hinstance: HINSTANCE,
            stale: HWND,
        }

        impl WindowOps for Win32Ops {
            fn surface_target(&self) -> SurfaceTarget {
                SurfaceTarget::win32(self.hwnd as usize, self.hinstance as usize)
            }

            fn stale_target(&self) -> SurfaceTarget {
                SurfaceTarget::win32(self.stale as usize, self.hinstance as usize)
            }

            fn pixel_size(&mut self) -> (u32, u32) {
                // SAFETY: the window is alive for the duration of the check.
                unsafe { client_size(self.hwnd) }
            }

            fn pump(&mut self) -> bool {
                // SAFETY: drains queued Win32 messages for the calling thread.
                unsafe { pump() }
            }

            fn resize_to_pixels(&mut self, width: u32, height: u32) -> (u32, u32) {
                // SAFETY: live window handle; resizes the client area to
                // `width` x `height` through SetWindowPos as before.
                unsafe {
                    let (outer_w, outer_h) = outer_size((width, height));
                    SetWindowPos(
                        self.hwnd,
                        std::ptr::null_mut(),
                        0,
                        0,
                        outer_w,
                        outer_h,
                        SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
                    );
                    pump();
                    client_size(self.hwnd)
                }
            }
        }

        pub unsafe fn run(
            hwnd: HWND,
            stale: HWND,
            hinstance: HINSTANCE,
            frames: u32,
            validation: bool,
            device: Option<usize>,
        ) -> Result<()> {
            ensure!(
                frames >= 2,
                "--vkhost needs at least 2 frames to resize between them"
            );
            let context = Context::new(validation, device, Some(WindowTarget { hwnd, hinstance }))?;
            let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
            let mut ops = Win32Ops {
                hwnd,
                hinstance,
                stale,
            };
            let line = vkhost_check::check(&*host, &mut ops, frames);
            // The host owns the device and the surfaces; dropping it before
            // the window is destroyed releases them in order, and anything
            // the layer reports there is counted below.
            drop(host);
            let line = line?;
            let errors = validation_errors();
            if errors > 0 {
                return Err(anyhow!("{errors} Vulkan validation error(s)"));
            }
            println!("{line}");
            Ok(())
        }
    }
}

/// Platform-neutral `--vkhost` presentation checks, shared by the Win32 and
/// macOS windows (RFC 0022 section 9.1).
#[cfg(any(windows, target_os = "macos"))]
mod vkhost_check {
    use anyhow::{anyhow, ensure, Result};
    use gantry_host_api::command::{
        Barrier, BufferTextureCopy, CommandListKind, Extent3, SubmitDesc, TextureSubresource,
    };
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange,
        TextureAspect, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{
        AcquiredImage, PresentMode, SurfaceTarget, SwapchainDesc, SwapchainInfo,
    };
    use gantry_host_api::{
        BufferId, CommandListId, FenceId, GpuError, GpuResult, HostGpu, SwapchainId,
    };

    /// The window's initial drawable, in backing pixels.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) const CLIENT_PIXELS: (u32, u32) = (320, 200);
    /// The drawable the check resizes the window to, in backing pixels.
    pub(crate) const RESIZED_PIXELS: (u32, u32) = (400, 250);
    /// Long enough to never race, short enough that a lost signal or a
    /// stuck image fails instead of hanging.
    const DEADLINE_NS: u64 = 10_000_000_000;

    /// The window operations the `--vkhost` check needs, in backing pixels.
    pub(crate) trait WindowOps {
        /// The target presented to (Win32 handles or a Metal layer).
        fn surface_target(&self) -> SurfaceTarget;
        /// A target that no longer names a live surface, for the `SurfaceLost`
        /// refusal check.
        fn stale_target(&self) -> SurfaceTarget;
        /// Current drawable size in backing pixels.
        fn pixel_size(&mut self) -> (u32, u32);
        /// Pump queued events; `false` once quit was requested.
        fn pump(&mut self) -> bool;
        /// Resize the window so its drawable is approximately `width` x
        /// `height` backing pixels and pump; returns the resulting pixel size.
        fn resize_to_pixels(&mut self, width: u32, height: u32) -> (u32, u32);
        /// An optional privacy-safe prefix describing the window for the
        /// summary line.
        fn evidence(&mut self) -> String {
            String::new()
        }
        /// How the summary names the dead target.
        fn stale_refusal(&self) -> &'static str {
            "a destroyed window"
        }
    }

    /// `result` must be exactly `expected`.
    fn refused<T>(what: &str, result: GpuResult<T>, expected: GpuError) -> Result<()> {
        match result {
            Err(error) if error == expected => Ok(()),
            Err(error) => Err(anyhow!("{what}: expected {expected:?}, got {error:?}")),
            Ok(_) => Err(anyhow!("{what}: expected {expected:?}, got success")),
        }
    }

    /// Frame `n`'s clear colour, exact in 8-bit unorm: channel values are
    /// multiples of 1/255.
    fn colour(n: u32) -> [f32; 4] {
        let k = n % 5;
        let unorm = |value: u32| (value % 256) as f32 / 255.0;
        [
            unorm(40 + 50 * k),
            unorm(200 - 30 * k),
            unorm(64 + 48 * k),
            1.0,
        ]
    }

    /// The sRGB encoding of an 8-bit linear layout.
    fn srgb_of(format: Format) -> Format {
        match format {
            Format::R8G8B8A8Unorm => Format::R8G8B8A8UnormSrgb,
            _ => Format::B8G8R8A8UnormSrgb,
        }
    }

    /// The four bytes an 8-bit unorm texel of `format` stores for `colour`.
    fn texel(format: Format, colour: [f32; 4]) -> Result<[u8; 4]> {
        let [r, g, b, a] = colour.map(|channel| (channel * 255.0).round() as u8);
        match format {
            Format::B8G8R8A8Unorm => Ok([b, g, r, a]),
            Format::R8G8B8A8Unorm => Ok([r, g, b, a]),
            other => Err(anyhow!("swapchain format {other:?} is not 8-bit unorm")),
        }
    }

    /// Bytes for an 8-bit four-channel extent, checked.
    fn readback_bytes(width: u32, height: u32) -> Result<u64> {
        u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| anyhow!("readback extent {width}x{height} overflows"))
    }

    /// Mode `mode` either creates a swapchain, which is released at once,
    /// or is refused by name.
    fn probe_mode(
        host: &dyn HostGpu,
        target: SurfaceTarget,
        width: u32,
        height: u32,
        mode: PresentMode,
    ) -> Result<&'static str> {
        let desc = SwapchainDesc::new(target, width, height, Format::B8G8R8A8Unorm)
            .with_present_mode(mode);
        match host.create_swapchain(&desc) {
            Ok(swapchain) => {
                host.destroy_swapchain(swapchain);
                Ok("created")
            }
            Err(GpuError::Unsupported("present mode")) => Ok("refused by name"),
            Err(error) => Err(anyhow!("{mode:?}: {error:?}")),
        }
    }

    pub(crate) fn check(
        host: &dyn HostGpu,
        ops: &mut dyn WindowOps,
        frames: u32,
    ) -> Result<String> {
        let adapter = host.adapter_info().name.clone();
        ensure!(
            host.features().single_plane_swapchain,
            "a windowed host does not report single_plane_swapchain"
        );
        let evidence = ops.evidence();
        // The drawable the window got; swapchain extents are backing pixels.
        let (width, height) = ops.pixel_size();
        ensure!(
            width > 0 && height > 0,
            "window has no drawable (pixel size {width}x{height})"
        );
        let target = ops.surface_target();
        let request = SwapchainDesc::new(target, width, height, Format::B8G8R8A8Unorm);

        // The named refusals, before any swapchain exists.
        refused(
            "zero extent",
            host.create_swapchain(&SwapchainDesc {
                width: 0,
                ..request
            }),
            GpuError::InvalidArgument("zero swapchain extent"),
        )?;
        refused(
            "one image",
            host.create_swapchain(&request.with_images(1)),
            GpuError::InvalidArgument("swapchain needs two images"),
        )?;
        refused(
            "depth format",
            host.create_swapchain(&SwapchainDesc {
                format: Format::D32Float,
                ..request
            }),
            GpuError::InvalidArgument("swapchain format is not colour"),
        )?;
        refused(
            "a format the surface does not offer",
            host.create_swapchain(&SwapchainDesc {
                format: Format::R32Uint,
                ..request
            }),
            GpuError::Unsupported("swapchain format"),
        )?;
        refused(
            "a dead surface target",
            host.create_swapchain(&SwapchainDesc {
                target: ops.stale_target(),
                ..request
            }),
            GpuError::SurfaceLost,
        )?;
        let mailbox = probe_mode(host, target, width, height, PresentMode::Mailbox)?;
        let immediate = probe_mode(host, target, width, height, PresentMode::Immediate)?;

        let swapchain = host.create_swapchain(&request)?;
        let info = host.swapchain_info(swapchain)?;
        ensure!(
            (info.width, info.height, info.generation) == (width, height, 0),
            "created {info:?}"
        );
        ensure!(info.image_count >= 2, "created {info:?}");
        let created = info;

        // Readback room for the larger of the initial and resized pixel
        // extents, four bytes per texel, checked arithmetic. It grows below if
        // the window's actual resized drawable is larger still.
        let initial_bytes = readback_bytes(width, height)?;
        let resized_bytes = readback_bytes(RESIZED_PIXELS.0, RESIZED_PIXELS.1)?;
        let readback_capacity = initial_bytes.max(resized_bytes);
        let list = host.create_command_list(CommandListKind::Graphics)?;
        let readback = host.create_buffer(
            &BufferDesc::new(readback_capacity, BufferUsage::STAGING)
                .in_memory(MemoryClass::Readback),
        )?;
        let fence = host.create_fence(0)?;
        let mut frame = Frame {
            host,
            swapchain,
            list,
            readback,
            fence,
            readback_capacity,
        };

        let mut info = info;
        let mut last = None;
        let mut stats = Stats::default();
        let mut resized = None;
        for n in 0..frames {
            if !ops.pump() {
                return Err(anyhow!("the window was closed"));
            }
            if n == frames / 2 {
                let old: AcquiredImage =
                    last.ok_or_else(|| anyhow!("no frame before the resize"))?;
                info = resize(host, ops, swapchain, info, old, &mut frame)?;
                resized = Some(info);
            }
            last = Some(frame.run(n, info, &mut stats)?);
        }

        // Minimised: an empty swapchain at the same generation, which
        // cannot acquire.
        let minimised = host.resize_swapchain(swapchain, 0, 0)?;
        ensure!(
            minimised.is_empty() && minimised.generation == info.generation,
            "minimised to {minimised:?}"
        );
        refused(
            "acquire while minimised",
            host.acquire_next_image(swapchain, Some(DEADLINE_NS)),
            GpuError::OutOfDate,
        )?;

        host.destroy_fence(frame.fence);
        host.destroy_buffer(frame.readback);
        host.destroy_command_list(frame.list);
        host.destroy_swapchain(swapchain);
        refused(
            "info of a destroyed swapchain",
            host.swapchain_info(swapchain),
            GpuError::InvalidHandle,
        )?;
        if let Some(image) = last {
            refused(
                "an image of a destroyed swapchain",
                host.texture_desc(image.texture),
                GpuError::InvalidHandle,
            )?;
        }
        let resized = resized.ok_or_else(|| anyhow!("no resize"))?;
        Ok(format!(
            "{evidence}device: {adapter} | VkHost swapchain | {:?} {}x{} x{} fifo | {frames} frames acquired, cleared, read back exactly ({} texels) and presented ({} suboptimal, {} out of date) | resize -> {}x{} generation {}, old image rejected | minimised -> out of date | mailbox {mailbox}, immediate {immediate} | zero extent, one image, depth, R32Uint and {} refused by name | 0 validation errors",
            created.format,
            created.width,
            created.height,
            created.image_count,
            stats.texels,
            stats.suboptimal,
            stats.out_of_date,
            resized.width,
            resized.height,
            resized.generation,
            ops.stale_refusal(),
        ))
    }

    /// Resize the window's drawable to `RESIZED_PIXELS` and the swapchain to
    /// the pixels it actually got; `old` is an image of the old swapchain,
    /// which must name nothing afterwards.
    fn resize(
        host: &dyn HostGpu,
        ops: &mut dyn WindowOps,
        swapchain: SwapchainId,
        before: SwapchainInfo,
        old: AcquiredImage,
        frame: &mut Frame<'_>,
    ) -> Result<SwapchainInfo> {
        let _ = ops.resize_to_pixels(RESIZED_PIXELS.0, RESIZED_PIXELS.1);
        if !ops.pump() {
            return Err(anyhow!("the window was closed"));
        }
        let (width, height) = ops.pixel_size();
        ensure!(
            width > 0 && height > 0,
            "window has no drawable after resize ({width}x{height})"
        );
        let info = host.resize_swapchain(swapchain, width, height)?;
        ensure!(
            (info.width, info.height) == (width, height),
            "resized to {info:?} for a {width}x{height} drawable"
        );
        ensure!(
            info.generation == before.generation + 1 && info.format == before.format,
            "resized from {before:?} to {info:?}"
        );
        let needed = readback_bytes(info.width, info.height)?;
        if needed > frame.readback_capacity {
            host.destroy_buffer(frame.readback);
            frame.readback = host.create_buffer(
                &BufferDesc::new(needed, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
            )?;
            frame.readback_capacity = needed;
        }
        refused(
            "an image of the old swapchain",
            host.texture_desc(old.texture),
            GpuError::InvalidHandle,
        )?;
        refused(
            "a view of an old image",
            host.create_texture_view(&TextureViewDesc::level_zero(old.texture, info.format)),
            GpuError::InvalidHandle,
        )?;
        Ok(info)
    }

    #[derive(Default)]
    struct Stats {
        texels: u64,
        suboptimal: u32,
        out_of_date: u32,
    }

    /// What one frame uses.
    struct Frame<'a> {
        host: &'a dyn HostGpu,
        swapchain: SwapchainId,
        list: CommandListId,
        readback: BufferId,
        fence: FenceId,
        readback_capacity: u64,
    }

    impl Frame<'_> {
        /// Acquire, clear, read back and present frame `n`.
        fn run(&self, n: u32, info: SwapchainInfo, stats: &mut Stats) -> Result<AcquiredImage> {
            let host = self.host;
            let image = host.acquire_next_image(self.swapchain, Some(DEADLINE_NS))?;
            ensure!(info.contains(image.index), "{image:?} is outside {info:?}");
            let desc = host.texture_desc(image.texture)?;
            ensure!(
                (desc.width, desc.height, desc.format) == (info.width, info.height, info.format),
                "image {desc:?} for {info:?}"
            );
            ensure!(
                desc.usage.render_target && desc.usage.copy_source,
                "image usage {:?}",
                desc.usage
            );
            refused(
                "a second acquire",
                host.acquire_next_image(self.swapchain, Some(DEADLINE_NS)),
                GpuError::InvalidArgument("an image is still acquired"),
            )?;
            if n == 0 {
                // The swapchain owns its images.
                host.destroy_texture(image.texture);
                ensure!(
                    host.texture_desc(image.texture)? == desc,
                    "destroy_texture changed a swapchain image"
                );
                refused(
                    "an sRGB view of a linear swapchain image",
                    host.create_texture_view(&TextureViewDesc::level_zero(
                        image.texture,
                        srgb_of(info.format),
                    )),
                    GpuError::Unsupported("swapchain view format"),
                )?;
            }
            let view =
                host.create_texture_view(&TextureViewDesc::level_zero(image.texture, info.format))?;
            let colour = colour(n);
            let recorded = self.record(image, view, info, colour);
            host.destroy_texture_view(view);
            recorded?;
            self.compare(n, info, colour, stats)?;

            let presented = host.present(self.swapchain, image)?;
            stats.suboptimal += u32::from(presented.suboptimal);
            stats.out_of_date += u32::from(presented.out_of_date);
            refused(
                "a second present",
                host.present(self.swapchain, image),
                GpuError::InvalidArgument("image is not currently acquired"),
            )?;
            Ok(image)
        }

        /// Record, submit and wait for the frame's commands.
        fn record(
            &self,
            image: AcquiredImage,
            view: gantry_host_api::TextureViewId,
            info: SwapchainInfo,
            colour: [f32; 4],
        ) -> Result<()> {
            let (host, list) = (self.host, self.list);
            let whole = SubresourceRange::single(TextureAspect::Color);
            let barrier = |before, after| Barrier::texture(image.texture, whole, before, after);
            host.begin_command_list(list)?;
            host.barriers(
                list,
                &[barrier(ResourceState::Present, ResourceState::RenderTarget)],
            )?;
            host.clear_render_target(list, view, colour)?;
            host.barriers(
                list,
                &[barrier(
                    ResourceState::RenderTarget,
                    ResourceState::CopySource,
                )],
            )?;
            host.copy_texture_to_buffer(
                list,
                &BufferTextureCopy {
                    buffer: self.readback,
                    buffer_offset: 0,
                    row_pitch: info.width * 4,
                    slice_pitch: info.width * info.height * 4,
                    texture: TextureSubresource::whole(image.texture, TextureAspect::Color),
                    extent: Extent3::texture_2d(info.width, info.height),
                },
            )?;
            host.barriers(
                list,
                &[barrier(ResourceState::CopySource, ResourceState::Present)],
            )?;
            host.end_command_list(list)?;
            let value = host.fence_value(self.fence)? + 1;
            host.submit(&SubmitDesc::new(&[list]).signalling(self.fence, value))?;
            host.wait_fence(self.fence, value, Some(DEADLINE_NS))?;
            Ok(())
        }

        /// Every texel of the readback must be frame `n`'s colour.
        fn compare(
            &self,
            n: u32,
            info: SwapchainInfo,
            colour: [f32; 4],
            stats: &mut Stats,
        ) -> Result<()> {
            let want = texel(info.format, colour)?;
            let size = readback_bytes(info.width, info.height)?;
            ensure!(
                size <= self.readback_capacity,
                "readback buffer {} bytes is smaller than {size} bytes",
                self.readback_capacity
            );
            let mut bytes = vec![0u8; size as usize];
            let mut window = self.host.map_buffer(self.readback, 0, size)?;
            let read = window.read(0, &mut bytes);
            self.host.unmap_buffer(window);
            read?;
            if let Some(at) = bytes.chunks_exact(4).position(|got| got != want) {
                let got = &bytes[at * 4..at * 4 + 4];
                return Err(anyhow!(
                    "frame {n}: texel {at} ({}, {}) is {got:?}, want {want:?}",
                    at as u32 % info.width,
                    at as u32 / info.width
                ));
            }
            stats.texels += size / 4;
            Ok(())
        }
    }
}

#[cfg(target_os = "macos")]
mod mac_imp {
    use std::time::{Duration, Instant};

    use anyhow::{anyhow, ensure, Result};
    use gantry_host::context::{validation_errors, Context};
    use gantry_host::display::{self, FrameAction};
    use gantry_host::macos;
    use gantry_host::vkhost::VkHost;
    use gantry_host_api::command::{Barrier, CommandListKind, SubmitDesc};
    use gantry_host_api::resource::{
        Format, ResourceState, SubresourceRange, TextureAspect, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{PresentMode, SurfaceTarget, SwapchainDesc};
    use gantry_host_api::{GpuError, HostGpu};

    use crate::vkhost_check::{self, WindowOps, CLIENT_PIXELS};

    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;
    const DEADLINE_NS: u64 = 10_000_000_000;

    pub fn main() -> Result<()> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let on_vkhost = args.iter().any(|a| a == "--vkhost");
        let frames = value(&args, "--frames")
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(if on_vkhost { 4 } else { 600 });
        let mode = match value(&args, "--present").as_deref() {
            Some("mailbox") => PresentMode::Mailbox,
            Some("immediate") => PresentMode::Immediate,
            _ => PresentMode::Fifo,
        };
        let validation = args.iter().any(|a| a == "--validation");
        let device = value(&args, "--device").and_then(|v| v.parse::<usize>().ok());
        if on_vkhost {
            run_vkhost(frames, validation, device)
        } else {
            run_plain(frames, mode, validation, device)
        }
    }

    fn value(args: &[String], key: &str) -> Option<String> {
        args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
    }

    struct MacOps<'a> {
        window: &'a mut macos::Window,
    }

    impl WindowOps for MacOps<'_> {
        fn surface_target(&self) -> SurfaceTarget {
            self.window.surface_target()
        }

        fn stale_target(&self) -> SurfaceTarget {
            SurfaceTarget::metal_layer(0)
        }

        fn pixel_size(&mut self) -> (u32, u32) {
            self.window.pixel_size()
        }

        fn pump(&mut self) -> bool {
            self.window.pump_events()
        }

        fn resize_to_pixels(&mut self, width: u32, height: u32) -> (u32, u32) {
            let _ = self.window.resize_pixels(width, height);
            let _ = self.window.pump_events();
            self.window.pixel_size()
        }

        fn evidence(&mut self) -> String {
            let (w, h) = self.window.pixel_size();
            let (lw, lh) = self.window.logical_size();
            let scale = self.window.backing_scale();
            format!("window: CAMetalLayer drawable {w}x{h} px ({lw}x{lh} pt, scale {scale}) | ")
        }

        fn stale_refusal(&self) -> &'static str {
            "a null Metal layer"
        }
    }

    fn run_vkhost(frames: u32, validation: bool, device: Option<usize>) -> Result<()> {
        ensure!(
            frames >= 2,
            "--vkhost needs at least 2 frames to resize between them"
        );
        let mut window = macos::Window::new_pixels(
            "vulkan-backend - VkHost CAMetalLayer",
            CLIENT_PIXELS.0,
            CLIENT_PIXELS.1,
        )?;
        let context = Context::new(validation, device, Some(window.window_target()))?;
        let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
        let mut ops = MacOps {
            window: &mut window,
        };
        let line = vkhost_check::check(&*host, &mut ops, frames);
        // Drop the host (device, surfaces and swapchains) before the window,
        // then read the validation count after that teardown.
        drop(host);
        let line = line?;
        let errors = validation_errors();
        if errors > 0 {
            return Err(anyhow!("{errors} Vulkan validation error(s)"));
        }
        println!("{line}");
        Ok(())
    }

    fn run_plain(
        frames: u32,
        mode: PresentMode,
        validation: bool,
        device: Option<usize>,
    ) -> Result<()> {
        let mut window =
            macos::Window::new_pixels("vulkan-backend - CAMetalLayer present", WIDTH, HEIGHT)?;
        let context = Context::new(validation, device, Some(window.window_target()))?;
        let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);

        let (start_w, start_h) = window.pixel_size();
        let (lw, lh) = window.logical_size();
        let scale = window.backing_scale();
        println!(
            "window: CAMetalLayer drawable {start_w}x{start_h} px ({lw}x{lh} pt, scale {scale})"
        );
        let target = window.surface_target();
        let mut desc = SwapchainDesc::new(
            target,
            start_w.max(1),
            start_h.max(1),
            Format::B8G8R8A8Unorm,
        )
        .with_present_mode(mode);
        let swapchain = match host.create_swapchain(&desc) {
            Ok(swapchain) => swapchain,
            Err(GpuError::Unsupported("present mode")) => {
                println!("present mode {mode:?} unavailable; using fifo");
                desc = desc.with_present_mode(PresentMode::Fifo);
                host.create_swapchain(&desc)?
            }
            Err(error) => return Err(error.into()),
        };
        let mut info = host.swapchain_info(swapchain)?;
        let list = host.create_command_list(CommandListKind::Graphics)?;
        let fence = host.create_fence(0)?;
        let whole = SubresourceRange::single(TextureAspect::Color);
        let start = Instant::now();
        let mut last = Instant::now();
        let mut shown = 0u32;
        let mut done = 0u32;

        let looped = (|| -> Result<()> {
            while done < frames {
                if !window.pump_events() {
                    break;
                }
                let (pixels_w, pixels_h) = window.pixel_size();
                match display::frame_action((pixels_w, pixels_h), &info) {
                    FrameAction::Suspend => {
                        std::thread::sleep(Duration::from_millis(16));
                        continue;
                    }
                    FrameAction::Resize => {
                        host.wait_idle()?;
                        match host.resize_swapchain(swapchain, pixels_w, pixels_h) {
                            Ok(resized) => info = resized,
                            Err(GpuError::OutOfDate) => {}
                            Err(error) => return Err(error.into()),
                        }
                        continue;
                    }
                    FrameAction::Draw => {}
                }

                let image = match host.acquire_next_image(swapchain, Some(DEADLINE_NS)) {
                    Ok(image) => image,
                    Err(GpuError::OutOfDate) => {
                        let (nw, nh) = window.pixel_size();
                        if nw > 0 && nh > 0 {
                            host.wait_idle()?;
                            if let Ok(resized) = host.resize_swapchain(swapchain, nw, nh) {
                                info = resized;
                            }
                        }
                        continue;
                    }
                    Err(error) => return Err(error.into()),
                };

                let view = host.create_texture_view(&TextureViewDesc::level_zero(
                    image.texture,
                    info.format,
                ))?;
                let t = start.elapsed().as_secs_f32();
                let clear = [
                    0.5 + 0.5 * (t * 0.8).sin(),
                    0.25,
                    0.5 + 0.25 * (t * 0.5).cos(),
                    1.0,
                ];
                let framed = (|| -> Result<()> {
                    host.begin_command_list(list)?;
                    host.barriers(
                        list,
                        &[Barrier::texture(
                            image.texture,
                            whole,
                            ResourceState::Present,
                            ResourceState::RenderTarget,
                        )],
                    )?;
                    host.clear_render_target(list, view, clear)?;
                    host.barriers(
                        list,
                        &[Barrier::texture(
                            image.texture,
                            whole,
                            ResourceState::RenderTarget,
                            ResourceState::Present,
                        )],
                    )?;
                    host.end_command_list(list)?;
                    let value = host.fence_value(fence)? + 1;
                    host.submit(&SubmitDesc::new(&[list]).signalling(fence, value))?;
                    host.wait_fence(fence, value, Some(DEADLINE_NS))?;
                    Ok(())
                })();
                host.destroy_texture_view(view);
                framed?;

                let presented = match host.present(swapchain, image) {
                    Ok(result) => result,
                    Err(GpuError::OutOfDate) => {
                        let (nw, nh) = window.pixel_size();
                        if nw > 0 && nh > 0 {
                            host.wait_idle()?;
                            if let Ok(resized) = host.resize_swapchain(swapchain, nw, nh) {
                                info = resized;
                            }
                        }
                        continue;
                    }
                    Err(error) => return Err(error.into()),
                };
                if presented.out_of_date || presented.suboptimal {
                    let (nw, nh) = window.pixel_size();
                    if nw > 0 && nh > 0 {
                        host.wait_idle()?;
                        info = host.resize_swapchain(swapchain, nw, nh)?;
                    }
                }
                done += 1;
                shown += 1;
                let elapsed = last.elapsed().as_secs_f32();
                if elapsed >= 1.0 {
                    println!("{shown} frames, {:.1} fps", shown as f32 / elapsed);
                    shown = 0;
                    last = Instant::now();
                }
            }
            Ok(())
        })();

        let waited = host.wait_idle();
        host.destroy_fence(fence);
        host.destroy_command_list(list);
        host.destroy_swapchain(swapchain);
        // Drop the host (device, surface, instance) before the window, then
        // read the validation count after that teardown.
        drop(host);
        looped?;
        waited?;
        let errors = validation_errors();
        ensure!(errors == 0, "{errors} Vulkan validation error(s)");
        println!("presented {done} frames");
        println!("0 validation errors");
        Ok(())
    }
}

#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    imp::main()
}

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    mac_imp::main()
}

#[cfg(not(any(windows, target_os = "macos")))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("present needs a window backend; Win32 and macOS are implemented")
}
