//! Device-free checks of `VkHost`'s swapchain rules (#165). Where a rule is
//! neutral, the same calls run on `MockHost` and both answers must match. The
//! device proof is `present --vkhost`.

use ash::vk;
use gantry_host_api::command::CommandListKind;
use gantry_host_api::device::Features as HostFeatures;
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{
    Format, MemoryClass, ResourceState as N, SubresourceRange, TextureAspect, TextureUsage,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{
    AcquiredImage, PresentMode, PresentResult, SurfaceTarget, SwapchainDesc, SwapchainInfo,
};
use gantry_host_api::{GpuError, GpuResult, HostGpu, TextureId};

use super::commands::{Commands, Used};
use super::swapchain::{
    acquire, acquire_outcome, check_swapchain_desc, check_swapchain_view, choose_alpha,
    choose_extent, choose_format, choose_image_count, choose_present_mode, choose_usage,
    created_info, image_desc, plan, present, present_outcome, presentable, swapchain_destroy_plan,
    Next, Pending, Pool, Rendered, Surface, Swapchain, SwapchainIdleOutcome,
};
use super::textures::{check_texture_barrier, check_texture_desc, check_view, TextureTable};
use crate::barriers::ResourceState as VkState;

const SRGB: vk::ColorSpaceKHR = vk::ColorSpaceKHR::SRGB_NONLINEAR;

fn invalid<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::InvalidArgument(what))
}

fn unsupported<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::Unsupported(what))
}

fn target() -> SurfaceTarget {
    SurfaceTarget::win32(0x1234, 0x5678)
}

fn desc(width: u32, height: u32, format: Format) -> SwapchainDesc {
    SwapchainDesc::new(target(), width, height, format)
}

fn surface_format(format: vk::Format) -> vk::SurfaceFormatKHR {
    vk::SurfaceFormatKHR {
        format,
        color_space: SRGB,
    }
}

/// A Win32 window's surface: the extent is the client area at every bound,
/// two to eight images, opaque or inherited alpha, colour and copy usages.
fn win32_caps(width: u32, height: u32) -> vk::SurfaceCapabilitiesKHR {
    let extent = vk::Extent2D { width, height };
    vk::SurfaceCapabilitiesKHR {
        min_image_count: 2,
        max_image_count: 8,
        current_extent: extent,
        min_image_extent: extent,
        max_image_extent: extent,
        max_image_array_layers: 1,
        supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY,
        current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
        supported_composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE
            | vk::CompositeAlphaFlagsKHR::INHERIT,
        supported_usage_flags: vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED,
    }
}

const ALL_FEATURES: vk::FormatFeatureFlags = vk::FormatFeatureFlags::from_raw(
    vk::FormatFeatureFlags::COLOR_ATTACHMENT.as_raw()
        | vk::FormatFeatureFlags::TRANSFER_SRC.as_raw()
        | vk::FormatFeatureFlags::TRANSFER_DST.as_raw(),
);

/// The formats MoltenVK 1.4.x offers for a `CAMetalLayer` surface, each in
/// the sRGB colour space.
fn moltenvk_formats() -> Vec<vk::SurfaceFormatKHR> {
    use vk::Format as V;
    [
        V::B8G8R8A8_UNORM,
        V::B8G8R8A8_SRGB,
        V::R16G16B16A16_SFLOAT,
        V::A2B10G10R10_UNORM_PACK32,
    ]
    .into_iter()
    .map(surface_format)
    .collect()
}

/// MoltenVK advertises FIFO always and IMMEDIATE where Metal supports it; it
/// has no MAILBOX mode.
const MOLTENVK_MODES: [vk::PresentModeKHR; 2] =
    [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE];

/// A `CAMetalLayer` surface's capabilities: the natural drawable extent,
/// Metal's image-count bounds (2..=3), a 1..=16384 extent clamp and the
/// composite/usage flags MoltenVK reports.
fn moltenvk_caps(extent: vk::Extent2D) -> vk::SurfaceCapabilitiesKHR {
    vk::SurfaceCapabilitiesKHR {
        min_image_count: 2,
        max_image_count: 3,
        current_extent: extent,
        min_image_extent: vk::Extent2D {
            width: 1,
            height: 1,
        },
        max_image_extent: vk::Extent2D {
            width: 16384,
            height: 16384,
        },
        max_image_array_layers: 1,
        supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY,
        current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
        supported_composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE
            | vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED
            | vk::CompositeAlphaFlagsKHR::INHERIT,
        supported_usage_flags: vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED,
    }
}

#[test]
fn descriptions_are_refused_in_the_mocks_order_and_words() {
    let good = desc(320, 200, Format::B8G8R8A8Unorm);
    let cases = [
        (good, Ok(())),
        (
            desc(0, 200, Format::B8G8R8A8Unorm),
            invalid("zero swapchain extent"),
        ),
        (
            desc(320, 0, Format::B8G8R8A8Unorm),
            invalid("zero swapchain extent"),
        ),
        (good.with_images(1), invalid("swapchain needs two images")),
        (good.with_images(0), invalid("swapchain needs two images")),
        (
            desc(320, 200, Format::D32Float),
            invalid("swapchain format is not colour"),
        ),
        (
            desc(320, 200, Format::D24UnormS8Uint),
            invalid("swapchain format is not colour"),
        ),
        // The extent before the count, the count before the format.
        (
            desc(0, 0, Format::D16Unorm).with_images(1),
            invalid("zero swapchain extent"),
        ),
        (
            desc(320, 200, Format::D16Unorm).with_images(1),
            invalid("swapchain needs two images"),
        ),
        // A colour format the surface may not offer still passes here; the
        // surface decides (`formats_are_the_request_or_its_family`).
        (desc(320, 200, Format::R32Uint), Ok(())),
    ];
    let mock = MockHost::new();
    for (desc, expected) in cases {
        assert_eq!(check_swapchain_desc(&desc), expected, "{desc:?}");
        let created = mock.create_swapchain(&desc);
        assert_eq!(created.map(|_| ()), expected, "MockHost on {desc:?}");
    }
}

#[test]
fn formats_are_the_request_or_its_family() {
    use vk::Format as V;
    let windows = [
        surface_format(V::B8G8R8A8_UNORM),
        surface_format(V::B8G8R8A8_SRGB),
    ];
    let choose = |format, offered: &[vk::SurfaceFormatKHR]| {
        choose_format(format, offered).map(|(chosen, surface)| (chosen, surface.format))
    };
    // The request itself, in whatever order the surface lists it.
    assert_eq!(
        choose(Format::B8G8R8A8Unorm, &windows),
        Ok((Format::B8G8R8A8Unorm, V::B8G8R8A8_UNORM))
    );
    assert_eq!(
        choose(Format::B8G8R8A8UnormSrgb, &windows),
        Ok((Format::B8G8R8A8UnormSrgb, V::B8G8R8A8_SRGB))
    );
    let reversed = [windows[1], windows[0]];
    assert_eq!(
        choose(Format::B8G8R8A8Unorm, &reversed),
        Ok((Format::B8G8R8A8Unorm, V::B8G8R8A8_UNORM))
    );
    // The other channel order keeps the transfer function.
    assert_eq!(
        choose(Format::R8G8B8A8Unorm, &windows),
        Ok((Format::B8G8R8A8Unorm, V::B8G8R8A8_UNORM))
    );
    assert_eq!(
        choose(Format::R8G8B8A8UnormSrgb, &windows),
        Ok((Format::B8G8R8A8UnormSrgb, V::B8G8R8A8_SRGB))
    );
    // Then the other transfer function in the same order, then the last
    // member of the family.
    let linear_bgra = [surface_format(V::B8G8R8A8_UNORM)];
    assert_eq!(
        choose(Format::B8G8R8A8UnormSrgb, &linear_bgra),
        Ok((Format::B8G8R8A8Unorm, V::B8G8R8A8_UNORM))
    );
    assert_eq!(
        choose(Format::R8G8B8A8UnormSrgb, &linear_bgra),
        Ok((Format::B8G8R8A8Unorm, V::B8G8R8A8_UNORM))
    );
    let both_orders = [
        surface_format(V::R8G8B8A8_SRGB),
        surface_format(V::B8G8R8A8_UNORM),
    ];
    assert_eq!(
        choose(Format::B8G8R8A8UnormSrgb, &both_orders),
        Ok((Format::R8G8B8A8UnormSrgb, V::R8G8B8A8_SRGB))
    );
    // Another colour space is not the format asked for.
    let hdr = [vk::SurfaceFormatKHR {
        format: V::B8G8R8A8_UNORM,
        color_space: vk::ColorSpaceKHR::HDR10_ST2084_EXT,
    }];
    assert_eq!(
        choose(Format::B8G8R8A8Unorm, &hdr),
        unsupported("swapchain format")
    );
    // A format outside the 8-bit family accepts only itself.
    assert_eq!(
        choose(Format::R32Uint, &windows),
        unsupported("swapchain format")
    );
    assert_eq!(
        choose(Format::R16G16B16A16Float, &windows),
        unsupported("swapchain format")
    );
    let half = [surface_format(V::R16G16B16A16_SFLOAT)];
    assert_eq!(
        choose(Format::R16G16B16A16Float, &half),
        Ok((Format::R16G16B16A16Float, V::R16G16B16A16_SFLOAT))
    );
    assert_eq!(
        choose(Format::B8G8R8A8Unorm, &[]),
        unsupported("swapchain format")
    );
}

#[test]
fn present_modes_need_the_surface_except_fifo() {
    use vk::PresentModeKHR as M;
    assert_eq!(choose_present_mode(PresentMode::Fifo, &[]), Ok(M::FIFO));
    assert_eq!(
        choose_present_mode(PresentMode::Mailbox, &[M::FIFO]),
        unsupported("present mode")
    );
    assert_eq!(
        choose_present_mode(PresentMode::Immediate, &[M::FIFO, M::MAILBOX]),
        unsupported("present mode")
    );
    assert_eq!(
        choose_present_mode(PresentMode::Immediate, &[M::FIFO, M::IMMEDIATE]),
        Ok(M::IMMEDIATE)
    );
    assert_eq!(
        choose_present_mode(PresentMode::Mailbox, &[M::MAILBOX]),
        Ok(M::MAILBOX)
    );
}

#[test]
fn image_counts_stay_inside_the_surface() {
    let caps = win32_caps(320, 200);
    assert_eq!(choose_image_count(2, &caps), Ok(2));
    assert_eq!(choose_image_count(8, &caps), Ok(8));
    assert_eq!(
        choose_image_count(9, &caps),
        unsupported("swapchain image count")
    );
    // Below the surface's minimum asks for the minimum; Vulkan may make more.
    let three = vk::SurfaceCapabilitiesKHR {
        min_image_count: 3,
        ..caps
    };
    assert_eq!(choose_image_count(2, &three), Ok(3));
    // A maximum of 0 means none.
    let unbounded = vk::SurfaceCapabilitiesKHR {
        max_image_count: 0,
        ..caps
    };
    assert_eq!(choose_image_count(64, &unbounded), Ok(64));
}

#[test]
fn extents_clamp_to_the_surface_and_a_minimised_one_is_out_of_date() {
    let extent = |width, height| vk::Extent2D { width, height };
    // Win32: every bound is the client area, so it wins.
    let window = win32_caps(320, 200);
    assert_eq!(choose_extent(320, 200, &window), Ok(extent(320, 200)));
    assert_eq!(choose_extent(640, 400, &window), Ok(extent(320, 200)));
    assert_eq!(choose_extent(1, 1, &window), Ok(extent(320, 200)));
    // A surface whose size the swapchain sets clamps each axis.
    let free = vk::SurfaceCapabilitiesKHR {
        current_extent: extent(u32::MAX, u32::MAX),
        min_image_extent: extent(1, 1),
        max_image_extent: extent(4096, 4096),
        ..window
    };
    assert_eq!(choose_extent(640, 400, &free), Ok(extent(640, 400)));
    assert_eq!(choose_extent(8000, 1, &free), Ok(extent(4096, 1)));
    // A minimised window has no area.
    let minimised = win32_caps(0, 0);
    assert_eq!(
        choose_extent(320, 200, &minimised),
        Err(GpuError::OutOfDate)
    );
    let flat = vk::SurfaceCapabilitiesKHR {
        min_image_extent: extent(0, 0),
        max_image_extent: extent(320, 0),
        ..window
    };
    assert_eq!(choose_extent(320, 200, &flat), Err(GpuError::OutOfDate));
    // Bounds that cross do not panic; the maximum wins.
    let crossed = vk::SurfaceCapabilitiesKHR {
        min_image_extent: extent(500, 500),
        max_image_extent: extent(400, 400),
        ..window
    };
    assert_eq!(choose_extent(10, 10, &crossed), Ok(extent(400, 400)));
}

#[test]
fn composite_alpha_prefers_opaque() {
    use vk::CompositeAlphaFlagsKHR as A;
    assert_eq!(choose_alpha(A::OPAQUE | A::INHERIT), Ok(A::OPAQUE));
    assert_eq!(choose_alpha(A::INHERIT | A::PRE_MULTIPLIED), Ok(A::INHERIT));
    assert_eq!(choose_alpha(A::POST_MULTIPLIED), Ok(A::POST_MULTIPLIED));
    assert_eq!(choose_alpha(A::empty()), unsupported("composite alpha"));
}

#[test]
fn usage_is_the_attachment_plus_the_copies_surface_and_format_allow() {
    use vk::FormatFeatureFlags as F;
    use vk::ImageUsageFlags as U;
    let all = U::COLOR_ATTACHMENT | U::TRANSFER_SRC | U::TRANSFER_DST;
    let (usage, texture) = choose_usage(all | U::STORAGE, ALL_FEATURES).unwrap();
    // Storage and sampling are never asked for.
    assert_eq!(usage, all);
    assert_eq!(texture, TextureUsage::RENDER_TARGET);
    let (usage, texture) = choose_usage(U::COLOR_ATTACHMENT, ALL_FEATURES).unwrap();
    assert_eq!(usage, U::COLOR_ATTACHMENT);
    assert_eq!(
        texture,
        TextureUsage {
            render_target: true,
            ..TextureUsage::NONE
        }
    );
    // A copy the format cannot do is dropped, not requested.
    let (usage, texture) = choose_usage(all, F::COLOR_ATTACHMENT | F::TRANSFER_DST).unwrap();
    assert_eq!(usage, U::COLOR_ATTACHMENT | U::TRANSFER_DST);
    assert!(!texture.copy_source && texture.copy_dest && texture.render_target);
    assert_eq!(
        choose_usage(U::TRANSFER_SRC, ALL_FEATURES),
        unsupported("swapchain usage")
    );
    assert_eq!(
        choose_usage(all, F::TRANSFER_SRC | F::TRANSFER_DST),
        unsupported("swapchain usage")
    );
}

#[test]
fn a_plan_refuses_in_order_and_fills_every_field() {
    use vk::Format as V;
    let formats = [surface_format(V::B8G8R8A8_UNORM)];
    let modes = [vk::PresentModeKHR::FIFO];
    let window = win32_caps(320, 200);
    let surface = |caps| Surface {
        caps,
        formats: &formats,
        modes: &modes,
    };
    let features = |_| ALL_FEATURES;
    let good = desc(640, 400, Format::B8G8R8A8Unorm).with_images(3);
    let planned = plan(&good, good.width, good.height, &surface(window), features).unwrap();
    assert_eq!(planned.format, Format::B8G8R8A8Unorm);
    assert_eq!(planned.surface_format, formats[0]);
    // The window's extent, not the request's.
    assert_eq!(
        planned.extent,
        vk::Extent2D {
            width: 320,
            height: 200
        }
    );
    assert_eq!(planned.min_images, 3);
    assert_eq!(planned.present_mode, vk::PresentModeKHR::FIFO);
    assert_eq!(planned.alpha, vk::CompositeAlphaFlagsKHR::OPAQUE);
    assert_eq!(planned.transform, window.current_transform);
    assert_eq!(planned.texture_usage, TextureUsage::RENDER_TARGET);
    let info = created_info(&planned, 3);
    assert_eq!(
        info,
        SwapchainInfo {
            width: 320,
            height: 200,
            format: Format::B8G8R8A8Unorm,
            image_count: 3,
            generation: 0,
        }
    );

    // Format, then present mode, then image count, then extent, then alpha.
    let check = |desc: SwapchainDesc, caps| plan(&desc, 320, 200, &surface(caps), features);
    let bad_format = desc(320, 200, Format::R32Uint);
    let mailbox = good.with_present_mode(PresentMode::Mailbox);
    assert_eq!(
        check(bad_format.with_present_mode(PresentMode::Mailbox), window).map(|_| ()),
        unsupported("swapchain format")
    );
    assert_eq!(
        check(mailbox.with_images(9), window).map(|_| ()),
        unsupported("present mode")
    );
    let minimised = win32_caps(0, 0);
    assert_eq!(
        check(good.with_images(9), minimised).map(|_| ()),
        unsupported("swapchain image count")
    );
    let minimised_no_alpha = vk::SurfaceCapabilitiesKHR {
        supported_composite_alpha: vk::CompositeAlphaFlagsKHR::empty(),
        ..minimised
    };
    assert_eq!(
        check(good, minimised_no_alpha).map(|_| ()),
        Err(GpuError::OutOfDate)
    );
    let no_alpha_no_usage = vk::SurfaceCapabilitiesKHR {
        supported_composite_alpha: vk::CompositeAlphaFlagsKHR::empty(),
        supported_usage_flags: vk::ImageUsageFlags::empty(),
        ..window
    };
    assert_eq!(
        check(good, no_alpha_no_usage).map(|_| ()),
        unsupported("composite alpha")
    );
    let no_usage = vk::SurfaceCapabilitiesKHR {
        supported_usage_flags: vk::ImageUsageFlags::TRANSFER_SRC,
        ..window
    };
    assert_eq!(
        check(good, no_usage).map(|_| ()),
        unsupported("swapchain usage")
    );
}

#[test]
fn swapchain_images_are_textures_of_the_swapchains_extent_starting_in_present() {
    let info = SwapchainInfo {
        width: 320,
        height: 200,
        format: Format::B8G8R8A8Unorm,
        image_count: 2,
        generation: 0,
    };
    let image = image_desc(&info, TextureUsage::RENDER_TARGET);
    assert_eq!((image.width, image.height, image.depth), (320, 200, 1));
    assert_eq!(
        (image.mip_levels, image.array_layers, image.sample_count),
        (1, 1, 1)
    );
    assert_eq!(image.format, Format::B8G8R8A8Unorm);
    assert_eq!(image.usage, TextureUsage::RENDER_TARGET);
    assert_eq!(image.memory, MemoryClass::Device);
    assert_eq!(image.initial_state, N::Present);
    // A description the texture rules accept, so views and copies of it are
    // checked like any texture's.
    let features = HostFeatures {
        max_texture_2d: 16384,
        max_texture_3d: 2048,
        max_array_layers: 2048,
        max_mip_levels: 15,
        ..HostFeatures::default()
    };
    assert!(check_texture_desc(&image, &features).is_ok());

    // A view in the image's own format is a render-target view; the sRGB
    // partner passes the texture rule but not the swapchain's, which is not
    // created mutable.
    let id = TextureId::new(0, 0);
    let view = TextureViewDesc::level_zero(id, Format::B8G8R8A8Unorm);
    assert!(check_view(&view, |_| Ok(image), false).is_ok());
    assert_eq!(
        check_swapchain_view(image.format, Format::B8G8R8A8Unorm),
        Ok(())
    );
    let srgb = TextureViewDesc::level_zero(id, Format::B8G8R8A8UnormSrgb);
    assert!(check_view(&srgb, |_| Ok(image), false).is_ok());
    assert_eq!(
        check_swapchain_view(image.format, srgb.format),
        unsupported("swapchain view format")
    );
}

#[test]
fn present_and_common_name_the_present_layout_on_a_swapchain_image() {
    let info = SwapchainInfo {
        width: 8,
        height: 8,
        format: Format::B8G8R8A8Unorm,
        image_count: 2,
        generation: 0,
    };
    let image = image_desc(&info, TextureUsage::RENDER_TARGET);
    let id = TextureId::new(1, 0);
    let whole = SubresourceRange::single(TextureAspect::Color);
    let barrier = |before, after| {
        let checked = check_texture_barrier(&image, id, whole, before, after).unwrap();
        (checked, presentable(checked))
    };
    // A plain texture keeps D3D12's Present = Common (GENERAL); the
    // swapchain image's is PRESENT_SRC_KHR either way.
    let (plain, swapchain) = barrier(N::Present, N::RenderTarget);
    assert_eq!(plain.before, Some(VkState::Common));
    assert_eq!(
        (swapchain.before, swapchain.after),
        (Some(VkState::Present), VkState::RenderTarget)
    );
    let (_, swapchain) = barrier(N::Common, N::RenderTarget);
    assert_eq!(swapchain.before, Some(VkState::Present));
    let (plain, swapchain) = barrier(N::RenderTarget, N::Present);
    assert_eq!(plain.after, VkState::Common);
    assert_eq!(
        (swapchain.before, swapchain.after),
        (Some(VkState::RenderTarget), VkState::Present)
    );
    let (_, swapchain) = barrier(N::CopySource, N::Common);
    assert_eq!(
        (swapchain.before, swapchain.after),
        (Some(VkState::CopySource), VkState::Present)
    );
    // Undefined keeps no layout, and the window and aspect are untouched.
    let (plain, swapchain) = barrier(N::Undefined, N::RenderTarget);
    assert_eq!(swapchain.before, None);
    assert_eq!(
        (swapchain.window, swapchain.aspect),
        (plain.window, plain.aspect)
    );
}

/// A two-image swapchain over `images`, as `create_swapchain` stores it.
fn two_images(images: [TextureId; 2]) -> Swapchain<(), u32> {
    let info = SwapchainInfo {
        width: 320,
        height: 200,
        format: Format::B8G8R8A8Unorm,
        image_count: 2,
        generation: 0,
    };
    let desc = desc(320, 200, Format::B8G8R8A8Unorm);
    Swapchain::new((), desc, info, images.to_vec(), vec![10, 11])
}

#[test]
fn acquire_and_present_follow_the_mocks_rules() {
    // The same script on the model and on MockHost; every refusal matches.
    let mock = MockHost::new();
    let mock_chain = mock
        .create_swapchain(&desc(320, 200, Format::B8G8R8A8Unorm))
        .unwrap();
    let [a, b] = [TextureId::new(4, 0), TextureId::new(5, 0)];
    let mut model = two_images([a, b]);

    // Acquire image 0; it still has to leave UNDEFINED.
    assert_eq!(model.check_acquire(), Ok(Next::Acquire));
    assert_eq!(model.image(0), Ok((a, true)));
    let first = model.acquired(0, false).unwrap();
    assert_eq!(
        first,
        AcquiredImage {
            index: 0,
            texture: a,
            suboptimal: false
        }
    );
    let mock_first = mock.acquire_next_image(mock_chain, None).unwrap();
    assert_eq!(model.image(0), Ok((a, false)));
    assert_eq!(model.image(2), Err(GpuError::OutOfRange));

    // One image at a time.
    let held = GpuError::InvalidArgument("an image is still acquired");
    assert_eq!(model.check_acquire(), Err(held));
    assert_eq!(mock.acquire_next_image(mock_chain, None), Err(held));

    // An image this swapchain did not hand out, then one not held.
    let foreign = AcquiredImage {
        texture: TextureId::new(9, 0),
        ..first
    };
    let not_here = GpuError::InvalidArgument("image was not acquired here");
    assert_eq!(model.check_present(foreign), Err(not_here));
    let mock_foreign = AcquiredImage {
        texture: TextureId::new(99, 0),
        ..mock_first
    };
    assert_eq!(mock.present(mock_chain, mock_foreign), Err(not_here));
    let out_of_range = AcquiredImage { index: 2, ..first };
    assert_eq!(model.check_present(out_of_range), Err(not_here));
    let swapped = AcquiredImage {
        index: 1,
        texture: a,
        ..first
    };
    assert_eq!(model.check_present(swapped), Err(not_here));
    let other = AcquiredImage {
        index: 1,
        texture: b,
        suboptimal: false,
    };
    assert_eq!(
        model.check_present(other),
        invalid("image is not currently acquired")
    );

    // Present the held one; presenting it twice is not a second acquire.
    assert_eq!(model.check_present(first), Ok(()));
    model.presented();
    assert_eq!(
        mock.present(mock_chain, mock_first),
        Ok(PresentResult::default())
    );
    let twice = GpuError::InvalidArgument("image is not currently acquired");
    assert_eq!(model.check_present(first), Err(twice));
    assert_eq!(mock.present(mock_chain, mock_first), Err(twice));
    assert_eq!(model.check_acquire(), Ok(Next::Acquire));

    // Minimised: the generation and ids stay, acquire and present are out of
    // date, on both.
    let second = model.acquired(1, true).unwrap();
    assert!(second.suboptimal);
    let mock_second = mock.acquire_next_image(mock_chain, None).unwrap();
    let minimised = model.minimise();
    let mock_minimised = mock.resize_swapchain(mock_chain, 0, 0).unwrap();
    assert!(minimised.is_empty() && mock_minimised.is_empty());
    assert_eq!(minimised.generation, mock_minimised.generation);
    assert_eq!(model.images, [a, b]);
    assert_eq!(model.check_acquire(), Err(GpuError::OutOfDate));
    assert_eq!(model.check_present(second), Err(GpuError::OutOfDate));
    assert_eq!(
        mock.acquire_next_image(mock_chain, None),
        Err(GpuError::OutOfDate)
    );
    assert_eq!(
        mock.present(mock_chain, mock_second),
        Err(GpuError::OutOfDate)
    );
}

#[test]
fn a_resize_mints_new_ids_and_the_old_ones_name_nothing() {
    let mut table: TextureTable<&str, &str> = TextureTable::new();
    let info = SwapchainInfo {
        width: 320,
        height: 200,
        format: Format::B8G8R8A8Unorm,
        image_count: 2,
        generation: 0,
    };
    let image = image_desc(&info, TextureUsage::RENDER_TARGET);
    let a = table.insert_swapchain_image(image, "a");
    let b = table.insert_swapchain_image(image, "b");
    let view_desc = TextureViewDesc::level_zero(a, Format::B8G8R8A8Unorm);
    let view = table.insert_view(view_desc, "view of a");
    let mut chain = two_images([a, b]);
    chain.acquired(0, false).unwrap();

    // `destroy_texture` on a swapchain image changes nothing: the image and
    // its view stay.
    assert_eq!(table.destroy(a, u64::MAX), (None, vec![]));
    assert_eq!(table.desc(a), Ok(image));
    assert_eq!(table.view_texture(view), Ok(a));
    assert!(table.get(a).unwrap().swapchain);
    // A texture the caller created is still the caller's.
    let owned = table.insert(image, "owned", 0);
    assert!(!table.get(owned).unwrap().swapchain);
    assert_eq!(table.destroy(owned, 0), (Some("owned"), vec![]));

    // A list that recorded image `a` before the resize.
    let mut lists: Commands<&str, &str> = Commands::new();
    let list = lists.create_list("pool", CommandListKind::Graphics);
    lists.begun(list, None);
    lists.uses(list, &[Used::Texture(a), Used::View(view)]);

    // The resize: new ids at the new extent, generation 1, nothing acquired,
    // every image back in UNDEFINED.
    let resized = SwapchainInfo {
        width: 400,
        height: 250,
        ..info
    };
    let new_image = image_desc(&resized, TextureUsage::RENDER_TARGET);
    let c = table.insert_swapchain_image(new_image, "c");
    let d = table.insert_swapchain_image(new_image, "d");
    let e = table.insert_swapchain_image(new_image, "e");
    let (old, old_rendered) = chain.replace(
        (400, 250),
        Format::B8G8R8A8Unorm,
        vec![c, d, e],
        vec![20, 21, 22],
    );
    assert_eq!(old, [a, b]);
    assert_eq!(old_rendered, [10, 11]);
    assert_eq!(
        chain.info,
        SwapchainInfo {
            width: 400,
            height: 250,
            format: Format::B8G8R8A8Unorm,
            image_count: 3,
            generation: 1,
        }
    );
    assert_eq!(chain.acquired, None);
    assert_eq!(chain.ready, [false, false, false]);
    assert_eq!(chain.image(2), Ok((e, true)));

    // The host releases the old ids with their views; they name nothing now,
    // and a second release is a no-op.
    assert_eq!(
        table.release_swapchain_image(a),
        (Some("a"), vec!["view of a"])
    );
    assert_eq!(table.release_swapchain_image(b), (Some("b"), vec![]));
    assert_eq!(table.release_swapchain_image(a), (None, vec![]));
    for stale in [a, b] {
        assert_eq!(table.desc(stale), Err(GpuError::InvalidHandle));
    }
    assert_eq!(table.view_texture(view), Err(GpuError::InvalidHandle));
    assert_eq!(
        table.desc(c).map(|desc| (desc.width, desc.height)),
        Ok((400, 250))
    );
    // The list that recorded the old image cannot go on.
    let live = |used| match used {
        Used::Texture(texture) => table.desc(texture).is_ok(),
        Used::View(view) => table.view_texture(view).is_ok(),
        _ => true,
    };
    assert_eq!(lists.recording(list, live), Err(GpuError::InvalidHandle));
    // Presenting an old image is refused.
    let stale = AcquiredImage {
        index: 0,
        texture: a,
        suboptimal: false,
    };
    assert_eq!(
        chain.check_present(stale),
        invalid("image was not acquired here")
    );

    // The generation wraps instead of overflowing.
    chain.info.generation = u32::MAX;
    chain.replace(
        (400, 250),
        Format::B8G8R8A8Unorm,
        vec![c, d, e],
        vec![30, 31, 32],
    );
    assert_eq!(chain.info.generation, 0);
}

#[test]
fn driver_results_map_to_the_neutral_errors() {
    use vk::Result as R;
    assert_eq!(acquire_outcome(Ok((1, false))), Ok((1, false)));
    assert_eq!(acquire_outcome(Ok((0, true))), Ok((0, true)));
    assert_eq!(
        acquire_outcome(Err(R::ERROR_OUT_OF_DATE_KHR)),
        Err(GpuError::OutOfDate)
    );
    assert_eq!(
        acquire_outcome(Err(R::ERROR_SURFACE_LOST_KHR)),
        Err(GpuError::SurfaceLost)
    );
    assert_eq!(acquire_outcome(Err(R::TIMEOUT)), Err(GpuError::Timeout));
    assert_eq!(acquire_outcome(Err(R::NOT_READY)), Err(GpuError::Timeout));
    assert_eq!(
        acquire_outcome(Err(R::ERROR_DEVICE_LOST)),
        Err(GpuError::DeviceLost)
    );
    assert_eq!(
        acquire_outcome(Err(R::ERROR_OUT_OF_HOST_MEMORY)),
        Err(GpuError::OutOfMemory)
    );

    let presented = |out_of_date, suboptimal| {
        Ok(PresentResult {
            out_of_date,
            suboptimal,
        })
    };
    assert_eq!(present_outcome(Ok(false)), (presented(false, false), true));
    assert_eq!(present_outcome(Ok(true)), (presented(false, true), true));
    // Out of date and lost surfaces still consume the present.
    assert_eq!(
        present_outcome(Err(R::ERROR_OUT_OF_DATE_KHR)),
        (presented(true, false), true)
    );
    assert_eq!(
        present_outcome(Err(R::ERROR_SURFACE_LOST_KHR)),
        (Err(GpuError::SurfaceLost), true)
    );
    assert_eq!(
        present_outcome(Err(R::ERROR_DEVICE_LOST)),
        (Err(GpuError::DeviceLost), true)
    );
    // A present that was never enqueued leaves the image acquired.
    assert_eq!(
        present_outcome(Err(R::ERROR_OUT_OF_DEVICE_MEMORY)),
        (Err(GpuError::OutOfMemory), false)
    );
}

#[test]
fn acquire_semaphores_return_once_their_wait_completes() {
    let mut pool: Pool<u32> = Pool::new();
    assert_eq!(pool.take(0), None);
    // Waited on by host-timeline submission 5.
    pool.give(1, 5);
    assert_eq!(pool.take(4), None);
    assert_eq!(pool.take(5), Some(1));
    assert_eq!(pool.take(u64::MAX), None);
    // A failed acquire never signalled it: free at once.
    pool.give(2, 0);
    assert_eq!(pool.take(0), Some(2));
    pool.give(3, 7);
    pool.give(4, 6);
    assert_eq!(pool.take(6), Some(4));
    assert_eq!(pool.drain(), [3]);
    assert_eq!(pool.take(u64::MAX), None);
}

/// A driver for `swapchain::acquire`: it hands out images in turn, counts
/// the ones it holds as acquired, and fails the next `fail_waits` host
/// submissions.
#[derive(Default)]
struct Driver {
    /// `vkAcquireNextImageKHR` calls that handed out an image.
    acquires: u32,
    /// Images the driver counts as acquired and not yet presented.
    held: u32,
    next: u32,
    fail_waits: u32,
    /// `(index, fresh)` of every host submission that succeeded.
    waited: Vec<(u32, bool)>,
    /// Hand out an index past the swapchain's, as a broken driver might.
    bogus_index: bool,
}

fn driver_acquire(driver: &mut Driver) -> GpuResult<Pending<u32>> {
    driver.acquires += 1;
    driver.held += 1;
    let index = if driver.bogus_index { 7 } else { driver.next };
    driver.next = (driver.next + 1) % 2;
    Ok(Pending {
        index,
        semaphore: 100 + driver.acquires,
        suboptimal: driver.acquires == 1,
    })
}

fn driver_wait(driver: &mut Driver, pending: &Pending<u32>, fresh: bool) -> GpuResult<()> {
    if driver.fail_waits > 0 {
        driver.fail_waits -= 1;
        return Err(GpuError::OutOfMemory);
    }
    driver.waited.push((pending.index, fresh));
    Ok(())
}

fn driven<P>(payload: P, images: [TextureId; 2]) -> Swapchain<P, u32> {
    let chain = two_images(images);
    Swapchain::new(
        payload,
        chain.desc,
        chain.info,
        images.to_vec(),
        vec![10, 11],
    )
}

#[test]
fn a_failed_acquire_submission_keeps_the_image_pending_and_never_acquires_another() {
    let [a, b] = [TextureId::new(4, 0), TextureId::new(5, 0)];
    let driver = Driver {
        fail_waits: 2,
        ..Driver::default()
    };
    let mut chain = driven(driver, [a, b]);
    let first = Pending {
        index: 0,
        semaphore: 101,
        suboptimal: true,
    };
    // The driver hands out image 0 and its host submission fails, twice.
    // The retry finishes the same image; the driver is asked only once.
    for _ in 0..2 {
        assert_eq!(
            acquire(&mut chain, driver_acquire, driver_wait),
            Err(GpuError::OutOfMemory)
        );
        assert_eq!((chain.payload.acquires, chain.payload.held), (1, 1));
        assert_eq!(chain.pending, Some(first));
        assert_eq!(chain.check_acquire(), Ok(Next::Finish(first)));
        assert_eq!(chain.acquired, None);
    }
    // The caller holds nothing it could present.
    let image_0 = AcquiredImage {
        index: 0,
        texture: a,
        suboptimal: true,
    };
    assert_eq!(
        chain.check_present(image_0),
        invalid("image is not currently acquired")
    );
    // The third try finishes it; the image still owed its first transition.
    assert_eq!(
        acquire(&mut chain, driver_acquire, driver_wait),
        Ok(image_0)
    );
    assert_eq!(chain.payload.waited, [(0, true)]);
    assert_eq!((chain.payload.acquires, chain.payload.held), (1, 1));
    assert_eq!(chain.pending, None);
    assert_eq!(chain.image(0), Ok((a, false)));
    // Held: refused before the driver is asked.
    assert_eq!(
        acquire(&mut chain, driver_acquire, driver_wait),
        invalid("an image is still acquired")
    );
    assert_eq!(chain.payload.acquires, 1);
    // Presented, the next acquire asks the driver for image 1.
    chain.presented();
    chain.payload.held -= 1;
    let next = acquire(&mut chain, driver_acquire, driver_wait).unwrap();
    assert_eq!((next.index, next.texture, next.suboptimal), (1, b, false));
    assert_eq!(chain.payload.acquires, 2);
    assert_eq!(chain.payload.held, 1, "the driver never held two images");
    assert_eq!(chain.payload.waited, [(0, true), (1, true)]);

    // A driver refusal hands out no image, so nothing is pending.
    let mut refused = driven(Driver::default(), [a, b]);
    let out_of_date = |_: &mut Driver| -> GpuResult<Pending<u32>> { Err(GpuError::OutOfDate) };
    assert_eq!(
        acquire(&mut refused, out_of_date, driver_wait),
        Err(GpuError::OutOfDate)
    );
    assert_eq!(refused.pending, None);
    assert_eq!(refused.check_acquire(), Ok(Next::Acquire));
}

#[test]
fn a_pending_image_survives_a_minimise_and_a_resize_drops_it() {
    let [a, b] = [TextureId::new(4, 0), TextureId::new(5, 0)];
    let driver = Driver {
        bogus_index: true,
        ..Driver::default()
    };
    let mut chain = driven(driver, [a, b]);
    // An index outside the swapchain: the driver holds it, so it is kept
    // pending and never re-acquired.
    for _ in 0..2 {
        assert_eq!(
            acquire(&mut chain, driver_acquire, driver_wait),
            Err(GpuError::OutOfRange)
        );
        assert_eq!(chain.payload.acquires, 1);
    }
    let stranded = Pending {
        index: 7,
        semaphore: 101,
        suboptimal: true,
    };
    assert_eq!(chain.pending, Some(stranded));
    // Minimised: still pending, and acquire is out of date first.
    chain.minimise();
    assert_eq!(chain.check_acquire(), Err(GpuError::OutOfDate));
    assert_eq!(chain.pending, Some(stranded));
    // A resize recreates the chain: the image went with the old one, and its
    // semaphore, which nothing will wait on, joins the orphans.
    let c = TextureId::new(6, 0);
    let (old, old_rendered) = chain.replace((320, 200), Format::B8G8R8A8Unorm, vec![c], vec![20]);
    assert_eq!((old, old_rendered), (vec![a, b], vec![10, 11]));
    assert_eq!(chain.pending, None);
    assert_eq!(chain.orphans, [101]);
    assert_eq!(chain.check_acquire(), Ok(Next::Acquire));
    // Teardown releases every semaphore once: in service, orphaned, pending.
    chain.stranded(Pending {
        index: 0,
        semaphore: 102,
        suboptimal: false,
    });
    assert_eq!(chain.take_semaphores(), [20, 101, 102]);
    assert_eq!(chain.take_semaphores(), Vec::<u32>::new());
}

/// A queue for `swapchain::present`: binary semaphores signalled and not yet
/// waited on, and scripted present results. Only a failure to enqueue skips
/// the present's wait, as in Vulkan.
#[derive(Default)]
struct Queue {
    unwaited: Vec<u32>,
    signals: u32,
    script: Vec<Result<bool, vk::Result>>,
}

fn queue_signal(queue: &mut Queue, semaphore: u32) -> GpuResult<()> {
    assert!(
        !queue.unwaited.contains(&semaphore),
        "semaphore {semaphore} signalled again with no wait in between"
    );
    queue.unwaited.push(semaphore);
    queue.signals += 1;
    Ok(())
}

fn queue_present(queue: &mut Queue, semaphore: u32) -> Result<bool, vk::Result> {
    let result = if queue.script.is_empty() {
        Ok(false)
    } else {
        queue.script.remove(0)
    };
    let enqueued = !matches!(
        result,
        Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
    );
    if enqueued {
        queue.unwaited.retain(|&waiting| waiting != semaphore);
    }
    result
}

fn in_service() -> GpuResult<u32> {
    panic!("a semaphore in service is not replaced")
}

#[test]
fn a_present_that_never_enqueued_never_signals_its_semaphore_again() {
    let [a, b] = [TextureId::new(4, 0), TextureId::new(5, 0)];
    let queue = Queue {
        script: vec![Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)],
        ..Queue::default()
    };
    let mut chain = driven(queue, [a, b]);
    let image = chain.acquired(0, false).unwrap();

    // Signalled, then the present fails to enqueue: semaphore 10 is spent
    // and the caller still holds the image.
    assert_eq!(
        present(&mut chain, image, in_service, queue_signal, queue_present),
        Err(GpuError::OutOfMemory)
    );
    assert_eq!(chain.payload.signals, 1);
    assert_eq!(chain.payload.unwaited, [10]);
    assert_eq!(chain.orphans, [10]);
    assert_eq!(chain.check_present(image), Ok(()));
    // No replacement can be made: nothing is signalled, and 10 stays out.
    let no_memory = || -> GpuResult<u32> { Err(GpuError::OutOfMemory) };
    for _ in 0..2 {
        assert_eq!(
            present(&mut chain, image, no_memory, queue_signal, queue_present),
            Err(GpuError::OutOfMemory)
        );
        assert_eq!(chain.payload.signals, 1);
    }
    // A failed signal submission signals nothing and spends nothing.
    let replaced = || -> GpuResult<u32> { Ok(20) };
    let no_submit = |_: &mut Queue, _: u32| -> GpuResult<()> { Err(GpuError::OutOfMemory) };
    assert_eq!(
        present(&mut chain, image, replaced, no_submit, queue_present),
        Err(GpuError::OutOfMemory)
    );
    assert_eq!(chain.orphans, [10]);
    // The retry signals the replacement and presents.
    assert_eq!(
        present(&mut chain, image, in_service, queue_signal, queue_present),
        Ok(PresentResult::default())
    );
    assert_eq!(chain.payload.signals, 2);
    assert_eq!(chain.acquired, None);
    // Only the orphan is left signalled; 20 is in service for image 0.
    assert_eq!(chain.payload.unwaited, [10]);
    let image = chain.acquired(0, false).unwrap();
    chain.payload.script = vec![Err(vk::Result::ERROR_OUT_OF_DATE_KHR)];
    // An out-of-date present still waits, so its semaphore stays in service.
    assert_eq!(
        present(&mut chain, image, in_service, queue_signal, queue_present),
        Ok(PresentResult {
            out_of_date: true,
            suboptimal: false
        })
    );
    assert_eq!(chain.payload.signals, 3);
    assert_eq!(chain.orphans, [10]);
    assert_eq!(chain.take_semaphores(), [20, 11, 10]);
}

#[test]
fn present_semaphores_are_replaced_only_when_spent() {
    let mut rendered = Rendered::new(vec![10, 11]);
    assert_eq!(rendered.ready(0, in_service), Ok(10));
    assert_eq!(rendered.ready(1, in_service), Ok(11));
    assert_eq!(rendered.ready(2, in_service), Err(GpuError::OutOfRange));
    assert_eq!(rendered.spent(2), None);
    // Spent: taken out of service once, then the slot is empty.
    assert_eq!(rendered.spent(0), Some(10));
    assert_eq!(rendered.spent(0), None);
    assert_eq!(
        rendered.ready(0, || Err(GpuError::OutOfMemory)),
        Err(GpuError::OutOfMemory)
    );
    assert_eq!(rendered.ready(0, || Ok(20)), Ok(20));
    assert_eq!(rendered.ready(0, in_service), Ok(20));
    // A resize hands back what is still in service.
    assert_eq!(rendered.spent(1), Some(11));
    assert_eq!(rendered.replace(vec![30, 31, 32]), [20]);
    assert_eq!(rendered.drain(), [30, 31, 32]);
    assert_eq!(rendered.ready(0, in_service), Err(GpuError::OutOfRange));
}

#[test]
fn moltenvk_surface_plans_a_backing_pixel_swapchain() {
    let formats = moltenvk_formats();
    let extent = vk::Extent2D {
        width: 640,
        height: 360,
    };
    let caps = moltenvk_caps(extent);
    let surface = Surface {
        caps,
        formats: &formats,
        modes: &MOLTENVK_MODES,
    };
    let features = |_| ALL_FEATURES;
    let desc = SwapchainDesc::new(
        SurfaceTarget::metal_layer(0x1000),
        640,
        360,
        Format::B8G8R8A8Unorm,
    );
    let planned = plan(&desc, 640, 360, &surface, features).unwrap();
    // The requested B8G8R8A8Unorm is offered directly, in the sRGB space.
    assert_eq!(planned.format, Format::B8G8R8A8Unorm);
    assert_eq!(
        planned.surface_format,
        vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: SRGB,
        }
    );
    // Swapchain extents are backing pixels: equal to the requested drawable.
    assert_eq!(planned.extent, extent);
    assert_eq!(planned.min_images, 2);
    assert_eq!(planned.present_mode, vk::PresentModeKHR::FIFO);
    assert_eq!(planned.alpha, vk::CompositeAlphaFlagsKHR::OPAQUE);
    assert_eq!(planned.transform, caps.current_transform);
    let (usage, texture_usage) = choose_usage(caps.supported_usage_flags, ALL_FEATURES).unwrap();
    assert_eq!(
        usage,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
    );
    assert_eq!(planned.usage, usage);
    assert_eq!(
        texture_usage,
        TextureUsage {
            render_target: true,
            copy_source: true,
            copy_dest: true,
            ..TextureUsage::NONE
        }
    );
    let info = created_info(&planned, 2);
    assert_eq!(
        info,
        SwapchainInfo {
            width: 640,
            height: 360,
            format: Format::B8G8R8A8Unorm,
            image_count: 2,
            generation: 0,
        }
    );
    // MoltenVK bounds the image count at 3.
    assert_eq!(choose_image_count(3, &caps), Ok(3));
    assert_eq!(
        choose_image_count(4, &caps),
        unsupported("swapchain image count")
    );
}

#[test]
fn moltenvk_surface_falls_back_channel_order_and_refuses_mailbox() {
    let formats = moltenvk_formats();
    let caps = moltenvk_caps(vk::Extent2D {
        width: 320,
        height: 200,
    });
    let surface = Surface {
        caps,
        formats: &formats,
        modes: &MOLTENVK_MODES,
    };
    let features = |_| ALL_FEATURES;
    let target = SurfaceTarget::metal_layer(0x1000);
    // Requesting R8G8B8A8Unorm plans the offered BGRA8Unorm instead.
    let rgba = SwapchainDesc::new(target, 320, 200, Format::R8G8B8A8Unorm);
    let planned = plan(&rgba, 320, 200, &surface, features).unwrap();
    assert_eq!(planned.format, Format::B8G8R8A8Unorm);
    assert_eq!(planned.surface_format.format, vk::Format::B8G8R8A8_UNORM);
    // Mailbox is refused by name: MoltenVK does not offer it.
    let mailbox = rgba.with_present_mode(PresentMode::Mailbox);
    assert_eq!(
        plan(&mailbox, 320, 200, &surface, features).map(|_| ()),
        unsupported("present mode")
    );
    // FIFO and Immediate are both accepted when the surface offers them.
    let fifo = plan(
        &rgba.with_present_mode(PresentMode::Fifo),
        320,
        200,
        &surface,
        features,
    )
    .unwrap();
    assert_eq!(fifo.present_mode, vk::PresentModeKHR::FIFO);
    let immediate = plan(
        &rgba.with_present_mode(PresentMode::Immediate),
        320,
        200,
        &surface,
        features,
    )
    .unwrap();
    assert_eq!(immediate.present_mode, vk::PresentModeKHR::IMMEDIATE);
    // Immediate is refused by name where only FIFO exists.
    let only_fifo = Surface {
        caps,
        formats: &formats,
        modes: &[vk::PresentModeKHR::FIFO],
    };
    assert_eq!(
        plan(
            &rgba.with_present_mode(PresentMode::Immediate),
            320,
            200,
            &only_fifo,
            features
        )
        .map(|_| ()),
        unsupported("present mode")
    );
}

#[test]
fn moltenvk_extent_clamps_to_the_surface_and_zero_area_is_out_of_date() {
    let extent = |width, height| vk::Extent2D { width, height };
    let caps = moltenvk_caps(extent(640, 360));
    // The requested backing pixels win while they are inside 1..=16384.
    assert_eq!(choose_extent(640, 360, &caps), Ok(extent(640, 360)));
    assert_eq!(choose_extent(1, 1, &caps), Ok(extent(1, 1)));
    assert_eq!(choose_extent(20000, 1, &caps), Ok(extent(16384, 1)));
    assert_eq!(choose_extent(1, 20000, &caps), Ok(extent(1, 16384)));
    // A soft-zero request clamps up to the 1x1 minimum rather than failing.
    assert_eq!(choose_extent(0, 0, &caps), Ok(extent(1, 1)));
    // A surface with no drawable area (a minimised layer) is out of date.
    let zero = vk::SurfaceCapabilitiesKHR {
        current_extent: extent(0, 0),
        max_image_extent: extent(0, 0),
        ..caps
    };
    assert_eq!(choose_extent(640, 360, &zero), Err(GpuError::OutOfDate));
    let formats = moltenvk_formats();
    let surface = Surface {
        caps: zero,
        formats: &formats,
        modes: &MOLTENVK_MODES,
    };
    let desc = SwapchainDesc::new(
        SurfaceTarget::metal_layer(0x1000),
        640,
        360,
        Format::B8G8R8A8Unorm,
    );
    assert_eq!(
        plan(&desc, 640, 360, &surface, |_| ALL_FEATURES).map(|_| ()),
        Err(GpuError::OutOfDate)
    );
}

#[test]
fn metal_layer_targets_pass_the_neutral_swapchain_rules() {
    let desc = SwapchainDesc::new(
        SurfaceTarget::metal_layer(0x1000),
        320,
        200,
        Format::B8G8R8A8Unorm,
    );
    assert_eq!(check_swapchain_desc(&desc), Ok(()));
    let mock = MockHost::new();
    let swapchain = mock.create_swapchain(&desc).unwrap();
    let info = mock.swapchain_info(swapchain).unwrap();
    assert_eq!(
        info,
        SwapchainInfo {
            width: 320,
            height: 200,
            format: Format::B8G8R8A8Unorm,
            image_count: 2,
            generation: 0,
        }
    );
    mock.destroy_swapchain(swapchain);
}

#[test]
fn swapchain_destroy_plan_reports_wait_error_before_polling_and_does_not_advance_completed() {
    // 1. Successful idle wait: covers `last`, neither error handler nor poll runs.
    let outcome = swapchain_destroy_plan(
        25,
        Ok(()),
        |err| panic!("unexpected error callback: {err:?}"),
        || panic!("successful idle wait must not re-poll timeline"),
    );
    assert_eq!(outcome, SwapchainIdleOutcome::Idle { completed: 25 });

    // 2. Device lost on wait: error is reported STRICTLY BEFORE polling, and
    //    `completed` does not advance to `last`.
    let order = std::cell::RefCell::new(Vec::new());
    let mut reported = None;
    let outcome = swapchain_destroy_plan(
        25,
        Err(vk::Result::ERROR_DEVICE_LOST),
        |err| {
            order.borrow_mut().push("report_error");
            reported = Some(err);
        },
        || {
            order.borrow_mut().push("poll_completed");
            19
        },
    );
    assert_eq!(reported, Some(vk::Result::ERROR_DEVICE_LOST));
    assert_eq!(*order.borrow(), ["report_error", "poll_completed"]);
    assert_eq!(outcome, SwapchainIdleOutcome::Failed { completed: 19 });

    // 3. Non-fatal wait error: also reported and does not pretend `last` finished.
    let mut reported = None;
    let outcome = swapchain_destroy_plan(
        40,
        Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
        |err| reported = Some(err),
        || 31,
    );
    assert_eq!(reported, Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    assert_eq!(outcome, SwapchainIdleOutcome::Failed { completed: 31 });
}

#[test]
fn detaching_swapchain_images_invalidates_handles_before_wait() {
    let info = SwapchainInfo {
        width: 320,
        height: 200,
        format: Format::B8G8R8A8Unorm,
        image_count: 2,
        generation: 0,
    };
    let desc = image_desc(&info, TextureUsage::RENDER_TARGET);
    let mut textures: TextureTable<u32, u32> = TextureTable::new();
    let img0 = textures.insert_swapchain_image(desc, 100);
    let img1 = textures.insert_swapchain_image(desc, 101);
    let view0 = textures.insert_view(TextureViewDesc::level_zero(img0, Format::B8G8R8A8Unorm), 1);

    // Detaching before `device_idle()` removes both images and their views
    // immediately so any concurrent list validation rejects them before the wait.
    let mut released_views = Vec::new();
    for id in [img0, img1] {
        let (_, views) = textures.release_swapchain_image(id);
        released_views.extend(views);
    }
    assert_eq!(released_views, vec![1]);
    assert_eq!(textures.desc(img0), Err(GpuError::InvalidHandle));
    assert_eq!(textures.desc(img1), Err(GpuError::InvalidHandle));
    assert_eq!(textures.view_texture(view0), Err(GpuError::InvalidHandle));
}
