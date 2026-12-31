//! Device-free checks of `VkHost`'s textures, views, texture barriers and
//! texture copies (#157). The device proof is `resources --vkhost`.

use ash::vk::{self, Handle};
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ClearColor, CommandListKind, Extent3, Offset3, TextureCopy,
    TextureResolve, TextureSubresource,
};
use gantry_host_api::device::{A8Support, Features as HostFeatures};
use gantry_host_api::resource::{
    copy_compatible, format_compatible, BufferDesc, BufferUsage, Format, MemoryClass,
    ResourceState as N, SubresourceRange, TextureAspect, TextureDesc, TextureUsage,
    TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, TextureId};

use super::collect_due;
use super::commands::{check_barriers, Checked, Commands, Fences, Retired, Used};
use super::textures::{
    block_staging_plan, check_buffer_texture_copy, check_clear_color_texture, check_format_usage,
    check_format_usage_via_partner, check_image_limits, check_storage_image_slot,
    check_texture_barrier, check_texture_copy, check_texture_desc, check_texture_resolve,
    check_view, image_flags, image_format_list, image_query_error, image_usage, image_view_formats,
    rgb9e5_partner_plan, rgb9e5_view_partner_refusal, rgb9e5_view_partner_supported, srgb_partner,
    texture_state, view_format_partner, view_usage, view_usage_for, vk_format, TextureBarrier,
    TextureTable, MAPPED_FORMATS,
};
use crate::barriers::{Barriers, ImageWindow, ResourceState as VkState};

const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;

fn invalid<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::InvalidArgument(what))
}

fn unsupported<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::Unsupported(what))
}

/// The limits of the RX 7900 XT class of device.
fn features() -> HostFeatures {
    HostFeatures {
        max_texture_2d: 16384,
        max_texture_3d: 2048,
        max_array_layers: 2048,
        max_mip_levels: 15,
        ..HostFeatures::default()
    }
}

fn texture_2d(width: u32, height: u32, format: Format, usage: TextureUsage) -> TextureDesc {
    TextureDesc::texture_2d(width, height, format, usage)
}

const DEPTH_USAGE: TextureUsage = TextureUsage {
    depth_stencil: true,
    copy_source: true,
    copy_dest: true,
    ..TextureUsage::NONE
};

const COPY_ONLY: TextureUsage = TextureUsage {
    copy_source: true,
    copy_dest: true,
    ..TextureUsage::NONE
};

#[test]
fn descriptions_follow_mocks_order_then_vulkans() {
    let features = features();
    let rgba = texture_2d(64, 64, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let check = |desc: TextureDesc| check_texture_desc(&desc, &features);
    let msaa = |desc: TextureDesc| TextureDesc {
        sample_count: 4,
        ..desc
    };

    // MockHost's rules, in its order: a zero extent wins over a missing usage.
    assert_eq!(
        check(TextureDesc {
            width: 0,
            usage: TextureUsage::NONE,
            ..rgba
        }),
        invalid("zero texture extent")
    );
    assert_eq!(check(rgba.with_mips(0)), invalid("zero mip or layer count"));
    assert_eq!(
        check(rgba.with_layers(0)),
        invalid("zero mip or layer count")
    );
    for count in [0, 3, 32] {
        assert_eq!(
            check(TextureDesc {
                sample_count: count,
                ..rgba
            }),
            invalid("unsupported sample count")
        );
    }
    // 64 has seven levels; 4x4x4 has three.
    assert_eq!(
        check(rgba.with_mips(8)),
        invalid("mip count exceeds the texture dimensions")
    );
    let volume = TextureDesc::texture_3d(4, 4, 4, Format::R32Float, TextureUsage::SAMPLED);
    assert_eq!(
        check(volume.with_mips(4)),
        invalid("mip count exceeds the texture dimensions")
    );
    assert_eq!(
        check(msaa(rgba).with_mips(2)),
        invalid("multisampled texture has more than one mip")
    );
    assert_eq!(
        check(msaa(volume)),
        invalid("a 3D texture cannot be multisampled")
    );
    assert_eq!(
        check(TextureDesc {
            usage: TextureUsage::NONE,
            ..rgba
        }),
        invalid("texture has no usage")
    );
    assert_eq!(
        check(TextureDesc { depth: 2, ..rgba }),
        invalid("dimension does not match depth/layers")
    );
    assert_eq!(
        check(volume.with_layers(2)),
        invalid("dimension does not match depth/layers")
    );
    // The device limits: one past an edge and past the layer count.
    assert_eq!(
        check(texture_2d(16385, 1, Format::R8Unorm, TextureUsage::SAMPLED)),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(check(rgba.with_layers(2049)), Err(GpuError::OutOfRange));

    // Vulkan's own rules come after.
    let depth_target = TextureUsage {
        render_target: true,
        ..DEPTH_USAGE
    };
    assert_eq!(
        check(texture_2d(4, 4, Format::D32Float, depth_target)),
        invalid("render target usage on a depth format")
    );
    assert_eq!(
        check(texture_2d(4, 4, Format::R8Unorm, DEPTH_USAGE)),
        invalid("depth usage on a colour format")
    );
    let storage = TextureUsage {
        unordered_access: true,
        ..TextureUsage::RENDER_TARGET
    };
    assert_eq!(
        check(msaa(texture_2d(4, 4, Format::R8G8B8A8Unorm, storage))),
        unsupported("multisampled unordered access")
    );
    // The first barrier's `before` is the initial state.
    assert_eq!(
        check(rgba.starting_in(N::VertexBuffer)),
        invalid("texture barrier names a buffer state")
    );
    assert_eq!(
        check(rgba.starting_in(N::RenderTarget)),
        invalid("texture usage does not allow the state")
    );
    assert_eq!(
        check(rgba.in_memory(MemoryClass::DeviceHostCoherent)),
        unsupported("device-local host-coherent textures are unsupported")
    );

    // Accepted, with the Vulkan format.
    assert_eq!(check(rgba.with_mips(7)), Ok(vk::Format::R8G8B8A8_UNORM));
    assert_eq!(check(volume.with_mips(3)), Ok(vk::Format::R32_SFLOAT));
    assert_eq!(check(msaa(rgba)), Ok(vk::Format::R8G8B8A8_UNORM));
    assert_eq!(
        check(texture_2d(4, 4, Format::D24UnormS8Uint, DEPTH_USAGE).starting_in(N::Undefined)),
        Ok(vk::Format::D24_UNORM_S8_UINT)
    );
    assert_eq!(
        check(rgba.starting_in(N::CopyDest)),
        Ok(vk::Format::R8G8B8A8_UNORM)
    );
}

#[test]
fn image_limits_come_from_the_format_query() {
    let limits = vk::ImageFormatProperties {
        max_extent: vk::Extent3D {
            width: 64,
            height: 32,
            depth: 1,
        },
        max_mip_levels: 7,
        max_array_layers: 4,
        sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        max_resource_size: 1 << 30,
    };
    let desc = texture_2d(64, 32, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
        .with_mips(7)
        .with_layers(4);
    assert_eq!(check_image_limits(&desc, &limits), Ok(()));
    for over in [
        TextureDesc { width: 65, ..desc },
        TextureDesc { height: 33, ..desc },
        desc.with_mips(8),
        desc.with_layers(5),
    ] {
        assert_eq!(
            check_image_limits(&over, &limits),
            Err(GpuError::OutOfRange),
            "{over:?}"
        );
    }
    let samples = |sample_count| TextureDesc {
        sample_count,
        ..desc.with_mips(1)
    };
    assert_eq!(check_image_limits(&samples(4), &limits), Ok(()));
    assert_eq!(
        check_image_limits(&samples(8), &limits),
        unsupported("texture sample count")
    );
}

#[test]
fn formats_usages_and_create_flags_reach_vulkan() {
    use vk::Format as F;
    let pairs = [
        (Format::R8Unorm, F::R8_UNORM),
        (Format::R8G8B8A8Unorm, F::R8G8B8A8_UNORM),
        (Format::R8G8B8A8UnormSrgb, F::R8G8B8A8_SRGB),
        (Format::B8G8R8A8Unorm, F::B8G8R8A8_UNORM),
        (Format::B8G8R8A8UnormSrgb, F::B8G8R8A8_SRGB),
        (Format::R16Float, F::R16_SFLOAT),
        (Format::R16G16Float, F::R16G16_SFLOAT),
        (Format::R16G16B16A16Float, F::R16G16B16A16_SFLOAT),
        (Format::R11G11B10Float, F::B10G11R11_UFLOAT_PACK32),
        (Format::B5G6R5Unorm, F::R5G6B5_UNORM_PACK16),
        (Format::B5G5R5A1Unorm, F::A1R5G5B5_UNORM_PACK16),
        (Format::R32Float, F::R32_SFLOAT),
        (Format::R32Uint, F::R32_UINT),
        (Format::R32G32B32A32Float, F::R32G32B32A32_SFLOAT),
        // RFC 0011 section 6.1: one exact format each.
        (Format::R32G32Float, F::R32G32_SFLOAT),
        (Format::R16G16Unorm, F::R16G16_UNORM),
        (Format::R8Uint, F::R8_UINT),
        // F2a, the native path: the alpha-only format, not `R8_UNORM` (the
        // fallback's image, which F2b maps in `check_texture_desc`).
        (Format::A8Unorm, F::A8_UNORM_KHR),
        (Format::R16Uint, F::R16_UINT),
        (Format::D16Unorm, F::D16_UNORM),
        (Format::D24UnormS8Uint, F::D24_UNORM_S8_UINT),
        (Format::D32Float, F::D32_SFLOAT),
        (Format::D32FloatS8Uint, F::D32_SFLOAT_S8_UINT),
    ];
    for (neutral, vulkan) in pairs {
        assert_eq!(vk_format(neutral), Some(vulkan), "{neutral:?}");
        assert!(format_compatible(neutral, neutral));
    }
    assert_ne!(vk_format(Format::A8Unorm), vk_format(Format::R8Unorm));
    // No two neutral formats share a Vulkan one: nothing is a substitute.
    for (index, (_, vulkan)) in pairs.iter().enumerate() {
        assert!(pairs[..index].iter().all(|(_, other)| other != vulkan));
    }
    // Only the linear/sRGB pairs reinterpret, both ways.
    assert!(format_compatible(
        Format::R8G8B8A8Unorm,
        Format::R8G8B8A8UnormSrgb
    ));
    assert!(format_compatible(
        Format::B8G8R8A8UnormSrgb,
        Format::B8G8R8A8Unorm
    ));
    assert!(!format_compatible(
        Format::R8G8B8A8Unorm,
        Format::B8G8R8A8Unorm
    ));
    assert!(!format_compatible(Format::D32Float, Format::R32Float));

    use vk::ImageUsageFlags as U;
    assert_eq!(
        image_usage(TextureUsage::SAMPLED),
        U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST
    );
    assert_eq!(
        image_usage(TextureUsage {
            depth_stencil: true,
            unordered_access: true,
            render_target: true,
            ..TextureUsage::NONE
        }),
        U::DEPTH_STENCIL_ATTACHMENT | U::STORAGE | U::COLOR_ATTACHMENT
    );
    // A view keeps the view usages its format supports, never a transfer.
    use vk::FormatFeatureFlags as FF;
    let all = U::SAMPLED | U::STORAGE | U::COLOR_ATTACHMENT | U::TRANSFER_SRC;
    assert_eq!(
        view_usage(all, FF::SAMPLED_IMAGE | FF::COLOR_ATTACHMENT),
        U::SAMPLED | U::COLOR_ATTACHMENT
    );
    assert_eq!(view_usage(U::TRANSFER_DST, FF::from_raw(!0)), U::empty());

    use vk::ImageCreateFlags as C;
    let flags = |desc: TextureDesc| image_flags(&desc, false);
    let square = texture_2d(8, 8, Format::R8Unorm, TextureUsage::SAMPLED);
    assert_eq!(flags(square.with_layers(6)), C::CUBE_COMPATIBLE);
    assert_eq!(flags(square.with_layers(5)), C::empty());
    assert_eq!(
        flags(texture_2d(8, 4, Format::R8Unorm, TextureUsage::SAMPLED).with_layers(6)),
        C::empty()
    );
    let msaa_six = TextureDesc {
        sample_count: 4,
        ..square.with_layers(6)
    };
    assert_eq!(flags(msaa_six), C::empty());
    assert_eq!(
        flags(texture_2d(8, 8, Format::B8G8R8A8UnormSrgb, TextureUsage::SAMPLED).with_layers(6)),
        C::CUBE_COMPATIBLE | C::MUTABLE_FORMAT
    );
}

#[test]
fn texture_states_need_the_usage_their_layout_does() {
    let sampled = texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let target = texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET);
    let depth = texture_2d(4, 4, Format::D32Float, DEPTH_USAGE);
    let storage = texture_2d(
        4,
        4,
        Format::R32Float,
        TextureUsage {
            unordered_access: true,
            ..TextureUsage::NONE
        },
    );
    let state = |state, desc: &TextureDesc| texture_state(state, desc);
    let refused = invalid("texture usage does not allow the state");

    assert_eq!(state(N::Undefined, &sampled), Ok(None));
    // PRESENT is COMMON on anything that is not a swapchain image.
    for desc in [&sampled, &target, &depth, &storage] {
        assert_eq!(state(N::Common, desc), Ok(Some(VkState::Common)));
        assert_eq!(state(N::Present, desc), Ok(Some(VkState::Common)));
    }
    assert_eq!(
        state(N::ShaderResource, &sampled),
        Ok(Some(VkState::NonPixelShaderResource))
    );
    assert_eq!(
        state(N::CopySource, &sampled),
        Ok(Some(VkState::CopySource))
    );
    assert_eq!(state(N::CopyDest, &target), Ok(Some(VkState::CopyDest)));
    assert_eq!(
        state(N::RenderTarget, &target),
        Ok(Some(VkState::RenderTarget))
    );
    assert_eq!(
        state(N::DepthStencilRead, &depth),
        Ok(Some(VkState::DepthRead))
    );
    assert_eq!(
        state(N::DepthStencilWrite, &depth),
        Ok(Some(VkState::DepthWrite))
    );
    assert_eq!(
        state(N::UnorderedAccess, &storage),
        Ok(Some(VkState::UnorderedAccess))
    );

    // Each optimal layout needs its usage.
    assert_eq!(state(N::ShaderResource, &target), refused);
    assert_eq!(state(N::RenderTarget, &sampled), refused);
    assert_eq!(state(N::DepthStencilWrite, &sampled), refused);
    assert_eq!(state(N::UnorderedAccess, &sampled), refused);
    assert_eq!(state(N::CopySource, &storage), refused);
    assert_eq!(state(N::CopyDest, &storage), refused);
    for buffer_only in [N::VertexBuffer, N::IndexBuffer, N::IndirectArgument] {
        assert_eq!(
            state(buffer_only, &sampled),
            invalid("texture barrier names a buffer state")
        );
    }
}

#[test]
fn texture_barriers_check_window_aspect_and_states() {
    let id = TextureId::new(3, 1);
    let desc = texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
        .with_mips(3)
        .with_layers(2);
    let range = |base_mip, mip_count, base_layer, layer_count| SubresourceRange {
        aspect: TextureAspect::Color,
        base_mip,
        mip_count,
        base_layer,
        layer_count,
    };
    let check = |desc: &TextureDesc, range, before, after| {
        check_texture_barrier(desc, id, range, before, after)
    };

    // The window: empty, past the mips or layers, or wrapping.
    for empty in [range(0, 0, 0, 1), range(0, 1, 0, 0)] {
        assert_eq!(
            check(&desc, empty, N::Common, N::CopyDest),
            invalid("empty subresource window")
        );
    }
    for outside in [
        range(3, 1, 0, 1),
        range(1, 3, 0, 1),
        range(0, 1, 1, 2),
        range(1, u32::MAX, 0, 1),
        range(0, 1, u32::MAX, 1),
    ] {
        assert_eq!(
            check(&desc, outside, N::Common, N::CopyDest),
            Err(GpuError::OutOfRange),
            "{outside:?}"
        );
    }
    // The window is checked before the aspect, the aspect before the states.
    let depth_range = SubresourceRange {
        aspect: TextureAspect::Depth,
        ..range(0, 1, 0, 1)
    };
    assert_eq!(
        check(&desc, depth_range, N::Common, N::Undefined),
        invalid("aspect does not match the format")
    );
    let combined = texture_2d(4, 4, Format::D24UnormS8Uint, DEPTH_USAGE);
    assert_eq!(
        check(&combined, depth_range, N::Common, N::CopySource),
        unsupported("separate depth and stencil states")
    );
    let stencil_range = SubresourceRange {
        aspect: TextureAspect::Stencil,
        ..range(0, 1, 0, 1)
    };
    assert_eq!(
        check(&combined, stencil_range, N::Common, N::CopySource),
        unsupported("separate depth and stencil states")
    );
    assert_eq!(
        check(&desc, range(0, 1, 0, 1), N::VertexBuffer, N::Undefined),
        invalid("barrier to the undefined state")
    );
    assert_eq!(
        check(&desc, range(0, 1, 0, 1), N::IndexBuffer, N::CopyDest),
        invalid("texture barrier names a buffer state")
    );
    assert_eq!(
        check(&desc, range(0, 1, 0, 1), N::Common, N::RenderTarget),
        invalid("texture usage does not allow the state")
    );

    // Accepted: the window, every aspect of the format, and an `Undefined`
    // source with no layout of its own.
    assert_eq!(
        check(&desc, range(1, 2, 1, 1), N::Undefined, N::ShaderResource),
        Ok(TextureBarrier {
            texture: id,
            window: ImageWindow {
                base_mip: 1,
                mip_count: 2,
                base_layer: 1,
                layer_count: 1,
            },
            aspect: COLOR,
            before: None,
            after: VkState::NonPixelShaderResource,
        })
    );
    let both = SubresourceRange::single(TextureAspect::DepthStencil);
    let barrier = check(&combined, both, N::CopyDest, N::DepthStencilWrite).unwrap();
    assert_eq!(barrier.aspect, DEPTH | vk::ImageAspectFlags::STENCIL);
    assert_eq!(
        (barrier.before, barrier.after),
        (Some(VkState::CopyDest), VkState::DepthWrite)
    );
    let depth_only = texture_2d(4, 4, Format::D32Float, DEPTH_USAGE);
    assert_eq!(
        check(&depth_only, depth_range, N::Common, N::DepthStencilRead)
            .unwrap()
            .aspect,
        DEPTH
    );
}

#[test]
fn barrier_batches_mix_buffers_and_live_textures() {
    let buffer = BufferId::new(0, 0);
    let texture = TextureId::new(1, 0);
    let gone = TextureId::new(1, 1);
    let desc = texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let check = |barriers: &[Barrier]| {
        check_barriers(
            barriers,
            |id| {
                (id == buffer)
                    .then(|| BufferDesc::new(16, BufferUsage::STAGING))
                    .ok_or(GpuError::InvalidHandle)
            },
            |id| {
                (id == texture)
                    .then_some(desc)
                    .ok_or(GpuError::InvalidHandle)
            },
        )
    };
    let whole = SubresourceRange::single(TextureAspect::Color);
    let upload = Barrier::texture(texture, whole, N::Common, N::CopyDest);
    let checked = check(&[
        Barrier::buffer(buffer, N::Common, N::CopySource),
        upload,
        Barrier::texture(texture, whole, N::CopyDest, N::ShaderResource),
    ])
    .unwrap();
    assert_eq!(checked.len(), 3);
    assert_eq!(
        checked[0],
        Checked::Buffer(buffer, VkState::Common, VkState::CopySource)
    );
    assert_eq!(checked[1].used(), Used::Texture(texture));
    assert!(matches!(
        checked[2],
        Checked::Texture(TextureBarrier {
            before: Some(VkState::CopyDest),
            after: VkState::NonPixelShaderResource,
            ..
        })
    ));

    // A dead texture refuses the whole batch, before its window is read.
    let dead = Barrier::texture(
        gone,
        SubresourceRange {
            mip_count: 0,
            ..whole
        },
        N::Common,
        N::CopyDest,
    );
    assert_eq!(check(&[upload, dead]), Err(GpuError::InvalidHandle));
    // A texture state on a buffer, and a buffer state on a texture.
    assert_eq!(
        check(&[upload, Barrier::buffer(buffer, N::Common, N::RenderTarget)]),
        invalid("buffer barrier names a texture state")
    );
    assert_eq!(
        check(&[Barrier::texture(texture, whole, N::Common, N::VertexBuffer)]),
        invalid("texture barrier names a buffer state")
    );
}

#[test]
fn image_windows_merge_or_wait_for_the_batch() {
    let image = vk::Image::from_raw(7);
    let other = vk::Image::from_raw(8);
    let whole = ImageWindow {
        base_mip: 0,
        mip_count: 3,
        base_layer: 0,
        layer_count: 2,
    };
    let mip1 = ImageWindow {
        base_mip: 1,
        mip_count: 1,
        ..whole
    };
    let layer1 = ImageWindow {
        base_layer: 1,
        layer_count: 1,
        ..whole
    };
    let layer0_mip2 = ImageWindow {
        base_mip: 2,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };
    assert!(whole.overlaps(&mip1) && mip1.overlaps(&layer1));
    assert!(!layer1.overlaps(&layer0_mip2));
    // Adjacent windows touch without sharing; a huge count saturates.
    let next = ImageWindow {
        base_mip: 3,
        ..whole
    };
    assert!(!whole.overlaps(&next));
    let huge = ImageWindow {
        mip_count: u32::MAX,
        ..mip1
    };
    assert!(huge.overlaps(&next) && !huge.overlaps(&ImageWindow::FIRST));

    let mut batch = Barriers::new();
    let (common, copy_dest) = (Some(VkState::Common), VkState::CopyDest);
    batch.transition_window(image, COLOR, whole, common, copy_dest);
    // The same window again extends the queued transition.
    batch.transition_window(image, COLOR, whole, Some(copy_dest), VkState::CopySource);
    assert_eq!(batch.pending(), 1);
    assert!(!batch.overlaps_pending(image, whole));
    // A different window that shares a subresource waits for the batch; one
    // of another image, or a disjoint window, joins it.
    assert!(batch.overlaps_pending(image, mip1));
    assert!(!batch.overlaps_pending(other, mip1));
    batch.transition_window(other, COLOR, mip1, None, copy_dest);
    assert_eq!(batch.pending(), 2);
    batch.transition_window(other, COLOR, layer0_mip2, common, copy_dest);
    assert_eq!(batch.pending(), 3);
    assert!(batch.overlaps_pending(other, whole));
}

#[test]
fn views_check_mocks_order_then_vulkans_shapes() {
    let texture = TextureId::new(0, 0);
    let cube_desc = texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
        .with_mips(4)
        .with_layers(12);
    let view = |dimension, base_layer, layer_count| TextureViewDesc {
        texture,
        dimension,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer,
        layer_count,
    };
    let check = |desc: TextureDesc, view: TextureViewDesc| check_view(&view, |_| Ok(desc), true);
    let shape = invalid("view dimension does not match the texture");
    use vk::ImageViewType as T;
    use TextureViewDimension as D;

    // The empty window is refused before the texture is looked up.
    let empty = TextureViewDesc {
        mip_count: 0,
        ..view(D::D2, 0, 1)
    };
    assert_eq!(
        check_view(&empty, |_| Err(GpuError::InvalidHandle), true),
        invalid("empty view window")
    );
    assert_eq!(
        check_view(&view(D::D2, 0, 1), |_| Err(GpuError::InvalidHandle), true),
        Err(GpuError::InvalidHandle)
    );
    let past = TextureViewDesc {
        base_mip: 3,
        mip_count: 2,
        ..view(D::D2, 0, 1)
    };
    assert_eq!(check(cube_desc, past), Err(GpuError::OutOfRange));
    assert_eq!(
        check(cube_desc, view(D::D2Array, 6, 7)),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        check(
            cube_desc,
            TextureViewDesc {
                format: Format::B8G8R8A8Unorm,
                ..view(D::D2, 0, 1)
            }
        ),
        invalid("view format is incompatible with the texture")
    );
    assert_eq!(
        check(
            cube_desc,
            TextureViewDesc {
                aspect: TextureAspect::Depth,
                ..view(D::D2, 0, 1)
            }
        ),
        invalid("view aspect does not match the format")
    );

    // The shapes a 2D array has, and the ones it does not.
    let srgb = TextureViewDesc {
        format: Format::R8G8B8A8UnormSrgb,
        ..view(D::D2, 11, 1)
    };
    assert_eq!(check(cube_desc, srgb), Ok((T::TYPE_2D, COLOR)));
    assert_eq!(check(cube_desc, view(D::D2, 0, 2)), shape);
    assert_eq!(
        check(cube_desc, view(D::D2Array, 1, 11)),
        Ok((T::TYPE_2D_ARRAY, COLOR))
    );
    assert_eq!(check(cube_desc, view(D::Cube, 6, 6)), Ok((T::CUBE, COLOR)));
    assert_eq!(check(cube_desc, view(D::Cube, 1, 6)), shape);
    assert_eq!(check(cube_desc, view(D::Cube, 0, 12)), shape);
    assert_eq!(
        check(cube_desc, view(D::CubeArray, 0, 12)),
        Ok((T::CUBE_ARRAY, COLOR))
    );
    assert_eq!(check(cube_desc, view(D::CubeArray, 0, 8)), shape);
    assert_eq!(
        check_view(&view(D::CubeArray, 0, 12), |_| Ok(cube_desc), false),
        unsupported("cube array views")
    );
    assert_eq!(check(cube_desc, view(D::D3, 0, 1)), shape);
    let rectangle = texture_2d(8, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED).with_layers(6);
    assert_eq!(check(rectangle, view(D::Cube, 0, 6)), shape);
    let msaa = TextureDesc {
        sample_count: 4,
        ..texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET).with_layers(6)
    };
    assert_eq!(check(msaa, view(D::Cube, 0, 6)), shape);
    assert_eq!(
        check(msaa, view(D::D2Array, 0, 6)),
        Ok((T::TYPE_2D_ARRAY, COLOR))
    );

    // A 1D texture accepts D1 (1 layer) and D1Array views.
    let line =
        TextureDesc::texture_1d(8, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED).with_layers(4);
    assert_eq!(check(line, view(D::D1, 2, 1)), Ok((T::TYPE_1D, COLOR)));
    assert_eq!(check(line, view(D::D1, 0, 2)), shape);
    assert_eq!(
        check(line, view(D::D1Array, 1, 3)),
        Ok((T::TYPE_1D_ARRAY, COLOR))
    );
    assert_eq!(check(line, view(D::D2, 0, 1)), shape);
    assert_eq!(check(cube_desc, view(D::D1, 0, 1)), shape);

    // A volume is a D3 view; a 2D slice of it is refused by name.
    let volume = TextureDesc::texture_3d(4, 4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    assert_eq!(check(volume, view(D::D3, 0, 1)), Ok((T::TYPE_3D, COLOR)));
    assert_eq!(
        check(volume, view(D::D2, 0, 1)),
        unsupported("2D view of a 3D texture")
    );
    assert_eq!(check(volume, view(D::Cube, 0, 1)), shape);

    // Vulkan has no view of an image without a view usage.
    let copies = texture_2d(4, 4, Format::R8G8B8A8Unorm, COPY_ONLY);
    assert_eq!(
        check(copies, view(D::D2, 0, 1)),
        unsupported("view of a copy-only texture")
    );
    // A combined depth/stencil format views its depth plane or both.
    let combined = texture_2d(4, 4, Format::D32FloatS8Uint, DEPTH_USAGE);
    let depth_view = |aspect| TextureViewDesc {
        format: Format::D32FloatS8Uint,
        aspect,
        ..view(D::D2, 0, 1)
    };
    assert_eq!(
        check(combined, depth_view(TextureAspect::Depth)),
        Ok((T::TYPE_2D, DEPTH))
    );
    assert_eq!(
        check(combined, depth_view(TextureAspect::Stencil)),
        Ok((T::TYPE_2D, vk::ImageAspectFlags::STENCIL))
    );
    assert_eq!(
        check(combined, depth_view(TextureAspect::DepthStencil)),
        Ok((T::TYPE_2D, DEPTH | vk::ImageAspectFlags::STENCIL))
    );
}

/// The textures the copy tests name, by slot.
fn copy_textures(id: TextureId) -> GpuResult<TextureDesc> {
    let depth = |format| texture_2d(4, 4, format, DEPTH_USAGE);
    let msaa = TextureDesc {
        sample_count: 4,
        ..texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
    };
    let source_only = TextureUsage {
        copy_source: true,
        sampled: true,
        ..TextureUsage::NONE
    };
    Ok(match id.index() {
        0 => texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED),
        1 => texture_2d(64, 64, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED),
        2 => texture_2d(64, 64, Format::R8G8B8A8UnormSrgb, TextureUsage::SAMPLED),
        3 | 4 => texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
            .with_mips(3)
            .with_layers(2),
        5 => TextureDesc::texture_3d(4, 4, 4, Format::R32Float, TextureUsage::SAMPLED),
        6 | 7 => msaa,
        8 | 9 => depth(Format::D24UnormS8Uint),
        10 => texture_2d(4, 4, Format::R8Unorm, source_only),
        11 => depth(Format::D16Unorm),
        12 => TextureDesc::texture_3d(4, 4, 2, Format::R32Float, TextureUsage::SAMPLED),
        _ => return Err(GpuError::InvalidHandle),
    })
}

fn whole(index: u32, aspect: TextureAspect) -> TextureSubresource {
    TextureSubresource::whole(TextureId::new(index, 0), aspect)
}

/// The fields of the ash copy structs, which do not implement `PartialEq`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layers {
    aspect: vk::ImageAspectFlags,
    mip: u32,
    base_layer: u32,
    count: u32,
}

impl From<vk::ImageSubresourceLayers> for Layers {
    fn from(layers: vk::ImageSubresourceLayers) -> Self {
        Self {
            aspect: layers.aspect_mask,
            mip: layers.mip_level,
            base_layer: layers.base_array_layer,
            count: layers.layer_count,
        }
    }
}

fn xyz(offset: vk::Offset3D) -> [i32; 3] {
    [offset.x, offset.y, offset.z]
}

fn whd(extent: vk::Extent3D) -> [u32; 3] {
    [extent.width, extent.height, extent.depth]
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CopyRegion {
    src: Layers,
    src_offset: [i32; 3],
    dst: Layers,
    dst_offset: [i32; 3],
    extent: [u32; 3],
}

fn copy_regions(regions: Vec<vk::ImageCopy>) -> Vec<CopyRegion> {
    let region = |copy: vk::ImageCopy| CopyRegion {
        src: copy.src_subresource.into(),
        src_offset: xyz(copy.src_offset),
        dst: copy.dst_subresource.into(),
        dst_offset: xyz(copy.dst_offset),
        extent: whd(copy.extent),
    };
    regions.into_iter().map(region).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BufferRegion {
    buffer_offset: u64,
    row_length: u32,
    image_height: u32,
    image: Layers,
    offset: [i32; 3],
    extent: [u32; 3],
}

fn buffer_region(copy: vk::BufferImageCopy) -> BufferRegion {
    BufferRegion {
        buffer_offset: copy.buffer_offset,
        row_length: copy.buffer_row_length,
        image_height: copy.buffer_image_height,
        image: copy.image_subresource.into(),
        offset: xyz(copy.image_offset),
        extent: whd(copy.image_extent),
    }
}

#[test]
fn texture_copies_follow_mocks_order_and_split_by_mip() {
    use TextureAspect::{Color, Depth, DepthStencil};
    let copy = |src, dst, width, height| TextureCopy {
        src,
        dst,
        extent: Extent3::texture_2d(width, height),
    };
    let check = |copy: TextureCopy| check_texture_copy(&copy, copy_textures).map(copy_regions);

    // Each side's handle, then its window; the source first.
    let dead = whole(99, Color);
    assert_eq!(check(copy(dead, dead, 0, 0)), Err(GpuError::InvalidHandle));
    assert_eq!(
        check(copy(whole(0, Depth), dead, 1, 1)),
        invalid("aspect does not match the format")
    );
    assert_eq!(
        check(copy(whole(0, Color), dead, 1, 1)),
        Err(GpuError::InvalidHandle)
    );
    assert_eq!(
        check(copy(whole(0, Color), whole(1, Color), 0, 1)),
        invalid("zero copy extent")
    );
    let past = whole(0, Color).at(Offset3::new(4, 0, 0));
    assert_eq!(
        check(copy(past, whole(1, Color), 1, 1)),
        Err(GpuError::OutOfRange)
    );
    // Then the pair, in MockHost's order.
    assert_eq!(
        check(copy(whole(8, Depth), whole(9, DepthStencil), 4, 4)),
        invalid("copy aspects differ")
    );
    let shifted = |src_x, dst_x, width| {
        copy(
            whole(0, Color).at(Offset3::new(src_x, 0, 0)),
            whole(0, Color).at(Offset3::new(dst_x, 0, 0)),
            width,
            4,
        )
    };
    assert_eq!(check(shifted(0, 1, 3)), invalid("overlapping texture copy"));
    assert_eq!(
        check(copy(whole(5, Color), whole(0, Color), 4, 4)),
        invalid("copy dimensions are incompatible")
    );
    let two_layers = TextureSubresource {
        subresource: SubresourceRange {
            layer_count: 2,
            ..SubresourceRange::single(Color)
        },
        ..whole(3, Color)
    };
    assert_eq!(
        check(copy(two_layers, whole(4, Color), 4, 4)),
        invalid("copy subresource counts differ")
    );
    assert_eq!(
        check(copy(whole(6, Color), whole(1, Color), 4, 4)),
        invalid("copy sample counts differ")
    );
    assert_eq!(
        check(copy(whole(0, Color), whole(1, Color), 4, 4)),
        invalid("copy formats are incompatible")
    );
    assert_eq!(
        check(copy(whole(0, Color), whole(10, Color), 4, 4)),
        invalid("destination texture is not a copy destination")
    );
    let dest_only = |id: TextureId| {
        copy_textures(id).map(|desc| TextureDesc {
            usage: TextureUsage {
                copy_source: id.index() != 0,
                ..desc.usage
            },
            ..desc
        })
    };
    assert_eq!(
        check_texture_copy(&copy(whole(0, Color), whole(10, Color), 4, 4), dest_only)
            .map(copy_regions),
        invalid("source texture is not a copy source")
    );
    // Touching boxes in one subresource do not overlap, but would need the
    // subresource in two layouts at once.
    assert_eq!(
        check(shifted(0, 3, 1)),
        unsupported("copy within one subresource")
    );

    // Accepted: the sRGB partner, matching sample counts, a depth plane, and
    // one region per mip of a two-mip, two-layer window.
    assert_eq!(
        check(copy(whole(1, Color), whole(2, Color), 4, 4)).map(|r| r.len()),
        Ok(1)
    );
    assert!(check(copy(whole(6, Color), whole(7, Color), 4, 4)).is_ok());
    let depth = check(copy(whole(8, Depth), whole(9, Depth), 4, 4)).unwrap();
    assert_eq!((depth[0].src.aspect, depth[0].dst.aspect), (DEPTH, DEPTH));
    let window = |index, base_mip, x| TextureSubresource {
        texture: TextureId::new(index, 0),
        subresource: SubresourceRange {
            aspect: Color,
            base_mip,
            mip_count: 2,
            base_layer: 0,
            layer_count: 2,
        },
        offset: Offset3::new(x, x, 0),
    };
    let layers = |mip| Layers {
        aspect: COLOR,
        mip,
        base_layer: 0,
        count: 2,
    };
    let region = |mip| CopyRegion {
        src: layers(mip),
        src_offset: [1, 1, 0],
        dst: layers(mip + 1),
        dst_offset: [0, 0, 0],
        extent: [2, 2, 1],
    };
    assert_eq!(
        check(copy(window(3, 0, 1), window(4, 1, 0), 2, 2)),
        Ok(vec![region(0), region(1)])
    );
    // Mip 2 of the 8x8 texture is 2x2, so a box at (1, 1) does not fit it.
    assert_eq!(
        check(copy(window(3, 0, 0), window(4, 1, 1), 2, 2)),
        Err(GpuError::OutOfRange)
    );
    // Two mips of one texture are two subresources.
    let one = |base_mip| TextureSubresource {
        subresource: SubresourceRange {
            base_mip,
            mip_count: 1,
            ..window(3, 0, 1).subresource
        },
        ..window(3, 0, 1)
    };
    assert!(check(copy(one(0), one(1), 2, 2)).is_ok());
}

/// The buffers the copy tests name, by slot.
fn copy_buffers(id: BufferId) -> GpuResult<BufferDesc> {
    let usage = |copy_source, copy_dest| BufferUsage {
        copy_source,
        copy_dest,
        ..BufferUsage::NONE
    };
    Ok(match id.index() {
        0 => BufferDesc::new(512, BufferUsage::STAGING),
        1 => BufferDesc::new(512, usage(false, true)),
        2 => BufferDesc::new(512, usage(true, false)),
        _ => return Err(GpuError::InvalidHandle),
    })
}

#[test]
fn buffer_copies_count_texels_and_rows() {
    use TextureAspect::{Color, Depth, DepthStencil};
    let staging = BufferId::new(0, 0);
    let rows = |texture: TextureSubresource, row_pitch, slice_pitch, extent| BufferTextureCopy {
        buffer: staging,
        buffer_offset: 0,
        row_pitch,
        slice_pitch,
        texture,
        extent,
    };
    let check = |copy: BufferTextureCopy, to_texture| {
        check_buffer_texture_copy(&copy, to_texture, copy_textures, copy_buffers).map(buffer_region)
    };
    let both = |copy: BufferTextureCopy| {
        let up = check(copy, true);
        assert_eq!(up, check(copy, false), "{copy:?}");
        up
    };
    let rgba = whole(1, Color);
    let square = |side| Extent3::texture_2d(side, side);

    // The texture side, in MockHost's order.
    assert_eq!(
        both(rows(whole(99, Color), 16, 0, square(4))),
        Err(GpuError::InvalidHandle)
    );
    assert_eq!(
        both(rows(rgba, 16, 0, Extent3::new(4, 4, 0))),
        invalid("zero copy extent")
    );
    let layers = TextureSubresource {
        subresource: SubresourceRange {
            layer_count: 2,
            ..SubresourceRange::single(Color)
        },
        ..whole(3, Color)
    };
    assert_eq!(
        both(rows(layers, 32, 256, square(8))),
        invalid("buffer copy addresses one subresource")
    );
    assert_eq!(
        both(rows(whole(8, DepthStencil), 16, 0, square(4))),
        invalid("buffer copy needs one texture aspect")
    );
    assert_eq!(
        both(rows(whole(6, Color), 16, 0, square(4))),
        invalid("buffer copy needs one sample")
    );
    let source_only = rows(whole(10, Color), 4, 0, square(4));
    assert_eq!(
        check(source_only, true),
        invalid("texture is not a copy destination")
    );
    assert!(check(source_only, false).is_ok());
    // Then the buffer side.
    let small = rows(whole(0, Color), 4, 0, square(4));
    let with_buffer = |index| BufferTextureCopy {
        buffer: BufferId::new(index, 0),
        ..small
    };
    assert_eq!(both(with_buffer(9)), Err(GpuError::InvalidHandle));
    assert_eq!(
        check(with_buffer(1), true),
        invalid("buffer is not a copy source")
    );
    assert_eq!(
        check(with_buffer(2), false),
        invalid("buffer is not a copy destination")
    );
    assert!(check(with_buffer(1), false).is_ok() && check(with_buffer(2), true).is_ok());

    // The layout: texel-aligned offset and pitches, then the pitch sizes,
    // then the buffer range.
    let at = |buffer_offset, copy: BufferTextureCopy| BufferTextureCopy {
        buffer_offset,
        ..copy
    };
    let two = rows(rgba, 12, 0, Extent3::texture_2d(2, 1));
    assert_eq!(
        both(at(1, two)),
        invalid("buffer offset is not texel-aligned")
    );
    assert_eq!(
        both(rows(rgba, 10, 0, Extent3::texture_2d(2, 1))),
        invalid("row pitch is not texel-aligned")
    );
    assert_eq!(
        both(rows(rgba, 12, 6, Extent3::texture_2d(2, 1))),
        invalid("slice pitch is not texel-aligned")
    );
    assert_eq!(
        both(rows(rgba, 4, 0, Extent3::texture_2d(2, 1))),
        invalid("row pitch is too small")
    );
    let volume = whole(5, Color);
    assert_eq!(
        both(rows(volume, 16, 32, Extent3::new(4, 4, 4))),
        invalid("slice pitch is too small")
    );
    // 64 rows of 256 bytes do not fit 512 even though the first row does.
    assert_eq!(
        both(rows(rgba, 256, 0, square(64))),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(both(at(u64::MAX - 3, two)), Err(GpuError::OutOfRange));
    // The last byte at the buffer's end fits; one texel more does not.
    assert!(both(at(504, two)).is_ok());
    assert_eq!(both(at(508, two)), Err(GpuError::OutOfRange));

    // Vulkan counts the layout in texels and rows.
    let wide = rows(rgba, 0x8000_0000, 0, Extent3::texture_2d(1, 1));
    assert_eq!(both(wide), unsupported("row pitch above 2^31 - 1 bytes"));
    let thin = whole(12, Color);
    assert_eq!(
        both(rows(thin, 16, 68, Extent3::new(4, 4, 2))),
        unsupported("slice pitch that is not whole rows")
    );

    // Accepted regions: the pitch in texels, the slice pitch in rows (0 for
    // one slice), and the subresource, offset and extent as named.
    let image = |aspect, mip, base_layer| Layers {
        aspect,
        mip,
        base_layer,
        count: 1,
    };
    assert_eq!(
        both(at(
            4,
            rows(rgba.at(Offset3::new(1, 1, 0)), 32, 0, square(2))
        )),
        Ok(BufferRegion {
            buffer_offset: 4,
            row_length: 8,
            image_height: 0,
            image: image(COLOR, 0, 0),
            offset: [1, 1, 0],
            extent: [2, 2, 1],
        })
    );
    let slices = both(rows(thin, 16, 80, Extent3::new(4, 4, 2))).unwrap();
    assert_eq!((slices.row_length, slices.image_height), (4, 5));
    assert_eq!(slices.extent, [4, 4, 2]);
    let mip = TextureSubresource {
        subresource: SubresourceRange {
            base_mip: 2,
            base_layer: 1,
            ..SubresourceRange::single(Color)
        },
        ..whole(3, Color)
    };
    assert_eq!(
        both(rows(mip, 8, 0, square(2))).map(|region| region.image),
        Ok(image(COLOR, 2, 1))
    );
    // A combined format's depth plane is 4 bytes; D16's is 2 but still
    // starts on four bytes.
    let plane = both(rows(whole(8, Depth), 16, 0, square(4))).unwrap();
    assert_eq!((plane.row_length, plane.image), (4, image(DEPTH, 0, 0)));
    let half = rows(whole(11, Depth), 2, 0, square(1));
    assert_eq!(
        both(at(2, half)),
        invalid("buffer offset is not texel-aligned")
    );
    assert_eq!(both(at(4, half)).map(|region| region.row_length), Ok(1));
}

/// (#184) The portable boot path's depth-plane round trip: a 4x4 plane of a
/// `D32FloatS8Uint` texture copied in from a buffer and back out.
///
/// VkHost keeps no resource state of its own: each copy records the transfer
/// layout it names (`CopyDest` in, `CopySource` out) and the caller's
/// barriers put the image and the buffer there, as on D3D12. Reading the
/// plane back therefore needs its own chain, and a combined format's barrier
/// names both planes, because `separateDepthStencilLayouts` is off. Nothing
/// here infers a missing transition: a round trip with no barriers has no
/// device-free rule to refuse it, so the validation layer is the check on a
/// device, and the portable case must record the chain.
#[test]
fn a_combined_depth_plane_round_trip_needs_its_barrier_chain() {
    use TextureAspect::{Depth, DepthStencil};
    let texture = TextureId::new(0, 0);
    let buffer = BufferId::new(0, 0);
    let combined = texture_2d(4, 4, Format::D32FloatS8Uint, DEPTH_USAGE);
    let plane = BufferDesc::new(64, BufferUsage::STAGING);
    let copy = BufferTextureCopy {
        buffer,
        buffer_offset: 0,
        row_pitch: 16,
        slice_pitch: 0,
        texture: TextureSubresource::whole(texture, Depth),
        extent: Extent3::texture_2d(4, 4),
    };

    // Both directions name the depth plane, four texels of four bytes a row.
    for to_texture in [true, false] {
        let region = check_buffer_texture_copy(&copy, to_texture, |_| Ok(combined), |_| Ok(plane))
            .map(buffer_region);
        assert_eq!(
            region,
            Ok(BufferRegion {
                buffer_offset: 0,
                row_length: 4,
                image_height: 0,
                image: Layers {
                    aspect: DEPTH,
                    mip: 0,
                    base_layer: 0,
                    count: 1,
                },
                offset: [0, 0, 0],
                extent: [4, 4, 1],
            })
        );
    }

    // The chain: into the texture, then out of it. Each barrier names the
    // state the caller says the resource is in, which is the layout it moves
    // from (nothing is promoted or remembered).
    let check = |barriers: &[Barrier]| check_barriers(barriers, |_| Ok(plane), |_| Ok(combined));
    let planes = SubresourceRange::single(DepthStencil);
    let both = DEPTH | vk::ImageAspectFlags::STENCIL;
    let step = |before, after| {
        check(&[Barrier::texture(texture, planes, before, after)]).map(
            |checked| match checked[..] {
                [Checked::Texture(barrier)] => (barrier.aspect, barrier.before, barrier.after),
                ref other => panic!("{other:?}"),
            },
        )
    };
    assert_eq!(
        step(N::Common, N::CopyDest),
        Ok((both, Some(VkState::Common), VkState::CopyDest))
    );
    assert_eq!(
        step(N::CopyDest, N::CopySource),
        Ok((both, Some(VkState::CopyDest), VkState::CopySource))
    );
    let buffers =
        |before, after| check(&[Barrier::buffer(buffer, before, after)]).map(|checked| checked[0]);
    assert_eq!(
        buffers(N::Common, N::CopySource),
        Ok(Checked::Buffer(
            buffer,
            VkState::Common,
            VkState::CopySource
        ))
    );
    assert_eq!(
        buffers(N::CopySource, N::CopyDest),
        Ok(Checked::Buffer(
            buffer,
            VkState::CopySource,
            VkState::CopyDest
        ))
    );
    // The texture's and the buffer's transitions are one batch between the
    // two copies.
    let between = [
        Barrier::texture(texture, planes, N::CopyDest, N::CopySource),
        Barrier::buffer(buffer, N::CopySource, N::CopyDest),
    ];
    assert_eq!(check(&between).map(|checked| checked.len()), Ok(2));

    // The depth plane alone is not a barrier VkHost can record.
    let depth_only = [Barrier::texture(
        texture,
        SubresourceRange::single(Depth),
        N::CopyDest,
        N::CopySource,
    )];
    assert_eq!(
        check(&depth_only),
        unsupported("separate depth and stencil states")
    );
}

type TestTable = TextureTable<&'static str, &'static str>;

/// Level 0 of `texture`, as a view description.
fn level(texture: TextureId) -> TextureViewDesc {
    TextureViewDesc::level_zero(texture, Format::R8Unorm)
}

#[test]
fn texture_ids_are_generational_and_views_die_with_their_texture() {
    let desc = texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED);
    let mut table = TestTable::new();
    let a = table.insert(desc, "a", 0);
    let b = table.insert(desc.with_layers(2), "b", 0);
    let view_a = table.insert_view(level(a), "view a");
    let view_b = table.insert_view(level(b), "view b");
    let view_a2 = table.insert_view(level(a), "view a2");
    assert_eq!(table.desc(b).map(|desc| desc.array_layers), Ok(2));
    assert_eq!(table.view_texture(view_a2), Ok(a));
    // A view keeps the description a pass checks.
    assert_eq!(table.view(view_b), Ok((level(b), &"view b")));

    // Destroying B takes its view in place: A's later view keeps its id.
    assert_eq!(table.destroy(b, 0), (Some("b"), vec!["view b"]));
    assert_eq!(table.desc(b), Err(GpuError::InvalidHandle));
    assert_eq!(table.view_texture(view_b), Err(GpuError::InvalidHandle));
    assert_eq!(table.view(view_b), Err(GpuError::InvalidHandle));
    assert_eq!(table.view_texture(view_a2), Ok(a));
    // A stale id names nothing, also after its slot is reused.
    assert_eq!(table.destroy(b, 0), (None, vec![]));
    let c = table.insert(desc, "c", 0);
    assert_eq!(c.index(), b.index());
    assert_ne!(c.generation(), b.generation());
    assert_eq!(table.desc(b), Err(GpuError::InvalidHandle));
    let view_c = table.insert_view(level(c), "view c");
    assert_eq!(view_c.index(), view_b.index());
    assert_eq!(table.view_texture(view_b), Err(GpuError::InvalidHandle));

    // A view can go on its own, once.
    assert_eq!(table.destroy_view(view_a), Some("view a"));
    assert_eq!(table.destroy_view(view_a), None);
    assert_eq!(table.view_texture(view_a2), Ok(a));
    assert_eq!(table.get(a).map(|texture| texture.payload), Ok("a"));

    // Its slot goes to a view of another texture, which A does not take with it.
    let view_c2 = table.insert_view(level(c), "view c2");
    assert_eq!(view_c2.index(), view_a.index());
    assert_eq!(table.destroy(a, 0), (Some("a"), vec!["view a2"]));
    assert_eq!(table.view_texture(view_c2), Ok(c));
    assert_eq!(table.destroy(c, 0), (Some("c"), vec!["view c", "view c2"]));
    assert_eq!(table.iter_views().count(), 0);
}

#[test]
fn a_texture_still_moving_into_its_initial_state_is_retired() {
    let desc = texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED);
    let mut table = TestTable::new();
    let moving = table.insert(desc, "moving", 5);
    let settled = table.insert(desc, "settled", 3);
    table.insert_view(level(moving), "view");
    // Submission 5 may still run at 4: the image waits, the view goes now.
    assert_eq!(table.destroy(moving, 4), (None, vec!["view"]));
    assert_eq!(table.desc(moving), Err(GpuError::InvalidHandle));
    assert!(table.due(4).is_empty());
    assert_eq!(table.due(5), ["moving"]);
    assert!(table.due(u64::MAX).is_empty());
    assert_eq!(table.destroy(settled, 3), (Some("settled"), vec![]));

    // Teardown drains retired and live images and every view.
    let retired = table.insert(desc, "retired", 9);
    table.insert_view(level(retired), "gone with it");
    table.destroy(retired, 0);
    let live = table.insert(desc, "live", 0);
    table.insert_view(level(live), "live view");
    assert_eq!(table.drain(), (vec!["retired", "live"], vec!["live view"]));
    assert_eq!(table.drain(), (vec![], vec![]));
}

#[test]
fn a_queued_transition_keeps_its_texture_pending_until_the_flush_patches_it() {
    let desc = texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED);
    let mut table = TestTable::new();
    // Created with the never-complete value a queued transition carries.
    let queued = table.insert(desc, "queued", u64::MAX);
    let other = table.insert(desc, "other", u64::MAX);
    assert_eq!(table.get(queued).map(|texture| texture.ready), Ok(u64::MAX));

    // Destroyed before any flush: the image can never be released by a
    // completed value, so it is retired against the sentinel.
    assert_eq!(table.destroy(other, u64::MAX - 1), (None, vec![]));
    assert!(table.due(u64::MAX - 1).is_empty());

    // The flush submitted every queued barrier as host-timeline value 6.
    table.set_ready(queued, 6);
    assert_eq!(table.get(queued).map(|texture| texture.ready), Ok(6));
    // A texture destroyed meanwhile is simply skipped.
    table.set_ready(other, 6);
    assert_eq!(table.destroy(queued, 5), (None, vec![]));
    assert_eq!(table.due(6), ["queued"]);

    // Teardown releases what stayed pending.
    assert_eq!(table.drain(), (vec!["other"], vec![]));
}

#[test]
fn destroy_at_defers_image_until_post_transition_submission_completes() {
    let desc = texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED);
    let mut table = TestTable::new();
    // Initial transition completed at timeline value 2, while a later
    // submission using the texture is still in flight at value 5.
    let used = table.insert(desc, "used", 2);
    let idle = table.insert(desc, "idle", 2);
    let pending = table.insert(desc, "pending", u64::MAX);

    // `ready (2) <= completed (3) < last (5)`: image must retire at 5.
    assert_eq!(table.destroy_at(used, 5, 3), (None, vec![]));
    assert!(table.due(4).is_empty());
    assert_eq!(table.due(5), ["used"]);

    // When `last <= completed`, image releases immediately.
    assert_eq!(table.destroy_at(idle, 3, 3), (Some("idle"), vec![]));

    // A never-flushed pending transition stays pinned at `u64::MAX`.
    assert_eq!(table.destroy_at(pending, 5, 5), (None, vec![]));
    assert!(table.due(u64::MAX - 1).is_empty());
    assert_eq!(table.drain(), (vec!["pending"], vec![]));
}
#[test]
fn an_idle_wait_releases_only_what_its_watermark_covers() {
    // `wait_idle` saw host-timeline value 3 under the submission lock. Once
    // the lock is free another thread submits a texture's initial transition
    // as 4 and destroys the texture, so it is retired against 4; a list is
    // retired against 4 too. The idle wait did not cover 4.
    let desc = texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED);
    let mut commands: Commands<&str, u32> = Commands::new();
    let mut table = TestTable::new();
    let covered = table.insert(desc, "covered", 3);
    let newer = table.insert(desc, "newer", 4);
    assert_eq!(table.destroy(covered, 2), (None, vec![]));
    assert_eq!(table.destroy(newer, 3), (None, vec![]));
    commands.retire(3, Retired::List("covered list"));
    commands.retire(4, Retired::List("newer list"));
    commands.retire(4, Retired::Fence(9));

    let watermark = 3;
    assert_eq!(
        collect_due(&mut commands, &mut table, watermark),
        (vec![Retired::List("covered list")], vec!["covered"])
    );
    // Nothing newer than the watermark was released; it goes with its own
    // submission.
    assert_eq!(
        collect_due(&mut commands, &mut table, watermark),
        (vec![], vec![])
    );
    assert_eq!(
        collect_due(&mut commands, &mut table, 4),
        (
            vec![Retired::List("newer list"), Retired::Fence(9)],
            vec!["newer"]
        )
    );
}

#[test]
fn a_list_whose_texture_was_destroyed_is_refused_until_reset() {
    let desc = texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED);
    let mut table = TestTable::new();
    let texture = table.insert(desc, "texture", 0);
    let mut commands: Commands<&str, u32> = Commands::new();
    let list: CommandListId = commands.create_list("list", CommandListKind::Copy);
    commands.begun(list, None);
    commands.uses(list, &[texture.into(), BufferId::new(0, 0).into()]);
    let live = |table: &TestTable, used| match used {
        Used::Texture(texture) => table.desc(texture).is_ok(),
        _ => true,
    };
    assert_eq!(
        commands.recording(list, |used| live(&table, used)),
        Ok("list")
    );

    // Vulkan invalidated the command buffer with the image.
    table.destroy(texture, 0);
    assert_eq!(
        commands.recording(list, |used| live(&table, used)),
        Err(GpuError::InvalidHandle)
    );
    commands.ended(list, true);
    let lists = [list];
    let submit = gantry_host_api::command::SubmitDesc::new(&lists);
    assert_eq!(
        commands
            .plan(
                &submit,
                &Fences::new(),
                |used| live(&table, used),
                |_| Ok(0),
                1
            )
            .map(|plan| plan.lists),
        Err(GpuError::InvalidHandle)
    );
    commands.reset(list).unwrap();
    commands.begun(list, None);
    assert_eq!(
        commands.recording(list, |used| live(&table, used)),
        Ok("list")
    );
}

// â”€â”€ RFC 0011 (F1) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// Every neutral format, so a variant a rule forgot fails its test.
const EVERY_FORMAT: [Format; 64] = [
    Format::R8Unorm,
    Format::R8G8B8A8Unorm,
    Format::R8G8B8A8UnormSrgb,
    Format::B8G8R8A8Unorm,
    Format::B8G8R8A8UnormSrgb,
    Format::R16Float,
    Format::R16G16Float,
    Format::R16G16B16A16Float,
    Format::R11G11B10Float,
    Format::R32Float,
    Format::R32Uint,
    Format::R32G32B32A32Float,
    Format::R32G32Float,
    Format::R16G16Unorm,
    Format::R8Uint,
    Format::A8Unorm,
    Format::R16Uint,
    Format::R8Snorm,
    Format::R8Sint,
    Format::R8G8Unorm,
    Format::R8G8Snorm,
    Format::R8G8Uint,
    Format::R8G8Sint,
    Format::R8G8B8A8Snorm,
    Format::R8G8B8A8Uint,
    Format::R8G8B8A8Sint,
    Format::R16Unorm,
    Format::R16Snorm,
    Format::R16Sint,
    Format::R16G16Snorm,
    Format::R16G16Uint,
    Format::R16G16Sint,
    Format::R16G16B16A16Unorm,
    Format::R16G16B16A16Snorm,
    Format::R16G16B16A16Uint,
    Format::R16G16B16A16Sint,
    Format::R32Sint,
    Format::R32G32Uint,
    Format::R32G32Sint,
    Format::R32G32B32A32Uint,
    Format::R32G32B32A32Sint,
    Format::R10G10B10A2Unorm,
    Format::R10G10B10A2Uint,
    Format::R9G9B9E5Ufloat,
    Format::B5G6R5Unorm,
    Format::B5G5R5A1Unorm,
    Format::Bc1Unorm,
    Format::Bc1UnormSrgb,
    Format::Bc2Unorm,
    Format::Bc2UnormSrgb,
    Format::Bc3Unorm,
    Format::Bc3UnormSrgb,
    Format::Bc4Unorm,
    Format::Bc4Snorm,
    Format::Bc5Unorm,
    Format::Bc5Snorm,
    Format::Bc6hUfloat,
    Format::Bc6hSfloat,
    Format::Bc7Unorm,
    Format::Bc7UnormSrgb,
    Format::D16Unorm,
    Format::D24UnormS8Uint,
    Format::D32Float,
    Format::D32FloatS8Uint,
];

/// The six usages in `check_format_usage`'s order, with the feature each needs
/// and the name it is refused by.
fn usage_rows() -> [(TextureUsage, vk::FormatFeatureFlags, &'static str); 6] {
    use vk::FormatFeatureFlags as F;
    let only = |usage: TextureUsage| usage;
    [
        (
            only(TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            }),
            F::SAMPLED_IMAGE,
            "sampled",
        ),
        (
            only(TextureUsage {
                render_target: true,
                ..TextureUsage::NONE
            }),
            F::COLOR_ATTACHMENT,
            "render target",
        ),
        (
            only(TextureUsage {
                depth_stencil: true,
                ..TextureUsage::NONE
            }),
            F::DEPTH_STENCIL_ATTACHMENT,
            "depth stencil",
        ),
        (
            only(TextureUsage {
                unordered_access: true,
                ..TextureUsage::NONE
            }),
            F::STORAGE_IMAGE,
            "storage",
        ),
        (
            only(TextureUsage {
                copy_source: true,
                ..TextureUsage::NONE
            }),
            F::TRANSFER_SRC,
            "copy source",
        ),
        (
            only(TextureUsage {
                copy_dest: true,
                ..TextureUsage::NONE
            }),
            F::TRANSFER_DST,
            "copy destination",
        ),
    ]
}

/// (RFC 0011 decision 12.6) `create_texture`'s usage check, driven with
/// feature sets that lack each usage in turn: for every mapped format and
/// every usage the refusal is `"texture format usage: <Format> <usage>"`, and
/// a format with the feature accepts the usage.
#[test]
fn every_mapped_format_names_each_missing_usage() {
    let rows = usage_rows();
    let all = rows
        .iter()
        .fold(vk::FormatFeatureFlags::empty(), |all, (_, feature, _)| {
            all | *feature
        });
    // The macro's table is the mapped formats, plus `A8Unorm`, whose rule is
    // the same set of names.
    for format in EVERY_FORMAT {
        let named = MAPPED_FORMATS.contains(&format);
        assert_eq!(
            named,
            vk_format(format).is_some() || format == Format::A8Unorm,
            "{format:?}"
        );
    }
    for &format in MAPPED_FORMATS {
        for (usage, feature, name) in rows {
            let expected = format!("texture format usage: {format:?} {name}");
            assert_eq!(check_format_usage(format, usage, all), Ok(()), "{format:?}");
            let lacking = all & !feature;
            assert_eq!(
                check_format_usage(format, usage, lacking),
                Err(GpuError::Unsupported(Box::leak(expected.into_boxed_str()))),
                "{format:?} {name}"
            );
            // A format lacking only another usage's feature takes this one.
            for (_, other, _) in rows {
                if other != feature {
                    assert_eq!(check_format_usage(format, usage, all & !other), Ok(()));
                }
            }
        }
        // Several usages: the first one the device lacks, in the fixed order
        // sampled, render target, depth stencil, storage, copy source, copy
        // destination.
        let everything = rows
            .iter()
            .fold(TextureUsage::NONE, |all, (usage, _, _)| TextureUsage {
                sampled: all.sampled || usage.sampled,
                render_target: all.render_target || usage.render_target,
                depth_stencil: all.depth_stencil || usage.depth_stencil,
                unordered_access: all.unordered_access || usage.unordered_access,
                copy_source: all.copy_source || usage.copy_source,
                copy_dest: all.copy_dest || usage.copy_dest,
            });
        for (index, (_, _, name)) in rows.iter().enumerate() {
            let lacking = rows[index..]
                .iter()
                .fold(all, |features, (_, feature, _)| features & !*feature);
            let expected = format!("texture format usage: {format:?} {name}");
            assert_eq!(
                check_format_usage(format, everything, lacking),
                Err(GpuError::Unsupported(Box::leak(expected.into_boxed_str()))),
                "{format:?}: first missing is {name}"
            );
        }
    }
    // The three formats this slice maps, by their documented names.
    assert_eq!(
        check_format_usage(
            Format::R16G16Unorm,
            rows[3].0,
            all & !vk::FormatFeatureFlags::STORAGE_IMAGE
        ),
        unsupported("texture format usage: R16G16Unorm storage")
    );
    // A format the host has no mapping for stays `"texture format"`.
    assert_eq!(
        check_format_usage(Format::R32G32Float, TextureUsage::NONE, all),
        Ok(())
    );
}

/// The device-free half of `create_texture`'s mapping row: the three new
/// formats are accepted by `check_texture_desc` and map to their own Vulkan
/// format, and nothing else is tried.
#[test]
fn the_three_ordinary_formats_pass_the_description_rows() {
    let features = features();
    for (format, expected) in [
        (Format::R32G32Float, vk::Format::R32G32_SFLOAT),
        (Format::R16G16Unorm, vk::Format::R16G16_UNORM),
        (Format::R16Uint, vk::Format::R16_UINT),
        (Format::R8Uint, vk::Format::R8_UINT),
        (Format::B5G6R5Unorm, vk::Format::R5G6B5_UNORM_PACK16),
        (Format::B5G5R5A1Unorm, vk::Format::A1R5G5B5_UNORM_PACK16),
    ] {
        let desc = texture_2d(13, 7, format, TextureUsage::RENDER_TARGET);
        assert_eq!(check_texture_desc(&desc, &features), Ok(expected));
        let desc = texture_2d(13, 7, format, TextureUsage::SAMPLED);
        assert_eq!(check_texture_desc(&desc, &features), Ok(expected));
        // A depth usage on a colour format is the same refusal as any other.
        let depth = texture_2d(13, 7, format, DEPTH_USAGE);
        assert_eq!(
            check_texture_desc(&depth, &features),
            invalid("depth usage on a colour format")
        );
    }
}

/// RFC 0011 section 6.2: while the reported rule is `NONE`, every `A8Unorm`
/// texture is refused by the first usage neither path carries, and a rule
/// changes which usage that is. A texture the native rule carries is the
/// alpha-only format (F2a); one only the fallback would carry stays refused
/// until F2b maps it.
#[test]
fn an_a8_texture_is_refused_by_the_first_usage_its_rule_does_not_carry() {
    use gantry_host_api::device::A8Support;
    let rows = usage_rows();
    let a8 = |usage: TextureUsage| texture_2d(8, 8, Format::A8Unorm, usage);
    let none = features();
    assert_eq!(none.a8, A8Support::NONE);
    for (usage, _, name) in rows {
        // Whichever single usage is asked for, the rule names it.
        let expected = format!("texture format usage: A8Unorm {name}");
        let refused = check_texture_desc(&a8(usage), &none);
        assert_eq!(
            refused,
            Err(GpuError::Unsupported(Box::leak(expected.into_boxed_str()))),
            "{name}"
        );
    }
    // The documented example: a sampled texture.
    assert_eq!(
        check_texture_desc(&a8(TextureUsage::SAMPLED), &none),
        unsupported("texture format usage: A8Unorm sampled")
    );
    assert_eq!(
        check_texture_desc(&a8(TextureUsage::RENDER_TARGET), &none),
        unsupported("texture format usage: A8Unorm render target")
    );
    let copies = TextureUsage {
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    assert_eq!(
        check_texture_desc(&a8(copies), &none),
        unsupported("texture format usage: A8Unorm copy source")
    );
    // A rule that carries some usages names the first one it does not.
    let sampled_only = HostFeatures {
        a8: A8Support {
            native: TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
            fallback: false,
        },
        ..features()
    };
    // `TextureUsage::SAMPLED` also copies, which this rule does not carry.
    assert_eq!(
        check_texture_desc(&a8(TextureUsage::SAMPLED), &sampled_only),
        unsupported("texture format usage: A8Unorm copy source")
    );
    let just_sampled = TextureUsage {
        sampled: true,
        ..TextureUsage::NONE
    };
    assert_eq!(
        check_texture_desc(&a8(just_sampled), &sampled_only),
        // F2a: a texture the rule gives the native path is the alpha-only
        // format, never `R8_UNORM`.
        Ok(vk::Format::A8_UNORM_KHR)
    );
    // The native path does not look at the sample count: the device's own
    // limit answers later (`"texture sample count"`), never a switch of path.
    let msaa_sampled = TextureDesc {
        sample_count: 4,
        ..a8(just_sampled)
    };
    assert_eq!(
        check_texture_desc(&msaa_sampled, &sampled_only),
        Ok(vk::Format::A8_UNORM_KHR)
    );
    let wants_more = TextureUsage {
        unordered_access: true,
        ..TextureUsage::SAMPLED
    };
    assert_eq!(
        check_texture_desc(&a8(wants_more), &sampled_only),
        unsupported("texture format usage: A8Unorm storage")
    );
    // The fallback carries what `FALLBACK_USAGE` names, so storage is still
    // the refusal, and a multisampled texture the native path does not carry
    // is `"a8 multisampling"`.
    let fallback_only = HostFeatures {
        a8: A8Support {
            native: TextureUsage::NONE,
            fallback: true,
        },
        ..features()
    };
    assert_eq!(
        check_texture_desc(&a8(wants_more), &fallback_only),
        unsupported("texture format usage: A8Unorm storage")
    );
    let msaa = TextureDesc {
        sample_count: 4,
        ..a8(TextureUsage::RENDER_TARGET)
    };
    assert_eq!(
        check_texture_desc(&msaa, &fallback_only),
        unsupported("a8 multisampling")
    );
    // The other description rows come first: a zero extent is still its own
    // refusal, not the rule's.
    assert_eq!(
        check_texture_desc(
            &texture_2d(0, 8, Format::A8Unorm, TextureUsage::SAMPLED),
            &none
        ),
        invalid("zero texture extent")
    );
}

/// RFC 0011 section 4.2: a texture copy takes the two typeless groups, byte
/// for byte, both ways; a view of the other member stays refused; the other
/// pairs stay refused.
#[test]
fn texture_copies_take_the_typeless_groups_and_views_do_not() {
    use TextureAspect::Color;
    const COPYABLE: TextureUsage = TextureUsage::SAMPLED;
    let by_slot = |id: TextureId| {
        let format = match id.index() {
            0 => Format::R8Unorm,
            1 => Format::R8Uint,
            2 => Format::R16G16Float,
            3 => Format::R16G16Unorm,
            4 => Format::R32G32Float,
            5 => Format::A8Unorm,
            6 => Format::R16Float,
            7 => Format::R16Uint,
            _ => return Err(GpuError::InvalidHandle),
        };
        Ok(texture_2d(13, 7, format, COPYABLE))
    };
    let check = |from: u32, to: u32| {
        let copy = TextureCopy {
            src: whole(from, Color),
            dst: whole(to, Color),
            extent: Extent3::texture_2d(13, 7),
        };
        check_texture_copy(&copy, by_slot).map(copy_regions)
    };
    for (from, to) in [(0, 1), (1, 0), (2, 3), (3, 2), (6, 7), (7, 6)] {
        let regions = check(from, to).unwrap_or_else(|error| panic!("{from}->{to}: {error:?}"));
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].extent, [13, 7, 1]);
    }
    // The same format still copies, and the other pairs do not.
    for same in 0..8 {
        assert!(check(same, same).is_err(), "one subresource is its own row");
    }
    for (from, to) in [
        (4, 2),
        (2, 4),
        (4, 3),
        (5, 0),
        (0, 5),
        (5, 1),
        (1, 5),
        (0, 2),
        (1, 3),
        (7, 1),
        (1, 7),
        (7, 2),
        (6, 2),
        (6, 4),
    ] {
        assert_eq!(
            check(from, to),
            invalid("copy formats are incompatible"),
            "{from}->{to}"
        );
    }
    // The pairs are the shared rule's, and nothing wider.
    for (src, dst) in [
        (Format::R8Unorm, Format::R8Uint),
        (Format::R16Float, Format::R16Uint),
        (Format::R16G16Float, Format::R16G16Unorm),
    ] {
        assert!(copy_compatible(src, dst) && copy_compatible(dst, src));
        // A view keeps the exact/sRGB rule: the other member is a cast.
        assert!(!format_compatible(src, dst) && !format_compatible(dst, src));
        let texture = texture_2d(4, 4, src, TextureUsage::SAMPLED);
        let cast = TextureViewDesc::level_zero(TextureId::new(0, 0), dst);
        assert_eq!(
            check_view(&cast, |_| Ok(texture), true),
            invalid("view format is incompatible with the texture")
        );
        let same = TextureViewDesc::level_zero(TextureId::new(0, 0), src);
        assert!(check_view(&same, |_| Ok(texture), true).is_ok());
    }
}

#[test]
fn bc_feature_gating_dimensions_and_multisampling_are_refused() {
    let disabled = features();
    let enabled = HostFeatures {
        texture_compression_bc: true,
        ..disabled
    };
    let bc_formats = [
        (Format::Bc1Unorm, vk::Format::BC1_RGBA_UNORM_BLOCK),
        (Format::Bc1UnormSrgb, vk::Format::BC1_RGBA_SRGB_BLOCK),
        (Format::Bc2Unorm, vk::Format::BC2_UNORM_BLOCK),
        (Format::Bc2UnormSrgb, vk::Format::BC2_SRGB_BLOCK),
        (Format::Bc3Unorm, vk::Format::BC3_UNORM_BLOCK),
        (Format::Bc3UnormSrgb, vk::Format::BC3_SRGB_BLOCK),
        (Format::Bc4Unorm, vk::Format::BC4_UNORM_BLOCK),
        (Format::Bc4Snorm, vk::Format::BC4_SNORM_BLOCK),
        (Format::Bc5Unorm, vk::Format::BC5_UNORM_BLOCK),
        (Format::Bc5Snorm, vk::Format::BC5_SNORM_BLOCK),
        (Format::Bc6hUfloat, vk::Format::BC6H_UFLOAT_BLOCK),
        (Format::Bc6hSfloat, vk::Format::BC6H_SFLOAT_BLOCK),
        (Format::Bc7Unorm, vk::Format::BC7_UNORM_BLOCK),
        (Format::Bc7UnormSrgb, vk::Format::BC7_SRGB_BLOCK),
    ];
    for (format, vk_fmt) in bc_formats {
        let valid = texture_2d(8, 8, format, TextureUsage::SAMPLED);
        assert_eq!(
            check_texture_desc(&valid, &disabled),
            unsupported("texture compression bc"),
            "{format:?}"
        );
        assert_eq!(check_texture_desc(&valid, &enabled), Ok(vk_fmt));

        let d1 = TextureDesc::texture_1d(8, format, TextureUsage::SAMPLED);
        assert_eq!(
            check_texture_desc(&d1, &enabled),
            unsupported("1D compressed texture"),
            "{format:?}"
        );

        let mut msaa = TextureDesc::texture_2d(8, 8, format, TextureUsage::SAMPLED);
        msaa.sample_count = 4;
        assert_eq!(
            check_texture_desc(&msaa, &enabled),
            unsupported("multisampled compressed texture"),
            "{format:?}"
        );
    }
}

#[test]
fn bc_buffer_texture_copies_validate_blocks_edges_and_texel_pitches() {
    let copy_dest = TextureUsage {
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let mip_chain = TextureDesc::texture_2d(6, 6, Format::Bc7Unorm, copy_dest).with_mips(3);
    let large_tex = TextureDesc::texture_2d(8, 8, Format::Bc1Unorm, copy_dest);
    let vol_bc = TextureDesc::texture_3d(6, 6, 2, Format::Bc1Unorm, copy_dest);

    let staging = BufferDesc::new;
    let level_range = |mip: u32| SubresourceRange {
        aspect: TextureAspect::Color,
        base_mip: mip,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };

    // Full mips of 6x6 -> 3x3 -> 1x1 Bc7 (16 B / 4x4 block).
    for (mip, ext, blocks, row_pitch, need_bytes) in [
        (0u32, Extent3::texture_2d(6, 6), 2u32, 32u32, 64u64),
        (1, Extent3::texture_2d(3, 3), 1, 16, 16),
        (2, Extent3::texture_2d(1, 1), 1, 16, 16),
    ] {
        let copy = BufferTextureCopy {
            buffer: BufferId::new(0, 0),
            buffer_offset: 0,
            row_pitch,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: TextureId::new(0, 0),
                subresource: level_range(mip),
                offset: Offset3::ZERO,
            },
            extent: ext,
        };
        let region = check_buffer_texture_copy(
            &copy,
            true,
            |_| Ok(mip_chain),
            |_| Ok(staging(need_bytes, BufferUsage::STAGING)),
        )
        .unwrap();
        assert_eq!(region.buffer_row_length, blocks * 4);
        assert_eq!(region.buffer_image_height, 0);
        assert_eq!(
            check_buffer_texture_copy(
                &copy,
                true,
                |_| Ok(mip_chain),
                |_| Ok(staging(need_bytes - 1, BufferUsage::STAGING)),
            )
            .map(|_| ()),
            Err(GpuError::OutOfRange)
        );
    }

    // Right/bottom edge 2x2 at (4, 4) inside 6x6 passes; interior 2x2 in 8x8 fails.
    let edge_copy = BufferTextureCopy {
        buffer: BufferId::new(0, 0),
        buffer_offset: 0,
        row_pitch: 16,
        slice_pitch: 0,
        texture: TextureSubresource {
            texture: TextureId::new(0, 0),
            subresource: level_range(0),
            offset: Offset3 { x: 4, y: 4, z: 0 },
        },
        extent: Extent3::texture_2d(2, 2),
    };
    assert!(check_buffer_texture_copy(
        &edge_copy,
        true,
        |_| Ok(mip_chain),
        |_| Ok(staging(64, BufferUsage::STAGING))
    )
    .is_ok());

    let interior_unaligned = BufferTextureCopy {
        texture: TextureSubresource {
            offset: Offset3::ZERO,
            ..edge_copy.texture
        },
        ..edge_copy
    };
    assert_eq!(
        check_buffer_texture_copy(
            &interior_unaligned,
            true,
            |_| Ok(large_tex),
            |_| Ok(staging(64, BufferUsage::STAGING))
        )
        .map(|_| ()),
        invalid("block-compressed copy extent is not block-aligned")
    );

    let unaligned_offset = BufferTextureCopy {
        texture: TextureSubresource {
            offset: Offset3 { x: 2, y: 0, z: 0 },
            ..edge_copy.texture
        },
        extent: Extent3::texture_2d(4, 4),
        ..edge_copy
    };
    assert_eq!(
        check_buffer_texture_copy(
            &unaligned_offset,
            true,
            |_| Ok(large_tex),
            |_| Ok(staging(64, BufferUsage::STAGING))
        )
        .map(|_| ()),
        invalid("block-compressed copy offset is not block-aligned")
    );

    // Alignment checks for 8-byte BC1 vs 16-byte BC7.
    let bad_bc7_buf_off = BufferTextureCopy {
        buffer_offset: 8,
        row_pitch: 32,
        slice_pitch: 0,
        texture: TextureSubresource::whole(TextureId::new(0, 0), TextureAspect::Color),
        extent: Extent3::texture_2d(6, 6),
        buffer: BufferId::new(0, 0),
    };
    assert_eq!(
        check_buffer_texture_copy(
            &bad_bc7_buf_off,
            true,
            |_| Ok(mip_chain),
            |_| Ok(staging(256, BufferUsage::STAGING))
        )
        .map(|_| ()),
        invalid("buffer offset is not block-aligned")
    );

    // 3D BC1 copy checks slice pitch in block rows and texel height in VkBufferImageCopy.
    let vol_copy = BufferTextureCopy {
        buffer: BufferId::new(0, 0),
        buffer_offset: 0,
        row_pitch: 16,
        slice_pitch: 32,
        texture: TextureSubresource::whole(TextureId::new(0, 0), TextureAspect::Color),
        extent: Extent3 {
            width: 6,
            height: 6,
            depth: 2,
        },
    };
    let region = check_buffer_texture_copy(
        &vol_copy,
        true,
        |_| Ok(vol_bc),
        |_| Ok(staging(64, BufferUsage::STAGING)),
    )
    .unwrap();
    assert_eq!(region.buffer_row_length, 8);
    assert_eq!(region.buffer_image_height, 8);
}

#[test]
fn all_srgb_pairs_set_mutable_flag_and_allow_srgb_views() {
    for (a, b) in [
        (Format::R8G8B8A8Unorm, Format::R8G8B8A8UnormSrgb),
        (Format::B8G8R8A8Unorm, Format::B8G8R8A8UnormSrgb),
        (Format::Bc1Unorm, Format::Bc1UnormSrgb),
        (Format::Bc2Unorm, Format::Bc2UnormSrgb),
        (Format::Bc3Unorm, Format::Bc3UnormSrgb),
        (Format::Bc7Unorm, Format::Bc7UnormSrgb),
    ] {
        for (tex_fmt, view_fmt) in [(a, b), (b, a)] {
            let desc = texture_2d(8, 8, tex_fmt, TextureUsage::SAMPLED);
            assert!(image_flags(&desc, false).contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
            let view = TextureViewDesc::level_zero(TextureId::new(0, 0), view_fmt);
            assert!(check_view(&view, |_| Ok(desc), true).is_ok());
        }
    }
}

/// (#328) A texture created in an sRGB format takes a usage a view exercises
/// from its linear partner: storage is linear-only on Vulkan, and the image
/// is then extended-usage with both formats listed.
#[test]
fn an_srgb_texture_borrows_view_usages_from_its_partner() {
    use vk::FormatFeatureFlags as F;
    let via = check_format_usage_via_partner;
    let usage = |sampled, render_target, unordered_access, copy_source, copy_dest| TextureUsage {
        sampled,
        render_target,
        unordered_access,
        copy_source,
        copy_dest,
        ..TextureUsage::NONE
    };
    let srgb = F::SAMPLED_IMAGE | F::COLOR_ATTACHMENT | F::TRANSFER_SRC | F::TRANSFER_DST;
    let linear = srgb | F::STORAGE_IMAGE;
    let name = Format::R8G8B8A8UnormSrgb;
    let storage = usage(false, false, true, false, false);
    // Storage: the sRGB format lacks it and its partner has it.
    assert_eq!(via(name, storage, srgb, Some(linear)), Ok(true));
    assert_eq!(
        via(
            name,
            usage(true, true, true, true, true),
            srgb,
            Some(linear)
        ),
        Ok(true)
    );
    // Nothing borrowed, nothing extended.
    assert_eq!(
        via(
            name,
            usage(true, true, false, true, true),
            srgb,
            Some(linear)
        ),
        Ok(false)
    );
    assert_eq!(via(name, storage, linear, Some(linear)), Ok(false));
    // The partner lacks it too (the BC pairs, say): the sRGB format's own
    // refusal, naming the texture's format.
    assert_eq!(
        via(Format::Bc1UnormSrgb, storage, srgb, Some(srgb)),
        unsupported("texture format usage: Bc1UnormSrgb storage")
    );
    // A format with no partner is `check_format_usage` alone.
    assert_eq!(
        via(Format::R8Unorm, storage, srgb, None),
        unsupported("texture format usage: R8Unorm storage")
    );
    // A copy acts on the image itself, so a transfer feature is never
    // borrowed, and a partner's attachment or sampling is borrowed like
    // storage.
    let linear_only_copy = linear | F::TRANSFER_DST;
    assert_eq!(
        via(
            name,
            usage(false, false, false, false, true),
            srgb & !F::TRANSFER_DST,
            Some(linear_only_copy)
        ),
        unsupported("texture format usage: R8G8B8A8UnormSrgb copy destination")
    );
    assert_eq!(
        via(
            name,
            usage(true, false, false, false, false),
            srgb & !F::SAMPLED_IMAGE,
            Some(linear)
        ),
        Ok(true)
    );
    // The first usage neither format has is the one named, in
    // `check_format_usage`'s order.
    assert_eq!(
        via(
            name,
            usage(true, false, true, false, true),
            F::SAMPLED_IMAGE,
            Some(F::SAMPLED_IMAGE)
        ),
        unsupported("texture format usage: R8G8B8A8UnormSrgb storage")
    );
}

/// (#328) `EXTENDED_USAGE` rides on `MUTABLE_FORMAT` and only when asked; the
/// format list names exactly the texture's own format and its partner's.
#[test]
fn an_srgb_pair_image_is_extended_only_on_request_and_lists_both_formats() {
    use vk::ImageCreateFlags as C;
    let srgb = texture_2d(8, 8, Format::R8G8B8A8UnormSrgb, TextureUsage::SAMPLED);
    let linear = texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    assert_eq!(image_flags(&srgb, false), C::MUTABLE_FORMAT);
    assert_eq!(
        image_flags(&srgb, true),
        C::MUTABLE_FORMAT | C::EXTENDED_USAGE
    );
    assert_eq!(
        image_flags(&linear, true),
        C::MUTABLE_FORMAT | C::EXTENDED_USAGE
    );
    // A format with no partner has no mutable image to extend.
    let plain = texture_2d(8, 8, Format::R32Float, TextureUsage::SAMPLED);
    assert_eq!(image_flags(&plain, true), C::empty());
    assert_eq!(image_view_formats(&plain), None);
    assert_eq!(
        image_view_formats(&srgb),
        Some([vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM])
    );
    assert_eq!(
        image_view_formats(&linear),
        Some([vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB])
    );
    // Every pair lists two distinct formats `create_texture_view` accepts.
    for (a, b) in [
        (Format::B8G8R8A8Unorm, Format::B8G8R8A8UnormSrgb),
        (Format::Bc1Unorm, Format::Bc1UnormSrgb),
        (Format::Bc2Unorm, Format::Bc2UnormSrgb),
        (Format::Bc3Unorm, Format::Bc3UnormSrgb),
        (Format::Bc7Unorm, Format::Bc7UnormSrgb),
    ] {
        let formats = image_view_formats(&texture_2d(8, 8, a, TextureUsage::SAMPLED)).unwrap();
        assert_eq!(formats, [vk_format(a).unwrap(), vk_format(b).unwrap()]);
        assert_ne!(formats[0], formats[1]);
    }
}

/// (#328) The creation path's two wiring points that need no device: the
/// format list the query and the creation each chain, and the meaning of the
/// query's `ERROR_FORMAT_NOT_SUPPORTED` for an extended image.
#[test]
fn an_extended_srgb_query_failure_names_the_usage_and_the_list_holds_the_pair() {
    use vk::FormatFeatureFlags as F;
    let usage = TextureUsage {
        sampled: true,
        unordered_access: true,
        ..TextureUsage::NONE
    };
    let desc = texture_2d(8, 8, Format::R8G8B8A8UnormSrgb, usage);
    let own = F::SAMPLED_IMAGE | F::COLOR_ATTACHMENT;
    let not_supported = vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    // Extended: the driver would not extend the usage, so the usage the
    // format lacks is named.
    assert_eq!(
        image_query_error(not_supported, true, &desc, own),
        GpuError::Unsupported("texture format usage: R8G8B8A8UnormSrgb storage")
    );
    // Not extended: the combination itself is the format's refusal.
    assert_eq!(
        image_query_error(not_supported, false, &desc, own),
        GpuError::Unsupported("texture format")
    );
    // Extended, but the format's own features cover the request: nothing to
    // name, so the format.
    assert_eq!(
        image_query_error(not_supported, true, &desc, own | F::STORAGE_IMAGE),
        GpuError::Unsupported("texture format")
    );
    assert_eq!(
        image_query_error(vk::Result::ERROR_DEVICE_LOST, true, &desc, own),
        GpuError::DeviceLost
    );

    // Each chain builds its own list from the same two formats; a format with
    // no partner chains an empty one nowhere (the caller skips `push_next`).
    let formats = image_view_formats(&desc);
    for _ in 0..2 {
        let list = image_format_list(formats.as_ref());
        assert_eq!(list.view_format_count, 2);
        let listed = unsafe { std::slice::from_raw_parts(list.p_view_formats, 2) };
        assert_eq!(
            listed,
            [vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM]
        );
    }
    assert_eq!(image_format_list(None).view_format_count, 0);
}

#[test]
fn typeless_copy_groups_cover_uncompressed_and_bc_formats() {
    let tex_a = TextureId::new(0, 0);
    let tex_b = TextureId::new(1, 0);
    let copy_source = TextureUsage {
        copy_source: true,
        ..TextureUsage::NONE
    };
    let copy_dest = TextureUsage {
        copy_dest: true,
        ..TextureUsage::NONE
    };
    for (src_fmt, dst_fmt, expected_ok) in [
        (Format::R8Unorm, Format::R8Sint, true),
        (Format::R10G10B10A2Unorm, Format::R10G10B10A2Uint, true),
        (Format::R32Float, Format::R32Sint, true),
        (Format::Bc4Unorm, Format::Bc4Snorm, true),
        (Format::Bc5Unorm, Format::Bc5Snorm, true),
        (Format::Bc6hUfloat, Format::Bc6hSfloat, true),
        (Format::Bc1Unorm, Format::Bc1UnormSrgb, true),
        (Format::Bc1Unorm, Format::Bc4Unorm, false),
        (Format::R9G9B9E5Ufloat, Format::R32Uint, true),
        (Format::R32Uint, Format::R9G9B9E5Ufloat, true),
    ] {
        let src = TextureDesc::texture_2d(8, 8, src_fmt, copy_source);
        let dst = TextureDesc::texture_2d(8, 8, dst_fmt, copy_dest);
        let copy = TextureCopy {
            src: TextureSubresource::whole(tex_a, TextureAspect::Color),
            dst: TextureSubresource::whole(tex_b, TextureAspect::Color),
            extent: Extent3::texture_2d(8, 8),
        };
        let res = check_texture_copy(&copy, |id| if id == tex_a { Ok(src) } else { Ok(dst) });
        assert_eq!(res.is_ok(), expected_ok, "{src_fmt:?} -> {dst_fmt:?}");
    }
}

#[test]
fn compressed_uncompressed_copies_scale_bounds_and_stage_partial_blocks() {
    use TextureAspect::{Color, Depth};
    let copy_usage = TextureUsage {
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let make = |idx, desc: TextureDesc| (TextureId::new(idx, 0), desc);
    let u128_2x2 = make(
        0,
        TextureDesc::texture_2d(2, 2, Format::R32G32B32A32Uint, copy_usage).with_mips(2),
    );
    let bc3_8x8 = make(
        1,
        TextureDesc::texture_2d(8, 8, Format::Bc3Unorm, copy_usage).with_mips(4),
    );
    let u64_4x2 = make(
        2,
        TextureDesc::texture_2d(4, 2, Format::R32G32Uint, copy_usage),
    );
    let bc1_16x8 = make(
        3,
        TextureDesc::texture_2d(16, 8, Format::Bc1Unorm, copy_usage),
    );
    let u64_16f_2x2 = make(
        4,
        TextureDesc::texture_2d(2, 2, Format::R16G16B16A16Float, copy_usage),
    );
    let bc4_8x8 = make(
        5,
        TextureDesc::texture_2d(8, 8, Format::Bc4Snorm, copy_usage),
    );
    let bc3_6x6 = make(
        6,
        TextureDesc::texture_2d(6, 6, Format::Bc3Unorm, copy_usage),
    );
    let u128_3d = make(
        7,
        TextureDesc::texture_3d(2, 2, 2, Format::R32G32B32A32Uint, copy_usage),
    );
    let bc3_3d = make(
        8,
        TextureDesc::texture_3d(8, 8, 2, Format::Bc3Unorm, copy_usage),
    );
    let u64_1x1 = make(
        9,
        TextureDesc::texture_2d(1, 1, Format::R32G32Uint, copy_usage),
    );
    let bc1_2x2 = make(
        10,
        TextureDesc::texture_2d(2, 2, Format::Bc1Unorm, copy_usage),
    );
    let bc3_4x4_2mips = make(
        11,
        TextureDesc::texture_2d(4, 4, Format::Bc3Unorm, copy_usage).with_mips(2),
    );
    let u128_2x1 = make(
        12,
        TextureDesc::texture_2d(2, 1, Format::R32G32B32A32Uint, copy_usage),
    );
    let bc3_2x2 = make(
        13,
        TextureDesc::texture_2d(2, 2, Format::Bc3Unorm, copy_usage),
    );
    let u128_1x1 = make(
        14,
        TextureDesc::texture_2d(1, 1, Format::R32G32B32A32Uint, copy_usage),
    );
    let d32s8_2x2 = make(15, texture_2d(2, 2, Format::D32FloatS8Uint, DEPTH_USAGE));
    let u128_msaa = make(
        16,
        TextureDesc {
            sample_count: 4,
            ..TextureDesc::texture_2d(2, 2, Format::R32G32B32A32Uint, copy_usage)
        },
    );
    let table = [
        u128_2x2,
        bc3_8x8,
        u64_4x2,
        bc1_16x8,
        u64_16f_2x2,
        bc4_8x8,
        bc3_6x6,
        u128_3d,
        bc3_3d,
        u64_1x1,
        bc1_2x2,
        bc3_4x4_2mips,
        u128_2x1,
        bc3_2x2,
        u128_1x1,
        d32s8_2x2,
        u128_msaa,
    ];
    let lookup = |id: TextureId| -> GpuResult<TextureDesc> {
        table
            .iter()
            .find(|(tid, _)| *tid == id)
            .map(|(_, desc)| *desc)
            .ok_or(GpuError::InvalidHandle)
    };
    let sub = |id: TextureId, mip, mip_count, x, y, z| TextureSubresource {
        texture: id,
        subresource: SubresourceRange {
            aspect: Color,
            base_mip: mip,
            mip_count,
            base_layer: 0,
            layer_count: 1,
        },
        offset: Offset3::new(x, y, z),
    };
    let plan_of = |copy: &TextureCopy| {
        let regions = check_texture_copy(copy, lookup).unwrap();
        let src = lookup(copy.src.texture).unwrap();
        let dst = lookup(copy.dst.texture).unwrap();
        (regions.clone(), block_staging_plan(&src, &dst, &regions))
    };

    // Direct vkCmdCopyImage fast path (`block_staging_plan` == `None`).
    let (_, p) = plan_of(&TextureCopy {
        src: sub(u128_2x2.0, 0, 1, 0, 0, 0),
        dst: sub(bc3_8x8.0, 0, 1, 0, 0, 0),
        extent: Extent3::texture_2d(2, 2),
    });
    assert!(p.is_none());
    let (_, p) = plan_of(&TextureCopy {
        src: sub(bc3_8x8.0, 0, 1, 0, 0, 0),
        dst: sub(u128_2x2.0, 0, 1, 0, 0, 0),
        extent: Extent3::texture_2d(8, 8),
    });
    assert!(p.is_none());
    let (_, p) = plan_of(&TextureCopy {
        src: sub(u64_4x2.0, 0, 1, 1, 0, 0),
        dst: sub(bc1_16x8.0, 0, 1, 4, 4, 0),
        extent: Extent3::texture_2d(2, 1),
    });
    assert!(p.is_none());
    let (_, p) = plan_of(&TextureCopy {
        src: sub(bc1_16x8.0, 0, 1, 4, 4, 0),
        dst: sub(u64_4x2.0, 0, 1, 1, 0, 0),
        extent: Extent3::texture_2d(8, 4),
    });
    assert!(p.is_none());
    let (_, p) = plan_of(&TextureCopy {
        src: sub(u64_16f_2x2.0, 0, 1, 0, 0, 0),
        dst: sub(bc4_8x8.0, 0, 1, 0, 0, 0),
        extent: Extent3::texture_2d(2, 2),
    });
    assert!(p.is_none());
    let (_, p) = plan_of(&TextureCopy {
        src: sub(bc4_8x8.0, 0, 1, 0, 0, 0),
        dst: sub(u64_16f_2x2.0, 0, 1, 0, 0, 0),
        extent: Extent3::texture_2d(8, 8),
    });
    assert!(p.is_none());
    // Interior 4x4 block of 6x6 Bc3Unorm stays on direct fast path.
    let (_, p) = plan_of(&TextureCopy {
        src: sub(u128_2x2.0, 0, 1, 0, 0, 0),
        dst: sub(bc3_6x6.0, 0, 1, 0, 0, 0),
        extent: Extent3::texture_2d(1, 1),
    });
    assert!(p.is_none());
    // 3D texture copies.
    let (_, p) = plan_of(&TextureCopy {
        src: sub(u128_3d.0, 0, 1, 0, 0, 0),
        dst: sub(bc3_3d.0, 0, 1, 0, 0, 0),
        extent: Extent3::new(2, 2, 2),
    });
    assert!(p.is_none());
    let (_, p) = plan_of(&TextureCopy {
        src: sub(bc3_3d.0, 0, 1, 0, 0, 0),
        dst: sub(u128_3d.0, 0, 1, 0, 0, 0),
        extent: Extent3::new(8, 8, 2),
    });
    assert!(p.is_none());

    // Partial-block staging fallback (`block_staging_plan` == `Some(plan)`).
    // 1x1 R32G32B32A32Uint -> 2x2 Bc3Unorm (mip 2 of 8x8).
    let (_, plan) = plan_of(&TextureCopy {
        src: sub(u128_2x2.0, 1, 1, 0, 0, 0),
        dst: sub(bc3_8x8.0, 2, 1, 0, 0, 0),
        extent: Extent3::texture_2d(1, 1),
    });
    let plan = plan.unwrap();
    assert_eq!(plan.size, 16);
    assert_eq!(plan.regions.len(), 1);
    let (out, back) = (
        buffer_region(plan.regions[0].0),
        buffer_region(plan.regions[0].1),
    );
    assert_eq!(out.buffer_offset, 0);
    assert_eq!(out.extent, [1, 1, 1]);
    assert_eq!(back.buffer_offset, 0);
    assert_eq!(back.extent, [2, 2, 1]);

    // 1x1 R32G32B32A32Uint -> 1x1 Bc3Unorm (mip 3 of 8x8).
    let (_, plan) = plan_of(&TextureCopy {
        src: sub(u128_2x2.0, 1, 1, 0, 0, 0),
        dst: sub(bc3_8x8.0, 3, 1, 0, 0, 0),
        extent: Extent3::texture_2d(1, 1),
    });
    let plan = plan.unwrap();
    assert_eq!(plan.size, 16);
    assert_eq!(buffer_region(plan.regions[0].0).extent, [1, 1, 1]);
    assert_eq!(buffer_region(plan.regions[0].1).extent, [1, 1, 1]);

    // 2x2 Bc3Unorm -> 1x1 R32G32B32A32Uint.
    let (_, plan) = plan_of(&TextureCopy {
        src: sub(bc3_8x8.0, 2, 1, 0, 0, 0),
        dst: sub(u128_2x2.0, 1, 1, 0, 0, 0),
        extent: Extent3::texture_2d(2, 2),
    });
    let plan = plan.unwrap();
    assert_eq!(plan.size, 16);
    assert_eq!(buffer_region(plan.regions[0].0).extent, [2, 2, 1]);
    assert_eq!(buffer_region(plan.regions[0].1).extent, [1, 1, 1]);

    // 1x1 R32G32Uint -> 2x2 Bc1Unorm (64-bit, 8 B).
    let (_, plan) = plan_of(&TextureCopy {
        src: sub(u64_1x1.0, 0, 1, 0, 0, 0),
        dst: sub(bc1_2x2.0, 0, 1, 0, 0, 0),
        extent: Extent3::texture_2d(1, 1),
    });
    let plan = plan.unwrap();
    assert_eq!(plan.size, 8);
    assert_eq!(buffer_region(plan.regions[0].0).extent, [1, 1, 1]);
    assert_eq!(buffer_region(plan.regions[0].1).extent, [2, 2, 1]);

    // 2x2 R32G32B32A32Uint -> 6x6 Bc3Unorm.
    let (_, plan) = plan_of(&TextureCopy {
        src: sub(u128_2x2.0, 0, 1, 0, 0, 0),
        dst: sub(bc3_6x6.0, 0, 1, 0, 0, 0),
        extent: Extent3::texture_2d(2, 2),
    });
    let plan = plan.unwrap();
    assert_eq!(plan.size, 64);
    assert_eq!(buffer_region(plan.regions[0].0).extent, [2, 2, 1]);
    assert_eq!(buffer_region(plan.regions[0].1).extent, [6, 6, 1]);

    // Edge subrect 1x1 R32G32B32A32Uint -> 6x6 Bc3Unorm at dstOffset (4, 4, 0).
    let (_, plan) = plan_of(&TextureCopy {
        src: sub(u128_2x2.0, 0, 1, 1, 1, 0),
        dst: sub(bc3_6x6.0, 0, 1, 4, 4, 0),
        extent: Extent3::texture_2d(1, 1),
    });
    let plan = plan.unwrap();
    assert_eq!(plan.size, 16);
    let back = buffer_region(plan.regions[0].1);
    assert_eq!(back.offset, [4, 4, 0]);
    assert_eq!(back.extent, [2, 2, 1]);

    // Multi-mip 2x2 (2 mips) -> 4x4 (2 mips: 4x4, 2x2) with extent (1, 1, 1).
    let (_, plan) = plan_of(&TextureCopy {
        src: sub(u128_2x2.0, 0, 2, 0, 0, 0),
        dst: sub(bc3_4x4_2mips.0, 0, 2, 0, 0, 0),
        extent: Extent3::texture_2d(1, 1),
    });
    let plan = plan.unwrap();
    assert_eq!(plan.size, 32);
    assert_eq!(plan.regions.len(), 2);
    let b0 = buffer_region(plan.regions[0].1);
    let b1 = buffer_region(plan.regions[1].1);
    assert_eq!((b0.buffer_offset, b0.extent), (0, [4, 4, 1]));
    assert_eq!((b1.buffer_offset, b1.extent), (16, [2, 2, 1]));

    // Negative cases and exact error precedence.
    let err = |copy: TextureCopy| check_texture_copy(&copy, lookup).map(|_| ());
    assert_eq!(
        err(TextureCopy {
            src: sub(bc1_16x8.0, 0, 1, 0, 0, 0),
            dst: sub(u128_2x2.0, 0, 1, 0, 0, 0),
            extent: Extent3::texture_2d(8, 8),
        }),
        invalid("copy formats are incompatible")
    );
    assert_eq!(
        err(TextureCopy {
            src: sub(u128_2x2.0, 0, 1, 0, 0, 0),
            dst: sub(bc1_16x8.0, 0, 1, 0, 0, 0),
            extent: Extent3::texture_2d(2, 2),
        }),
        invalid("copy formats are incompatible")
    );
    assert_eq!(
        err(TextureCopy {
            src: sub(bc3_8x8.0, 0, 1, 0, 0, 0),
            dst: sub(u64_4x2.0, 0, 1, 0, 0, 0),
            extent: Extent3::texture_2d(8, 8),
        }),
        invalid("copy formats are incompatible")
    );
    assert_eq!(
        err(TextureCopy {
            src: sub(u64_4x2.0, 0, 1, 0, 0, 0),
            dst: sub(bc3_8x8.0, 0, 1, 0, 0, 0),
            extent: Extent3::texture_2d(2, 2),
        }),
        invalid("copy formats are incompatible")
    );
    let depth_dst = TextureSubresource {
        subresource: SubresourceRange::single(Depth),
        ..sub(d32s8_2x2.0, 0, 1, 0, 0, 0)
    };
    assert_eq!(
        err(TextureCopy {
            src: sub(bc1_16x8.0, 0, 1, 0, 0, 0),
            dst: depth_dst,
            extent: Extent3::texture_2d(8, 8),
        }),
        invalid("copy aspects differ")
    );
    assert_eq!(
        err(TextureCopy {
            src: sub(u128_msaa.0, 0, 1, 0, 0, 0),
            dst: sub(bc3_8x8.0, 0, 1, 0, 0, 0),
            extent: Extent3::texture_2d(2, 2),
        }),
        invalid("copy sample counts differ")
    );
    assert_eq!(
        err(TextureCopy {
            src: sub(u128_1x1.0, 0, 1, 0, 0, 0),
            dst: sub(bc3_8x8.0, 0, 1, 2, 0, 0),
            extent: Extent3::texture_2d(1, 1),
        }),
        invalid("block-compressed copy offset is not block-aligned")
    );
    assert_eq!(
        err(TextureCopy {
            src: sub(bc3_8x8.0, 0, 1, 0, 0, 0),
            dst: sub(u128_2x2.0, 0, 1, 0, 0, 0),
            extent: Extent3::texture_2d(2, 2),
        }),
        invalid("block-compressed copy extent is not block-aligned")
    );
    assert_eq!(
        err(TextureCopy {
            src: sub(u128_2x1.0, 0, 1, 0, 0, 0),
            dst: sub(bc3_2x2.0, 0, 1, 0, 0, 0),
            extent: Extent3::texture_2d(2, 1),
        }),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        err(TextureCopy {
            src: sub(bc3_8x8.0, 0, 1, 0, 0, 0),
            dst: sub(u128_1x1.0, 0, 1, 0, 0, 0),
            extent: Extent3::texture_2d(8, 8),
        }),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        err(TextureCopy {
            src: sub(u128_1x1.0, 0, 1, 0, 0, 0),
            dst: sub(bc3_8x8.0, 0, 1, 8, 0, 0),
            extent: Extent3::texture_2d(1, 1),
        }),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        err(TextureCopy {
            src: sub(u128_1x1.0, 0, 1, 0, 0, 0),
            dst: sub(bc3_8x8.0, 0, 1, u32::MAX - 3, 0, 0),
            extent: Extent3::texture_2d(1, 1),
        }),
        Err(GpuError::OutOfRange)
    );
}

#[test]
fn depth_shader_resource_states_unify_on_read_only_depth_layout() {
    let depth_and_sampled = TextureUsage {
        depth_stencil: true,
        sampled: true,
        ..TextureUsage::NONE
    };
    let desc = TextureDesc::texture_2d(4, 4, Format::D32Float, depth_and_sampled);
    assert_eq!(
        texture_state(N::ShaderResource, &desc),
        Ok(Some(VkState::DepthShaderResource))
    );
    assert_eq!(
        texture_state(N::DepthStencilRead, &desc),
        Ok(Some(VkState::DepthReadSampled))
    );
}

#[test]
fn texture_resolve_validation_follows_rfc_0025() {
    let usage = COPY_ONLY;
    let msaa = TextureDesc {
        sample_count: 4,
        ..texture_2d(16, 16, Format::R8G8B8A8Unorm, usage).with_layers(2)
    };
    let single = texture_2d(16, 16, Format::R8G8B8A8Unorm, usage).with_layers(2);
    let srgb = texture_2d(16, 16, Format::R8G8B8A8UnormSrgb, usage);
    let depth_msaa = TextureDesc {
        sample_count: 4,
        ..texture_2d(16, 16, Format::D32Float, DEPTH_USAGE)
    };
    let depth_single = texture_2d(16, 16, Format::D32Float, DEPTH_USAGE);
    let bc_single = texture_2d(16, 16, Format::Bc1Unorm, usage);
    let tex_3d = TextureDesc::texture_3d(16, 16, 4, Format::R8G8B8A8Unorm, usage);
    let no_src = texture_2d(
        16,
        16,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            ..TextureUsage::NONE
        },
    );
    let no_src_msaa = TextureDesc {
        sample_count: 4,
        ..no_src
    };
    let a8_native_rule = A8Support {
        native: TextureUsage {
            copy_source: true,
            ..TextureUsage::NONE
        },
        fallback: true,
    };
    let a8_msaa = TextureDesc {
        sample_count: 4,
        ..texture_2d(
            16,
            16,
            Format::A8Unorm,
            TextureUsage {
                copy_source: true,
                ..TextureUsage::NONE
            },
        )
    };
    let a8_fallback = texture_2d(
        16,
        16,
        Format::A8Unorm,
        TextureUsage {
            copy_dest: true,
            ..TextureUsage::NONE
        },
    );

    let id = |i| TextureId::new(i, 0);
    let lookup = |tid: TextureId| match tid.index() {
        0 => Ok(msaa),
        1 => Ok(single),
        2 => Ok(srgb),
        3 => Ok(depth_msaa),
        4 => Ok(depth_single),
        5 => Ok(bc_single),
        6 => Ok(tex_3d),
        7 => Ok(no_src_msaa),
        8 => Ok(no_src),
        9 => Ok(a8_msaa),
        10 => Ok(a8_fallback),
        _ => Err(GpuError::InvalidHandle),
    };
    let sub =
        |tid: TextureId, aspect, base_mip, mip_count, base_layer, layer_count| TextureSubresource {
            texture: tid,
            subresource: SubresourceRange {
                aspect,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
            },
            offset: Offset3::ZERO,
        };
    let rule = A8Support::NONE;
    let ext = Extent3::texture_2d(16, 16);

    // Valid single-layer and multi-layer 4x -> 1x resolves.
    let region = check_texture_resolve(
        &TextureResolve::new(
            sub(id(0), TextureAspect::Color, 0, 1, 0, 2),
            sub(id(1), TextureAspect::Color, 0, 1, 0, 2),
            ext,
        ),
        &rule,
        lookup,
    )
    .unwrap();
    assert_eq!(region.src_subresource.layer_count, 2);
    assert_eq!(region.dst_subresource.layer_count, 2);
    assert_eq!(region.extent.width, 16);
    assert_eq!(region.extent.height, 16);

    // Error rules.
    let err = |r, rule: &A8Support| check_texture_resolve(&r, rule, lookup).err();
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Depth, 0, 1, 0, 1),
                sub(id(1), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument("resolve requires color aspect"))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(3), TextureAspect::Color, 0, 1, 0, 1),
                sub(id(4), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument(
            "resolve requires uncompressed color format"
        ))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 1, 0, 1),
                sub(id(5), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument(
            "resolve requires uncompressed color format"
        ))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 2, 0, 1),
                sub(id(1), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument(
            "resolve requires single mip level"
        ))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 1, 0, 0),
                sub(id(1), TextureAspect::Color, 0, 1, 0, 0),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument("empty subresource window"))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 1, 0, 2),
                sub(id(1), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument("resolve layer counts differ"))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 1, 0, 1),
                sub(id(1), TextureAspect::Color, 0, 1, 0, 1),
                Extent3::texture_2d(0, 16),
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument("zero resolve extent"))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 1, 1, 2),
                sub(id(1), TextureAspect::Color, 0, 1, 0, 2),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::OutOfRange)
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 1, 0, 1).at(Offset3::new(8, 0, 0)),
                sub(id(1), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::OutOfRange)
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(1), TextureAspect::Color, 0, 1, 0, 1),
                sub(id(1), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument(
            "resolve source must be multisampled"
        ))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 1, 0, 1),
                sub(id(0), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument(
            "resolve destination must be single-sampled"
        ))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 1, 0, 1),
                sub(id(6), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument("resolve dimensions differ"))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 1, 0, 1),
                sub(id(2), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument("resolve formats must match"))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(9), TextureAspect::Color, 0, 1, 0, 1),
                sub(id(10), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &a8_native_rule,
        ),
        Some(GpuError::Unsupported("a8 cross-path resolve"))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(7), TextureAspect::Color, 0, 1, 0, 1),
                sub(id(1), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument(
            "source texture is not a copy source"
        ))
    );
    assert_eq!(
        err(
            TextureResolve::new(
                sub(id(0), TextureAspect::Color, 0, 1, 0, 1),
                sub(id(8), TextureAspect::Color, 0, 1, 0, 1),
                ext,
            ),
            &rule,
        ),
        Some(GpuError::InvalidArgument(
            "destination texture is not a copy destination"
        ))
    );
}

#[test]
fn clear_color_texture_validation_follows_rfc_0025() {
    let usage = COPY_ONLY;
    let rgba = texture_2d(8, 8, Format::R8G8B8A8Unorm, usage)
        .with_mips(2)
        .with_layers(2);
    let r32f = texture_2d(8, 8, Format::R32Float, usage);
    let r32u = texture_2d(8, 8, Format::R32Uint, usage);
    let r32s = texture_2d(8, 8, Format::R32Sint, usage);
    let msaa = TextureDesc {
        sample_count: 4,
        ..texture_2d(8, 8, Format::R8G8B8A8Unorm, usage)
    };
    let no_dst = texture_2d(
        8,
        8,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            ..TextureUsage::NONE
        },
    );
    let depth = texture_2d(8, 8, Format::D32Float, DEPTH_USAGE);
    let bc = texture_2d(8, 8, Format::Bc1Unorm, usage);
    let a8 = texture_2d(
        8,
        8,
        Format::A8Unorm,
        TextureUsage {
            copy_dest: true,
            ..TextureUsage::NONE
        },
    );

    let id = |i| TextureId::new(i, 0);
    let lookup = |tid: TextureId| match tid.index() {
        0 => Ok(rgba),
        1 => Ok(r32f),
        2 => Ok(r32u),
        3 => Ok(r32s),
        4 => Ok(msaa),
        5 => Ok(no_dst),
        6 => Ok(depth),
        7 => Ok(bc),
        8 => Ok(a8),
        _ => Err(GpuError::InvalidHandle),
    };
    let full = SubresourceRange::single(TextureAspect::Color);
    let fallback_rule = A8Support {
        native: TextureUsage::NONE,
        fallback: true,
    };

    // Valid Float (multi-mip/multi-layer), R32Float, exact Uint/Int above 2^24, MSAA.
    let (range, val) = check_clear_color_texture(
        id(0),
        SubresourceRange::whole(TextureAspect::Color, 2, 2),
        ClearColor::Float([1.0, 0.5, 0.25, 0.75]),
        &A8Support::NONE,
        lookup,
    )
    .unwrap();
    assert_eq!(range.level_count, 2);
    assert_eq!(range.layer_count, 2);
    assert_eq!(unsafe { val.float32 }, [1.0, 0.5, 0.25, 0.75]);

    assert!(check_clear_color_texture(
        id(1),
        full,
        ClearColor::Float([2.5, 0.0, 0.0, 0.0]),
        &A8Support::NONE,
        lookup,
    )
    .is_ok());
    let (_, uval) = check_clear_color_texture(
        id(2),
        full,
        ClearColor::Uint([0x1234_5679, 0, 0, 0]),
        &A8Support::NONE,
        lookup,
    )
    .unwrap();
    assert_eq!(unsafe { uval.uint32 }, [0x1234_5679, 0, 0, 0]);
    let (_, sval) = check_clear_color_texture(
        id(3),
        full,
        ClearColor::Int([-0x1234_5679, 0, 0, 0]),
        &A8Support::NONE,
        lookup,
    )
    .unwrap();
    assert_eq!(unsafe { sval.int32 }, [-0x1234_5679, 0, 0, 0]);
    assert!(check_clear_color_texture(
        id(4),
        full,
        ClearColor::Float([0.0, 1.0, 0.0, 1.0]),
        &A8Support::NONE,
        lookup,
    )
    .is_ok());

    // A8Unorm fallback remap: rgba[3] -> red channel.
    let (_, a8val) = check_clear_color_texture(
        id(8),
        full,
        ClearColor::Float([0.1, 0.2, 0.3, 0.8]),
        &fallback_rule,
        lookup,
    )
    .unwrap();
    assert_eq!(unsafe { a8val.float32 }, [0.8, 0.0, 0.0, 0.0]);

    // Refusals.
    assert_eq!(
        check_clear_color_texture(
            id(5),
            full,
            ClearColor::Float([0.0; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::InvalidArgument(
            "destination texture is not a copy destination"
        ))
    );
    assert_eq!(
        check_clear_color_texture(
            id(6),
            full,
            ClearColor::Float([0.0; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::InvalidArgument(
            "clear color texture requires uncompressed color format"
        ))
    );
    assert_eq!(
        check_clear_color_texture(
            id(7),
            full,
            ClearColor::Float([0.0; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::InvalidArgument(
            "clear color texture requires uncompressed color format"
        ))
    );
    assert_eq!(
        check_clear_color_texture(
            id(0),
            SubresourceRange::single(TextureAspect::Depth),
            ClearColor::Float([0.0; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::InvalidArgument(
            "clear color texture requires color aspect"
        ))
    );
    assert_eq!(
        check_clear_color_texture(
            id(0),
            SubresourceRange {
                aspect: TextureAspect::Color,
                base_mip: 0,
                mip_count: 0,
                base_layer: 0,
                layer_count: 1,
            },
            ClearColor::Float([0.0; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::InvalidArgument("empty subresource window"))
    );
    assert_eq!(
        check_clear_color_texture(
            id(0),
            SubresourceRange {
                aspect: TextureAspect::Color,
                base_mip: 1,
                mip_count: 2,
                base_layer: 0,
                layer_count: 1,
            },
            ClearColor::Float([0.0; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::OutOfRange)
    );
    // Mismatched ClearColor variants for all 3 classes.
    assert_eq!(
        check_clear_color_texture(
            id(0),
            full,
            ClearColor::Uint([1; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::InvalidArgument(
            "clear color type does not match texture format"
        ))
    );
    assert_eq!(
        check_clear_color_texture(
            id(2),
            full,
            ClearColor::Float([1.0; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::InvalidArgument(
            "clear color type does not match texture format"
        ))
    );
    assert_eq!(
        check_clear_color_texture(
            id(2),
            full,
            ClearColor::Int([1; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::InvalidArgument(
            "clear color type does not match texture format"
        ))
    );
    assert_eq!(
        check_clear_color_texture(
            id(3),
            full,
            ClearColor::Uint([1; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::InvalidArgument(
            "clear color type does not match texture format"
        ))
    );
    assert_eq!(
        check_clear_color_texture(
            id(3),
            full,
            ClearColor::Float([1.0; 4]),
            &A8Support::NONE,
            lookup,
        )
        .err(),
        Some(GpuError::InvalidArgument(
            "clear color type does not match texture format"
        ))
    );
}

#[test]
fn depth_color_bit_copies_plan_staging_and_keep_public_rules_strict() {
    use TextureAspect::{Color, Depth};
    let valid_pairs = [
        (Format::D16Unorm, Format::R16Unorm, 2u64),
        (Format::D16Unorm, Format::R16Uint, 2u64),
        (Format::D16Unorm, Format::R16Float, 2u64),
        (Format::D32Float, Format::R32Float, 4u64),
        (Format::D32Float, Format::R32Uint, 4u64),
        (Format::D32Float, Format::R32Sint, 4u64),
    ];

    let color_usage = TextureUsage {
        sampled: true,
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let make_desc = |format: Format, w, h, mips, layers, samples, usage| TextureDesc {
        sample_count: samples,
        ..texture_2d(w, h, format, usage)
            .with_mips(mips)
            .with_layers(layers)
    };
    let sub =
        |id: TextureId, aspect, base_mip, mip_count, base_layer, layer_count| TextureSubresource {
            texture: id,
            subresource: SubresourceRange {
                aspect,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
            },
            offset: Offset3::ZERO,
        };

    let src_id = TextureId::new(0, 0);
    let dst_id = TextureId::new(1, 0);

    for (depth_fmt, color_fmt, bpp) in valid_pairs {
        // Public API compatibility rules remain strict in both directions.
        assert!(!format_compatible(depth_fmt, color_fmt));
        assert!(!format_compatible(color_fmt, depth_fmt));
        assert!(!copy_compatible(depth_fmt, color_fmt));
        assert!(!copy_compatible(color_fmt, depth_fmt));

        for (layers, base_layer, w, h) in [(1u32, 0u32, 4u32, 4u32), (6, 0, 5, 3), (3, 2, 4, 2)] {
            let total_layers = base_layer + layers;
            let depth_desc = make_desc(depth_fmt, w, h, 1, total_layers, 1, DEPTH_USAGE);
            let color_desc = make_desc(color_fmt, w, h, 1, total_layers, 1, color_usage);
            let extent = Extent3::texture_2d(w, h);
            let want_size =
                (u64::from(w) * u64::from(h) * u64::from(layers) * bpp).next_multiple_of(4);

            for (s_desc, d_desc, s_asp, d_asp, s_vk, d_vk) in [
                (
                    depth_desc,
                    color_desc,
                    TextureAspect::Depth,
                    TextureAspect::Color,
                    DEPTH,
                    COLOR,
                ),
                (
                    color_desc,
                    depth_desc,
                    TextureAspect::Color,
                    TextureAspect::Depth,
                    COLOR,
                    DEPTH,
                ),
            ] {
                let copy = TextureCopy {
                    src: sub(src_id, s_asp, 0, 1, base_layer, layers),
                    dst: sub(dst_id, d_asp, 0, 1, base_layer, layers),
                    extent,
                };
                let lookup = |id| {
                    if id == src_id {
                        Ok(s_desc)
                    } else if id == dst_id {
                        Ok(d_desc)
                    } else {
                        Err(GpuError::InvalidHandle)
                    }
                };
                let regions = check_texture_copy(&copy, lookup).unwrap();
                assert_eq!(regions.len(), 1);
                let plan = block_staging_plan(&s_desc, &d_desc, &regions).unwrap();
                assert_eq!(plan.size, want_size);
                assert_eq!(plan.regions.len(), 1);
                let (out, back) = plan.regions[0];
                assert_eq!(out.buffer_offset, 0);
                assert_eq!(out.buffer_row_length, 0);
                assert_eq!(out.buffer_image_height, 0);
                assert_eq!(out.image_subresource.aspect_mask, s_vk);
                assert_eq!(out.image_subresource.base_array_layer, base_layer);
                assert_eq!(out.image_subresource.layer_count, layers);
                assert_eq!(back.buffer_offset, 0);
                assert_eq!(back.buffer_row_length, 0);
                assert_eq!(back.buffer_image_height, 0);
                assert_eq!(back.image_subresource.aspect_mask, d_vk);
                assert_eq!(back.image_subresource.base_array_layer, base_layer);
                assert_eq!(back.image_subresource.layer_count, layers);
            }
        }
    }

    // Multi-mip D16Unorm odd-size copy aligns each region's buffer_offset to 4 bytes.
    let d16_mip = make_desc(Format::D16Unorm, 3, 3, 2, 1, 1, DEPTH_USAGE);
    let r16_mip = make_desc(Format::R16Uint, 3, 3, 2, 1, 1, color_usage);
    let mip_copy = TextureCopy {
        src: sub(src_id, TextureAspect::Depth, 0, 2, 0, 1),
        dst: sub(dst_id, TextureAspect::Color, 0, 2, 0, 1),
        extent: Extent3::texture_2d(1, 1),
    };
    let regions = check_texture_copy(&mip_copy, |id| {
        if id == src_id {
            Ok(d16_mip)
        } else {
            Ok(r16_mip)
        }
    })
    .unwrap();
    let plan = block_staging_plan(&d16_mip, &r16_mip, &regions).unwrap();
    assert_eq!(plan.regions.len(), 2);
    assert_eq!(plan.regions[0].0.buffer_offset, 0);
    assert_eq!(plan.regions[0].1.buffer_offset, 0);
    assert_eq!(plan.regions[1].0.buffer_offset, 4);
    assert_eq!(plan.regions[1].1.buffer_offset, 4);
    assert_eq!(plan.size, 8);

    // Explicit refusals.
    let check_pair = |s_desc: TextureDesc,
                      d_desc: TextureDesc,
                      s_asp: TextureAspect,
                      d_asp: TextureAspect,
                      s_layers: u32,
                      d_layers: u32,
                      extent: Extent3| {
        let copy = TextureCopy {
            src: sub(src_id, s_asp, 0, 1, 0, s_layers),
            dst: sub(dst_id, d_asp, 0, 1, 0, d_layers),
            extent,
        };
        check_texture_copy(
            &copy,
            |id| {
                if id == src_id {
                    Ok(s_desc)
                } else {
                    Ok(d_desc)
                }
            },
        )
        .map(|_| ())
    };

    let d16 = make_desc(Format::D16Unorm, 4, 4, 1, 1, 1, DEPTH_USAGE);
    let r16 = make_desc(Format::R16Uint, 4, 4, 1, 1, 1, color_usage);
    let r16s = make_desc(Format::R16Sint, 4, 4, 1, 1, 1, color_usage);
    let r32 = make_desc(Format::R32Uint, 4, 4, 1, 1, 1, color_usage);
    let d32 = make_desc(Format::D32Float, 4, 4, 1, 1, 1, DEPTH_USAGE);
    let d24s8 = make_desc(Format::D24UnormS8Uint, 4, 4, 1, 1, 1, DEPTH_USAGE);
    let d32s8 = make_desc(Format::D32FloatS8Uint, 4, 4, 1, 1, 1, DEPTH_USAGE);
    let ext4 = Extent3::texture_2d(4, 4);

    // Mismatched bit-widths and unrequested formats.
    assert_eq!(
        check_pair(d16, r32, Depth, Color, 1, 1, ext4),
        invalid("copy aspects differ")
    );
    assert_eq!(
        check_pair(d32, r16, Depth, Color, 1, 1, ext4),
        invalid("copy aspects differ")
    );
    assert_eq!(
        check_pair(d16, r16s, Depth, Color, 1, 1, ext4),
        invalid("copy aspects differ")
    );
    // Combined depth-stencil formats are not eligible.
    assert_eq!(
        check_pair(d24s8, r32, Depth, Color, 1, 1, ext4),
        invalid("copy aspects differ")
    );
    assert_eq!(
        check_pair(d32s8, r32, Depth, Color, 1, 1, ext4),
        invalid("copy aspects differ")
    );
    // Wrong aspects on valid format pairs.
    assert_eq!(
        check_pair(d16, r16, Color, Color, 1, 1, ext4),
        invalid("aspect does not match the format")
    );
    assert_eq!(
        check_pair(d16, r16, Depth, Depth, 1, 1, ext4),
        invalid("aspect does not match the format")
    );
    // MSAA refusal (both 4x->4x and 4x->1x).
    let d32_msaa = make_desc(Format::D32Float, 4, 4, 1, 1, 4, DEPTH_USAGE);
    let r32_msaa = make_desc(Format::R32Uint, 4, 4, 1, 1, 4, color_usage);
    assert_eq!(
        check_pair(d32_msaa, r32_msaa, Depth, Color, 1, 1, ext4),
        invalid("multisampled depth-color copy")
    );
    assert_eq!(
        check_pair(d32_msaa, r32, Depth, Color, 1, 1, ext4),
        invalid("copy sample counts differ")
    );
    // Mismatched layer counts and missing transfer usage.
    let d16_6 = make_desc(Format::D16Unorm, 4, 4, 1, 6, 1, DEPTH_USAGE);
    let r16_6 = make_desc(Format::R16Uint, 4, 4, 1, 6, 1, color_usage);
    assert_eq!(
        check_pair(d16_6, r16_6, Depth, Color, 6, 1, ext4),
        invalid("copy subresource counts differ")
    );
    let d16_no_src = make_desc(
        Format::D16Unorm,
        4,
        4,
        1,
        1,
        1,
        TextureUsage {
            depth_stencil: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    );
    let r16_no_dst = make_desc(
        Format::R16Uint,
        4,
        4,
        1,
        1,
        1,
        TextureUsage {
            sampled: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    );
    assert_eq!(
        check_pair(d16_no_src, r16, Depth, Color, 1, 1, ext4),
        invalid("source texture is not a copy source")
    );
    assert_eq!(
        check_pair(d16, r16_no_dst, Depth, Color, 1, 1, ext4),
        invalid("destination texture is not a copy destination")
    );
    // Mismatched dimension (D2 vs D3).
    let r32_3d = TextureDesc::texture_3d(4, 4, 1, Format::R32Uint, color_usage);
    assert_eq!(
        check_pair(d32, r32_3d, Depth, Color, 1, 1, ext4),
        invalid("copy dimensions are incompatible")
    );
}

#[test]
fn rgb9e5_r32uint_mutable_view_pair_and_refusals() {
    use vk::FormatFeatureFlags as F;
    use vk::ImageCreateFlags as C;
    use vk::ImageUsageFlags as U;

    let sampled = TextureUsage::SAMPLED;
    let sampled_uav = TextureUsage {
        sampled: true,
        unordered_access: true,
        ..TextureUsage::NONE
    };
    let sampled_rt = TextureUsage {
        sampled: true,
        render_target: true,
        ..TextureUsage::NONE
    };

    // Split between sRGB transfer-function partners and general view partners.
    assert_eq!(srgb_partner(Format::R32Uint), None);
    assert_eq!(srgb_partner(Format::R9G9B9E5Ufloat), None);
    assert_eq!(
        srgb_partner(Format::R8G8B8A8UnormSrgb),
        Some(Format::R8G8B8A8Unorm)
    );

    let r32_desc = texture_2d(8, 8, Format::R32Uint, sampled);
    let r32_uav_desc = texture_2d(8, 8, Format::R32Uint, sampled_uav);
    let r32_rt_desc = texture_2d(8, 8, Format::R32Uint, sampled_rt);
    let rgb9e5_desc = texture_2d(8, 8, Format::R9G9B9E5Ufloat, sampled);
    let mut r32_msaa = texture_2d(8, 8, Format::R32Uint, sampled);
    r32_msaa.sample_count = 4;
    let mut rgb9e5_msaa = texture_2d(8, 8, Format::R9G9B9E5Ufloat, sampled);
    rgb9e5_msaa.sample_count = 4;
    let mut srgb_msaa = texture_2d(8, 8, Format::R8G8B8A8UnormSrgb, sampled);
    srgb_msaa.sample_count = 4;

    assert_eq!(view_format_partner(&r32_desc), Some(Format::R9G9B9E5Ufloat));
    assert_eq!(view_format_partner(&rgb9e5_desc), Some(Format::R32Uint));
    assert_eq!(view_format_partner(&r32_msaa), None);
    assert_eq!(view_format_partner(&rgb9e5_msaa), None);
    // Multisampled sRGB/linear pairs stay intact.
    assert_eq!(view_format_partner(&srgb_msaa), Some(Format::R8G8B8A8Unorm));
    assert_eq!(
        view_format_partner(&texture_2d(8, 8, Format::R16Float, sampled)),
        None
    );

    // Flags and format lists for both single-sampled directions.
    assert_eq!(image_flags(&r32_desc, false), C::MUTABLE_FORMAT);
    assert_eq!(
        image_flags(&r32_uav_desc, true),
        C::MUTABLE_FORMAT | C::EXTENDED_USAGE
    );
    assert_eq!(image_flags(&rgb9e5_desc, false), C::MUTABLE_FORMAT);
    assert_eq!(
        image_view_formats(&r32_desc),
        Some([vk::Format::R32_UINT, vk::Format::E5B9G9R9_UFLOAT_PACK32])
    );
    assert_eq!(
        image_view_formats(&rgb9e5_desc),
        Some([vk::Format::E5B9G9R9_UFLOAT_PACK32, vk::Format::R32_UINT])
    );

    // Multisampled R32Uint/R9G9B9E5Ufloat textures are never created mutable
    // or given format lists; multisampled sRGB/linear pairs keep theirs.
    assert_eq!(image_flags(&r32_msaa, true), C::empty());
    assert_eq!(image_flags(&rgb9e5_msaa, true), C::empty());
    assert_eq!(
        image_flags(&srgb_msaa, true),
        C::MUTABLE_FORMAT | C::EXTENDED_USAGE
    );
    assert_eq!(image_view_formats(&r32_msaa), None);
    assert_eq!(image_view_formats(&rgb9e5_msaa), None);
    assert_eq!(
        image_view_formats(&srgb_msaa),
        Some([vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM])
    );

    // Mutability planner: EXTENDED_USAGE only when partner lacks a requested view usage.
    let rgb9e5_ok = F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR | F::TRANSFER_SRC;
    assert_eq!(rgb9e5_view_partner_supported(rgb9e5_ok), true);
    assert_eq!(
        rgb9e5_partner_plan(&r32_desc, true, rgb9e5_ok),
        (true, false)
    );
    assert_eq!(
        rgb9e5_partner_plan(&r32_uav_desc, true, rgb9e5_ok),
        (true, true)
    );
    assert_eq!(
        rgb9e5_partner_plan(&r32_rt_desc, true, rgb9e5_ok),
        (true, true)
    );
    assert_eq!(
        rgb9e5_partner_plan(&rgb9e5_desc, true, rgb9e5_ok),
        (true, false)
    );

    // Portability subset disables reinterpretation in both directions.
    assert_eq!(
        rgb9e5_partner_plan(&r32_desc, false, rgb9e5_ok),
        (false, false)
    );
    assert_eq!(
        rgb9e5_partner_plan(&rgb9e5_desc, false, rgb9e5_ok),
        (false, false)
    );

    // Multisampled images stay non-mutable even with reinterpret enabled.
    assert_eq!(
        rgb9e5_partner_plan(&r32_msaa, true, rgb9e5_ok),
        (false, false)
    );
    assert_eq!(
        rgb9e5_partner_plan(&rgb9e5_msaa, true, rgb9e5_ok),
        (false, false)
    );

    // Missing SAMPLED_IMAGE or SAMPLED_IMAGE_FILTER_LINEAR omits partner from R32Uint
    // creation and produces a named refusal at view creation.
    assert!(!rgb9e5_view_partner_supported(F::SAMPLED_IMAGE));
    assert!(!rgb9e5_view_partner_supported(
        F::SAMPLED_IMAGE_FILTER_LINEAR
    ));
    assert_eq!(
        rgb9e5_partner_plan(&r32_uav_desc, true, F::SAMPLED_IMAGE),
        (false, false)
    );
    assert_eq!(
        rgb9e5_partner_plan(&r32_uav_desc, true, F::empty()),
        (false, false)
    );
    assert_eq!(
        rgb9e5_view_partner_refusal(F::empty()),
        GpuError::Unsupported("texture format usage: R9G9B9E5Ufloat sampled")
    );
    assert_eq!(
        rgb9e5_view_partner_refusal(F::SAMPLED_IMAGE),
        GpuError::Unsupported("texture slot filter")
    );

    // Non-pair formats keep (true, false) so sRGB and plain paths are untouched.
    assert_eq!(
        rgb9e5_partner_plan(
            &texture_2d(8, 8, Format::R8G8B8A8UnormSrgb, sampled),
            false,
            F::empty()
        ),
        (true, false)
    );

    // Creation refusals for R9G9B9E5Ufloat storage and render target are preserved
    // because srgb_partner(R9G9B9E5Ufloat) is None.
    let rgb9e5_uav_desc = texture_2d(8, 8, Format::R9G9B9E5Ufloat, sampled_uav);
    let rgb9e5_rt_desc = texture_2d(8, 8, Format::R9G9B9E5Ufloat, sampled_rt);
    let all_partner_features = F::SAMPLED_IMAGE
        | F::COLOR_ATTACHMENT
        | F::STORAGE_IMAGE
        | F::TRANSFER_SRC
        | F::TRANSFER_DST;
    assert_eq!(
        check_format_usage_via_partner(
            rgb9e5_uav_desc.format,
            rgb9e5_uav_desc.usage,
            rgb9e5_ok,
            srgb_partner(rgb9e5_uav_desc.format).map(|_| all_partner_features),
        ),
        unsupported("texture format usage: R9G9B9E5Ufloat storage")
    );
    assert_eq!(
        check_format_usage_via_partner(
            rgb9e5_rt_desc.format,
            rgb9e5_rt_desc.usage,
            rgb9e5_ok,
            srgb_partner(rgb9e5_rt_desc.format).map(|_| all_partner_features),
        ),
        unsupported("texture format usage: R9G9B9E5Ufloat render target")
    );

    // View checks accept single-sampled pairs symmetrically, refuse multisampled
    // cross-format views by name, and keep unrelated typeless pairs refused.
    let id = TextureId::new(0, 0);
    assert!(check_view(
        &TextureViewDesc::level_zero(id, Format::R9G9B9E5Ufloat),
        |_| Ok(r32_uav_desc),
        true
    )
    .is_ok());
    assert!(check_view(
        &TextureViewDesc::level_zero(id, Format::R32Uint),
        |_| Ok(rgb9e5_desc),
        true
    )
    .is_ok());
    assert_eq!(
        check_view(
            &TextureViewDesc::level_zero(id, Format::R9G9B9E5Ufloat),
            |_| Ok(r32_msaa),
            true
        ),
        unsupported("multisampled format reinterpretation")
    );
    assert_eq!(
        check_view(
            &TextureViewDesc::level_zero(id, Format::R32Uint),
            |_| Ok(rgb9e5_msaa),
            true
        ),
        unsupported("multisampled format reinterpretation")
    );
    assert!(check_view(
        &TextureViewDesc::level_zero(id, Format::R8G8B8A8Unorm),
        |_| Ok(srgb_msaa),
        true
    )
    .is_ok());
    // Same-format views over multisampled textures stay accepted.
    assert!(check_view(
        &TextureViewDesc::level_zero(id, Format::R32Uint),
        |_| Ok(r32_msaa),
        true
    )
    .is_ok());
    assert_eq!(
        check_view(
            &TextureViewDesc::level_zero(id, Format::R8Uint),
            |_| Ok(texture_2d(8, 8, Format::R8Unorm, sampled)),
            true
        ),
        invalid("view format is incompatible with the texture")
    );
    assert_eq!(
        check_view(
            &TextureViewDesc::level_zero(id, Format::R16Uint),
            |_| Ok(texture_2d(8, 8, Format::R16Float, sampled)),
            true
        ),
        invalid("view format is incompatible with the texture")
    );

    // Stripped STORAGE/COLOR_ATTACHMENT usage causes check_storage_image_slot to
    // reject binding the reinterpreted R9G9B9E5Ufloat view as a UAV, even when
    // the driver advertises those features on E5B9G9R9_UFLOAT_PACK32 (RDNA3).
    let rdna3_like = rgb9e5_ok | F::STORAGE_IMAGE | F::COLOR_ATTACHMENT;
    let stripped = view_usage_for(
        r32_uav_desc.format,
        Format::R9G9B9E5Ufloat,
        image_usage(r32_uav_desc.usage) | U::COLOR_ATTACHMENT,
        rdna3_like,
    );
    assert_eq!(stripped, U::SAMPLED);
    let rgb9e5_view = TextureViewDesc::level_zero(id, Format::R9G9B9E5Ufloat);
    assert_eq!(
        check_storage_image_slot(
            &rgb9e5_view,
            &r32_uav_desc,
            stripped.contains(U::STORAGE),
            true,
        ),
        invalid("storage slot needs a storage view")
    );
}

#[test]
fn retire_at_always_uses_one_gate_and_attaches_sparse_bind_gate() {
    #[derive(Debug, PartialEq, Eq)]
    struct Img {
        tag: u32,
        bind_gate: u64,
    }

    let desc = TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let mut table: TextureTable<Img, u32> = TextureTable::new();

    // 1. Normal texture whose initial transition completed at 2, destroyed at last = 5:
    //    `retire_at` retires the image into `table.retired` at gate = 5 and returns
    //    its views with the exact same gate (even if `completed >= 5`).
    let tex = table.insert(
        desc,
        Img {
            tag: 1,
            bind_gate: 0,
        },
        2,
    );
    let _v1 = table.insert_view(TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm), 10);
    let _v2 = table.insert_view(TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm), 11);
    let (gate, views) = table
        .retire_at(tex, 5, |img| img.bind_gate = 77)
        .expect("owned texture must retire");
    assert_eq!(gate, 5);
    assert_eq!(views, vec![10, 11]);
    assert!(table.has_retired());
    assert_eq!(table.due(4), Vec::new());
    assert_eq!(
        table.due(5),
        vec![Img {
            tag: 1,
            bind_gate: 77
        }]
    );
    assert!(!table.has_retired());

    // 2. Pending initial transition (`u64::MAX`): gate stays `u64::MAX` for both
    //    image and returned views so views/slots and image share one gate.
    let pending = table.insert(
        desc,
        Img {
            tag: 2,
            bind_gate: 0,
        },
        u64::MAX,
    );
    let _vp = table.insert_view(
        TextureViewDesc::level_zero(pending, Format::R8G8B8A8Unorm),
        20,
    );
    let (gate, views) = table
        .retire_at(pending, 9, |_| {})
        .expect("pending texture must retire");
    assert_eq!(gate, u64::MAX);
    assert_eq!(views, vec![20]);
    assert_eq!(table.due(100), Vec::new());

    // 3. Swapchain images are never retired by `retire_at`.
    let swap = table.insert_swapchain_image(
        desc,
        Img {
            tag: 3,
            bind_gate: 0,
        },
    );
    assert!(table.retire_at(swap, 10, |_| {}).is_none());
    assert!(table.desc(swap).is_ok());
}

/// Every selection reaches Vulkan as itself, and forced values stay forced.
#[test]
fn a_component_mapping_reaches_vulkan_channel_by_channel() {
    use gantry_host_api::resource::{ComponentMapping, ComponentSelect as S};
    use vk::ComponentSwizzle as V;
    let pairs = [
        (S::Red, V::R),
        (S::Green, V::G),
        (S::Blue, V::B),
        (S::Alpha, V::A),
        (S::Zero, V::ZERO),
        (S::One, V::ONE),
    ];
    for (select, swizzle) in pairs {
        let all = ComponentMapping {
            r: select,
            g: select,
            b: select,
            a: select,
        };
        let got = super::textures::vk_component_mapping(all, false);
        assert_eq!([got.r, got.g, got.b, got.a], [swizzle; 4], "{select:?}");
    }
    let identity = super::textures::vk_component_mapping(ComponentMapping::IDENTITY, false);
    assert_eq!(
        [identity.r, identity.g, identity.b, identity.a],
        [V::R, V::G, V::B, V::A]
    );
}

/// A fallback `A8Unorm` texture stores alpha in red: only the mapping's alpha
/// reads the texel, and its other colour channels read zero.
#[test]
fn a_component_mapping_over_a_fallback_a8_texture_reads_alpha_only() {
    use gantry_host_api::resource::{ComponentMapping, ComponentSelect as S};
    use vk::ComponentSwizzle as V;
    let mapping = ComponentMapping {
        r: S::Alpha,
        g: S::Red,
        b: S::One,
        a: S::Green,
    };
    let got = super::textures::vk_component_mapping(mapping, true);
    assert_eq!(
        [got.r, got.g, got.b, got.a],
        [V::R, V::ZERO, V::ONE, V::ZERO]
    );
    // The identity mapping is the fallback slot's own.
    let identity = super::textures::vk_component_mapping(ComponentMapping::IDENTITY, true);
    let slot = super::textures::FALLBACK_SLOT_SWIZZLE;
    assert_eq!(
        [identity.r, identity.g, identity.b, identity.a],
        [slot.r, slot.g, slot.b, slot.a]
    );
}
