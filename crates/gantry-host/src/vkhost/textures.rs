//! V5 (#157): the bookkeeping and the neutral rules behind `VkHost`'s textures,
//! views, texture barriers and texture copies, with no Vulkan call in it, so
//! every rule is unit-tested without a device.
//!
//! - [`TextureTable`] mints generational texture and view ids. Destroying a
//!   texture destroys every view over it in place, so later view ids keep
//!   their slots. A texture whose initial-state transition may still run is
//!   retired against that submission instead of being released. (#165) A
//!   swapchain image is a texture its swapchain owns: `destroy` leaves it,
//!   and only the swapchain's resize or destroy releases it.
//! - The checks run in `MockHost`'s order and categories, then refuse by name
//!   what Vulkan cannot take: a state the image's usage has no layout for, a
//!   depth-only barrier on a combined depth/stencil format (separate depth and
//!   stencil layouts are not enabled), a 2D view of a 3D texture, a view of a
//!   copy-only texture, a copy within one subresource and a slice pitch that
//!   is not whole rows.
//! - A barrier's old layout is its `before` state's, as on D3D12: the caller
//!   tracks states. A layout the host guessed at record time would be wrong
//!   whenever lists run in another order than they were recorded, or not at
//!   all. Copies expect `CopySource` and `CopyDest`; nothing is promoted.

use ash::vk;
use gantry_host_api::command::{
    BufferTextureCopy, ClearColor, Extent3, Offset3, TextureCopy, TextureResolve,
    TextureSubresource,
};
use gantry_host_api::device::{
    is_supported_sample_count, A8Path, A8Support, Features as HostFeatures,
};
use gantry_host_api::handle::{TextureTag, TextureViewTag};
// The view and copy rules are `MockHost`'s own, shared (RFC 0011 section 4.2).
use gantry_host_api::resource::{
    aspect_compatible, copy_compatible, format_compatible, BufferDesc, ComponentMapping,
    ComponentSelect, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureDimension, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{BufferId, GpuError, GpuResult, TextureId, TextureViewId};

use super::a8;
use super::commands::Registry;
use super::vk_error;
use crate::barriers::{ImageWindow, ResourceState as VkState};
use crate::context::PortabilitySubset;

fn invalid<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::InvalidArgument(what))
}

/// `OutOfRange` unless every mip of `(base, count)` and every layer of
/// `(base, count)` exists in `desc`.
fn inside(desc: &TextureDesc, mips: (u32, u32), layers: (u32, u32)) -> GpuResult<()> {
    let fits =
        |(base, count): (u32, u32), limit| base.checked_add(count).is_some_and(|end| end <= limit);
    if fits(mips, desc.mip_levels) && fits(layers, desc.array_layers) {
        Ok(())
    } else {
        Err(GpuError::OutOfRange)
    }
}

/// The Vulkan format for a neutral one; `None` for a format this host does
/// not know.
pub(crate) fn vk_format(format: Format) -> Option<vk::Format> {
    Some(match format {
        Format::R8Unorm => vk::Format::R8_UNORM,
        Format::R8Snorm => vk::Format::R8_SNORM,
        Format::R8Uint => vk::Format::R8_UINT,
        Format::R8Sint => vk::Format::R8_SINT,
        Format::A8Unorm => vk::Format::A8_UNORM_KHR,
        Format::R8G8Unorm => vk::Format::R8G8_UNORM,
        Format::R8G8Snorm => vk::Format::R8G8_SNORM,
        Format::R8G8Uint => vk::Format::R8G8_UINT,
        Format::R8G8Sint => vk::Format::R8G8_SINT,
        Format::R8G8B8A8Unorm => vk::Format::R8G8B8A8_UNORM,
        Format::R8G8B8A8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
        Format::R8G8B8A8Snorm => vk::Format::R8G8B8A8_SNORM,
        Format::R8G8B8A8Uint => vk::Format::R8G8B8A8_UINT,
        Format::R8G8B8A8Sint => vk::Format::R8G8B8A8_SINT,
        Format::B8G8R8A8Unorm => vk::Format::B8G8R8A8_UNORM,
        Format::B8G8R8A8UnormSrgb => vk::Format::B8G8R8A8_SRGB,
        Format::R16Unorm => vk::Format::R16_UNORM,
        Format::R16Snorm => vk::Format::R16_SNORM,
        Format::R16Float => vk::Format::R16_SFLOAT,
        Format::R16Uint => vk::Format::R16_UINT,
        Format::R16Sint => vk::Format::R16_SINT,
        Format::R16G16Unorm => vk::Format::R16G16_UNORM,
        Format::R16G16Snorm => vk::Format::R16G16_SNORM,
        Format::R16G16Float => vk::Format::R16G16_SFLOAT,
        Format::R16G16Uint => vk::Format::R16G16_UINT,
        Format::R16G16Sint => vk::Format::R16G16_SINT,
        Format::R16G16B16A16Unorm => vk::Format::R16G16B16A16_UNORM,
        Format::R16G16B16A16Snorm => vk::Format::R16G16B16A16_SNORM,
        Format::R16G16B16A16Float => vk::Format::R16G16B16A16_SFLOAT,
        Format::R16G16B16A16Uint => vk::Format::R16G16B16A16_UINT,
        Format::R16G16B16A16Sint => vk::Format::R16G16B16A16_SINT,
        Format::R10G10B10A2Unorm => vk::Format::A2B10G10R10_UNORM_PACK32,
        Format::R10G10B10A2Uint => vk::Format::A2B10G10R10_UINT_PACK32,
        // The same bits: red in 0..11, green in 11..22, blue in 22..32.
        Format::R11G11B10Float => vk::Format::B10G11R11_UFLOAT_PACK32,
        Format::R9G9B9E5Ufloat => vk::Format::E5B9G9R9_UFLOAT_PACK32,
        // Bits 0..5 = B, 5..11 = G, 11..16 = R (DXGI_FORMAT_B5G6R5_UNORM).
        Format::B5G6R5Unorm => vk::Format::R5G6B5_UNORM_PACK16,
        // Bits 0..5 = B, 5..10 = G, 10..15 = R, 15 = A (DXGI_FORMAT_B5G5R5A1_UNORM).
        Format::B5G5R5A1Unorm => vk::Format::A1R5G5B5_UNORM_PACK16,
        Format::R32Float => vk::Format::R32_SFLOAT,
        Format::R32Uint => vk::Format::R32_UINT,
        Format::R32Sint => vk::Format::R32_SINT,
        Format::R32G32Float => vk::Format::R32G32_SFLOAT,
        Format::R32G32Uint => vk::Format::R32G32_UINT,
        Format::R32G32Sint => vk::Format::R32G32_SINT,
        Format::R32G32B32Float => vk::Format::R32G32B32_SFLOAT,
        Format::R32G32B32A32Float => vk::Format::R32G32B32A32_SFLOAT,
        Format::R32G32B32A32Uint => vk::Format::R32G32B32A32_UINT,
        Format::R32G32B32A32Sint => vk::Format::R32G32B32A32_SINT,
        Format::Bc1Unorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
        Format::Bc1UnormSrgb => vk::Format::BC1_RGBA_SRGB_BLOCK,
        Format::Bc2Unorm => vk::Format::BC2_UNORM_BLOCK,
        Format::Bc2UnormSrgb => vk::Format::BC2_SRGB_BLOCK,
        Format::Bc3Unorm => vk::Format::BC3_UNORM_BLOCK,
        Format::Bc3UnormSrgb => vk::Format::BC3_SRGB_BLOCK,
        Format::Bc4Unorm => vk::Format::BC4_UNORM_BLOCK,
        Format::Bc4Snorm => vk::Format::BC4_SNORM_BLOCK,
        Format::Bc5Unorm => vk::Format::BC5_UNORM_BLOCK,
        Format::Bc5Snorm => vk::Format::BC5_SNORM_BLOCK,
        Format::Bc6hUfloat => vk::Format::BC6H_UFLOAT_BLOCK,
        Format::Bc6hSfloat => vk::Format::BC6H_SFLOAT_BLOCK,
        Format::Bc7Unorm => vk::Format::BC7_UNORM_BLOCK,
        Format::Bc7UnormSrgb => vk::Format::BC7_SRGB_BLOCK,
        Format::D16Unorm => vk::Format::D16_UNORM,
        Format::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        Format::D32Float => vk::Format::D32_SFLOAT,
        Format::D32FloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
        _ => return None,
    })
}

/// Whether `native` carries every usage of
/// [`A8Support::FALLBACK_USAGE`], so no texture the fallback could carry
/// would be left for it.
const fn covers_fallback_usage(native: TextureUsage) -> bool {
    let all = A8Support::FALLBACK_USAGE;
    (!all.sampled || native.sampled)
        && (!all.render_target || native.render_target)
        && (!all.depth_stencil || native.depth_stencil)
        && (!all.unordered_access || native.unordered_access)
        && (!all.copy_source || native.copy_source)
        && (!all.copy_dest || native.copy_dest)
}

/// The rule for a `native` set: `fallback` is true exactly when `native` does
/// not cover `FALLBACK_USAGE` (RFC 0011 section 6.2), so some texture within
/// it would not be native.
const fn a8_rule(native: TextureUsage) -> A8Support {
    A8Support {
        native,
        fallback: !covers_fallback_usage(native),
    }
}

/// (RFC 0011 section 6.2) The `A8Unorm` rule for a device with
/// `maintenance5` and the optimal-tiling features of `VK_FORMAT_A8_UNORM`.
///
/// `native` holds each usage whose required features are present; `sampled`
/// also requires `SAMPLED_IMAGE_FILTER_LINEAR`, because an RFC 0005 slot's
/// view may meet a bilinear sampler. `depth_stencil` is never native. Without
/// the feature every usage is absent. (F2b) `fallback` is true exactly when
/// `native` does not cover `FALLBACK_USAGE`: Vulkan's required-format table
/// gives `R8_UNORM` sampling, linear filtering, colour attachment, blending
/// and transfer on every device, so the fallback needs no device check, and
/// on a device whose native A8 carries every such usage no texture could take
/// it.
pub fn a8_support(maintenance5: bool, features: vk::FormatFeatureFlags) -> A8Support {
    use vk::FormatFeatureFlags as F;
    if !maintenance5 {
        return a8_rule(TextureUsage::NONE);
    }
    a8_rule(TextureUsage {
        sampled: features.contains(F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR),
        render_target: features.contains(F::COLOR_ATTACHMENT),
        depth_stencil: false,
        unordered_access: features.contains(F::STORAGE_IMAGE),
        copy_source: features.contains(F::TRANSFER_SRC),
        copy_dest: features.contains(F::TRANSFER_DST),
    })
}

/// (RFC 0011 section 6.2) The test hook: a `VkHost`-specific construction
/// option, not a `HostGpu` method, that limits which `A8Unorm` textures are
/// native so a mixed host is testable on one machine. The reported
/// [`A8Support`] is always the rule the host applies, so the field never
/// misstates a path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum A8Hook {
    /// The rule the device's own features give.
    #[default]
    Auto,
    /// `native` is `NONE` and `fallback` is true: every `A8Unorm` texture
    /// within `FALLBACK_USAGE` takes the fallback path.
    Fallback,
    /// `native` is the device's intersected with this usage, imitating a
    /// device whose native A8 lacks the others; `fallback` follows the rule.
    NativeOnly(TextureUsage),
}

impl A8Hook {
    /// The rule a host applies: `device`'s, as the hook limits it.
    pub fn apply(self, device: A8Support) -> A8Support {
        let native = match self {
            A8Hook::Auto => return device,
            A8Hook::Fallback => TextureUsage::NONE,
            A8Hook::NativeOnly(usage) => {
                let native = device.native;
                TextureUsage {
                    sampled: native.sampled && usage.sampled,
                    render_target: native.render_target && usage.render_target,
                    depth_stencil: native.depth_stencil && usage.depth_stencil,
                    unordered_access: native.unordered_access && usage.unordered_access,
                    copy_source: native.copy_source && usage.copy_source,
                    copy_dest: native.copy_dest && usage.copy_dest,
                }
            }
        };
        a8_rule(native)
    }
}

/// The path of `desc` under `rule`: `None` for a texture that is not
/// `A8Unorm` (it has no path) and for one the rule refuses.
pub(crate) fn a8_path(desc: &TextureDesc, rule: &A8Support) -> Option<A8Path> {
    if desc.format == Format::A8Unorm {
        rule.path(desc)
    } else {
        None
    }
}

/// The Vulkan format an `A8Unorm` image of `path` is stored in: the native
/// alpha-only format, or `R8_UNORM` whose byte is the alpha (section 7.1).
pub(crate) fn a8_storage_format(path: A8Path) -> GpuResult<vk::Format> {
    match path {
        A8Path::Native => Ok(vk::Format::A8_UNORM_KHR),
        A8Path::Fallback => Ok(vk::Format::R8_UNORM),
        // A path added after F2b is not this host's to map silently.
        _ => Err(GpuError::Unsupported("texture format")),
    }
}

/// The Vulkan format of a view of `texture` as `format`. An `A8Unorm` view
/// has the format of its texture's path, so an image never has views of both
/// paths (RFC 0011 section 6.2: every view, clear, pass, pipeline variant and
/// copy of a texture follows its path).
pub(crate) fn view_vk_format(
    texture: &TextureDesc,
    format: Format,
    rule: &A8Support,
) -> GpuResult<vk::Format> {
    if format != Format::A8Unorm {
        return vk_format(format).ok_or(GpuError::Unsupported("texture format"));
    }
    let path = a8_path(texture, rule).ok_or(GpuError::Unsupported("texture format"))?;
    a8_storage_format(path)
}

/// (RFC 0011 section 7.1) The component mapping of a fallback texture's
/// sampled view: the stored red byte is the alpha, and the other three
/// channels read zero, so a read returns `(0, 0, 0, a)` as native A8 does.
/// Vulkan allows a swizzle on sampled views only, so attachments and clears
/// keep the identity view.
pub(crate) const FALLBACK_SLOT_SWIZZLE: vk::ComponentMapping = vk::ComponentMapping {
    r: vk::ComponentSwizzle::ZERO,
    g: vk::ComponentSwizzle::ZERO,
    b: vk::ComponentSwizzle::ZERO,
    a: vk::ComponentSwizzle::R,
};

/// What a mapped view keeps of its usages: Vulkan allows a component mapping
/// on neither a storage image nor an attachment.
pub(crate) fn mapped_view_usage(usage: vk::ImageUsageFlags) -> vk::ImageUsageFlags {
    usage & !(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT)
}

/// The Vulkan component mapping of a sampled view created with `mapping`.
///
/// A fallback `A8Unorm` texture (`a8_fallback`) stores its alpha in red, so
/// its texels read as `(0, 0, 0, stored)` and the mapping is taken over that,
/// as [`FALLBACK_SLOT_SWIZZLE`] is for the identity mapping.
pub(crate) fn vk_component_mapping(
    mapping: ComponentMapping,
    a8_fallback: bool,
) -> vk::ComponentMapping {
    use vk::ComponentSwizzle as Swizzle;
    let swizzle = |select: ComponentSelect| match select {
        ComponentSelect::Zero => Swizzle::ZERO,
        ComponentSelect::One => Swizzle::ONE,
        ComponentSelect::Alpha if a8_fallback => Swizzle::R,
        _ if a8_fallback => Swizzle::ZERO,
        ComponentSelect::Red => Swizzle::R,
        ComponentSelect::Green => Swizzle::G,
        ComponentSelect::Blue => Swizzle::B,
        ComponentSelect::Alpha => Swizzle::A,
    };
    vk::ComponentMapping {
        r: swizzle(mapping.r),
        g: swizzle(mapping.g),
        b: swizzle(mapping.b),
        a: swizzle(mapping.a),
    }
}

/// The other transfer function of an sRGB/linear layout pair.
///
/// Used where transfer-function equivalence matters (usage borrowing in
/// [`check_format_usage_via_partner`] and swapchain format selection). For
/// general mutable image view creation (including `R32Uint <-> R9G9B9E5Ufloat`),
/// see [`view_format_partner`].
pub(crate) fn srgb_partner(format: Format) -> Option<Format> {
    match format {
        Format::R8G8B8A8Unorm => Some(Format::R8G8B8A8UnormSrgb),
        Format::R8G8B8A8UnormSrgb => Some(Format::R8G8B8A8Unorm),
        Format::B8G8R8A8Unorm => Some(Format::B8G8R8A8UnormSrgb),
        Format::B8G8R8A8UnormSrgb => Some(Format::B8G8R8A8Unorm),
        Format::Bc1Unorm => Some(Format::Bc1UnormSrgb),
        Format::Bc1UnormSrgb => Some(Format::Bc1Unorm),
        Format::Bc2Unorm => Some(Format::Bc2UnormSrgb),
        Format::Bc2UnormSrgb => Some(Format::Bc2Unorm),
        Format::Bc3Unorm => Some(Format::Bc3UnormSrgb),
        Format::Bc3UnormSrgb => Some(Format::Bc3Unorm),
        Format::Bc7Unorm => Some(Format::Bc7UnormSrgb),
        Format::Bc7UnormSrgb => Some(Format::Bc7Unorm),
        _ => None,
    }
}

/// Whether `(a, b)` is the cross-format 32-bit view pair
/// `R32Uint <-> R9G9B9E5Ufloat`.
pub(crate) fn is_rgb9e5_pair(a: Format, b: Format) -> bool {
    matches!(
        (a, b),
        (Format::R32Uint, Format::R9G9B9E5Ufloat) | (Format::R9G9B9E5Ufloat, Format::R32Uint)
    )
}

/// The mutable view partner format for a texture: the six sRGB/linear pairs
/// from [`srgb_partner`] (for any sample count, preserving existing sRGB
/// behaviour) plus single-sampled `R32Uint <-> R9G9B9E5Ufloat`.
///
/// Multisampled `R32Uint` and `R9G9B9E5Ufloat` images return `None` so they
/// are never created mutable in either direction. Unlike [`srgb_partner`],
/// `R32Uint <-> R9G9B9E5Ufloat` does not borrow creation usages through
/// [`check_format_usage_via_partner`].
pub(crate) fn view_format_partner(desc: &TextureDesc) -> Option<Format> {
    srgb_partner(desc.format).or_else(|| {
        if desc.sample_count != 1 {
            return None;
        }
        match desc.format {
            Format::R32Uint => Some(Format::R9G9B9E5Ufloat),
            Format::R9G9B9E5Ufloat => Some(Format::R32Uint),
            _ => None,
        }
    })
}

/// Whether `E5B9G9R9_UFLOAT_PACK32` supports sampling and linear filtering so
/// an `R32Uint` image may list it as a mutable view format.
pub(crate) fn rgb9e5_view_partner_supported(features: vk::FormatFeatureFlags) -> bool {
    features.contains(
        vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
    )
}

/// Named refusal when an `R9G9B9E5Ufloat` view over an `R32Uint` texture cannot
/// be created because the device's `E5B9G9R9_UFLOAT_PACK32` lacks sampling or
/// linear filtering.
pub(crate) fn rgb9e5_view_partner_refusal(features: vk::FormatFeatureFlags) -> GpuError {
    if !features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        GpuError::Unsupported("texture format usage: R9G9B9E5Ufloat sampled")
    } else {
        GpuError::Unsupported("texture slot filter")
    }
}

/// Whether any requested view-exercised usage bit lacks support in
/// `partner_features`, requiring `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`.
pub(crate) fn partner_lacks_view_usage(
    usage: TextureUsage,
    partner_features: vk::FormatFeatureFlags,
) -> bool {
    use vk::FormatFeatureFlags as F;
    (usage.sampled && !partner_features.contains(F::SAMPLED_IMAGE))
        || (usage.render_target && !partner_features.contains(F::COLOR_ATTACHMENT))
        || (usage.depth_stencil && !partner_features.contains(F::DEPTH_STENCIL_ATTACHMENT))
        || (usage.unordered_access && !partner_features.contains(F::STORAGE_IMAGE))
}

/// Plans `R32Uint <-> R9G9B9E5Ufloat` mutability for `desc`.
///
/// Returns `(allow_partner, needs_extended_usage)`. Non-pair formats return
/// `(true, false)` so sRGB and plain formats follow their existing rules.
/// Single-sampled `R32Uint` enables the partner only when
/// `E5B9G9R9_UFLOAT_PACK32` supports `SAMPLED_IMAGE | SAMPLED_IMAGE_FILTER_LINEAR`,
/// and sets `EXTENDED_USAGE` only when `desc.usage` includes a view usage the
/// partner lacks (such as `unordered_access` or `render_target`).
pub(crate) fn rgb9e5_partner_plan(
    desc: &TextureDesc,
    reinterpret: bool,
    rgb9e5_features: vk::FormatFeatureFlags,
) -> (bool, bool) {
    if !matches!(desc.format, Format::R32Uint | Format::R9G9B9E5Ufloat) {
        return (true, false);
    }
    if !reinterpret || desc.sample_count != 1 {
        return (false, false);
    }
    match desc.format {
        Format::R32Uint if rgb9e5_view_partner_supported(rgb9e5_features) => {
            (true, partner_lacks_view_usage(desc.usage, rgb9e5_features))
        }
        Format::R32Uint => (false, false),
        Format::R9G9B9E5Ufloat => (true, false),
        _ => unreachable!(),
    }
}

/// The Vulkan aspect mask of a neutral aspect.
pub(crate) fn aspect_mask(aspect: TextureAspect) -> vk::ImageAspectFlags {
    match aspect {
        TextureAspect::Color => vk::ImageAspectFlags::COLOR,
        TextureAspect::Depth => vk::ImageAspectFlags::DEPTH,
        TextureAspect::Stencil => vk::ImageAspectFlags::STENCIL,
        TextureAspect::DepthStencil => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
    }
}

/// Every aspect of `format`, which a whole-image barrier names.
pub(crate) fn full_aspect(format: Format) -> vk::ImageAspectFlags {
    aspect_mask(format.aspect())
}

pub(crate) fn image_usage(usage: TextureUsage) -> vk::ImageUsageFlags {
    use vk::ImageUsageFlags as U;
    [
        (usage.sampled, U::SAMPLED),
        (usage.render_target, U::COLOR_ATTACHMENT),
        (usage.depth_stencil, U::DEPTH_STENCIL_ATTACHMENT),
        (usage.unordered_access, U::STORAGE),
        (usage.copy_source, U::TRANSFER_SRC),
        (usage.copy_dest, U::TRANSFER_DST),
    ]
    .into_iter()
    .filter(|&(on, _)| on)
    .fold(U::empty(), |flags, (_, flag)| flags | flag)
}

/// The view usages of `usage` that a format with `features` supports.
pub(crate) fn view_usage(
    usage: vk::ImageUsageFlags,
    features: vk::FormatFeatureFlags,
) -> vk::ImageUsageFlags {
    use vk::FormatFeatureFlags as F;
    use vk::ImageUsageFlags as U;
    [
        (U::SAMPLED, F::SAMPLED_IMAGE),
        (U::STORAGE, F::STORAGE_IMAGE),
        (U::COLOR_ATTACHMENT, F::COLOR_ATTACHMENT),
        (U::DEPTH_STENCIL_ATTACHMENT, F::DEPTH_STENCIL_ATTACHMENT),
    ]
    .into_iter()
    .filter(|&(view, feature)| usage.contains(view) && features.contains(feature))
    .fold(U::empty(), |flags, (view, _)| flags | view)
}

/// View usages for a view of `view_format` over a texture of `texture_format`.
///
/// Keeps only usages supported by `features`, and always strips `STORAGE` and
/// `COLOR_ATTACHMENT` from a reinterpreted `R9G9B9E5Ufloat` view over
/// `R32Uint` so UAV binding refusal is consistent even on drivers (such as
/// RDNA3) that advertise them on `E5B9G9R9_UFLOAT_PACK32`.
pub(crate) fn view_usage_for(
    texture_format: Format,
    view_format: Format,
    usage: vk::ImageUsageFlags,
    features: vk::FormatFeatureFlags,
) -> vk::ImageUsageFlags {
    let mut out = view_usage(usage, features);
    if texture_format == Format::R32Uint && view_format == Format::R9G9B9E5Ufloat {
        out &= !(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT);
    }
    out
}

/// Cube-compatible when a cube view can exist; mutable when a view partner
/// exists ([`view_format_partner`]); extended-usage when `extended` says a
/// usage comes from or is unsupported by the partner format.
pub(crate) fn image_flags(desc: &TextureDesc, extended: bool) -> vk::ImageCreateFlags {
    let mut flags = vk::ImageCreateFlags::empty();
    if desc.dimension == TextureDimension::D2
        && desc.sample_count == 1
        && desc.width == desc.height
        && desc.array_layers >= 6
    {
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if view_format_partner(desc).is_some() {
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        if extended {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        }
    }
    flags
}

/// The formats a mutable pair's image is created with
/// (`VkImageFormatListCreateInfo`): the texture's own and its partner's,
/// which are the only formats `create_texture_view` makes views in
/// (`format_compatible`). `None` for a format with no partner (including
/// multisampled `R32Uint`/`R9G9B9E5Ufloat`).
pub(crate) fn image_view_formats(desc: &TextureDesc) -> Option<[vk::Format; 2]> {
    let partner = view_format_partner(desc)?;
    Some([vk_format(desc.format)?, vk_format(partner)?])
}

/// The `VkImageFormatListCreateInfo` of an image's formats (empty for a format
/// with no partner, where it is not chained). The query and the creation each
/// build their own, because a `push_next` struct is chained once.
pub(crate) fn image_format_list(
    formats: Option<&[vk::Format; 2]>,
) -> vk::ImageFormatListCreateInfo<'_> {
    vk::ImageFormatListCreateInfo::default()
        .view_formats(formats.map_or(&[][..], |formats| &formats[..]))
}

/// What a failed `vkGetPhysicalDeviceImageFormatProperties2` means for a
/// description. `ERROR_FORMAT_NOT_SUPPORTED` is `"texture format"`, unless the
/// image was extended with the partner's usage: a driver that will not extend
/// it refuses the usage the format lacks, by name (`check_format_usage`).
pub(crate) fn image_query_error(
    result: vk::Result,
    extended: bool,
    desc: &TextureDesc,
    own: vk::FormatFeatureFlags,
) -> GpuError {
    match result {
        vk::Result::ERROR_FORMAT_NOT_SUPPORTED if extended => {
            check_format_usage(desc.format, desc.usage, own)
                .err()
                .unwrap_or(GpuError::Unsupported("texture format"))
        }
        vk::Result::ERROR_FORMAT_NOT_SUPPORTED => GpuError::Unsupported("texture format"),
        other => vk_error(other),
    }
}

/// The rules a description must meet before any Vulkan object exists:
/// `MockHost`'s, in its order and categories, then Vulkan's. Returns the
/// Vulkan format.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_texture_desc(
    desc: &TextureDesc,
    features: &HostFeatures,
) -> GpuResult<vk::Format> {
    check_texture_desc_with_portability(desc, features, &PortabilitySubset::default())
}

/// [`check_texture_desc`] with the device's `VK_KHR_portability_subset`
/// negotiation. A nonzero sample count on an array image is refused by name
/// where the advertised extension does not support `multisampleArrayImage`.
pub(crate) fn check_texture_desc_with_portability(
    desc: &TextureDesc,
    features: &HostFeatures,
    portability: &PortabilitySubset,
) -> GpuResult<vk::Format> {
    if desc.width == 0 || desc.height == 0 || desc.depth == 0 {
        return invalid("zero texture extent");
    }
    if desc.mip_levels == 0 || desc.array_layers == 0 {
        return invalid("zero mip or layer count");
    }
    if !is_supported_sample_count(desc.sample_count) {
        return invalid("unsupported sample count");
    }
    let largest = desc.width.max(desc.height).max(desc.depth);
    if desc.mip_levels > u32::BITS - largest.leading_zeros() {
        return invalid("mip count exceeds the texture dimensions");
    }
    if desc.sample_count > 1 && desc.mip_levels != 1 {
        return invalid("multisampled texture has more than one mip");
    }
    if desc.sample_count > 1 && desc.dimension == TextureDimension::D1 {
        return invalid("a 1D texture cannot be multisampled");
    }
    if desc.sample_count > 1 && desc.dimension == TextureDimension::D3 {
        return invalid("a 3D texture cannot be multisampled");
    }
    // `VK_KHR_portability_subset::multisampleArrayImage`: when advertised
    // and unsupported, multisampled array images are refused by name.
    if desc.sample_count > 1
        && desc.array_layers > 1
        && !portability.allows_multisample_array_image()
    {
        return Err(GpuError::Unsupported("multisample array image"));
    }
    if !desc.usage.any() {
        return invalid("texture has no usage");
    }
    let volume_mismatch = match desc.dimension {
        TextureDimension::D1 => desc.height != 1 || desc.depth != 1,
        TextureDimension::D2 => desc.depth != 1,
        TextureDimension::D3 => desc.array_layers != 1,
    };
    if volume_mismatch {
        return invalid("dimension does not match depth/layers");
    }
    // `A8Unorm` takes its path from the reported rule (RFC 0011 section 6.2):
    // the native path is `VK_FORMAT_A8_UNORM`, the fallback an `R8_UNORM`
    // image whose byte is the alpha. A path this host cannot store is a
    // refusal, and a refusal never moves a texture to the other path.
    let format = if desc.format == Format::A8Unorm {
        match features.a8.path(desc) {
            Some(path) => a8_storage_format(path)?,
            None => return Err(a8_refusal(desc, &features.a8)),
        }
    } else {
        vk_format(desc.format).ok_or(GpuError::Unsupported("texture format"))?
    };
    if desc.format.is_block_compressed() {
        if !features.texture_compression_bc {
            return Err(GpuError::Unsupported("texture compression bc"));
        }
        if desc.sample_count > 1 {
            return Err(GpuError::Unsupported("multisampled compressed texture"));
        }
        if desc.dimension == TextureDimension::D1 {
            return Err(GpuError::Unsupported("1D compressed texture"));
        }
    }
    if !features.accepts_texture(desc) {
        return Err(GpuError::OutOfRange);
    }
    if desc.memory == MemoryClass::DeviceHostCoherent {
        return Err(GpuError::Unsupported(
            "device-local host-coherent textures are unsupported",
        ));
    }
    if desc.usage.render_target && desc.format.is_depth() {
        return invalid("render target usage on a depth format");
    }
    if desc.usage.depth_stencil && !desc.format.is_depth() {
        return invalid("depth usage on a colour format");
    }
    // `shaderStorageImageMultisample` is not enabled.
    if desc.sample_count > 1 && desc.usage.unordered_access {
        return Err(GpuError::Unsupported("multisampled unordered access"));
    }
    // The first barrier names the initial state as its `before`.
    texture_state(desc.initial_state, desc)?;
    Ok(format)
}

/// What `vkGetPhysicalDeviceImageFormatProperties` allows for this format,
/// type, usage and flags.
pub(crate) fn check_image_limits(
    desc: &TextureDesc,
    limits: &vk::ImageFormatProperties,
) -> GpuResult<()> {
    let max = limits.max_extent;
    if desc.width > max.width
        || desc.height > max.height
        || desc.depth > max.depth
        || desc.mip_levels > limits.max_mip_levels
        || desc.array_layers > limits.max_array_layers
    {
        return Err(GpuError::OutOfRange);
    }
    // The sample count is 1, 2, 4, 8 or 16: the flag's own bit.
    if !limits
        .sample_counts
        .contains(vk::SampleCountFlags::from_raw(desc.sample_count))
    {
        return Err(GpuError::Unsupported("texture sample count"));
    }
    Ok(())
}

/// A neutral state as the host's D3D12-state translator names it for a
/// texture with `desc`'s usage; `None` for `Undefined` (layout `UNDEFINED`).
/// A state whose layout the image's usage cannot take is refused, because
/// Vulkan ties each optimal layout to a usage.
pub(crate) fn texture_state(
    state: ResourceState,
    desc: &TextureDesc,
) -> GpuResult<Option<VkState>> {
    let usage = desc.usage;
    let (translated, allowed) = match state {
        ResourceState::Undefined => return Ok(None),
        // D3D12's PRESENT is COMMON for anything that is not a swapchain image.
        ResourceState::Common | ResourceState::Present => (VkState::Common, true),
        ResourceState::UnorderedAccess => (VkState::UnorderedAccess, usage.unordered_access),
        // Every shader stage reads it, the pixel stage included.
        ResourceState::ShaderResource => {
            if !usage.depth_stencil {
                (VkState::NonPixelShaderResource, usage.sampled)
            } else {
                (VkState::DepthShaderResource, usage.sampled)
            }
        }
        ResourceState::CopySource => (VkState::CopySource, usage.copy_source),
        ResourceState::CopyDest => (VkState::CopyDest, usage.copy_dest),
        ResourceState::RenderTarget => (VkState::RenderTarget, usage.render_target),
        ResourceState::DepthStencilRead => {
            if !usage.sampled {
                (VkState::DepthRead, usage.depth_stencil)
            } else {
                (VkState::DepthReadSampled, usage.depth_stencil)
            }
        }
        ResourceState::DepthStencilWrite => (VkState::DepthWrite, usage.depth_stencil),
        ResourceState::VertexBuffer
        | ResourceState::IndexBuffer
        | ResourceState::IndirectArgument => {
            return invalid("texture barrier names a buffer state")
        }
        _ => return Err(GpuError::Unsupported("resource state")),
    };
    if !allowed {
        return invalid("texture usage does not allow the state");
    }
    Ok(Some(translated))
}

/// One checked texture barrier, translated for the recorder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureBarrier {
    pub(crate) texture: TextureId,
    pub(crate) window: ImageWindow,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) before: Option<VkState>,
    pub(crate) after: VkState,
}

/// `MockHost`'s window rules for a barrier (empty, then past the texture),
/// then the aspect and both states.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_texture_barrier(
    desc: &TextureDesc,
    texture: TextureId,
    range: SubresourceRange,
    before: ResourceState,
    after: ResourceState,
) -> GpuResult<TextureBarrier> {
    check_texture_barrier_with_separate(desc, texture, range, before, after, false)
}

/// Same as [`check_texture_barrier`], permitting single-aspect depth or
/// stencil barriers on combined depth/stencil formats when
/// `separate_depth_stencil` is `true`.
pub(crate) fn check_texture_barrier_with_separate(
    desc: &TextureDesc,
    texture: TextureId,
    range: SubresourceRange,
    before: ResourceState,
    after: ResourceState,
    separate_depth_stencil: bool,
) -> GpuResult<TextureBarrier> {
    if range.mip_count == 0 || range.layer_count == 0 {
        return invalid("empty subresource window");
    }
    let (mips, layers) = (
        (range.base_mip, range.mip_count),
        (range.base_layer, range.layer_count),
    );
    inside(desc, mips, layers)?;
    if !aspect_compatible(desc.format, range.aspect) {
        return invalid("aspect does not match the format");
    }
    // Without `separateDepthStencilLayouts` both planes share one layout.
    if desc.format.has_stencil()
        && range.aspect != TextureAspect::DepthStencil
        && !separate_depth_stencil
    {
        return Err(GpuError::Unsupported("separate depth and stencil states"));
    }
    let undefined = GpuError::InvalidArgument("barrier to the undefined state");
    if after == ResourceState::Undefined {
        return Err(undefined);
    }
    let before = texture_state(before, desc)?;
    let after = texture_state(after, desc)?.ok_or(undefined)?;
    let aspect = if separate_depth_stencil {
        aspect_mask(range.aspect)
    } else {
        full_aspect(desc.format)
    };
    Ok(TextureBarrier {
        texture,
        window: ImageWindow {
            base_mip: range.base_mip,
            mip_count: range.mip_count,
            base_layer: range.base_layer,
            layer_count: range.layer_count,
        },
        aspect,
        before,
        after,
    })
}

/// Whether a view's shape is one its texture can present: `MockHost`'s rule,
/// plus a single sample for a cube.
fn view_dimension_compatible(texture: &TextureDesc, view: &TextureViewDesc) -> bool {
    let cube = texture.width == texture.height && texture.sample_count == 1;
    let cube = cube && view.base_layer % 6 == 0;
    match (texture.dimension, view.dimension) {
        (TextureDimension::D1, TextureViewDimension::D1) => view.layer_count == 1,
        (TextureDimension::D1, TextureViewDimension::D1Array) => true,
        (TextureDimension::D3, TextureViewDimension::D3)
        | (TextureDimension::D3, TextureViewDimension::D2)
        | (TextureDimension::D2, TextureViewDimension::D2) => view.layer_count == 1,
        (TextureDimension::D2, TextureViewDimension::D2Array) => true,
        (TextureDimension::D2, TextureViewDimension::Cube) => cube && view.layer_count == 6,
        (TextureDimension::D2, TextureViewDimension::CubeArray) => {
            cube && view.layer_count % 6 == 0
        }
        _ => false,
    }
}

/// Check a view in `MockHost`'s order (empty window, the texture, its range,
/// format, aspect and shape), then what Vulkan needs. Returns the view type
/// and aspect mask. `texture` looks the description up; `cube_arrays` says
/// whether `imageCubeArray` is enabled.
pub(crate) fn check_view(
    view: &TextureViewDesc,
    texture: impl FnOnce(TextureId) -> GpuResult<TextureDesc>,
    cube_arrays: bool,
) -> GpuResult<(vk::ImageViewType, vk::ImageAspectFlags)> {
    if view.mip_count == 0 || view.layer_count == 0 {
        return invalid("empty view window");
    }
    let desc = texture(view.texture)?;
    inside(
        &desc,
        (view.base_mip, view.mip_count),
        (view.base_layer, view.layer_count),
    )?;
    if !format_compatible(desc.format, view.format) {
        return invalid("view format is incompatible with the texture");
    }
    if is_rgb9e5_pair(desc.format, view.format) && desc.sample_count > 1 {
        return Err(GpuError::Unsupported(
            "multisampled format reinterpretation",
        ));
    }
    if !aspect_compatible(desc.format, view.aspect) {
        return invalid("view aspect does not match the format");
    }
    if !view_dimension_compatible(&desc, view) {
        return invalid("view dimension does not match the texture");
    }
    let view_type = match (desc.dimension, view.dimension) {
        // Vulkan allows it only as an attachment, at one mip of a
        // 2D-array-compatible image, and the neutral window cannot name the
        // slice.
        (TextureDimension::D3, TextureViewDimension::D2) => {
            return Err(GpuError::Unsupported("2D view of a 3D texture"))
        }
        (_, TextureViewDimension::D1) => vk::ImageViewType::TYPE_1D,
        (_, TextureViewDimension::D1Array) => vk::ImageViewType::TYPE_1D_ARRAY,
        (_, TextureViewDimension::D2) => vk::ImageViewType::TYPE_2D,
        (_, TextureViewDimension::D2Array) => vk::ImageViewType::TYPE_2D_ARRAY,
        (_, TextureViewDimension::D3) => vk::ImageViewType::TYPE_3D,
        (_, TextureViewDimension::Cube) => vk::ImageViewType::CUBE,
        (_, TextureViewDimension::CubeArray) if cube_arrays => vk::ImageViewType::CUBE_ARRAY,
        (_, TextureViewDimension::CubeArray) => {
            return Err(GpuError::Unsupported("cube array views"))
        }
    };
    let usage = desc.usage;
    if !(usage.sampled || usage.render_target || usage.depth_stencil || usage.unordered_access) {
        return Err(GpuError::Unsupported("view of a copy-only texture"));
    }
    Ok((view_type, aspect_mask(view.aspect)))
}

/// (#168, #244) VkHost's rows for an RFC 0005 image slot (binding 0). The view
/// must keep the sampled usage (`sampled`; a swapchain image never has it), and
/// the fixed array holds single-sampled 2D or 3D float images (`OpTypeImage
/// %float 2D/3D 0 0 0 1`) of RFC 0005 section 4.5's one mip and one layer, so
/// another shape, an integer format and a depth/stencil format are refused by
/// name.
///
/// (RFC 0011 section 6.4) A shader picks its sampler at run time (RFC 0005
/// section 4.6), so any S# the host accepts may filter a slot's view, and a
/// view whose format lacks `SAMPLED_IMAGE_FILTER_LINEAR` is refused as
/// `"texture slot filter"`: `filterable` is that feature, read for the view's
/// format by the caller.
pub(crate) fn check_image_slot(
    view: &TextureViewDesc,
    texture: &TextureDesc,
    sampled: bool,
    filterable: bool,
) -> GpuResult<()> {
    if !sampled {
        return invalid("texture slot needs a sampled view");
    }
    let mips_and_samples_ok = view.mip_count >= 1 && texture.sample_count == 1;
    let shape_ok = match view.dimension {
        TextureViewDimension::D1 | TextureViewDimension::D2 | TextureViewDimension::D3 => {
            view.layer_count == 1
        }
        TextureViewDimension::D1Array | TextureViewDimension::D2Array => view.layer_count >= 1,
        TextureViewDimension::Cube => {
            texture.dimension == TextureDimension::D2
                && texture.width == texture.height
                && texture.array_layers >= 6
                && view.layer_count == 6
        }
        TextureViewDimension::CubeArray => {
            texture.dimension == TextureDimension::D2
                && texture.width == texture.height
                && texture.array_layers >= 6
                && view.layer_count >= 6
                && view.layer_count % 6 == 0
        }
    };
    if !(mips_and_samples_ok && shape_ok) {
        return Err(GpuError::Unsupported("texture slot view"));
    }
    let depth_only_sampled = view.format.is_depth()
        && view.aspect == TextureAspect::Depth
        && view.dimension != TextureViewDimension::D3;
    let stencil_only_sampled = view.format.has_stencil()
        && view.aspect == TextureAspect::Stencil
        && view.dimension != TextureViewDimension::D3;
    if view.format.is_depth() && !depth_only_sampled && !stencil_only_sampled {
        return Err(GpuError::Unsupported("texture slot format"));
    }
    if !view.format.is_integer() && !stencil_only_sampled && !filterable {
        return Err(GpuError::Unsupported("texture slot filter"));
    }
    Ok(())
}

/// (#210, #254) VkHost's rows for an RFC 0005 storage-image slot (binding 2).
/// The view must keep the storage usage (`storage`), and the fixed array holds
/// single-sampled 1D, 1DArray, 2D, 2DArray, or 3D float/unorm/snorm images
/// (`OpTypeImage %float ... 0 2 Unknown`) of one mip without requiring
/// `SAMPLED_IMAGE_FILTER_LINEAR`.
///
/// Binding 2 shaders write through `OpTypeImage ... Unknown`
/// (`StorageImageWriteWithoutFormat`), so a view whose format lacks
/// `VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT` is refused as
/// `"storage slot write without format"`: `write_without_format` is that
/// feature, read for the view's Vulkan format by the caller.
pub(crate) fn check_storage_image_slot(
    view: &TextureViewDesc,
    texture: &TextureDesc,
    storage: bool,
    write_without_format: bool,
) -> GpuResult<()> {
    if !storage {
        return invalid("storage slot needs a storage view");
    }
    let single_mip_single_sample = view.mip_count == 1 && texture.sample_count == 1;
    let shape_ok = match view.dimension {
        TextureViewDimension::D1 | TextureViewDimension::D2 | TextureViewDimension::D3 => {
            view.layer_count == 1
        }
        TextureViewDimension::D1Array | TextureViewDimension::D2Array => view.layer_count >= 1,
        TextureViewDimension::Cube | TextureViewDimension::CubeArray => false,
    };
    if !(single_mip_single_sample && shape_ok) {
        return Err(GpuError::Unsupported("storage slot view"));
    }
    if view.format.is_depth() {
        return Err(GpuError::Unsupported("storage slot format"));
    }
    if view.format != Format::R32Uint && !write_without_format {
        return Err(GpuError::Unsupported("storage slot write without format"));
    }
    Ok(())
}

/// `usage_reasons` for the formats `vk_format` maps, and for `A8Unorm`, whose
/// rule names the same usages: one literal per (variant, usage), so a refusal
/// carries `&'static str` and nothing allocates. The columns are
/// `check_format_usage`'s six usages, in its order.
macro_rules! usage_reasons {
    ($($variant:ident),* $(,)?) => {
        fn usage_reasons(format: Format) -> Option<[&'static str; 6]> {
            Some(match format {
                $(Format::$variant => [
                    concat!("texture format usage: ", stringify!($variant), " sampled"),
                    concat!("texture format usage: ", stringify!($variant), " render target"),
                    concat!("texture format usage: ", stringify!($variant), " depth stencil"),
                    concat!("texture format usage: ", stringify!($variant), " storage"),
                    concat!("texture format usage: ", stringify!($variant), " copy source"),
                    concat!("texture format usage: ", stringify!($variant), " copy destination"),
                ],)*
                _ => return None,
            })
        }

        /// Every format `usage_reasons` names, for the test that holds it to
        /// `vk_format`'s table.
        #[cfg(test)]
        pub(crate) const MAPPED_FORMATS: &[Format] = &[$(Format::$variant),*];
    };
}

usage_reasons!(
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,
    A8Unorm,
    R8G8Unorm,
    R8G8Snorm,
    R8G8Uint,
    R8G8Sint,
    R8G8B8A8Unorm,
    R8G8B8A8UnormSrgb,
    R8G8B8A8Snorm,
    R8G8B8A8Uint,
    R8G8B8A8Sint,
    B8G8R8A8Unorm,
    B8G8R8A8UnormSrgb,
    R16Unorm,
    R16Snorm,
    R16Float,
    R16Uint,
    R16Sint,
    R16G16Unorm,
    R16G16Snorm,
    R16G16Float,
    R16G16Uint,
    R16G16Sint,
    R16G16B16A16Unorm,
    R16G16B16A16Snorm,
    R16G16B16A16Float,
    R16G16B16A16Uint,
    R16G16B16A16Sint,
    R10G10B10A2Unorm,
    R10G10B10A2Uint,
    R11G11B10Float,
    R9G9B9E5Ufloat,
    B5G6R5Unorm,
    B5G5R5A1Unorm,
    R32Float,
    R32Uint,
    R32Sint,
    R32G32Float,
    R32G32Uint,
    R32G32Sint,
    R32G32B32Float,
    R32G32B32A32Float,
    R32G32B32A32Uint,
    R32G32B32A32Sint,
    Bc1Unorm,
    Bc1UnormSrgb,
    Bc2Unorm,
    Bc2UnormSrgb,
    Bc3Unorm,
    Bc3UnormSrgb,
    Bc4Unorm,
    Bc4Snorm,
    Bc5Unorm,
    Bc5Snorm,
    Bc6hUfloat,
    Bc6hSfloat,
    Bc7Unorm,
    Bc7UnormSrgb,
    D16Unorm,
    D24UnormS8Uint,
    D32Float,
    D32FloatS8Uint,
);

/// (RFC 0011 section 6.2) What an `A8Unorm` texture is refused with when the
/// reported rule gives it no path: the first usage, in `check_format_usage`'s
/// order, that neither the native usages nor the fallback's carry, as
/// `"texture format usage: A8Unorm <usage>"`; `"a8 multisampling"` when every
/// usage is carried and only the sample count is not. No path is chosen
/// here: [`A8Support::path`] decides, and a refusal never moves a texture to
/// the other path.
fn a8_refusal(desc: &TextureDesc, rule: &A8Support) -> GpuError {
    let carried = |native: bool, fallback: bool| native || (rule.fallback && fallback);
    let (native, fallback) = (rule.native, A8Support::FALLBACK_USAGE);
    let asked = [
        (
            desc.usage.sampled,
            carried(native.sampled, fallback.sampled),
        ),
        (
            desc.usage.render_target,
            carried(native.render_target, fallback.render_target),
        ),
        (
            desc.usage.depth_stencil,
            carried(native.depth_stencil, fallback.depth_stencil),
        ),
        (
            desc.usage.unordered_access,
            carried(native.unordered_access, fallback.unordered_access),
        ),
        (
            desc.usage.copy_source,
            carried(native.copy_source, fallback.copy_source),
        ),
        (
            desc.usage.copy_dest,
            carried(native.copy_dest, fallback.copy_dest),
        ),
    ];
    // `usage_reasons` names every variant its macro lists, `A8Unorm` among
    // them.
    let reasons = usage_reasons(Format::A8Unorm).unwrap_or([""; 6]);
    match asked
        .iter()
        .zip(reasons)
        .find(|((asked, carried), _)| *asked && !*carried)
    {
        Some((_, reason)) => GpuError::Unsupported(reason),
        None => GpuError::Unsupported("a8 multisampling"),
    }
}

/// (RFC 0011 section 6.3, decision 12.6) The device's optimal-tiling
/// `features` of a mapped format against the usages a texture asks for, in a
/// fixed order: sampled, render target, depth stencil, storage, copy source,
/// copy destination. The first usage the device lacks is
/// `Unsupported("texture format usage: <Format> <usage>")`, for example
/// `"texture format usage: R16G16Unorm storage"`; no other Vulkan format is
/// ever tried. A format with no mapping is `"texture format"`, as before.
pub(crate) fn check_format_usage(
    format: Format,
    usage: TextureUsage,
    features: vk::FormatFeatureFlags,
) -> GpuResult<()> {
    use vk::FormatFeatureFlags as F;
    let reasons = usage_reasons(format).ok_or(GpuError::Unsupported("texture format"))?;
    let asked = [
        (usage.sampled, F::SAMPLED_IMAGE),
        (usage.render_target, F::COLOR_ATTACHMENT),
        (usage.depth_stencil, F::DEPTH_STENCIL_ATTACHMENT),
        (usage.unordered_access, F::STORAGE_IMAGE),
        (usage.copy_source, F::TRANSFER_SRC),
        (usage.copy_dest, F::TRANSFER_DST),
    ];
    for ((on, feature), reason) in asked.into_iter().zip(reasons) {
        if on && !features.contains(feature) {
            return Err(GpuError::Unsupported(reason));
        }
    }
    Ok(())
}

/// The features of an sRGB/linear partner that can stand in for the image's
/// own: the ones a *view* exercises (sampling, a colour attachment, storage).
/// A copy acts on the image itself, so a transfer feature is never borrowed.
const PARTNER_VIEW_FEATURES: vk::FormatFeatureFlags = vk::FormatFeatureFlags::from_raw(
    vk::FormatFeatureFlags::SAMPLED_IMAGE.as_raw()
        | vk::FormatFeatureFlags::COLOR_ATTACHMENT.as_raw()
        | vk::FormatFeatureFlags::STORAGE_IMAGE.as_raw(),
);

/// [`check_format_usage`] for a format that has an sRGB/linear partner
/// (`partner`, that format's features). D3D12 lets a texture created in an
/// sRGB format carry the unordered-access flag because its UAV views use the
/// linear format; Vulkan has no storage on sRGB formats, but an image created
/// with `MUTABLE_FORMAT` and `EXTENDED_USAGE` takes any usage some view
/// format supports. So a view-exercised usage the format lacks is checked
/// against the partner instead, and the first usage neither has is refused as
/// `"texture format usage: <Format> <usage>"`, naming the texture's own
/// format as before. Returns whether some usage is carried by the partner
/// alone, which is when the image needs `EXTENDED_USAGE`.
pub(crate) fn check_format_usage_via_partner(
    format: Format,
    usage: TextureUsage,
    own: vk::FormatFeatureFlags,
    partner: Option<vk::FormatFeatureFlags>,
) -> GpuResult<bool> {
    let borrowed = partner.map_or(vk::FormatFeatureFlags::empty(), |partner| {
        partner & PARTNER_VIEW_FEATURES & !own
    });
    check_format_usage(format, usage, own | borrowed)?;
    Ok(check_format_usage(format, usage, own).is_err())
}

/// `MockHost`'s rules for one side of a copy: aspect, empty window, empty
/// extent, the window inside the texture, and the box inside every mip.
fn check_copy_window(
    desc: &TextureDesc,
    window: &TextureSubresource,
    extent: Extent3,
) -> GpuResult<()> {
    let range = window.subresource;
    if !aspect_compatible(desc.format, range.aspect) {
        return invalid("aspect does not match the format");
    }
    if range.mip_count == 0 || range.layer_count == 0 {
        return invalid("empty subresource window");
    }
    if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
        return invalid("zero copy extent");
    }
    let (mips, layers) = (
        (range.base_mip, range.mip_count),
        (range.base_layer, range.layer_count),
    );
    inside(desc, mips, layers)?;
    let (bw, bh) = desc.format.block_extent();
    if window.offset.x % bw != 0 || window.offset.y % bh != 0 {
        return invalid("block-compressed copy offset is not block-aligned");
    }
    let outside =
        |offset: u32, size: u32, limit: u32| offset.checked_add(size).is_none_or(|end| end > limit);
    for level in range.mips() {
        let (width, height, depth) = desc.mip_extent(level);
        if outside(window.offset.x, extent.width, width)
            || outside(window.offset.y, extent.height, height)
            || outside(window.offset.z, extent.depth, depth)
        {
            return Err(GpuError::OutOfRange);
        }
        if bw > 1
            && ((extent.width % bw != 0 && window.offset.x + extent.width != width)
                || (extent.height % bh != 0 && window.offset.y + extent.height != height))
        {
            return invalid("block-compressed copy extent is not block-aligned");
        }
    }
    Ok(())
}

/// Destination window validation for a texture copy when `src_format` and
/// `dst.format` may have differing block extents (4×4 compressed <-> 1×1
/// uncompressed); `extent` is always in source texels.
fn check_copy_dst_window(
    src_format: Format,
    dst: &TextureDesc,
    window: &TextureSubresource,
    extent: Extent3,
) -> GpuResult<()> {
    let (src_bw, src_bh) = src_format.block_extent();
    let (dst_bw, dst_bh) = dst.format.block_extent();
    if (src_bw, src_bh) == (dst_bw, dst_bh) {
        return check_copy_window(dst, window, extent);
    }
    if src_bw > 1 && dst_bw == 1 {
        let dst_extent = Extent3::new(
            extent.width.div_ceil(src_bw),
            extent.height.div_ceil(src_bh),
            extent.depth,
        );
        return check_copy_window(dst, window, dst_extent);
    }
    let range = window.subresource;
    if !aspect_compatible(dst.format, range.aspect) {
        return invalid("aspect does not match the format");
    }
    if range.mip_count == 0 || range.layer_count == 0 {
        return invalid("empty subresource window");
    }
    if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
        return invalid("zero copy extent");
    }
    let (mips, layers) = (
        (range.base_mip, range.mip_count),
        (range.base_layer, range.layer_count),
    );
    inside(dst, mips, layers)?;
    if window.offset.x % dst_bw != 0 || window.offset.y % dst_bh != 0 {
        return invalid("block-compressed copy offset is not block-aligned");
    }
    let (ox, oy) = (window.offset.x / dst_bw, window.offset.y / dst_bh);
    let outside =
        |offset: u32, size: u32, limit: u32| offset.checked_add(size).is_none_or(|end| end > limit);
    for level in range.mips() {
        let (width, height, depth) = dst.mip_extent(level);
        if outside(ox, extent.width, width.div_ceil(dst_bw))
            || outside(oy, extent.height, height.div_ceil(dst_bh))
            || outside(window.offset.z, extent.depth, depth)
        {
            return Err(GpuError::OutOfRange);
        }
    }
    Ok(())
}

/// Whether the two windows of one texture share a mip and a layer.
fn shares_subresource(copy: &TextureCopy) -> bool {
    let (src, dst) = (copy.src.subresource, copy.dst.subresource);
    let meet = |a: core::ops::Range<u32>, b: core::ops::Range<u32>| {
        a.start.max(b.start) < a.end.min(b.end)
    };
    copy.src.texture == copy.dst.texture
        && meet(src.mips(), dst.mips())
        && meet(src.layers(), dst.layers())
}

/// Whether a copy reads and writes the same texels: a shared subresource and
/// boxes that intersect on every axis.
fn texture_copy_overlaps(copy: &TextureCopy) -> bool {
    let meet = |a: u32, b: u32, len: u32| a < b.saturating_add(len) && b < a.saturating_add(len);
    let (src, dst, extent) = (copy.src.offset, copy.dst.offset, copy.extent);
    shares_subresource(copy)
        && meet(src.x, dst.x, extent.width)
        && meet(src.y, dst.y, extent.height)
        && meet(src.z, dst.z, extent.depth)
}

fn layers(aspect: TextureAspect, mip: u32, range: &SubresourceRange) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: aspect_mask(aspect),
        mip_level: mip,
        base_array_layer: range.base_layer,
        layer_count: range.layer_count,
    }
}

/// A checked offset is inside a mip, whose edge fits an `i32`.
fn offset(offset: Offset3) -> vk::Offset3D {
    vk::Offset3D {
        x: offset.x as i32,
        y: offset.y as i32,
        z: offset.z as i32,
    }
}

fn extent(extent: Extent3) -> vk::Extent3D {
    vk::Extent3D {
        width: extent.width,
        height: extent.height,
        depth: extent.depth,
    }
}

/// Byte width per texel for an internal raw bit-preserving copy between a
/// single-aspect depth format and an equal-width colour format via a
/// device-local staging buffer.
///
/// Public [`format_compatible`] and [`copy_compatible`] stay strict: depth and
/// colour formats never alias views or copy directly with `vkCmdCopyImage`.
fn depth_color_bit_copy_bytes(src: Format, dst: Format) -> Option<u64> {
    match (src, dst) {
        (Format::D16Unorm, Format::R16Unorm | Format::R16Uint | Format::R16Float)
        | (Format::R16Unorm | Format::R16Uint | Format::R16Float, Format::D16Unorm) => Some(2),
        (Format::D32Float, Format::R32Float | Format::R32Uint | Format::R32Sint)
        | (Format::R32Float | Format::R32Uint | Format::R32Sint, Format::D32Float) => Some(4),
        _ => None,
    }
}

/// Check a texture copy in `MockHost`'s order, then refuse a copy within one
/// subresource, which would need the subresource in two layouts at once.
/// Returns one region per mip: the box fits every mip the windows name.
pub(crate) fn check_texture_copy(
    copy: &TextureCopy,
    desc: impl Fn(TextureId) -> GpuResult<TextureDesc>,
) -> GpuResult<Vec<vk::ImageCopy>> {
    let src = desc(copy.src.texture)?;
    check_copy_window(&src, &copy.src, copy.extent)?;
    let dst = desc(copy.dst.texture)?;
    check_copy_dst_window(src.format, &dst, &copy.dst, copy.extent)?;
    let (src_range, dst_range) = (copy.src.subresource, copy.dst.subresource);
    let depth_color_copy = depth_color_bit_copy_bytes(src.format, dst.format).is_some()
        && matches!(
            (src_range.aspect, dst_range.aspect),
            (TextureAspect::Depth, TextureAspect::Color)
                | (TextureAspect::Color, TextureAspect::Depth)
        );
    if !depth_color_copy && src_range.aspect != dst_range.aspect {
        return invalid("copy aspects differ");
    }
    if texture_copy_overlaps(copy) {
        return invalid("overlapping texture copy");
    }
    if src.dimension != dst.dimension {
        return invalid("copy dimensions are incompatible");
    }
    if src_range.mip_count != dst_range.mip_count || src_range.layer_count != dst_range.layer_count
    {
        return invalid("copy subresource counts differ");
    }
    if src.sample_count != dst.sample_count {
        return invalid("copy sample counts differ");
    }
    if depth_color_copy && src.sample_count != 1 {
        return invalid("multisampled depth-color copy");
    }
    let depth_plane_copy = matches!(
        (src.format, dst.format),
        (Format::D32FloatS8Uint, Format::D32Float) | (Format::D32Float, Format::D32FloatS8Uint)
    ) && src_range.aspect == TextureAspect::Depth;
    if !copy_compatible(src.format, dst.format) && !depth_plane_copy && !depth_color_copy {
        return invalid("copy formats are incompatible");
    }
    if !src.usage.copy_source {
        return invalid("source texture is not a copy source");
    }
    if !dst.usage.copy_dest {
        return invalid("destination texture is not a copy destination");
    }
    if shares_subresource(copy) {
        return Err(GpuError::Unsupported("copy within one subresource"));
    }
    Ok((0..src_range.mip_count)
        .map(|level| vk::ImageCopy {
            src_subresource: layers(src_range.aspect, src_range.base_mip + level, &src_range),
            src_offset: offset(copy.src.offset),
            dst_subresource: layers(dst_range.aspect, dst_range.base_mip + level, &dst_range),
            dst_offset: offset(copy.dst.offset),
            extent: extent(copy.extent),
        })
        .collect())
}

/// Device-local staging fallback for copies that `vkCmdCopyImage` cannot carry
/// directly:
/// - `(D32FloatS8Uint, D32Float)` depth-plane copies (4 B/texel),
/// - single-aspect depth <-> equal-width colour bit copies (`D16Unorm` <->
///   `R16Unorm`/`R16Uint`/`R16Float`, `D32Float` <->
///   `R32Float`/`R32Uint`/`R32Sint`), and
/// - compressed <-> uncompressed copies that touch partial blocks (tail mips
///   such as `2×2` / `1×1` or non-multiple-of-4 edge blocks such as `6×6`),
///   where direct `vkCmdCopyImage` would violate
///   `VUID-vkCmdCopyImage-dstOffset-00150`/`00151` or hit driver block division.
///
/// Returns `None` when both textures have the same block extent (and are not a
/// staged depth pair) or when every region is whole-block aligned and fits
/// within `dst`'s logical mip bounds (the direct `vkCmdCopyImage` fast path).
pub(crate) fn block_staging_plan(
    src: &TextureDesc,
    dst: &TextureDesc,
    regions: &[vk::ImageCopy],
) -> Option<super::a8::StagingPlan> {
    let staged_bpp = match (src.format, dst.format) {
        (Format::D32FloatS8Uint, Format::D32Float) | (Format::D32Float, Format::D32FloatS8Uint) => {
            Some(4u64)
        }
        (s, d) => depth_color_bit_copy_bytes(s, d),
    };
    if let Some(bpp) = staged_bpp {
        let mut size = 0u64;
        let mut planned = Vec::with_capacity(regions.len());
        for region in regions {
            let layers = u64::from(region.src_subresource.layer_count);
            let bytes = u64::from(region.extent.width)
                * u64::from(region.extent.height)
                * u64::from(region.extent.depth)
                * layers
                * bpp;
            let out = vk::BufferImageCopy {
                buffer_offset: size,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: region.src_subresource,
                image_offset: region.src_offset,
                image_extent: region.extent,
            };
            let back = vk::BufferImageCopy {
                buffer_offset: size,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: region.dst_subresource,
                image_offset: region.dst_offset,
                image_extent: region.extent,
            };
            planned.push((out, back));
            // Depth buffer copies require 4-byte aligned bufferOffset (D16 is 2 B/texel).
            size += bytes.next_multiple_of(4);
        }
        return Some(super::a8::StagingPlan {
            size,
            regions: planned,
        });
    }
    let (src_bw, src_bh) = src.format.block_extent();
    let (dst_bw, dst_bh) = dst.format.block_extent();
    if (src_bw, src_bh) == (dst_bw, dst_bh) {
        return None;
    }
    let all_direct = regions.iter().all(|region| {
        if src_bw > 1 {
            region.extent.width % src_bw == 0 && region.extent.height % src_bh == 0
        } else {
            let (dw, dh, _) = dst.mip_extent(region.dst_subresource.mip_level);
            let dx = region.dst_offset.x as u32;
            let dy = region.dst_offset.y as u32;
            region
                .extent
                .width
                .checked_mul(dst_bw)
                .and_then(|w| dx.checked_add(w))
                .is_some_and(|end| end <= dw)
                && region
                    .extent
                    .height
                    .checked_mul(dst_bh)
                    .and_then(|h| dy.checked_add(h))
                    .is_some_and(|end| end <= dh)
        }
    });
    if all_direct {
        return None;
    }
    let block_bytes = u64::from(src.format.block_bytes()?);
    let mut size = 0u64;
    let mut planned = Vec::with_capacity(regions.len());
    for region in regions {
        let src_ext = region.extent;
        let (blocks_w, blocks_h, dst_ext) = if src_bw > 1 {
            let bw = src_ext.width.div_ceil(src_bw);
            let bh = src_ext.height.div_ceil(src_bh);
            (
                bw,
                bh,
                vk::Extent3D {
                    width: bw,
                    height: bh,
                    depth: src_ext.depth,
                },
            )
        } else {
            let (dw, dh, _) = dst.mip_extent(region.dst_subresource.mip_level);
            let dx = region.dst_offset.x as u32;
            let dy = region.dst_offset.y as u32;
            let dst_w = src_ext
                .width
                .checked_mul(dst_bw)
                .map_or(dw - dx, |w| w.min(dw - dx));
            let dst_h = src_ext
                .height
                .checked_mul(dst_bh)
                .map_or(dh - dy, |h| h.min(dh - dy));
            (
                src_ext.width,
                src_ext.height,
                vk::Extent3D {
                    width: dst_w,
                    height: dst_h,
                    depth: src_ext.depth,
                },
            )
        };
        let layers = u64::from(region.src_subresource.layer_count);
        let bytes = u64::from(blocks_w)
            * u64::from(blocks_h)
            * u64::from(src_ext.depth)
            * layers
            * block_bytes;
        let out = vk::BufferImageCopy {
            buffer_offset: size,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: region.src_subresource,
            image_offset: region.src_offset,
            image_extent: src_ext,
        };
        let back = vk::BufferImageCopy {
            buffer_offset: size,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: region.dst_subresource,
            image_offset: region.dst_offset,
            image_extent: dst_ext,
        };
        planned.push((out, back));
        size += bytes;
    }
    Some(super::a8::StagingPlan {
        size,
        regions: planned,
    })
}

/// Check a buffer/texture copy in `MockHost`'s order (the texture side, then
/// the buffer side, then the row layout and the buffer range), then what
/// Vulkan's texel-and-row layout cannot express. Returns the region.
pub(crate) fn check_buffer_texture_copy(
    copy: &BufferTextureCopy,
    to_texture: bool,
    texture: impl Fn(TextureId) -> GpuResult<TextureDesc>,
    buffer: impl Fn(BufferId) -> GpuResult<BufferDesc>,
) -> GpuResult<vk::BufferImageCopy> {
    let desc = texture(copy.texture.texture)?;
    check_copy_window(&desc, &copy.texture, copy.extent)?;
    let range = copy.texture.subresource;
    if range.mip_count != 1 || range.layer_count != 1 {
        return invalid("buffer copy addresses one subresource");
    }
    if range.aspect == TextureAspect::DepthStencil {
        return invalid("buffer copy needs one texture aspect");
    }
    if desc.sample_count != 1 {
        return invalid("buffer copy needs one sample");
    }
    if to_texture && !desc.usage.copy_dest {
        return invalid("texture is not a copy destination");
    }
    if !to_texture && !desc.usage.copy_source {
        return invalid("texture is not a copy source");
    }
    let buffer = buffer(copy.buffer)?;
    if to_texture && !buffer.usage.copy_source {
        return invalid("buffer is not a copy source");
    }
    if !to_texture && !buffer.usage.copy_dest {
        return invalid("buffer is not a copy destination");
    }
    let (bw, bh) = desc.format.block_extent();
    let unit = match range.aspect {
        TextureAspect::Color => desc.format.block_bytes(),
        aspect => desc.format.texel_size(aspect),
    }
    .map(u64::from)
    .ok_or(GpuError::Unsupported("format has no texel size"))?;
    let row_blocks = u64::from(copy.extent.width).div_ceil(u64::from(bw));
    let block_rows = u64::from(copy.extent.height).div_ceil(u64::from(bh));
    let row = row_blocks * unit;
    // A depth transfer starts on four bytes even when its plane is two (D16).
    let alignment = if range.aspect == TextureAspect::Color {
        unit
    } else {
        4
    };
    let (row_pitch, slice_pitch) = (u64::from(copy.row_pitch), u64::from(copy.slice_pitch));
    let depth = u64::from(copy.extent.depth);
    if copy.buffer_offset % alignment != 0 {
        return invalid(if desc.format.is_block_compressed() {
            "buffer offset is not block-aligned"
        } else {
            "buffer offset is not texel-aligned"
        });
    }
    if row_pitch % unit != 0 {
        return invalid(if desc.format.is_block_compressed() {
            "row pitch is not block-aligned"
        } else {
            "row pitch is not texel-aligned"
        });
    }
    if slice_pitch % unit != 0 {
        return invalid(if desc.format.is_block_compressed() {
            "slice pitch is not block-aligned"
        } else {
            "slice pitch is not texel-aligned"
        });
    }
    if row_pitch < row {
        return invalid("row pitch is too small");
    }
    if depth > 1 && slice_pitch < row_pitch * block_rows {
        return invalid("slice pitch is too small");
    }
    // The byte after the last one copied: each block-row `row_pitch` and each
    // slice `slice_pitch` apart, the last block-row `row` wide.
    let end = ((depth - 1) * slice_pitch)
        .checked_add((block_rows - 1) * row_pitch + row)
        .and_then(|tail| copy.buffer_offset.checked_add(tail));
    if end.is_none_or(|end| end > buffer.size) {
        return Err(GpuError::OutOfRange);
    }
    // VUID-VkBufferImageCopy-bufferRowLength-09106 / 09107, and a slice that
    // Vulkan counts in texel rows (multiples of block height for BC formats).
    if row_pitch > i32::MAX as u64 {
        return Err(GpuError::Unsupported("row pitch above 2^31 - 1 bytes"));
    }
    if depth > 1 && slice_pitch % row_pitch != 0 {
        return Err(GpuError::Unsupported("slice pitch that is not whole rows"));
    }
    let buffer_row_length = ((row_pitch / unit) * u64::from(bw)) as u32;
    let buffer_image_height = if depth > 1 {
        ((slice_pitch / row_pitch) * u64::from(bh)) as u32
    } else {
        0
    };
    Ok(vk::BufferImageCopy {
        buffer_offset: copy.buffer_offset,
        buffer_row_length,
        buffer_image_height,
        image_subresource: layers(range.aspect, range.base_mip, &range),
        image_offset: offset(copy.texture.offset),
        image_extent: extent(copy.extent),
    })
}

/// Validate a multisample-to-single-sample colour resolve against RFC 0025
/// section 3.1 (rules 4–20) and return the Vulkan region.
pub(crate) fn check_texture_resolve(
    resolve: &TextureResolve,
    a8_rule: &A8Support,
    desc: impl Fn(TextureId) -> GpuResult<TextureDesc>,
) -> GpuResult<vk::ImageResolve> {
    let src = desc(resolve.src.texture)?;
    let dst = desc(resolve.dst.texture)?;
    let (src_range, dst_range) = (resolve.src.subresource, resolve.dst.subresource);
    if src_range.aspect != TextureAspect::Color || dst_range.aspect != TextureAspect::Color {
        return invalid("resolve requires color aspect");
    }
    if src.format.is_depth()
        || src.format.is_block_compressed()
        || dst.format.is_depth()
        || dst.format.is_block_compressed()
    {
        return invalid("resolve requires uncompressed color format");
    }
    if src_range.mip_count != 1 || dst_range.mip_count != 1 {
        return invalid("resolve requires single mip level");
    }
    if src_range.layer_count == 0 || dst_range.layer_count == 0 {
        return invalid("empty subresource window");
    }
    if src_range.layer_count != dst_range.layer_count {
        return invalid("resolve layer counts differ");
    }
    if resolve.extent.width == 0 || resolve.extent.height == 0 || resolve.extent.depth == 0 {
        return invalid("zero resolve extent");
    }
    inside(
        &src,
        (src_range.base_mip, src_range.mip_count),
        (src_range.base_layer, src_range.layer_count),
    )?;
    inside(
        &dst,
        (dst_range.base_mip, dst_range.mip_count),
        (dst_range.base_layer, dst_range.layer_count),
    )?;
    let outside =
        |off: u32, size: u32, limit: u32| off.checked_add(size).is_none_or(|end| end > limit);
    let (sw, sh, sd) = src.mip_extent(src_range.base_mip);
    let (dw, dh, dd) = dst.mip_extent(dst_range.base_mip);
    if outside(resolve.src.offset.x, resolve.extent.width, sw)
        || outside(resolve.src.offset.y, resolve.extent.height, sh)
        || outside(resolve.src.offset.z, resolve.extent.depth, sd)
        || outside(resolve.dst.offset.x, resolve.extent.width, dw)
        || outside(resolve.dst.offset.y, resolve.extent.height, dh)
        || outside(resolve.dst.offset.z, resolve.extent.depth, dd)
    {
        return Err(GpuError::OutOfRange);
    }
    if src.sample_count <= 1 {
        return invalid("resolve source must be multisampled");
    }
    if dst.sample_count != 1 {
        return invalid("resolve destination must be single-sampled");
    }
    if resolve.src.texture == resolve.dst.texture {
        return invalid("resolve source and destination must differ");
    }
    if src.dimension != dst.dimension {
        return invalid("resolve dimensions differ");
    }
    if src.format != dst.format {
        return invalid("resolve formats must match");
    }
    if src.format == Format::A8Unorm && a8_path(&src, a8_rule) != a8_path(&dst, a8_rule) {
        return Err(GpuError::Unsupported("a8 cross-path resolve"));
    }
    if !src.usage.copy_source {
        return invalid("source texture is not a copy source");
    }
    if !dst.usage.copy_dest {
        return invalid("destination texture is not a copy destination");
    }
    Ok(vk::ImageResolve {
        src_subresource: layers(src_range.aspect, src_range.base_mip, &src_range),
        src_offset: offset(resolve.src.offset),
        dst_subresource: layers(dst_range.aspect, dst_range.base_mip, &dst_range),
        dst_offset: offset(resolve.dst.offset),
        extent: extent(resolve.extent),
    })
}

/// Validate a non-render-pass colour texture clear against RFC 0025 section 3.3
/// (rules 4–10) and return the Vulkan subresource range and exact clear value.
pub(crate) fn check_clear_color_texture(
    texture: TextureId,
    subresource: SubresourceRange,
    color: ClearColor,
    a8_rule: &A8Support,
    desc: impl Fn(TextureId) -> GpuResult<TextureDesc>,
) -> GpuResult<(vk::ImageSubresourceRange, vk::ClearColorValue)> {
    let tex = desc(texture)?;
    if !tex.usage.copy_dest {
        return invalid("destination texture is not a copy destination");
    }
    if tex.format.is_depth() || tex.format.is_block_compressed() {
        return invalid("clear color texture requires uncompressed color format");
    }
    if subresource.aspect != TextureAspect::Color {
        return invalid("clear color texture requires color aspect");
    }
    if subresource.mip_count == 0 || subresource.layer_count == 0 {
        return invalid("empty subresource window");
    }
    inside(
        &tex,
        (subresource.base_mip, subresource.mip_count),
        (subresource.base_layer, subresource.layer_count),
    )?;
    let vk_color = match color {
        ClearColor::Float(rgba) => {
            if tex.format.is_integer() {
                return invalid("clear color type does not match texture format");
            }
            let remapped = a8::fallback_clear(a8_path(&tex, a8_rule), rgba);
            vk::ClearColorValue { float32: remapped }
        }
        ClearColor::Uint(v) => {
            if !tex.format.is_unsigned_integer() {
                return invalid("clear color type does not match texture format");
            }
            vk::ClearColorValue { uint32: v }
        }
        ClearColor::Int(v) => {
            if !tex.format.is_signed_integer() {
                return invalid("clear color type does not match texture format");
            }
            vk::ClearColorValue { int32: v }
        }
    };
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: subresource.base_mip,
        level_count: subresource.mip_count,
        base_array_layer: subresource.base_layer,
        layer_count: subresource.layer_count,
    };
    Ok((range, vk_color))
}

/// Generational texture and view ids, and what each one names.
///
/// Generic over the payloads so the whole lifecycle is unit-tested without a
/// device; every method that removes a payload hands it back for the caller
/// to release outside the lock.
pub(crate) struct TextureTable<I, V> {
    textures: Registry<TextureTag, Texture<I>>,
    views: Registry<TextureViewTag, View<V>>,
    /// Textures destroyed while their initial transition may still run, with
    /// that submission's host-timeline value.
    retired: Vec<(u64, I)>,
    /// Monotonic counter incremented whenever a texture or view is removed.
    destroy_epoch: u64,
}

pub(crate) struct Texture<I> {
    pub(crate) desc: TextureDesc,
    pub(crate) payload: I,
    /// The host-timeline value of the submission that moved the image into
    /// its initial state; 0 when there was none, and `u64::MAX` while that
    /// transition is queued and not yet submitted (it then never completes,
    /// so a destroy retires the image).
    pub(crate) ready: u64,
    /// (#165) Whether a swapchain owns the image. `destroy` leaves such a
    /// texture alone; only its swapchain releases it.
    pub(crate) swapchain: bool,
    /// The live views over it.
    views: Vec<TextureViewId>,
}

struct View<V> {
    /// The description it was created with; render passes and clears check
    /// its shape.
    desc: TextureViewDesc,
    payload: V,
}

impl<I, V> TextureTable<I, V> {
    pub(crate) fn new() -> Self {
        Self {
            textures: Registry::new(),
            views: Registry::new(),
            retired: Vec::new(),
            destroy_epoch: 1,
        }
    }

    /// Monotonic non-zero counter incremented whenever a texture or view is
    /// removed. `0` is reserved as an "unvalidated" sentinel by callers.
    pub(crate) fn destroy_epoch(&self) -> u64 {
        self.destroy_epoch
    }

    fn bump_destroy_epoch(&mut self) {
        let next = self.destroy_epoch.wrapping_add(1);
        self.destroy_epoch = if next == 0 { 1 } else { next };
    }

    pub(crate) fn insert(&mut self, desc: TextureDesc, payload: I, ready: u64) -> TextureId {
        self.textures.insert(Texture {
            desc,
            payload,
            ready,
            swapchain: false,
            views: Vec::new(),
        })
    }

    /// Store one image of a swapchain, which keeps ownership of it.
    pub(crate) fn insert_swapchain_image(&mut self, desc: TextureDesc, payload: I) -> TextureId {
        self.textures.insert(Texture {
            desc,
            payload,
            ready: 0,
            swapchain: true,
            views: Vec::new(),
        })
    }

    pub(crate) fn get(&self, texture: TextureId) -> GpuResult<&Texture<I>> {
        self.textures.get(texture)
    }

    pub(crate) fn get_mut(&mut self, texture: TextureId) -> GpuResult<&mut Texture<I>> {
        self.textures.get_mut(texture)
    }

    /// Iterate over every live texture `(id, &Texture<I>)`.
    pub(crate) fn iter_textures(&self) -> impl Iterator<Item = (TextureId, &Texture<I>)> + '_ {
        self.textures.iter()
    }

    /// Iterate over every live view `(id, &TextureViewDesc, &V)`.
    pub(crate) fn iter_views(
        &self,
    ) -> impl Iterator<Item = (TextureViewId, &TextureViewDesc, &V)> + '_ {
        self.views
            .iter()
            .map(|(id, view)| (id, &view.desc, &view.payload))
    }

    /// The queued initial transition of `texture` was submitted as
    /// host-timeline `ready`. A destroyed texture is left alone.
    pub(crate) fn set_ready(&mut self, texture: TextureId, ready: u64) {
        if let Ok(entry) = self.textures.get_mut(texture) {
            entry.ready = ready;
        }
    }

    pub(crate) fn desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        Ok(self.textures.get(texture)?.desc)
    }

    /// Store a view described by `desc`, whose texture the caller checked is
    /// live.
    pub(crate) fn insert_view(&mut self, desc: TextureViewDesc, payload: V) -> TextureViewId {
        let view = self.views.insert(View { desc, payload });
        if let Ok(texture) = self.textures.get_mut(desc.texture) {
            texture.views.push(view);
        }
        view
    }

    /// The texture a live view is over.
    pub(crate) fn view_texture(&self, view: TextureViewId) -> GpuResult<TextureId> {
        Ok(self.views.get(view)?.desc.texture)
    }

    /// A live view's description and payload.
    pub(crate) fn view(&self, view: TextureViewId) -> GpuResult<(TextureViewDesc, &V)> {
        let view = self.views.get(view)?;
        Ok((view.desc, &view.payload))
    }

    /// A live view's description and payload by reference (no copy of
    /// `TextureViewDesc`).
    pub(crate) fn view_ref(&self, view: TextureViewId) -> GpuResult<(&TextureViewDesc, &V)> {
        let view = self.views.get(view)?;
        Ok((&view.desc, &view.payload))
    }

    /// A live view's payload, to record what the host attached to it.
    pub(crate) fn view_payload_mut(&mut self, view: TextureViewId) -> GpuResult<&mut V> {
        Ok(&mut self.views.get_mut(view)?.payload)
    }

    pub(crate) fn destroy_view(&mut self, view: TextureViewId) -> Option<V> {
        let removed = self.views.remove(view)?;
        self.bump_destroy_epoch();
        if let Ok(texture) = self.textures.get_mut(removed.desc.texture) {
            texture.views.retain(|&over| over != view);
        }
        Some(removed.payload)
    }

    /// Remove `texture` and every view over it. Returns the image to release
    /// now, or `None` when the id is stale or the initial transition has not
    /// completed by `completed` (the image is then retired against it), and
    /// the views. A swapchain image is not the caller's to destroy: it stays,
    /// with its views.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn destroy(&mut self, texture: TextureId, completed: u64) -> (Option<I>, Vec<V>) {
        self.destroy_at(texture, 0, completed)
    }

    /// Remove `texture` and every view over it, retiring the image against
    /// `entry.ready.max(last)` whenever that value has not completed by
    /// `completed`. This covers both a pending initial transition and any
    /// later in-flight submission that may still refer to the image or its
    /// views (`VUID-vkDestroyImage-image-01000`). A swapchain image is not
    /// the caller's to destroy: it stays, with its views.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn destroy_at(
        &mut self,
        texture: TextureId,
        last: u64,
        completed: u64,
    ) -> (Option<I>, Vec<V>) {
        let owned = self
            .textures
            .get(texture)
            .is_ok_and(|entry| !entry.swapchain);
        if !owned {
            return (None, Vec::new());
        }
        let Some((entry, views)) = self.remove(texture) else {
            return (None, Vec::new());
        };
        let gate = entry.ready.max(last);
        if gate > completed {
            self.retired.push((gate, entry.payload));
            (None, views)
        } else {
            (Some(entry.payload), views)
        }
    }

    /// Remove `texture` and every view over it, always retiring the image into
    /// `self.retired` at `gate = entry.ready.max(last)` and returning
    /// `Some((gate, views))` so the caller retires the image, its views, and
    /// their fixed-set slots at one timeline value before `release_due` scrubs
    /// slots and destroys due views and images in order. Runs `on_image` on
    /// the removed payload before storing it (e.g. to attach a reserved
    /// texture's bind gate). Returns `None` for stale ids or swapchain images.
    pub(crate) fn retire_at(
        &mut self,
        texture: TextureId,
        last: u64,
        on_image: impl FnOnce(&mut I),
    ) -> Option<(u64, Vec<V>)> {
        let owned = self
            .textures
            .get(texture)
            .is_ok_and(|entry| !entry.swapchain);
        if !owned {
            return None;
        }
        let (mut entry, views) = self.remove(texture)?;
        on_image(&mut entry.payload);
        let gate = entry.ready.max(last);
        self.retired.push((gate, entry.payload));
        Some((gate, views))
    }

    /// Release one image of a swapchain and every view over it, for a resize
    /// or a destroy that has waited for the queue. Returns the payload, whose
    /// image the swapchain destroys, and the views.
    pub(crate) fn release_swapchain_image(&mut self, texture: TextureId) -> (Option<I>, Vec<V>) {
        match self.remove(texture) {
            Some((entry, views)) => (Some(entry.payload), views),
            None => (None, Vec::new()),
        }
    }

    /// Take `texture` and the views over it out of the table.
    fn remove(&mut self, texture: TextureId) -> Option<(Texture<I>, Vec<V>)> {
        let entry = self.textures.remove(texture)?;
        self.bump_destroy_epoch();
        let views = entry
            .views
            .iter()
            .filter_map(|&view| self.views.remove(view))
            .map(|view| view.payload)
            .collect();
        Some((entry, views))
    }

    pub(crate) fn has_retired(&self) -> bool {
        !self.retired.is_empty()
    }

    /// Every retired image whose transition is at or below `completed`.
    pub(crate) fn due(&mut self, completed: u64) -> Vec<I> {
        let (due, keep) = self
            .retired
            .drain(..)
            .partition(|&(value, _)| value <= completed);
        self.retired = keep;
        due.into_iter().map(|(_, image)| image).collect()
    }

    /// Every image and view still held, for the host's teardown once the
    /// device is idle.
    pub(crate) fn drain(&mut self) -> (Vec<I>, Vec<V>) {
        let mut images: Vec<I> = self.retired.drain(..).map(|(_, image)| image).collect();
        images.extend(self.textures.drain().map(|texture| texture.payload));
        let views = self.views.drain().map(|view| view.payload).collect();
        (images, views)
    }
}
