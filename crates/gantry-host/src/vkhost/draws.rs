//! V5 (#161): render passes, draw state, draws, dispatches and clears on
//! `VkHost`, with no Vulkan call in it, so every rule is unit-tested without
//! a device.
//!
//! Each call is checked in `MockHost`'s order and words first, then by
//! Vulkan's rules, refused by name, before anything is recorded:
//!
//! - [`pass_plan`] checks a render pass and plans one dynamic-rendering
//!   instance: an attachment is one mip of a 2D view whose usage includes its
//!   role, in the attachment layout of its state (`RenderTarget`,
//!   `DepthStencilWrite`); a depth/stencil format attaches both planes
//!   through one view, because `separateDepthStencilLayouts` is not enabled;
//!   a read-only depth attachment and a depth clear outside `0..=1` are
//!   refused, and so is one subresource in two attachments. (RFC 0011) An
//!   integer colour clear is converted ([`integer_clear`]), not refused.
//! - [`check_clear`] plans a clear as a one-attachment rendering instance
//!   over the view's whole mip and layers, in the same attachment layout, as
//!   D3D12 clears a target in its render-target or depth-write state. Inside
//!   an open pass (#184) Vulkan cannot begin a second instance, so the clear
//!   is `vkCmdClearAttachments` on the pass's own one: it names the pass
//!   attachment the view is (its `pColorAttachments` index, or the depth and
//!   stencil planes) and covers the whole view only when the render area is
//!   exactly the view's mip over the pass's layers; a view the pass does not
//!   attach and a smaller area are refused by name.
//! - [`DrawState`] is one list's recording state: the open pass, the
//!   viewport and scissor counts, and the vertex and index bindings, which
//!   last until the list is next begun or reset. A binding is recorded at the
//!   draw that reads it, so a destroyed buffer that no draw reads never
//!   invalidates the command buffer.
//! - [`vk_viewports`], [`vk_scissors`], [`check_vertex_buffers`] and
//!   [`check_index_buffer`] map the draw state; a negative scissor origin is
//!   clamped to 0, which covers the same pixels.
//! - [`check_draw`] and [`check_dispatch`] need the bound pipeline, then
//!   (#177) refuse a signature with a descriptor table that no
//!   `set_descriptor_table` wrote since it was bound, rather than reading a
//!   zero address. A table the list wrote is a heap address, and its ranges
//!   are marked used, so a recording whose range no longer passes the table's
//!   heap rows (a destroyed heap, an emptied slot, a T# whose view is gone)
//!   answers `InvalidHandle` before it records, ends or submits. (#168) A
//!   pipeline that declares RFC 0005's texture set is not refused: the plan
//!   says so, and the host binds its fixed set before the draw. A draw also
//!   needs a viewport and a scissor (Vulkan has no default), equal counts of
//!   both, and a live, non-empty binding with a wide enough stride in every
//!   vertex-buffer slot its pipeline reads, with every attribute address on
//!   its component alignment (`1`, `2`, or `4` bytes).

use std::ops::Range;

use ash::vk;
use gantry_host_api::command::{
    ColorAttachment, DepthAttachment, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView,
    IndexFormat, IndirectArgs, LoadOp, Rect, RenderPassDesc, RenderPassDescEx, ScissorRect,
    StoreOp, VertexBufferView, Viewport,
};
use gantry_host_api::device::A8Path;
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx, StencilFaceState, StencilOp,
};
use gantry_host_api::resource::{
    BufferDesc, Format, TextureAspect, TextureDesc, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{
    BufferId, ComputePipelineId, GpuAddress, GpuError, GpuResult, GraphicsPipelineId, TextureId,
    TextureViewId,
};

use super::queries::ActiveQuery;
use super::roots::{Bound, BoundPipeline};

/// (#177) What a draw or dispatch answers when its signature has a
/// descriptor table that no `set_descriptor_table` wrote since the signature
/// was bound: the field is still zero, and the shader would read records at
/// address 0.
pub(crate) const UNBOUND_TABLE: GpuError =
    GpuError::InvalidArgument("descriptor table is not bound");

/// (RFC 0013 section 10.2) A draw or dispatch whose signature has a heap root
/// of a class with no heap set.
pub(crate) const UNSET_HEAP: GpuError = GpuError::InvalidArgument("descriptor heap is not set");

/// What `MockHost` answers for a transfer recorded inside a pass.
pub(crate) const TRANSFER_IN_PASS: GpuError =
    GpuError::InvalidArgument("transfer inside a render pass");

/// What a list answers when it ends with a pass open; `MockHost`'s reason.
pub(crate) const PASS_STILL_OPEN: GpuError = GpuError::InvalidArgument("render pass is still open");

fn invalid<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::InvalidArgument(what))
}

fn unsupported<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::Unsupported(what))
}

/// What the device allows a pass, a draw and a dispatch, read once by the
/// host.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DrawCaps {
    pub(crate) max_color_attachments: u32,
    /// `maxFramebufferWidth`, `maxFramebufferHeight`, `maxFramebufferLayers`.
    pub(crate) max_framebuffer: [u32; 3],
    /// `maxViewports`: 1 without `multiViewport`.
    pub(crate) max_viewports: u32,
    pub(crate) max_viewport_dimensions: [u32; 2],
    pub(crate) viewport_bounds: [f32; 2],
    pub(crate) max_vertex_stride: u32,
    pub(crate) max_dispatch: [u32; 3],
    /// Whether `robustBufferAccess` is enabled, so a vertex fetch past a
    /// binding reads zeros instead of being invalid usage.
    pub(crate) robust_vertex_fetch: bool,
    /// `VkPhysicalDeviceFeatures::multiDrawIndirect`: enables `draw_count > 1`
    /// without a count buffer.
    pub(crate) multi_draw_indirect: bool,
    /// `VkPhysicalDeviceVulkan12Features::drawIndirectCount`: enables
    /// `count_address.is_some()` on indirect draws.
    pub(crate) draw_indirect_count: bool,
    /// `VkPhysicalDeviceLimits::maxDrawIndirectCount`.
    pub(crate) max_draw_indirect_count: u32,
    /// (RFC 0014 section 7.4) `maxMeshWorkGroupCount`: what a mesh draw's
    /// group counts may be, per dimension. Zeros where the device has no mesh
    /// stage.
    pub(crate) max_mesh_group_count: [u32; 3],
    /// (RFC 0014 section 7.4) `maxMeshWorkGroupTotalCount`.
    pub(crate) max_mesh_group_total_count: u32,
    /// `VkPhysicalDeviceVulkan12Features::separateDepthStencilLayouts`.
    pub(crate) separate_depth_stencil_layouts: bool,
    /// `VkPhysicalDevicePortabilitySubsetPropertiesKHR::minVertexInputBindingStrideAlignment`
    /// (1 where the portability subset extension is not advertised).
    pub(crate) min_vertex_stride_alignment: u32,
}

/// What a render-pass attachment's or a clear's view resolves to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Attached {
    pub(crate) view: TextureViewDesc,
    /// The viewed texture's description.
    pub(crate) desc: TextureDesc,
    /// The usages the view was created with.
    pub(crate) usage: vk::ImageUsageFlags,
}

/// One attachment's load and store operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ops {
    pub(crate) load: vk::AttachmentLoadOp,
    pub(crate) store: vk::AttachmentStoreOp,
}

fn ops(load: LoadOp, store: StoreOp) -> GpuResult<Ops> {
    let load = match load {
        LoadOp::Load => vk::AttachmentLoadOp::LOAD,
        LoadOp::Clear => vk::AttachmentLoadOp::CLEAR,
        LoadOp::DontCare => vk::AttachmentLoadOp::DONT_CARE,
        _ => return unsupported("attachment load or store"),
    };
    let store = match store {
        StoreOp::Store => vk::AttachmentStoreOp::STORE,
        StoreOp::Discard => vk::AttachmentStoreOp::DONT_CARE,
        _ => return unsupported("attachment load or store"),
    };
    Ok(Ops { load, store })
}

/// The subresource one attachment of an open pass renders to, which a clear
/// inside the pass names by its view (#184): a view of the same texture, mip,
/// layers, format and aspect is that attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) texture: TextureId,
    pub(crate) format: Format,
    pub(crate) aspect: TextureAspect,
    pub(crate) base_mip: u32,
    pub(crate) base_layer: u32,
    pub(crate) layer_count: u32,
}

impl Slot {
    fn of(attached: &Attached) -> Self {
        let view = attached.view;
        Self {
            texture: view.texture,
            format: view.format,
            aspect: view.aspect,
            base_mip: view.base_mip,
            base_layer: view.base_layer,
            layer_count: view.layer_count,
        }
    }
}

/// (#184) What a clear inside a pass needs of the rendering instance: its
/// attachments in `pColorAttachments` order, whether the depth attachment is
/// also the stencil attachment, and the render area and layer count that
/// bound a `vkCmdClearAttachments` rectangle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Attachments {
    pub(crate) colors: Vec<Option<Slot>>,
    pub(crate) depth: Option<Slot>,
    pub(crate) stencil: bool,
    pub(crate) area: Rect,
    pub(crate) layers: u32,
}

impl Default for Attachments {
    fn default() -> Self {
        Self {
            colors: Vec::new(),
            depth: None,
            stencil: false,
            area: Rect::new(0, 0, 0, 0),
            layers: 1,
        }
    }
}

/// The pass a list has open, as a draw checks it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Pass {
    pub(crate) colors: Vec<Option<Format>>,
    pub(crate) depth: Option<Format>,
    pub(crate) depth_read_only: bool,
    pub(crate) stencil_read_only: bool,
    pub(crate) samples: u32,
    /// (#184) The attachments a clear inside the pass is matched against.
    pub(crate) attachments: Attachments,
}

/// One checked render pass: what the rendering instance records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PassPlan {
    pub(crate) pass: Pass,
    /// Each colour attachment's operations, in order (`None` for unbound holes).
    pub(crate) colors: Vec<Option<Ops>>,
    /// The depth attachment's depth operations, and its stencil operations
    /// when the format has stencil (the same view is then attached to both).
    pub(crate) depth: Option<(Ops, Option<Ops>)>,
    pub(crate) depth_read_only: bool,
    pub(crate) stencil_read_only: bool,
    pub(crate) area: Rect,
    pub(crate) layers: u32,
}

/// Whether the aspect can back a depth/stencil attachment.
fn is_depth_aspect(aspect: TextureAspect) -> bool {
    matches!(aspect, TextureAspect::Depth | TextureAspect::DepthStencil)
}

/// Per-channel maximum for an unsigned integer colour format, or `None` when
/// `format` is not an unsigned integer format.
const fn unsigned_integer_max(format: Format) -> Option<[u32; 4]> {
    match format {
        Format::R8Uint | Format::R8G8Uint | Format::R8G8B8A8Uint => Some([u8::MAX as u32; 4]),
        Format::R16Uint | Format::R16G16Uint | Format::R16G16B16A16Uint => {
            Some([u16::MAX as u32; 4])
        }
        Format::R32Uint | Format::R32G32Uint | Format::R32G32B32A32Uint => Some([u32::MAX; 4]),
        Format::R10G10B10A2Uint => Some([1023, 1023, 1023, 3]),
        _ => None,
    }
}

/// Per-channel `(min, max)` bounds for a signed integer colour format, or
/// `None` when `format` is not a signed integer format.
const fn signed_integer_bounds(format: Format) -> Option<(i32, i32)> {
    match format {
        Format::R8Sint | Format::R8G8Sint | Format::R8G8B8A8Sint => {
            Some((i8::MIN as i32, i8::MAX as i32))
        }
        Format::R16Sint | Format::R16G16Sint | Format::R16G16B16A16Sint => {
            Some((i16::MIN as i32, i16::MAX as i32))
        }
        Format::R32Sint | Format::R32G32Sint | Format::R32G32B32A32Sint => {
            Some((i32::MIN, i32::MAX))
        }
        _ => None,
    }
}

/// (RFC 0011 section 4.3) The four `u32`s an unsigned integer colour format's
/// clear stores for the neutral `[f32; 4]`, or `None` for any other format.
///
/// This is the conversion D3D11.1's `ClearView` documents for integer
/// formats: each float is read as an integral value and rounded toward zero,
/// NaN becomes 0, and a negative value, an out-of-range value or an infinity
/// clamps to `0..=max` per channel (including `1023/3` for `R10G10B10A2Uint`).
pub(crate) fn integer_clear(format: Format, color: [f32; 4]) -> Option<[u32; 4]> {
    let max = unsigned_integer_max(format)?;
    Some([
        (color[0] as u32).min(max[0]),
        (color[1] as u32).min(max[1]),
        (color[2] as u32).min(max[2]),
        (color[3] as u32).min(max[3]),
    ])
}

/// The four `i32`s a signed integer colour format's clear stores for the
/// neutral `[f32; 4]`, or `None` for any other format. Rounds toward zero,
/// turns NaN into 0, and clamps to the channel's signed range.
pub(crate) fn signed_integer_clear(format: Format, color: [f32; 4]) -> Option<[i32; 4]> {
    let (min, max) = signed_integer_bounds(format)?;
    Some(color.map(|component| (component as i32).clamp(min, max)))
}

/// The Vulkan clear value for `color` in a target of `format`: `uint32` for
/// unsigned integers, `int32` for signed integers, and `float32` otherwise.
pub(crate) fn clear_color(format: Format, color: [f32; 4]) -> vk::ClearColorValue {
    if let Some(uint32) = integer_clear(format, color) {
        vk::ClearColorValue { uint32 }
    } else if let Some(int32) = signed_integer_clear(format, color) {
        vk::ClearColorValue { int32 }
    } else {
        vk::ClearColorValue { float32: color }
    }
}

/// The width and height of the mip a view renders to.
fn mip(attached: &Attached) -> (u32, u32) {
    let (width, height, _) = attached.desc.mip_extent(attached.view.base_mip);
    (width, height)
}

/// Vulkan's rows for any attachment view: one mip of a 1D/1DArray/2D/2DArray
/// view (3D and cube views cannot be attached), a usage the view's format kept
/// for `role`, and the framebuffer limits. `depth` names the depth role.
fn attachment_shape(attached: &Attached, depth: bool, caps: &DrawCaps) -> GpuResult<()> {
    if !matches!(
        attached.view.dimension,
        TextureViewDimension::D1
            | TextureViewDimension::D1Array
            | TextureViewDimension::D2
            | TextureViewDimension::D2Array
    ) || attached.view.mip_count != 1
    {
        return unsupported("attachment view shape");
    }
    let role = if depth {
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
    } else {
        vk::ImageUsageFlags::COLOR_ATTACHMENT
    };
    if !attached.usage.contains(role) {
        return unsupported("attachment format");
    }
    let (width, height) = mip(attached);
    let [max_width, max_height, max_layers] = caps.max_framebuffer;
    if width > max_width || height > max_height || attached.view.layer_count > max_layers {
        return unsupported("attachment exceeds the framebuffer limits");
    }
    Ok(())
}

/// The depth rows shared by a pass and a clear: both planes of a stencil
/// format through one view, and a clear value Vulkan accepts.
fn depth_view(attached: &Attached, clear: Option<f32>) -> GpuResult<bool> {
    let stencil = attached.desc.format.has_stencil();
    if stencil && attached.view.aspect != TextureAspect::DepthStencil {
        return unsupported("depth-only attachment of a depth/stencil format");
    }
    if clear.is_some_and(|depth| !(0.0..=1.0).contains(&depth)) {
        return invalid("depth clear outside 0..=1");
    }
    Ok(stencil)
}

/// Whether two attachments name one subresource: the same texture, mip and
/// a shared layer.
fn same_subresource(a: &Attached, b: &Attached) -> bool {
    let (a, b) = (a.view, b.view);
    a.texture == b.texture
        && a.base_mip == b.base_mip
        && a.base_layer < b.base_layer.saturating_add(b.layer_count)
        && b.base_layer < a.base_layer.saturating_add(a.layer_count)
}

/// Check render pass `desc`, resolving each view through `lookup` (a stale
/// view is its `InvalidHandle`), and plan its rendering instance.
///
/// `MockHost`'s rows come first, in its order and words: some attachment or
/// an explicit render area, each colour view colour and of a render target,
/// the depth view depth and of a depth target, one sample count, a non-empty
/// render area inside every attachment's mip. Then Vulkan's: the colour
/// attachment count, each attachment's shape, usage and operations, no
/// read-only depth, both planes of a stencil format, a depth clear inside
/// `0..=1`, and each subresource in one attachment only.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pass_plan(
    desc: &RenderPassDesc<'_>,
    caps: &DrawCaps,
    lookup: impl Fn(TextureViewId) -> GpuResult<Attached>,
) -> GpuResult<PassPlan> {
    let slots: Vec<Option<ColorAttachment>> = desc.colors.iter().copied().map(Some).collect();
    let ex = RenderPassDescEx {
        colors: &slots,
        depth: desc.depth,
        area: desc.area,
    };
    pass_plan_ex(&ex, caps, lookup)
}

/// [`pass_plan`] for an extended render pass description supporting sparse (`None`) colour holes.
pub(crate) fn pass_plan_ex(
    desc: &RenderPassDescEx<'_>,
    caps: &DrawCaps,
    lookup: impl Fn(TextureViewId) -> GpuResult<Attached>,
) -> GpuResult<PassPlan> {
    if desc.is_empty() && desc.area.is_none() {
        return invalid("render pass has no attachments");
    }
    let mut samples = None;
    let mut same_samples = |count: u32| match samples {
        Some(expected) if expected != count => invalid("attachment sample counts differ"),
        _ => {
            samples = Some(count);
            Ok(())
        }
    };
    let mut colors = Vec::with_capacity(desc.colors.len());
    for slot in desc.colors {
        let Some(attachment) = slot else {
            colors.push(None);
            continue;
        };
        let found = lookup(attachment.view)?;
        if found.view.aspect != TextureAspect::Color {
            return invalid("colour attachment view is not colour");
        }
        if !found.desc.usage.render_target {
            return invalid("colour attachment is not a render target");
        }
        same_samples(found.desc.sample_count)?;
        colors.push(Some((attachment, found)));
    }
    let depth = match &desc.depth {
        Some(depth) => {
            let found = lookup(depth.view)?;
            if !is_depth_aspect(found.view.aspect) {
                return invalid("depth attachment view is not depth");
            }
            if !found.desc.usage.depth_stencil {
                return invalid("depth attachment is not a depth target");
            }
            same_samples(found.desc.sample_count)?;
            Some((depth, found))
        }
        None => None,
    };
    let samples = samples.unwrap_or(1);
    let all: Vec<&Attached> = colors
        .iter()
        .filter_map(|slot| slot.as_ref().map(|(_, found)| found))
        .chain(depth.as_ref().map(|(_, found)| found))
        .collect();
    let area = match desc.area {
        Some(area) if area.width == 0 || area.height == 0 => return invalid("empty render area"),
        Some(area) => area,
        None => {
            let (width, height) = mip(all[0]);
            Rect::new(0, 0, width, height)
        }
    };
    let inside = |found: &&Attached| {
        let (width, height) = mip(found);
        area.x
            .checked_add(area.width)
            .is_some_and(|end| end <= width)
            && area
                .y
                .checked_add(area.height)
                .is_some_and(|end| end <= height)
    };
    if !all.iter().all(inside) {
        return Err(GpuError::OutOfRange);
    }

    // Vulkan's rows.
    if desc.colors.len() > caps.max_color_attachments as usize {
        return unsupported("render target count");
    }
    if all.is_empty() {
        let [max_width, max_height, _] = caps.max_framebuffer;
        let in_bounds = area
            .x
            .checked_add(area.width)
            .is_some_and(|end| end <= max_width)
            && area
                .y
                .checked_add(area.height)
                .is_some_and(|end| end <= max_height);
        if !in_bounds {
            return unsupported("render area exceeds the framebuffer limits");
        }
    }
    let mut color_ops = Vec::with_capacity(colors.len());
    for slot in &colors {
        let Some((attachment, found)) = slot else {
            color_ops.push(None);
            continue;
        };
        attachment_shape(found, false, caps)?;
        color_ops.push(Some(color_ops_of(attachment)?));
    }
    let (depth_ops, depth_read_only, stencil_read_only) = match &depth {
        Some((depth, found)) => (
            Some(depth_ops_of(depth, found, caps)?),
            depth.read_only,
            depth.stencil_read_only.unwrap_or(depth.read_only),
        ),
        None => (None, false, false),
    };
    if all.iter().enumerate().any(|(at, found)| {
        all[..at]
            .iter()
            .any(|earlier| same_subresource(earlier, found))
    }) {
        return invalid("render pass attaches a subresource twice");
    }
    let layers = all
        .iter()
        .map(|found| found.view.layer_count)
        .min()
        .unwrap_or(1);
    let attachments = Attachments {
        colors: colors
            .iter()
            .map(|slot| slot.as_ref().map(|(_, found)| Slot::of(found)))
            .collect(),
        depth: depth.as_ref().map(|(_, found)| Slot::of(found)),
        stencil: matches!(depth_ops, Some((_, Some(_)))),
        area,
        layers,
    };
    Ok(PassPlan {
        pass: Pass {
            colors: colors
                .iter()
                .map(|slot| slot.as_ref().map(|(_, found)| found.view.format))
                .collect(),
            depth: depth.map(|(_, found)| found.view.format),
            depth_read_only,
            stencil_read_only,
            samples,
            attachments,
        },
        colors: color_ops,
        depth: depth_ops,
        depth_read_only,
        stencil_read_only,
        area,
        layers,
    })
}

/// A colour attachment's operations. A clear load of an integer format is
/// converted by [`integer_clear`] when it is recorded (RFC 0011 section 4.3),
/// so no format refuses one.
fn color_ops_of(attachment: &ColorAttachment) -> GpuResult<Ops> {
    ops(attachment.load, attachment.store)
}

fn depth_ops_of(
    depth: &DepthAttachment,
    found: &Attached,
    caps: &DrawCaps,
) -> GpuResult<(Ops, Option<Ops>)> {
    attachment_shape(found, true, caps)?;
    let mut depth_ops = ops(depth.depth_load, depth.depth_store)?;
    let mut stencil_ops = ops(depth.stencil_load, depth.stencil_store)?;
    let depth_ro = depth.read_only;
    let stencil_ro = depth.stencil_read_only.unwrap_or(depth.read_only);
    if depth_ro != stencil_ro && !caps.separate_depth_stencil_layouts {
        return unsupported("separate depth and stencil states");
    }
    if depth_ro {
        if depth_ops.load == vk::AttachmentLoadOp::CLEAR {
            return invalid("read-only depth attachment cannot clear");
        }
        depth_ops.store = vk::AttachmentStoreOp::NONE;
    }
    if stencil_ro && found.desc.format.has_stencil() {
        if stencil_ops.load == vk::AttachmentLoadOp::CLEAR {
            return invalid("read-only depth attachment cannot clear");
        }
        stencil_ops.store = vk::AttachmentStoreOp::NONE;
    }
    let clear = (depth_ops.load == vk::AttachmentLoadOp::CLEAR).then_some(depth.clear_depth);
    let stencil = depth_view(found, clear)?;
    Ok((depth_ops, stencil.then_some(stencil_ops)))
}

/// A clear: a colour, or a depth and stencil value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Clear {
    Color([f32; 4]),
    Depth(f32, u8),
}

/// Where a checked clear records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Within {
    /// A one-attachment rendering instance of its own, outside any pass.
    Instance,
    /// (#184) `vkCmdClearAttachments` on the open pass's instance, at this
    /// colour attachment index.
    Color(u32),
    /// (#184) `vkCmdClearAttachments` on the open pass's depth attachment
    /// (and its stencil plane when [`ClearPlan::stencil`]).
    Depth,
}

/// One checked clear over the view's whole mip and layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ClearPlan {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) layers: u32,
    /// Whether the view is also attached as the stencil attachment.
    pub(crate) stencil: bool,
    pub(crate) within: Within,
}

/// Checked plan for [`crate::vkhost::VkHost::clear_depth_stencil_planes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DepthPlanesClearPlan {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) layers: u32,
    pub(crate) has_depth: bool,
    pub(crate) has_stencil: bool,
}

/// Check a clear through `attached` after the list rows: `MockHost`'s view
/// rows, then Vulkan's: the attachment shape, both
/// planes of a stencil format, a depth inside `0..=1`, and (#184) inside an
/// open `pass` the attachment the clear names.
///
/// A clear inside a pass is `vkCmdClearAttachments` on the pass's own
/// rendering instance, so it stays ordered with the pass's load operations
/// and draws, in the attachment's layout, and the pass's store operation
/// still decides whether its result survives. Vulkan clears a rectangle of
/// the render area, not of a view, so the clear is expressible only when the
/// view is one of the pass's attachments (same texture, mip, layers, format
/// and aspect; `"clear of a view the pass does not attach"` otherwise) and
/// the render area is exactly the view's mip, over every layer the pass
/// renders (`"clear larger than the render area"`): a smaller area would
/// leave the rest of the view uncleared where D3D12 clears all of it.
pub(crate) fn check_clear(
    attached: &Attached,
    clear: Clear,
    pass: Option<&Pass>,
    caps: &DrawCaps,
) -> GpuResult<ClearPlan> {
    let depth = matches!(clear, Clear::Depth(..));
    if depth {
        if !is_depth_aspect(attached.view.aspect) {
            return invalid("depth view is not depth");
        }
        if !attached.desc.usage.depth_stencil {
            return invalid("depth attachment is not a depth target");
        }
    } else {
        if attached.view.aspect != TextureAspect::Color {
            return invalid("render target view is not colour");
        }
        if !attached.desc.usage.render_target {
            return invalid("colour attachment is not a render target");
        }
    }
    attachment_shape(attached, depth, caps)?;
    let stencil = match clear {
        Clear::Color(_) => false,
        Clear::Depth(value, _) => depth_view(attached, Some(value))?,
    };
    let (width, height) = mip(attached);
    let layers = attached.view.layer_count;
    let within = match pass {
        None => Within::Instance,
        Some(pass) => {
            if depth && (pass.depth_read_only || (stencil && pass.stencil_read_only)) {
                return invalid("depth clear in a read-only depth pass");
            }
            let slot = Slot::of(attached);
            let attachments = &pass.attachments;
            let within = if depth {
                (attachments.depth == Some(slot)).then_some(Within::Depth)
            } else {
                attachments
                    .colors
                    .iter()
                    .position(|color| *color == Some(slot))
                    .map(|index| Within::Color(index as u32))
            };
            let Some(within) = within else {
                return unsupported("clear of a view the pass does not attach");
            };
            if attachments.area != Rect::new(0, 0, width, height) || attachments.layers != layers {
                return unsupported("clear larger than the render area");
            }
            within
        }
    };
    Ok(ClearPlan {
        width,
        height,
        layers,
        stencil,
        within,
    })
}

/// Check `clear_depth_stencil_planes` outside a render pass.
pub(crate) fn check_clear_depth_planes(
    attached: &Attached,
    pass: Option<&Pass>,
    depth: Option<f32>,
    stencil: Option<u8>,
    caps: &DrawCaps,
) -> GpuResult<DepthPlanesClearPlan> {
    if pass.is_some() {
        return invalid("clear inside a render pass");
    }
    if !is_depth_aspect(attached.view.aspect) {
        return invalid("depth view is not depth");
    }
    if !attached.desc.usage.depth_stencil {
        return invalid("depth attachment is not a depth target");
    }
    attachment_shape(attached, true, caps)?;
    let format_has_stencil = depth_view(attached, depth)?;
    if stencil.is_some() && !format_has_stencil {
        return invalid("depth format has no stencil plane");
    }
    let (width, height) = mip(attached);
    Ok(DepthPlanesClearPlan {
        width,
        height,
        layers: attached.view.layer_count,
        has_depth: depth.is_some(),
        has_stencil: stencil.is_some(),
    })
}

/// A vertex buffer bound to a slot, as a later draw binds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VertexBinding {
    pub(crate) buffer: BufferId,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) stride: u32,
}

/// One list's draw state for a recording, cleared by every begin and reset.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DrawState {
    pub(crate) pass: Option<Pass>,
    /// (RFC 0011 section 6.5) The `A8Unorm` path of each colour attachment of
    /// the open pass, `None` for a target that is not `A8Unorm`: a draw uses
    /// the pipeline variant whose paths these are.
    pub(crate) a8_paths: Vec<Option<A8Path>>,
    /// How many viewports and scissors are set; 0 before the first.
    pub(crate) viewports: u32,
    pub(crate) scissors: u32,
    /// The binding of each vertex-buffer slot.
    pub(crate) vertex: Vec<Option<VertexBinding>>,
    pub(crate) index: Option<IndexBufferView>,
    /// The stencil reference of `set_stencil_reference`: 0 until set, kept
    /// across pipeline binds and draws. A draw of a stencil pipeline records
    /// it (`vkCmdSetStencilReference`) first, so no draw reads a stale one.
    pub(crate) stencil_reference: u32,
    /// The depth bounds range of `set_depth_bounds`: `[0.0, 1.0]` until
    /// set, kept across pipeline binds and draws. A draw of a bounds
    /// pipeline records it (`vkCmdSetDepthBounds`) first, so no draw reads
    /// a stale one.
    pub(crate) depth_bounds: (f32, f32),
    /// Constant blend factor of `set_blend_factor`: `[1.0; 4]` until set.
    pub(crate) blend_factor: [f32; 4],
    /// Currently open occlusion query on this command list, if any.
    pub(crate) active_query: Option<ActiveQuery>,
}

impl Default for DrawState {
    /// The state a recording begins in: no pass, nothing bound, the stencil
    /// reference 0 and the whole depth bounds range, as D3D12 and Vulkan
    /// both start them.
    fn default() -> Self {
        Self {
            pass: None,
            a8_paths: Vec::new(),
            viewports: 0,
            scissors: 0,
            vertex: Vec::new(),
            index: None,
            stencil_reference: 0,
            depth_bounds: (0.0, 1.0),
            blend_factor: [1.0; 4],
            active_query: None,
        }
    }
}

impl DrawState {
    /// Bind `views` from `first_slot`, after [`check_vertex_buffers`]. An
    /// empty binding changes nothing, from any slot; a range that wraps or
    /// passes `max_slots` is `OutOfRange` before the slots grow.
    pub(crate) fn set_vertex_buffers(
        &mut self,
        first_slot: u32,
        views: &[VertexBufferView],
        max_slots: u32,
    ) -> GpuResult<()> {
        let Some(slots) = slot_range(first_slot, views.len(), max_slots)? else {
            return Ok(());
        };
        if self.vertex.len() < slots.end {
            self.vertex.resize(slots.end, None);
        }
        for (slot, view) in self.vertex[slots].iter_mut().zip(views) {
            *slot = Some(VertexBinding {
                buffer: view.buffer,
                offset: view.offset,
                size: view.size,
                stride: view.stride,
            });
        }
        Ok(())
    }
}

/// The slots `count` views bound from `first_slot` take: `None` for no view
/// (nothing is bound), `OutOfRange` when the range wraps or passes
/// `max_slots`.
fn slot_range(first_slot: u32, count: usize, max_slots: u32) -> GpuResult<Option<Range<usize>>> {
    if count == 0 {
        return Ok(None);
    }
    let end = u32::try_from(count)
        .ok()
        .and_then(|count| first_slot.checked_add(count))
        .ok_or(GpuError::OutOfRange)?;
    if end > max_slots {
        return Err(GpuError::OutOfRange);
    }
    Ok(Some(first_slot as usize..end as usize))
}

/// The Vulkan viewports of `viewports`: `MockHost`'s row (`"empty
/// viewport"`), then Vulkan's: the count, finite numbers inside the
/// device's dimensions and bounds, and depths inside `0..=1`. The rectangle
/// maps as given, so NDC `y = -1` is its top edge, as Vulkan rules.
pub(crate) fn vk_viewports(
    viewports: &[Viewport],
    caps: &DrawCaps,
) -> GpuResult<Vec<vk::Viewport>> {
    if viewports.iter().any(|v| v.width <= 0.0 || v.height <= 0.0) {
        return invalid("empty viewport");
    }
    if viewports.len() > caps.max_viewports as usize {
        return unsupported("viewport count");
    }
    let [low, high] = caps.viewport_bounds;
    let [max_width, max_height] = caps.max_viewport_dimensions;
    viewports
        .iter()
        .map(|v| {
            let numbers = [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth];
            let inside = |start: f32, length: f32| start >= low && start + length <= high;
            if !numbers.iter().all(|n| n.is_finite())
                || v.width > max_width as f32
                || v.height > max_height as f32
                || !inside(v.x, v.width)
                || !inside(v.y, v.height)
            {
                return unsupported("viewport bounds");
            }
            let depth = 0.0..=1.0;
            if !depth.contains(&v.min_depth) || !depth.contains(&v.max_depth) {
                return unsupported("viewport depth range");
            }
            Ok(vk::Viewport {
                x: v.x,
                y: v.y,
                width: v.width,
                height: v.height,
                min_depth: v.min_depth,
                max_depth: v.max_depth,
            })
        })
        .collect()
}

/// The Vulkan scissors of `scissors`: `MockHost`'s row (`"empty
/// scissor"`), then Vulkan's: the count and edges inside `0..2^31`. A
/// negative origin is clamped to 0, which covers the same pixels, since no
/// pixel has a negative coordinate.
pub(crate) fn vk_scissors(scissors: &[ScissorRect], caps: &DrawCaps) -> GpuResult<Vec<vk::Rect2D>> {
    if scissors.iter().any(|s| s.width == 0 || s.height == 0) {
        return invalid("empty scissor");
    }
    if scissors.len() > caps.max_viewports as usize {
        return unsupported("scissor count");
    }
    let edge = |start: i32, length: u32| -> GpuResult<(i32, u32)> {
        let end = i64::from(start) + i64::from(length);
        if end > i64::from(i32::MAX) {
            return unsupported("scissor bounds");
        }
        let start = start.max(0);
        Ok((start, (end - i64::from(start)).max(0) as u32))
    };
    scissors
        .iter()
        .map(|s| {
            let (x, width) = edge(s.x, s.width)?;
            let (y, height) = edge(s.y, s.height)?;
            Ok(vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D { width, height },
            })
        })
        .collect()
}

/// `MockHost`'s rows for `set_vertex_buffers` (the slot range, then each
/// view's buffer, usage and window), then Vulkan's stride limit. `buffer`
/// looks a description up.
pub(crate) fn check_vertex_buffers(
    first_slot: u32,
    views: &[VertexBufferView],
    max_slots: u32,
    max_stride: u32,
    min_stride_alignment: u32,
    buffer: impl Fn(BufferId) -> GpuResult<BufferDesc>,
) -> GpuResult<()> {
    slot_range(first_slot, views.len(), max_slots)?;
    for view in views {
        let desc = buffer(view.buffer)?;
        if !desc.usage.vertex {
            return invalid("vertex buffer is missing vertex usage");
        }
        if view.stride == 0 || view.offset.saturating_add(view.size) > desc.size {
            return Err(GpuError::OutOfRange);
        }
    }
    if views.iter().any(|view| view.stride > max_stride) {
        return unsupported("vertex stride");
    }
    if min_stride_alignment > 1
        && views
            .iter()
            .any(|view| view.stride % min_stride_alignment != 0)
    {
        return unsupported("vertex stride alignment");
    }
    Ok(())
}

/// `MockHost`'s rows for `set_index_buffer`: the offset's alignment, then
/// the buffer, its usage and the window.
pub(crate) fn check_index_buffer(
    view: &IndexBufferView,
    buffer: impl Fn(BufferId) -> GpuResult<BufferDesc>,
) -> GpuResult<()> {
    if view.offset % u64::from(view.format.size()) != 0 {
        return invalid("index buffer offset is not aligned");
    }
    let desc = buffer(view.buffer)?;
    if !desc.usage.index {
        return invalid("index buffer is missing index usage");
    }
    if view.offset.saturating_add(view.size) > desc.size {
        return Err(GpuError::OutOfRange);
    }
    Ok(())
}

pub(crate) fn index_type(format: IndexFormat) -> vk::IndexType {
    match format {
        IndexFormat::Uint16 => vk::IndexType::UINT16,
        IndexFormat::Uint32 => vk::IndexType::UINT32,
    }
}

/// What a graphics pipeline's draws are checked against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Outputs {
    pub(crate) colors: Vec<Option<Format>>,
    pub(crate) depth: Option<Format>,
    pub(crate) writes_depth: bool,
    pub(crate) writes_stencil: bool,
    pub(crate) samples: u32,
    /// Each vertex-buffer slot the pipeline reads, ascending.
    pub(crate) reads: Vec<VertexRead>,
}

/// What a pipeline's attributes read from one vertex-buffer slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct VertexRead {
    pub(crate) slot: u32,
    /// The bytes the attributes span from a vertex's start: the least
    /// stride Vulkan accepts there.
    pub(crate) span: u32,
    /// Required stride alignment in bytes (`1`, `2`, or `4`): the largest
    /// component alignment of the attributes in this slot.
    pub(crate) stride_align: u32,
    /// Bit `r` (`0..4`) is set when a `VertexBufferView` offset with
    /// `offset % 4 == r` aligns every attribute in this slot to its component
    /// boundary.
    pub(crate) valid_offsets: u8,
}

fn offset_mask(offset: u32, align: u32) -> u8 {
    (0..4u32).fold(0u8, |mask, r| {
        if (r + offset % 4) % align == 0 {
            mask | (1 << r)
        } else {
            mask
        }
    })
}

fn stencil_face_writes(face: StencilFaceState) -> bool {
    face.fail != StencilOp::Keep
        || face.pass != StencilOp::Keep
        || face.depth_fail != StencilOp::Keep
}

fn pipeline_writes_stencil(depth_format: Option<Format>, depth: &DepthState) -> bool {
    depth_format.is_some_and(Format::has_stencil)
        && depth.stencil.is_some_and(|s| {
            s.write_mask != 0 && (stencil_face_writes(s.front) || stencil_face_writes(s.back))
        })
}

impl Outputs {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn of(desc: &GraphicsPipelineDesc<'_>) -> Self {
        let ex = GraphicsPipelineDescEx::new(*desc);
        Self::of_ex(&ex)
    }

    pub(crate) fn of_ex(desc: &GraphicsPipelineDescEx<'_>) -> Self {
        let base = &desc.base;
        let mut reads: Vec<VertexRead> = Vec::new();
        for element in base.vertices {
            let extent = element.offset.saturating_add(element.format.size());
            let align = element.format.alignment();
            let mask = offset_mask(element.offset, align);
            match reads
                .iter_mut()
                .find(|read| read.slot == element.buffer_slot)
            {
                Some(read) => {
                    read.span = read.span.max(extent);
                    read.stride_align = read.stride_align.max(align);
                    read.valid_offsets &= mask;
                }
                None => reads.push(VertexRead {
                    slot: element.buffer_slot,
                    span: extent,
                    stride_align: align,
                    valid_offsets: mask,
                }),
            }
        }
        reads.sort_unstable();
        let colors = match desc.render_target_slots {
            Some(slots) => slots
                .iter()
                .map(|slot| slot.map(|target| target.format))
                .collect(),
            None => base
                .render_targets
                .iter()
                .map(|target| Some(target.format))
                .collect(),
        };
        Self {
            colors,
            depth: base.depth_format,
            writes_depth: base.depth_format.is_some() && base.depth.write,
            writes_stencil: pipeline_writes_stencil(base.depth_format, &base.depth),
            samples: base.sample_count,
            reads,
        }
    }
}

/// What a draw needs of its bound pipeline.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target<'a> {
    pub(crate) outputs: &'a Outputs,
    /// Whether a module declares RFC 0005's set 0, which the draw binds.
    pub(crate) texture_set: bool,
    /// (RFC 0014 section 7.3) Whether the pipeline is a mesh pipeline, which
    /// only mesh draws may use, and which they alone may use.
    pub(crate) mesh: bool,
}

/// What a vertex draw answers on a mesh pipeline (RFC 0014 section 7.4).
pub(crate) const VERTEX_DRAW_ON_MESH: GpuError =
    GpuError::InvalidArgument("vertex draw on a mesh pipeline");

/// What a mesh draw answers on a vertex pipeline (RFC 0014 section 7.4).
pub(crate) const MESH_DRAW_ON_VERTEX: GpuError =
    GpuError::InvalidArgument("mesh draw on a vertex pipeline");

/// A draw's arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Draw {
    Plain(DrawArgs),
    Indexed(DrawIndexedArgs),
    /// (RFC 0014 section 7.4) `draw_mesh_tasks`: the group counts of one
    /// `vkCmdDrawMeshTasksEXT`.
    Mesh(DispatchArgs),
}

/// What a checked draw binds before it records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DrawPlan {
    /// Each slot the pipeline reads and its binding.
    pub(crate) vertex: Vec<(u32, VertexBinding)>,
    pub(crate) index: Option<IndexBufferView>,
    /// (#168) Whether the pipeline reads RFC 0005's set, which the draw
    /// binds first.
    pub(crate) texture_set: bool,
}

/// The open pass and the bound graphics pipeline a draw runs on, after the
/// pipeline's attachments and samples against the pass's and (RFC 0014
/// section 7.4) its kind against the draw's: `mesh` is whether the draw is a
/// mesh draw.
fn check_graphics_target<'a, 'b>(
    state: &DrawState,
    bound: Option<&'b Bound>,
    pipeline: impl FnOnce(GraphicsPipelineId) -> GpuResult<Target<'a>>,
    mesh: bool,
) -> GpuResult<(Target<'a>, &'b Bound)> {
    const NO_PIPELINE: GpuError = GpuError::InvalidArgument("draw needs a bound pipeline");
    let pass = state.pass.as_ref().ok_or(GpuError::InvalidArgument(
        "draw needs an active render pass",
    ))?;
    let bound = bound.ok_or(NO_PIPELINE)?;
    let BoundPipeline::Graphics(id) = bound.pipeline else {
        return Err(NO_PIPELINE);
    };
    let target = pipeline(id)?;
    let outputs = target.outputs;
    if outputs.samples != pass.samples {
        return invalid("draw sample count does not match the pass");
    }
    if outputs.colors != pass.colors || outputs.depth != pass.depth {
        return invalid("draw attachments do not match the pipeline");
    }
    if pass.depth_read_only && outputs.writes_depth {
        return invalid("depth write in a read-only depth pass");
    }
    if pass.stencil_read_only && outputs.writes_stencil {
        return invalid("stencil write in a read-only depth pass");
    }
    match (mesh, target.mesh) {
        (true, false) => return Err(MESH_DRAW_ON_VERTEX),
        (false, true) => return Err(VERTEX_DRAW_ON_MESH),
        _ => {}
    }
    Ok((target, bound))
}

/// (RFC 0014 section 7.4) A mesh draw's group counts: none zero
/// (`"zero mesh dispatch"`), each within `maxMeshWorkGroupCount` and their
/// product within `maxMeshWorkGroupTotalCount` (`"mesh group count"`,
/// `VUID-vkCmdDrawMeshTasksEXT-groupCountX-07322` and its siblings).
fn check_mesh_groups(args: DispatchArgs, caps: &DrawCaps) -> GpuResult<()> {
    let groups = [args.x, args.y, args.z];
    if groups.contains(&0) {
        return invalid("zero mesh dispatch");
    }
    let total: u128 = groups.iter().map(|&count| u128::from(count)).product();
    if groups
        .iter()
        .zip(caps.max_mesh_group_count)
        .any(|(&count, limit)| count > limit)
        || total > u128::from(caps.max_mesh_group_total_count)
    {
        return unsupported("mesh group count");
    }
    Ok(())
}

fn check_draw_bindings<'a>(
    state: &DrawState,
    bound: &Bound,
    target: Target<'a>,
    caps: &DrawCaps,
    buffer: &impl Fn(BufferId) -> GpuResult<BufferDesc>,
    index: Option<IndexBufferView>,
) -> GpuResult<DrawPlan> {
    // VkHost's rows.
    if bound.unbound_table() {
        return Err(UNBOUND_TABLE);
    }
    if bound.unset_heap() {
        return Err(UNSET_HEAP);
    }
    if state.viewports == 0 || state.scissors == 0 {
        return unsupported("draw without a viewport and scissor");
    }
    if state.viewports != state.scissors {
        return unsupported("viewport and scissor counts differ");
    }
    if !caps.robust_vertex_fetch && !target.outputs.reads.is_empty() {
        return unsupported("vertex input without robust buffer access");
    }
    let mut vertex = Vec::with_capacity(target.outputs.reads.len());
    for read in &target.outputs.reads {
        let binding = state
            .vertex
            .get(read.slot as usize)
            .copied()
            .flatten()
            .ok_or(GpuError::InvalidArgument(
                "draw reads an unbound vertex buffer slot",
            ))?;
        buffer(binding.buffer)?;
        if binding.size == 0 {
            return unsupported("empty vertex buffer view");
        }
        if binding.stride < read.span {
            return unsupported("vertex stride below the attributes");
        }
        // Vertex k's attribute at offset o is fetched at
        // base + offset + k * stride + o, with the base a multiple of 4.
        let misaligned = binding.stride % read.stride_align != 0
            || read.valid_offsets & (1 << (binding.offset % 4)) == 0;
        if misaligned {
            return unsupported("vertex fetch alignment");
        }
        vertex.push((read.slot, binding));
    }
    Ok(DrawPlan {
        vertex,
        index,
        texture_set: target.texture_set,
    })
}

/// Check a draw on a graphics list. `MockHost`'s rows first, in its order
/// and words: an open pass, a bound pipeline (`pipeline` resolves it; a
/// destroyed one is its `InvalidHandle`), its sample count and attachment
/// formats against the pass, a non-empty draw, and for an indexed draw a
/// live index buffer that holds its indices. Then VkHost's: every
/// descriptor table of the signature written (#177), a viewport and a
/// scissor in equal counts, and every
/// vertex-buffer slot the pipeline reads bound to a live, non-empty window
/// whose stride spans the attributes and puts every attribute of every
/// vertex on its component alignment (`1`, `2`, or `4` bytes; a buffer's base
/// address is a multiple of 4). The plan records whether the pipeline reads RFC
/// 0005's set. `buffer` looks a description up.
pub(crate) fn check_draw<'a>(
    state: &DrawState,
    bound: Option<&Bound>,
    pipeline: impl FnOnce(GraphicsPipelineId) -> GpuResult<Target<'a>>,
    draw: Draw,
    caps: &DrawCaps,
    buffer: impl Fn(BufferId) -> GpuResult<BufferDesc>,
) -> GpuResult<DrawPlan> {
    let (target, bound) =
        check_graphics_target(state, bound, pipeline, matches!(draw, Draw::Mesh(_)))?;
    let index = match draw {
        Draw::Mesh(args) => {
            check_mesh_groups(args, caps)?;
            None
        }
        Draw::Plain(args) => {
            if args.vertex_count == 0 || args.instance_count == 0 {
                return invalid("zero draw");
            }
            None
        }
        Draw::Indexed(args) => {
            if args.index_count == 0 || args.instance_count == 0 {
                return invalid("zero indexed draw");
            }
            let view = state
                .index
                .ok_or(GpuError::InvalidArgument("no index buffer bound"))?;
            // The binding is recording state; its buffer may have died since.
            buffer(view.buffer)?;
            let end = args
                .first_index
                .checked_add(args.index_count)
                .ok_or(GpuError::OutOfRange)?;
            if u64::from(end) > view.index_count() {
                return invalid("indexed draw exceeds the bound index buffer");
            }
            Some(view)
        }
    };
    check_draw_bindings(state, bound, target, caps, &buffer, index)
}

/// Checked plan for `draw_indirect` and `draw_indexed_indirect`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IndirectDrawPlan {
    pub(crate) draw: DrawPlan,
    pub(crate) buffer: BufferId,
    pub(crate) offset: u64,
    pub(crate) count_buffer: Option<(BufferId, u64)>,
    pub(crate) record: bool,
}

/// Check `draw_indirect` (`indexed = false`) or `draw_indexed_indirect` (`indexed = true`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_draw_indirect<'a>(
    state: &DrawState,
    bound: Option<&Bound>,
    pipeline: impl FnOnce(GraphicsPipelineId) -> GpuResult<Target<'a>>,
    indexed: bool,
    args: IndirectArgs,
    caps: &DrawCaps,
    buffer: impl Fn(BufferId) -> GpuResult<BufferDesc>,
    resolve_buffer: impl Fn(u64) -> Option<(BufferId, u64, BufferDesc)>,
) -> GpuResult<IndirectDrawPlan> {
    let kind = if indexed {
        IndirectKind::Indexed
    } else {
        IndirectKind::Plain
    };
    check_indirect(
        state,
        bound,
        pipeline,
        kind,
        args,
        caps,
        buffer,
        resolve_buffer,
    )
}

/// Check `draw_mesh_tasks_indirect` (RFC 0014 section 7.5): the plan of
/// [`check_draw_indirect`] with a record of [`IndirectArgs::MESH_RECORD_BYTES`]
/// and no vertex or index state. The records' group counts are the GPU's:
/// the host cannot read what the GPU has not written, so a count above
/// `maxMeshWorkGroupCount` there is the caller's invalid usage, as it is for
/// `ExecuteIndirect` and the other indirect draws and dispatches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_mesh_draw_indirect<'a>(
    state: &DrawState,
    bound: Option<&Bound>,
    pipeline: impl FnOnce(GraphicsPipelineId) -> GpuResult<Target<'a>>,
    args: IndirectArgs,
    caps: &DrawCaps,
    buffer: impl Fn(BufferId) -> GpuResult<BufferDesc>,
    resolve_buffer: impl Fn(u64) -> Option<(BufferId, u64, BufferDesc)>,
) -> GpuResult<IndirectDrawPlan> {
    check_indirect(
        state,
        bound,
        pipeline,
        IndirectKind::Mesh,
        args,
        caps,
        buffer,
        resolve_buffer,
    )
}

/// Which indirect draw a plan is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndirectKind {
    Plain,
    Indexed,
    Mesh,
}

#[allow(clippy::too_many_arguments)]
fn check_indirect<'a>(
    state: &DrawState,
    bound: Option<&Bound>,
    pipeline: impl FnOnce(GraphicsPipelineId) -> GpuResult<Target<'a>>,
    kind: IndirectKind,
    args: IndirectArgs,
    caps: &DrawCaps,
    buffer: impl Fn(BufferId) -> GpuResult<BufferDesc>,
    resolve_buffer: impl Fn(u64) -> Option<(BufferId, u64, BufferDesc)>,
) -> GpuResult<IndirectDrawPlan> {
    let indexed = kind == IndirectKind::Indexed;
    let (target, bound) =
        check_graphics_target(state, bound, pipeline, kind == IndirectKind::Mesh)?;
    let record_bytes = match kind {
        IndirectKind::Plain => IndirectArgs::DRAW_RECORD_BYTES,
        IndirectKind::Indexed => IndirectArgs::DRAW_INDEXED_RECORD_BYTES,
        IndirectKind::Mesh => IndirectArgs::MESH_RECORD_BYTES,
    };
    if args.address % 4 != 0 {
        return invalid("indirect draw address alignment");
    }
    if args.stride < record_bytes {
        return invalid("indirect draw stride smaller than record");
    }
    if args.stride % 4 != 0 {
        return invalid("indirect draw stride alignment");
    }
    if let Some(count_address) = args.count_address {
        if count_address % 4 != 0 {
            return invalid("indirect count address alignment");
        }
        if !caps.draw_indirect_count {
            return unsupported("draw indirect count");
        }
    } else if args.count > 1 && !caps.multi_draw_indirect {
        return unsupported("multi draw indirect");
    }
    if args.count > caps.max_draw_indirect_count {
        return unsupported("indirect draw count");
    }

    let (arg_buf, arg_off, arg_desc) = resolve_buffer(args.address)
        .ok_or(GpuError::InvalidArgument("address is not in a buffer"))?;
    if !arg_desc.usage.indirect {
        return invalid("indirect draw buffer lacks INDIRECT usage");
    }
    if args.count > 0 {
        let span = u64::from(args.stride)
            .checked_mul(u64::from(args.count - 1))
            .and_then(|s| s.checked_add(u64::from(record_bytes)))
            .ok_or(GpuError::OutOfRange)?;
        let end = arg_off.checked_add(span).ok_or(GpuError::OutOfRange)?;
        if end > arg_desc.size {
            return Err(GpuError::OutOfRange);
        }
    }

    let count_buffer = match args.count_address {
        Some(count_address) => {
            let (cnt_buf, cnt_off, cnt_desc) = resolve_buffer(count_address).ok_or(
                GpuError::InvalidArgument("count address is not in a buffer"),
            )?;
            if !cnt_desc.usage.indirect {
                return invalid("indirect count buffer lacks INDIRECT usage");
            }
            let cnt_end = cnt_off.checked_add(4).ok_or(GpuError::OutOfRange)?;
            if cnt_end > cnt_desc.size {
                return Err(GpuError::OutOfRange);
            }
            Some((cnt_buf, cnt_off))
        }
        None => None,
    };

    let index = if indexed {
        let view = state
            .index
            .ok_or(GpuError::InvalidArgument("no index buffer bound"))?;
        let idx_desc = buffer(view.buffer)?;
        if view.size == 0 {
            return invalid("indexed draw exceeds the bound index buffer");
        }
        if view.offset >= idx_desc.size {
            return Err(GpuError::OutOfRange);
        }
        Some(view)
    } else {
        None
    };

    let draw = check_draw_bindings(state, bound, target, caps, &buffer, index)?;
    Ok(IndirectDrawPlan {
        draw,
        buffer: arg_buf,
        offset: arg_off,
        count_buffer,
        record: args.count > 0,
    })
}

/// Checked plan for `dispatch_indirect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndirectDispatchPlan {
    pub(crate) texture_set: bool,
    pub(crate) buffer: BufferId,
    pub(crate) offset: u64,
}

fn check_compute_target(
    bound: Option<&Bound>,
    texture_set: impl FnOnce(ComputePipelineId) -> GpuResult<bool>,
) -> GpuResult<(bool, &Bound)> {
    const NO_PIPELINE: GpuError = GpuError::InvalidArgument("dispatch needs a bound pipeline");
    let bound = bound.ok_or(NO_PIPELINE)?;
    let BoundPipeline::Compute(id) = bound.pipeline else {
        return Err(NO_PIPELINE);
    };
    Ok((texture_set(id)?, bound))
}

/// Check a dispatch on a compute list: `MockHost`'s rows (a bound pipeline,
/// which `texture_set` resolves, a destroyed one being its `InvalidHandle`,
/// then a non-empty dispatch), then VkHost's: the device's group counts and
/// every descriptor table of the signature written (#177). Returns whether
/// the pipeline reads RFC 0005's set, which the dispatch binds first (#168).
pub(crate) fn check_dispatch(
    bound: Option<&Bound>,
    texture_set: impl FnOnce(ComputePipelineId) -> GpuResult<bool>,
    args: DispatchArgs,
    max_groups: [u32; 3],
) -> GpuResult<bool> {
    let (texture_set, bound) = check_compute_target(bound, texture_set)?;
    if args.x == 0 || args.y == 0 || args.z == 0 {
        return invalid("zero dispatch");
    }
    let groups = [args.x, args.y, args.z];
    if groups
        .iter()
        .zip(max_groups)
        .any(|(&count, max)| count > max)
    {
        return unsupported("dispatch group count");
    }
    if bound.unbound_table() {
        return Err(UNBOUND_TABLE);
    }
    if bound.unset_heap() {
        return Err(UNSET_HEAP);
    }
    Ok(texture_set)
}

/// Check `dispatch_indirect` outside a render pass on a compute list.
pub(crate) fn check_dispatch_indirect(
    bound: Option<&Bound>,
    texture_set: impl FnOnce(ComputePipelineId) -> GpuResult<bool>,
    address: u64,
    resolve_buffer: impl FnOnce(u64) -> Option<(BufferId, u64, BufferDesc)>,
) -> GpuResult<IndirectDispatchPlan> {
    let (texture_set, bound) = check_compute_target(bound, texture_set)?;
    if bound.unbound_table() {
        return Err(UNBOUND_TABLE);
    }
    if bound.unset_heap() {
        return Err(UNSET_HEAP);
    }
    if address % 4 != 0 {
        return invalid("indirect dispatch address alignment");
    }
    let (buffer, offset, desc) =
        resolve_buffer(address).ok_or(GpuError::InvalidArgument("address is not in a buffer"))?;
    if !desc.usage.indirect {
        return invalid("indirect dispatch buffer lacks INDIRECT usage");
    }
    let end = offset
        .checked_add(u64::from(IndirectArgs::DISPATCH_RECORD_BYTES))
        .ok_or(GpuError::OutOfRange)?;
    if end > desc.size {
        return Err(GpuError::OutOfRange);
    }
    Ok(IndirectDispatchPlan {
        texture_set,
        buffer,
        offset,
    })
}

/// Host cap on `dispatch_indirect_ex` `count` (fits comfortably in the
/// pre-pass clamp loop and host-bounded multi-dispatch unroll).
pub(crate) const MAX_COMPUTE_INDIRECT_DISPATCHES: u32 = 4096;

/// Checked plan for `dispatch_indirect_ex`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndirectDispatchExPlan {
    pub(crate) texture_set: bool,
    pub(crate) buffer: BufferId,
    pub(crate) offset: u64,
    pub(crate) stride: u32,
    pub(crate) count: u32,
    pub(crate) count_address: Option<GpuAddress>,
    pub(crate) count_buffer: Option<(BufferId, u64)>,
}

/// Check `dispatch_indirect_ex` outside a render pass on a compute list.
pub(crate) fn check_dispatch_indirect_ex(
    bound: Option<&Bound>,
    texture_set: impl FnOnce(ComputePipelineId) -> GpuResult<bool>,
    args: IndirectArgs,
    resolve_buffer: impl Fn(u64) -> Option<(BufferId, u64, BufferDesc)>,
) -> GpuResult<IndirectDispatchExPlan> {
    let (texture_set, bound) = check_compute_target(bound, texture_set)?;
    if bound.unbound_table() {
        return Err(UNBOUND_TABLE);
    }
    if bound.unset_heap() {
        return Err(UNSET_HEAP);
    }
    if args.address % 4 != 0 {
        return invalid("indirect dispatch address alignment");
    }
    if args.stride < IndirectArgs::DISPATCH_RECORD_BYTES {
        return invalid("indirect dispatch stride smaller than record");
    }
    if args.stride % 4 != 0 {
        return invalid("indirect dispatch stride alignment");
    }
    if let Some(count_address) = args.count_address {
        if count_address % 4 != 0 {
            return invalid("indirect count address alignment");
        }
    }
    if args.count > MAX_COMPUTE_INDIRECT_DISPATCHES {
        return unsupported("indirect dispatch count");
    }
    let (buffer, offset, desc) = resolve_buffer(args.address)
        .ok_or(GpuError::InvalidArgument("address is not in a buffer"))?;
    if !desc.usage.indirect {
        return invalid("indirect dispatch buffer lacks INDIRECT usage");
    }
    if args.count > 0 {
        let span = u64::from(args.stride)
            .checked_mul(u64::from(args.count - 1))
            .and_then(|s| s.checked_add(u64::from(IndirectArgs::DISPATCH_RECORD_BYTES)))
            .ok_or(GpuError::OutOfRange)?;
        let end = offset.checked_add(span).ok_or(GpuError::OutOfRange)?;
        if end > desc.size {
            return Err(GpuError::OutOfRange);
        }
    }
    let count_buffer = match args.count_address {
        Some(count_address) => {
            let (cnt_buf, cnt_off, cnt_desc) = resolve_buffer(count_address).ok_or(
                GpuError::InvalidArgument("count address is not in a buffer"),
            )?;
            if !cnt_desc.usage.indirect {
                return invalid("indirect count buffer lacks INDIRECT usage");
            }
            let cnt_end = cnt_off.checked_add(4).ok_or(GpuError::OutOfRange)?;
            if cnt_end > cnt_desc.size {
                return Err(GpuError::OutOfRange);
            }
            Some((cnt_buf, cnt_off))
        }
        None => None,
    };
    Ok(IndirectDispatchExPlan {
        texture_set,
        buffer,
        offset,
        stride: args.stride,
        count: args.count,
        count_address: args.count_address,
        count_buffer,
    })
}
