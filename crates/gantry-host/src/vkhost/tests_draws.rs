//! Device-free checks of `VkHost`'s render passes, draw state, draws,
//! dispatches and clears (#161). The device proof is `resources --vkhost`.
//!
//! Each refusal is asserted by its category and name, and each boundary is
//! taken from both sides: the last pixel, index, slot and group a call may
//! name, and one past it.

use std::sync::Arc;

use ash::vk;
use gantry_host_api::command::{
    ColorAttachment, CommandListKind, DepthAttachment, DispatchArgs, DrawArgs, DrawIndexedArgs,
    IndexBufferView, IndexFormat, IndirectArgs, LoadOp, Rect, RenderPassDesc, ScissorRect, StoreOp,
    VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
    ShaderCode, ShaderDesc, ShaderStage, TableRange, VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
    TextureViewDimension,
};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, GpuError, GpuResult, GraphicsPipelineId,
    RootSignatureId, TextureId, TextureViewId,
};

use super::commands::{Commands, Used};
use super::draws::{
    check_clear, check_clear_depth_planes, check_dispatch, check_dispatch_indirect, check_draw,
    check_draw_indirect, check_index_buffer, check_mesh_draw_indirect, check_vertex_buffers,
    index_type, pass_plan, vk_scissors, vk_viewports, Attached, Attachments, Clear, ClearPlan,
    Draw, DrawCaps, DrawPlan, DrawState, Ops, Outputs, Pass, Slot, Target, VertexBinding,
    VertexRead, Within, MESH_DRAW_ON_VERTEX, UNBOUND_TABLE, UNSET_HEAP, VERTEX_DRAW_ON_MESH,
};
use super::roots::{Bound, BoundPipeline, Field, HeapClass, HeapPair, HeapRef, RootLayout};

fn invalid<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::InvalidArgument(what))
}

fn unsupported<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::Unsupported(what))
}

/// The limits of the RX 7900 XT class of device.
fn caps() -> DrawCaps {
    DrawCaps {
        max_color_attachments: 8,
        max_framebuffer: [16384, 16384, 1024],
        max_viewports: 16,
        max_viewport_dimensions: [16384, 16384],
        viewport_bounds: [-32768.0, 32767.0],
        max_vertex_stride: 2048,
        max_dispatch: [u32::MAX, 65535, 65535],
        robust_vertex_fetch: true,
        multi_draw_indirect: true,
        draw_indirect_count: true,
        max_draw_indirect_count: u32::MAX,
        max_mesh_group_count: [65535; 3],
        max_mesh_group_total_count: 1 << 22,
        separate_depth_stencil_layouts: true,
        min_vertex_stride_alignment: 1,
    }
}

const COLOR: vk::ImageUsageFlags = vk::ImageUsageFlags::COLOR_ATTACHMENT;
const DEPTH: vk::ImageUsageFlags = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;

const TARGET: TextureUsage = TextureUsage {
    render_target: true,
    copy_source: true,
    ..TextureUsage::NONE
};

const DEPTH_TARGET: TextureUsage = TextureUsage {
    depth_stencil: true,
    ..TextureUsage::NONE
};

/// Texture `index`, a 2D `width x height` texture of `format` and `usage`,
/// viewed at level 0 with `view_usage`.
fn attached(
    index: u32,
    (width, height): (u32, u32),
    format: Format,
    usage: TextureUsage,
    view_usage: vk::ImageUsageFlags,
) -> Attached {
    let texture = TextureId::new(index, 0);
    Attached {
        view: TextureViewDesc::level_zero(texture, format),
        desc: TextureDesc::texture_2d(width, height, format, usage),
        usage: view_usage,
    }
}

fn color(index: u32, side: u32) -> Attached {
    attached(index, (side, side), Format::R8G8B8A8Unorm, TARGET, COLOR)
}

fn depth(index: u32, side: u32, format: Format) -> Attached {
    attached(index, (side, side), format, DEPTH_TARGET, DEPTH)
}

/// View `index` names `views[index]`; any other id is stale.
fn lookup(views: &[Attached]) -> impl Fn(TextureViewId) -> GpuResult<Attached> + '_ {
    |view| {
        views
            .get(view.index() as usize)
            .filter(|_| view.generation() == 0)
            .copied()
            .ok_or(GpuError::InvalidHandle)
    }
}

fn view(index: u32) -> TextureViewId {
    TextureViewId::new(index, 0)
}

fn depth_load(index: u32) -> DepthAttachment {
    DepthAttachment {
        view: view(index),
        depth_load: LoadOp::Load,
        depth_store: StoreOp::Store,
        stencil_load: LoadOp::DontCare,
        stencil_store: StoreOp::Discard,
        clear_depth: 0.0,
        clear_stencil: 0,
        read_only: false,
        stencil_read_only: None,
    }
}

fn plan(desc: &RenderPassDesc<'_>, views: &[Attached]) -> GpuResult<super::draws::PassPlan> {
    pass_plan(desc, &caps(), lookup(views))
}

/// The slot a clear of `found` is matched against.
fn slot(found: &Attached) -> Slot {
    let view = found.view;
    Slot {
        texture: view.texture,
        format: view.format,
        aspect: view.aspect,
        base_mip: view.base_mip,
        base_layer: view.base_layer,
        layer_count: view.layer_count,
    }
}

const LOAD: Ops = Ops {
    load: vk::AttachmentLoadOp::LOAD,
    store: vk::AttachmentStoreOp::STORE,
};

#[test]
fn a_pass_plans_one_rendering_instance() {
    let views = [color(0, 16), depth(1, 16, Format::D32Float)];
    let colors = [ColorAttachment::clear(view(0), [0.5; 4])];
    let pass = RenderPassDesc::color(&colors).with_depth(depth_load(1));
    let planned = plan(&pass, &views).unwrap();
    assert_eq!(
        planned.pass,
        Pass {
            colors: vec![Some(Format::R8G8B8A8Unorm)],
            depth: Some(Format::D32Float),
            depth_read_only: false,
            stencil_read_only: false,
            samples: 1,
            attachments: Attachments {
                colors: vec![Some(slot(&views[0]))],
                depth: Some(slot(&views[1])),
                stencil: false,
                area: Rect::new(0, 0, 16, 16),
                layers: 1,
            },
        }
    );
    let clear = Ops {
        load: vk::AttachmentLoadOp::CLEAR,
        store: vk::AttachmentStoreOp::STORE,
    };
    assert_eq!(planned.colors, [Some(clear)]);
    // D32 has no stencil plane: no stencil attachment.
    assert_eq!(planned.depth, Some((LOAD, None)));
    // No area: the whole of the first attachment's mip.
    assert_eq!(planned.area, Rect::new(0, 0, 16, 16));
    assert_eq!(planned.layers, 1);

    // A stencil format attaches the same view as stencil, with its ops.
    let views = [depth(0, 8, Format::D24UnormS8Uint)];
    let pass = RenderPassDesc::color(&[]).with_depth(DepthAttachment::clear(view(0), 1.0));
    let planned = plan(&pass, &views).unwrap();
    let discard = Ops {
        load: vk::AttachmentLoadOp::CLEAR,
        store: vk::AttachmentStoreOp::DONT_CARE,
    };
    assert_eq!(planned.depth, Some((clear, Some(discard))));
    assert_eq!(planned.area, Rect::new(0, 0, 8, 8));
}

#[test]
fn a_render_area_holds_at_the_edge_and_refuses_one_past_it() {
    let views = [color(0, 16), color(1, 8)];
    let colors = [ColorAttachment::load(view(0))];
    let pass = RenderPassDesc::color(&colors);
    let area = |rect| plan(&pass.in_area(rect), &views).map(|planned| planned.area);
    assert_eq!(area(Rect::new(15, 15, 1, 1)), Ok(Rect::new(15, 15, 1, 1)));
    assert_eq!(area(Rect::new(8, 0, 9, 16)), Err(GpuError::OutOfRange));
    assert_eq!(area(Rect::new(0, 16, 16, 1)), Err(GpuError::OutOfRange));
    assert_eq!(
        area(Rect::new(u32::MAX, 0, 2, 1)),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(area(Rect::new(0, 0, 0, 4)), invalid("empty render area"));
    assert_eq!(area(Rect::new(0, 0, 4, 0)), invalid("empty render area"));
    // The area must fit every attachment, measured at each view's mip.
    let both = [
        ColorAttachment::load(view(0)),
        ColorAttachment::load(view(1)),
    ];
    let pass = RenderPassDesc::color(&both);
    assert_eq!(plan(&pass, &views), Err(GpuError::OutOfRange));
    let planned = plan(&pass.in_area(Rect::new(0, 0, 8, 8)), &views).unwrap();
    assert_eq!(planned.area, Rect::new(0, 0, 8, 8));
    let mut mip1 = color(2, 16);
    mip1.desc = mip1.desc.with_mips(2);
    mip1.view = mip1.view.with_mips(1, 1);
    let views = [mip1];
    let colors = [ColorAttachment::load(view(0))];
    let pass = RenderPassDesc::color(&colors);
    assert_eq!(
        plan(&pass, &views).map(|p| p.area),
        Ok(Rect::new(0, 0, 8, 8))
    );
    let past = pass.in_area(Rect::new(0, 0, 9, 8));
    assert_eq!(plan(&past, &views), Err(GpuError::OutOfRange));
}

#[test]
fn pass_rows_follow_mocks_order_then_vulkans() {
    let depth_view = depth(1, 16, Format::D32Float);
    let mut sampled = color(2, 16);
    sampled.desc.usage = TextureUsage::SAMPLED;
    let mut four_samples = color(3, 16);
    four_samples.desc.sample_count = 4;
    let mut volume = color(4, 16);
    volume.view.dimension = TextureViewDimension::D3;
    let mut two_mips = color(5, 16);
    two_mips.desc = two_mips.desc.with_mips(2);
    two_mips.view = two_mips.view.with_mips(0, 2);
    let mut no_attachment_usage = color(6, 16);
    no_attachment_usage.usage = vk::ImageUsageFlags::SAMPLED;
    let uint = attached(7, (16, 16), Format::R32Uint, TARGET, COLOR);
    let views = [
        color(0, 16),
        depth_view,
        sampled,
        four_samples,
        volume,
        two_mips,
        no_attachment_usage,
        uint,
    ];
    let one = |index| [ColorAttachment::load(view(index))];
    let check = |colors: &[ColorAttachment]| plan(&RenderPassDesc::color(colors), &views);

    assert_eq!(check(&[]), invalid("render pass has no attachments"));
    assert_eq!(
        check(&one(1)),
        invalid("colour attachment view is not colour")
    );
    assert_eq!(
        check(&one(2)),
        invalid("colour attachment is not a render target")
    );
    assert_eq!(
        check(&[
            ColorAttachment::load(view(0)),
            ColorAttachment::load(view(3))
        ]),
        invalid("attachment sample counts differ")
    );
    // A stale view is its handle error, before any later attachment's row.
    assert_eq!(
        check(&[
            ColorAttachment::load(TextureViewId::new(0, 1)),
            ColorAttachment::load(view(2))
        ]),
        Err(GpuError::InvalidHandle)
    );
    // The mock's rows of every attachment come before Vulkan's of the first.
    assert_eq!(
        check(&[
            ColorAttachment::load(view(4)),
            ColorAttachment::load(view(2))
        ]),
        invalid("colour attachment is not a render target")
    );
    assert_eq!(check(&one(4)), unsupported("attachment view shape"));
    assert_eq!(check(&one(5)), unsupported("attachment view shape"));
    assert_eq!(check(&one(6)), unsupported("attachment format"));
    let mut cube_target = color(0, 16);
    cube_target.view.dimension = TextureViewDimension::Cube;
    assert_eq!(
        plan(
            &RenderPassDesc::color(&[ColorAttachment::load(view(0))]),
            &[cube_target]
        ),
        unsupported("attachment view shape")
    );
    let mut d1_target = color(0, 16);
    d1_target.desc = TextureDesc::texture_1d(16, Format::R8G8B8A8Unorm, TARGET);
    d1_target.view.dimension = TextureViewDimension::D1;
    assert!(plan(
        &RenderPassDesc::color(&[ColorAttachment::load(view(0))]),
        &[d1_target]
    )
    .is_ok());
    // An integer target loads and clears: the floats are converted when the
    // clear is recorded (RFC 0011 section 4.3), so no clear is refused.
    assert!(check(&one(7)).is_ok());
    assert!(check(&[ColorAttachment::clear(view(7), [1.0; 4])]).is_ok());
    assert!(check(&[ColorAttachment::clear(
        view(7),
        [f32::NAN, -1.0, 3.7, f32::INFINITY]
    )])
    .is_ok());
    let nine: Vec<_> = (0..9).map(|_| ColorAttachment::load(view(0))).collect();
    assert_eq!(check(&nine), unsupported("render target count"));
    // One subresource twice (other mips and layers: the next test).
    assert_eq!(
        check(&[
            ColorAttachment::load(view(0)),
            ColorAttachment::load(view(0))
        ]),
        invalid("render pass attaches a subresource twice")
    );
}

#[test]
fn depth_rows_follow_mocks_order_then_vulkans() {
    let views = [
        color(0, 16),
        depth(1, 16, Format::D32Float),
        attached(2, (16, 16), Format::D32Float, TextureUsage::SAMPLED, DEPTH),
        depth(3, 16, Format::D24UnormS8Uint),
        {
            let mut depth_only = depth(4, 16, Format::D24UnormS8Uint);
            depth_only.view.aspect = TextureAspect::Depth;
            depth_only
        },
        attached(5, (16, 16), Format::D32Float, DEPTH_TARGET, COLOR),
        {
            let mut four = depth(6, 16, Format::D32Float);
            four.desc.sample_count = 4;
            four
        },
    ];
    let colors = [ColorAttachment::load(view(0))];
    let check =
        |depth: DepthAttachment| plan(&RenderPassDesc::color(&colors).with_depth(depth), &views);
    let alone =
        |depth: DepthAttachment| plan(&RenderPassDesc::color(&[]).with_depth(depth), &views);
    assert_eq!(
        check(depth_load(0)),
        invalid("depth attachment view is not depth")
    );
    assert_eq!(
        check(depth_load(2)),
        invalid("depth attachment is not a depth target")
    );
    assert_eq!(
        check(depth_load(6)),
        invalid("attachment sample counts differ")
    );
    assert_eq!(alone(depth_load(5)), unsupported("attachment format"));
    let ro = alone(DepthAttachment::read_only(view(1))).unwrap();
    assert!(ro.depth_read_only);
    assert_eq!(
        ro.depth,
        Some((
            Ops {
                load: vk::AttachmentLoadOp::LOAD,
                store: vk::AttachmentStoreOp::NONE,
            },
            None
        ))
    );
    assert_eq!(
        alone(DepthAttachment {
            depth_load: LoadOp::Clear,
            ..DepthAttachment::read_only(view(1))
        }),
        invalid("read-only depth attachment cannot clear")
    );
    assert_eq!(
        alone(depth_load(4)),
        unsupported("depth-only attachment of a depth/stencil format")
    );
    // Both bounds of the depth clear hold; one past either does not, and a
    // loaded depth's clear value is never read.
    for value in [0.0, 1.0] {
        assert!(alone(DepthAttachment::clear(view(1), value)).is_ok());
    }
    for value in [-f32::EPSILON, 1.0 + f32::EPSILON, f32::NAN] {
        assert_eq!(
            alone(DepthAttachment::clear(view(1), value)),
            invalid("depth clear outside 0..=1")
        );
    }
    assert!(alone(DepthAttachment {
        clear_depth: 2.0,
        ..depth_load(1)
    })
    .is_ok());
    assert_eq!(
        alone(depth_load(3)).map(|planned| planned.depth),
        Ok(Some((
            LOAD,
            Some(Ops {
                load: vk::AttachmentLoadOp::DONT_CARE,
                store: vk::AttachmentStoreOp::DONT_CARE,
            })
        )))
    );
}

#[test]
fn layers_are_the_fewest_and_overlap_is_per_mip_and_layer() {
    let array = |index, base_layer, layer_count| {
        let mut found = color(index, 16);
        found.desc = found.desc.with_layers(6).with_mips(2);
        found.view = TextureViewDesc {
            dimension: TextureViewDimension::D2Array,
            base_layer,
            layer_count,
            ..found.view
        };
        found
    };
    let mut other_mip = array(0, 0, 6);
    other_mip.view.base_mip = 1;
    let views = [
        array(0, 0, 4),
        array(0, 4, 2),
        array(0, 3, 2),
        other_mip,
        color(1, 16),
    ];
    let check = |indices: &[u32]| {
        let colors: Vec<_> = indices
            .iter()
            .map(|&i| ColorAttachment::load(view(i)))
            .collect();
        plan(
            &RenderPassDesc::color(&colors).in_area(Rect::new(0, 0, 8, 8)),
            &views,
        )
    };
    assert_eq!(check(&[0, 1]).map(|planned| planned.layers), Ok(2));
    assert_eq!(check(&[0, 4]).map(|planned| planned.layers), Ok(1));
    assert_eq!(check(&[0, 3]).map(|planned| planned.layers), Ok(4));
    assert_eq!(
        check(&[1, 2]),
        invalid("render pass attaches a subresource twice")
    );
    let mut limited = caps();
    limited.max_framebuffer[2] = 3;
    let colors = [ColorAttachment::load(view(0))];
    assert_eq!(
        pass_plan(&RenderPassDesc::color(&colors), &limited, lookup(&views)),
        unsupported("attachment exceeds the framebuffer limits")
    );
}

#[test]
fn a_clear_covers_the_whole_view_outside_a_pass() {
    let caps = caps();
    let mut array = color(0, 16);
    array.desc = array.desc.with_layers(3).with_mips(3);
    array.view = TextureViewDesc {
        dimension: TextureViewDimension::D2Array,
        layer_count: 3,
        ..array.view.with_mips(2, 1)
    };
    assert_eq!(
        check_clear(&array, Clear::Color([0.0; 4]), None, &caps),
        Ok(ClearPlan {
            width: 4,
            height: 4,
            layers: 3,
            stencil: false,
            within: Within::Instance,
        })
    );
    let stencil = depth(1, 8, Format::D32FloatS8Uint);
    assert_eq!(
        check_clear(&stencil, Clear::Depth(1.0, 7), None, &caps).map(|plan| plan.stencil),
        Ok(true)
    );
    let plain = depth(2, 8, Format::D16Unorm);
    assert_eq!(
        check_clear(&plain, Clear::Depth(0.0, 7), None, &caps).map(|plan| plan.stencil),
        Ok(false)
    );
}

/// The pass of `desc` over `views`, as an open list holds it.
fn open(desc: &RenderPassDesc<'_>, views: &[Attached]) -> Pass {
    plan(desc, views).unwrap().pass
}

#[test]
fn a_clear_inside_a_pass_names_the_colour_attachment_it_clears() {
    // (#184) The index is the attachment's place in the pass, not its
    // texture's or view's: colours 2, 0, 1 are attachments 0, 1, 2.
    let caps = caps();
    let views = [
        color(0, 16),
        color(1, 16),
        color(2, 16),
        depth(3, 16, Format::D32Float),
    ];
    let colors = [
        ColorAttachment::load(view(2)),
        ColorAttachment::clear(view(0), [0.5; 4]),
        ColorAttachment::load(view(1)),
    ];
    let desc = RenderPassDesc::color(&colors);
    let pass = open(&desc, &views);
    let clear = |at: usize| {
        check_clear(
            &views[at],
            Clear::Color([1.0, 0.0, 0.0, 1.0]),
            Some(&pass),
            &caps,
        )
    };
    let planned = |index| {
        Ok(ClearPlan {
            width: 16,
            height: 16,
            layers: 1,
            stencil: false,
            within: Within::Color(index),
        })
    };
    assert_eq!(clear(2), planned(0));
    assert_eq!(clear(0), planned(1));
    assert_eq!(clear(1), planned(2));
    // The depth plane is not a colour attachment of this pass, whatever its
    // colour-looking index says.
    assert_eq!(
        check_clear(&views[3], Clear::Depth(1.0, 0), Some(&pass), &caps),
        unsupported("clear of a view the pass does not attach")
    );
    // Another view of an attachment's subresource and format is the same
    // attachment.
    let mut twin = views[1];
    twin.view.dimension = TextureViewDimension::D2Array;
    assert_eq!(
        check_clear(&twin, Clear::Color([0.0; 4]), Some(&pass), &caps),
        planned(2)
    );
}

#[test]
fn a_clear_inside_a_pass_names_the_depth_attachment_and_its_planes() {
    let caps = caps();
    let views = [color(0, 8), depth(1, 8, Format::D32FloatS8Uint)];
    let colors = [ColorAttachment::load(view(0))];
    let desc = RenderPassDesc::color(&colors).with_depth(depth_load(1));
    let pass = open(&desc, &views);
    assert_eq!(pass.attachments.depth, Some(slot(&views[1])));
    // Both planes of a stencil format, through the one attachment.
    assert_eq!(
        check_clear(&views[1], Clear::Depth(0.25, 9), Some(&pass), &caps),
        Ok(ClearPlan {
            width: 8,
            height: 8,
            layers: 1,
            stencil: true,
            within: Within::Depth,
        })
    );
    // A depth-only format clears the depth plane alone.
    let views = [depth(0, 8, Format::D16Unorm)];
    let desc = RenderPassDesc::color(&[]).with_depth(depth_load(0));
    let pass = open(&desc, &views);
    assert_eq!(
        check_clear(&views[0], Clear::Depth(0.0, 0), Some(&pass), &caps)
            .map(|plan| (plan.within, plan.stencil)),
        Ok((Within::Depth, false))
    );
    // A depth clear of a colour attachment's view is the view row, not a
    // colour clear by another name.
    let views = [color(0, 8)];
    let colors = [ColorAttachment::load(view(0))];
    let pass = open(&RenderPassDesc::color(&colors), &views);
    assert_eq!(
        check_clear(&views[0], Clear::Depth(0.0, 0), Some(&pass), &caps),
        invalid("depth view is not depth")
    );
    // A pass with no depth attachment has nothing to clear.
    let depth_view = depth(1, 8, Format::D32Float);
    assert_eq!(
        check_clear(&depth_view, Clear::Depth(0.0, 0), Some(&pass), &caps),
        unsupported("clear of a view the pass does not attach")
    );
}

#[test]
fn a_clear_inside_a_pass_covers_the_view_or_is_refused_by_name() {
    let caps = caps();
    let colour = Clear::Color([0.0; 4]);
    let views = [color(0, 16), depth(1, 16, Format::D32Float)];
    let colors = [ColorAttachment::load(view(0))];
    let desc = RenderPassDesc::color(&colors).with_depth(depth_load(1));

    // A render area smaller than the view would clear a corner of it.
    let corner = open(&desc.in_area(Rect::new(0, 0, 8, 8)), &views);
    let larger = unsupported("clear larger than the render area");
    assert_eq!(check_clear(&views[0], colour, Some(&corner), &caps), larger);
    assert_eq!(
        check_clear(&views[1], Clear::Depth(0.0, 0), Some(&corner), &caps),
        larger
    );
    // One pixel short on either edge is still short, and the offset area is
    // not the view's origin.
    for area in [
        Rect::new(0, 0, 15, 16),
        Rect::new(0, 0, 16, 15),
        Rect::new(1, 0, 15, 16),
        Rect::new(0, 1, 16, 15),
    ] {
        let pass = open(&desc.in_area(area), &views);
        assert_eq!(check_clear(&views[0], colour, Some(&pass), &caps), larger);
    }
    // The whole mip, stated or implied, is the view.
    for area in [None, Some(Rect::new(0, 0, 16, 16))] {
        let desc = RenderPassDesc {
            area,
            ..desc.clone()
        };
        let pass = open(&desc, &views);
        assert_eq!(
            check_clear(&views[0], colour, Some(&pass), &caps).map(|plan| (
                plan.width,
                plan.height,
                plan.layers
            )),
            Ok((16, 16, 1))
        );
    }

    // A mip view: the area is measured at that mip.
    let mut mip1 = color(2, 16);
    mip1.desc = mip1.desc.with_mips(2);
    mip1.view = mip1.view.with_mips(1, 1);
    let pass = open(
        &RenderPassDesc::color(&[ColorAttachment::load(view(0))]),
        &[mip1],
    );
    assert_eq!(
        check_clear(&mip1, colour, Some(&pass), &caps).map(|plan| (plan.width, plan.height)),
        Ok((8, 8))
    );

    // An array view in a pass whose layers are cut short by another
    // attachment: the clear would miss the upper layers.
    let mut array = color(3, 8);
    array.desc = array.desc.with_layers(3);
    array.view = TextureViewDesc {
        dimension: TextureViewDimension::D2Array,
        layer_count: 3,
        ..array.view
    };
    let mut single = color(4, 8);
    single.desc = single.desc.with_layers(1);
    let colors = [
        ColorAttachment::load(view(0)),
        ColorAttachment::load(view(1)),
    ];
    let desc = RenderPassDesc::color(&colors);
    let views = [array, single];
    let cut = open(&desc, &views);
    assert_eq!(cut.attachments.layers, 1);
    assert_eq!(check_clear(&array, colour, Some(&cut), &caps), larger);
    assert_eq!(
        check_clear(&single, colour, Some(&cut), &caps).map(|plan| plan.layers),
        Ok(1)
    );
    let whole = open(&RenderPassDesc::color(&colors[..1]), &views);
    assert_eq!(
        check_clear(&array, colour, Some(&whole), &caps).map(|plan| plan.layers),
        Ok(3)
    );
}

#[test]
fn a_clear_inside_a_pass_matches_only_the_attachment_it_names() {
    let caps = caps();
    let colour = Clear::Color([0.0; 4]);
    let views = [color(0, 16), color(1, 16)];
    let colors = [ColorAttachment::load(view(0))];
    let pass = open(&RenderPassDesc::color(&colors), &views);
    let not_attached = unsupported("clear of a view the pass does not attach");
    // Another texture of the same shape.
    assert_eq!(
        check_clear(&views[1], colour, Some(&pass), &caps),
        not_attached
    );
    // The same texture and mip through another format (a sRGB view of a
    // linear attachment would reinterpret the clear value).
    let mut srgb = views[0];
    srgb.view.format = Format::R8G8B8A8UnormSrgb;
    assert_eq!(check_clear(&srgb, colour, Some(&pass), &caps), not_attached);
    // The same texture at another mip or layer.
    let mut next_mip = views[0];
    next_mip.desc = next_mip.desc.with_mips(2);
    next_mip.view = next_mip.view.with_mips(1, 1);
    assert_eq!(
        check_clear(&next_mip, colour, Some(&pass), &caps),
        not_attached
    );
    let mut layer = views[0];
    layer.desc = layer.desc.with_layers(2);
    layer.view.base_layer = 1;
    assert_eq!(
        check_clear(&layer, colour, Some(&pass), &caps),
        not_attached
    );
    // The attachment itself.
    assert_eq!(
        check_clear(&views[0], colour, Some(&pass), &caps).map(|plan| plan.within),
        Ok(Within::Color(0))
    );
}

#[test]
fn clear_rows_follow_mocks_order_then_vulkans() {
    let caps = caps();
    let check =
        |found: &Attached, clear, pass: Option<&Pass>| check_clear(found, clear, pass, &caps);
    // A pass that attaches none of the views below.
    let other = [color(9, 16)];
    let others = [ColorAttachment::load(view(0))];
    let unrelated = open(&RenderPassDesc::color(&others), &other);
    let in_pass = Some(&unrelated);
    let target = color(0, 16);
    let mut sampled = color(1, 16);
    sampled.desc.usage = TextureUsage::SAMPLED;
    let depth_view = depth(2, 16, Format::D32Float);
    let mut sampled_depth = depth(3, 16, Format::D32Float);
    sampled_depth.desc.usage = TextureUsage::SAMPLED;
    let colour = Clear::Color([1.0; 4]);
    let depth_clear = Clear::Depth(0.5, 0);

    assert_eq!(
        check(&depth_view, colour, None),
        invalid("render target view is not colour")
    );
    assert_eq!(
        check(&sampled, colour, in_pass),
        invalid("colour attachment is not a render target")
    );
    assert_eq!(
        check(&target, depth_clear, None),
        invalid("depth view is not depth")
    );
    assert_eq!(
        check(&sampled_depth, depth_clear, in_pass),
        invalid("depth attachment is not a depth target")
    );
    // Inside a pass the view rows and Vulkan's value rows come first, and
    // then the pass names the attachment (#184): a view the pass does not
    // attach is refused by name, not by "inside a render pass".
    assert_eq!(
        check(&target, colour, in_pass),
        unsupported("clear of a view the pass does not attach")
    );
    assert_eq!(
        check(&depth_view, depth_clear, in_pass),
        unsupported("clear of a view the pass does not attach")
    );
    assert_eq!(
        check(&depth_view, Clear::Depth(2.0, 0), in_pass),
        invalid("depth clear outside 0..=1")
    );
    // (RFC 0011 section 4.3) An integer target clears like any other: outside
    // a pass it is its own instance, and inside one it must be an attachment.
    for format in [Format::R32Uint, Format::R16Uint, Format::R8Uint] {
        let uint = attached(4, (4, 4), format, TARGET, COLOR);
        assert!(check(&uint, colour, None).is_ok(), "{format:?}");
        assert_eq!(
            check(&uint, colour, in_pass),
            unsupported("clear of a view the pass does not attach"),
            "{format:?}"
        );
    }
    assert_eq!(
        check(&depth_view, Clear::Depth(1.5, 0), None),
        invalid("depth clear outside 0..=1")
    );
    let mut depth_only = depth(5, 16, Format::D24UnormS8Uint);
    depth_only.view.aspect = TextureAspect::Depth;
    assert_eq!(
        check(&depth_only, depth_clear, None),
        unsupported("depth-only attachment of a depth/stencil format")
    );
    assert_eq!(
        check(&depth_only, depth_clear, in_pass),
        unsupported("depth-only attachment of a depth/stencil format")
    );
    let mut volume = color(6, 16);
    volume.view.dimension = TextureViewDimension::D3;
    assert_eq!(
        check(&volume, colour, None),
        unsupported("attachment view shape")
    );
    assert_eq!(
        check(&volume, colour, in_pass),
        unsupported("attachment view shape")
    );
}

#[test]
fn viewports_map_as_given_inside_the_device_bounds() {
    let caps = caps();
    let full = Viewport::new(0.0, 0.0, 16.0, 16.0);
    assert_eq!(
        vk_viewports(&[full], &caps).map(|v| (v[0].x, v[0].y, v[0].width, v[0].height)),
        Ok((0.0, 0.0, 16.0, 16.0))
    );
    assert_eq!(vk_viewports(&[], &caps).map(|v| v.len()), Ok(0));
    let refusal = |viewport: Viewport| vk_viewports(&[full, viewport], &caps).err();
    // The mock's row first, for any viewport in the slice.
    assert_eq!(
        refusal(Viewport::new(0.0, 0.0, 0.0, 16.0)),
        Some(GpuError::InvalidArgument("empty viewport"))
    );
    assert_eq!(
        refusal(Viewport {
            max_depth: 2.0,
            ..Viewport::new(0.0, 0.0, 16.0, -1.0)
        }),
        Some(GpuError::InvalidArgument("empty viewport"))
    );
    assert_eq!(
        refusal(Viewport::new(0.0, 0.0, f32::NAN, 16.0)),
        Some(GpuError::Unsupported("viewport bounds"))
    );
    assert_eq!(refusal(Viewport::new(-32768.0, 0.0, 16384.0, 16.0)), None);
    assert_eq!(
        refusal(Viewport::new(-32769.0, 0.0, 16.0, 16.0)),
        Some(GpuError::Unsupported("viewport bounds"))
    );
    assert_eq!(
        refusal(Viewport::new(32760.0, 0.0, 16.0, 16.0)),
        Some(GpuError::Unsupported("viewport bounds"))
    );
    assert_eq!(
        refusal(Viewport::new(0.0, 0.0, 16385.0, 16.0)),
        Some(GpuError::Unsupported("viewport bounds"))
    );
    for (min_depth, max_depth) in [(-0.5, 1.0), (0.0, 1.5)] {
        assert_eq!(
            refusal(Viewport {
                min_depth,
                max_depth,
                ..full
            }),
            Some(GpuError::Unsupported("viewport depth range"))
        );
    }
    // A reversed range is Vulkan's to take.
    assert_eq!(
        refusal(Viewport {
            min_depth: 1.0,
            max_depth: 0.0,
            ..full
        }),
        None
    );
    let one = DrawCaps {
        max_viewports: 1,
        ..caps
    };
    assert_eq!(
        vk_viewports(&[full, full], &one).err(),
        Some(GpuError::Unsupported("viewport count"))
    );
    assert_eq!(vk_viewports(&[full], &one).map(|v| v.len()), Ok(1));
}

#[test]
fn scissors_clamp_a_negative_origin_and_hold_to_two_to_the_31() {
    let caps = caps();
    let rect = |s: ScissorRect| {
        vk_scissors(&[s], &caps).map(|r| {
            (
                r[0].offset.x,
                r[0].offset.y,
                r[0].extent.width,
                r[0].extent.height,
            )
        })
    };
    assert_eq!(rect(ScissorRect::new(10, 10, 4, 3)), Ok((10, 10, 4, 3)));
    // The pixels of x -4..2 that exist are 0..2.
    assert_eq!(rect(ScissorRect::new(-4, 14, 6, 2)), Ok((0, 14, 2, 2)));
    // Wholly left of the target: no pixel.
    assert_eq!(rect(ScissorRect::new(-10, 0, 5, 1)), Ok((0, 0, 0, 1)));
    assert_eq!(rect(ScissorRect::new(-10, -3, 10, 3)), Ok((0, 0, 0, 0)));
    assert_eq!(
        rect(ScissorRect::new(i32::MAX - 1, 0, 1, 1)),
        Ok((i32::MAX - 1, 0, 1, 1))
    );
    assert_eq!(
        rect(ScissorRect::new(i32::MAX, 0, 1, 1)),
        unsupported("scissor bounds")
    );
    assert_eq!(
        rect(ScissorRect::new(0, 1, 1, i32::MAX as u32)),
        unsupported("scissor bounds")
    );
    assert_eq!(
        rect(ScissorRect::new(i32::MIN, 0, u32::MAX, 1)),
        Ok((0, 0, i32::MAX as u32, 1))
    );
    assert_eq!(rect(ScissorRect::new(0, 0, 0, 1)), invalid("empty scissor"));
    assert_eq!(vk_scissors(&[], &caps).map(|r| r.len()), Ok(0));
    let one = DrawCaps {
        max_viewports: 1,
        ..caps
    };
    let full = ScissorRect::new(0, 0, 16, 16);
    assert_eq!(
        vk_scissors(&[full, full], &one),
        unsupported("scissor count")
    );
    // The mock's row beats the count.
    assert_eq!(
        vk_scissors(&[full, ScissorRect::new(0, 0, 1, 0)], &one),
        invalid("empty scissor")
    );
}

fn buffers(id: BufferId) -> GpuResult<BufferDesc> {
    match (id.index(), id.generation()) {
        (0, 0) => Ok(BufferDesc::new(144, BufferUsage::VERTEX)),
        (1, 0) => Ok(BufferDesc::new(20, BufferUsage::INDEX)),
        (2, 0) => Ok(BufferDesc::new(64, BufferUsage::STAGING)),
        _ => Err(GpuError::InvalidHandle),
    }
}

fn buffer(index: u32) -> BufferId {
    BufferId::new(index, 0)
}

fn vertices(stride: u32) -> VertexBufferView {
    VertexBufferView {
        buffer: buffer(0),
        offset: 0,
        stride,
        size: 144,
    }
}

#[test]
fn vertex_buffers_follow_mocks_rows_then_the_stride_limit() {
    let check = |first: u32, views: &[VertexBufferView]| {
        check_vertex_buffers(first, views, 8, 2048, 1, buffers)
    };
    assert_eq!(check(7, &[vertices(12)]), Ok(()));
    assert_eq!(check(8, &[vertices(12)]), Err(GpuError::OutOfRange));
    assert_eq!(check(7, &[vertices(12); 2]), Err(GpuError::OutOfRange));
    assert_eq!(check(u32::MAX, &[vertices(12)]), Err(GpuError::OutOfRange));
    // No view binds nothing, from any slot.
    assert_eq!(check(u32::MAX, &[]), Ok(()));
    let stale = VertexBufferView {
        buffer: BufferId::new(0, 1),
        ..vertices(12)
    };
    assert_eq!(check(0, &[stale]), Err(GpuError::InvalidHandle));
    let staging = VertexBufferView {
        buffer: buffer(2),
        size: 64,
        ..vertices(12)
    };
    assert_eq!(
        check(0, &[staging]),
        invalid("vertex buffer is missing vertex usage")
    );
    assert_eq!(check(0, &[vertices(0)]), Err(GpuError::OutOfRange));
    let window = |offset, size| VertexBufferView {
        offset,
        size,
        ..vertices(12)
    };
    assert_eq!(check(0, &[window(140, 4)]), Ok(()));
    assert_eq!(check(0, &[window(144, 0)]), Ok(()));
    assert_eq!(check(0, &[window(140, 5)]), Err(GpuError::OutOfRange));
    assert_eq!(check(0, &[window(u64::MAX, 2)]), Err(GpuError::OutOfRange));
    assert_eq!(check(0, &[vertices(2048)]), Ok(()));
    assert_eq!(check(0, &[vertices(2049)]), unsupported("vertex stride"));
    // Every view's mock rows run before the stride limit.
    assert_eq!(
        check(0, &[vertices(4096), vertices(0)]),
        Err(GpuError::OutOfRange)
    );
}

#[test]
fn an_index_buffer_is_checked_offset_first() {
    let view = |buffer, offset, size, format| IndexBufferView {
        buffer,
        offset,
        size,
        format,
    };
    let check = |view: IndexBufferView| check_index_buffer(&view, buffers);
    assert_eq!(check(view(buffer(1), 2, 18, IndexFormat::Uint16)), Ok(()));
    // Alignment before the lookup, as the mock does.
    assert_eq!(
        check(view(BufferId::new(9, 0), 1, 2, IndexFormat::Uint16)),
        invalid("index buffer offset is not aligned")
    );
    assert_eq!(
        check(view(buffer(1), 2, 4, IndexFormat::Uint32)),
        invalid("index buffer offset is not aligned")
    );
    assert_eq!(
        check(view(BufferId::new(9, 0), 0, 2, IndexFormat::Uint16)),
        Err(GpuError::InvalidHandle)
    );
    assert_eq!(
        check(view(buffer(0), 0, 2, IndexFormat::Uint16)),
        invalid("index buffer is missing index usage")
    );
    assert_eq!(check(view(buffer(1), 20, 0, IndexFormat::Uint16)), Ok(()));
    assert_eq!(
        check(view(buffer(1), 16, 8, IndexFormat::Uint32)),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(index_type(IndexFormat::Uint16), vk::IndexType::UINT16);
    assert_eq!(index_type(IndexFormat::Uint32), vk::IndexType::UINT32);
}

#[test]
fn vertex_bindings_last_per_slot() {
    let mut state = DrawState::default();
    let mut bind = |first, views: &[VertexBufferView]| state.set_vertex_buffers(first, views, 8);
    assert_eq!(bind(2, &[vertices(12), vertices(16)]), Ok(()));
    assert_eq!(bind(0, &[vertices(20)]), Ok(()));
    assert_eq!(bind(3, &[]), Ok(()));
    let binding = |stride| {
        Some(VertexBinding {
            buffer: buffer(0),
            offset: 0,
            size: 144,
            stride,
        })
    };
    assert_eq!(state.vertex, [binding(20), None, binding(12), binding(16)]);
}

#[test]
fn an_empty_or_out_of_range_binding_never_grows_the_slots() {
    let mut state = DrawState::default();
    // No view binds nothing, from the last slot a u32 names, whatever the
    // limit.
    assert_eq!(state.set_vertex_buffers(u32::MAX, &[], 8), Ok(()));
    assert_eq!(state.set_vertex_buffers(u32::MAX, &[], u32::MAX), Ok(()));
    // A huge first slot, a wrapping range and one slot past the limit are
    // refused before anything is allocated.
    let refused: [(u32, &[VertexBufferView], u32); 5] = [
        (u32::MAX, &[vertices(12)], u32::MAX),
        (u32::MAX - 1, &[vertices(12), vertices(12)], u32::MAX),
        (1 << 30, &[vertices(12)], 8),
        (8, &[vertices(12)], 8),
        (7, &[vertices(12), vertices(12)], 8),
    ];
    for (first, views, max_slots) in refused {
        assert_eq!(
            state.set_vertex_buffers(first, views, max_slots),
            Err(GpuError::OutOfRange)
        );
    }
    assert!(state.vertex.is_empty());
    assert_eq!(state.vertex.capacity(), 0);
    // The last slot under the limit binds.
    assert_eq!(state.set_vertex_buffers(7, &[vertices(12)], 8), Ok(()));
    assert_eq!(state.vertex.len(), 8);
}

/// One slot-0 read spanning `span` bytes with 4-byte stride alignment and
/// valid `VertexBufferView.offset % 4` bitmask `valid_offsets`.
fn read(span: u32, valid_offsets: u8) -> VertexRead {
    VertexRead {
        slot: 0,
        span,
        stride_align: 4,
        valid_offsets,
    }
}

fn outputs() -> Outputs {
    Outputs {
        colors: vec![Some(Format::R8G8B8A8Unorm)],
        depth: Some(Format::D32Float),
        writes_depth: false,
        writes_stencil: false,
        samples: 1,
        reads: vec![read(12, 1)],
    }
}

fn layout(fields: Vec<Field>) -> Arc<RootLayout> {
    Arc::new(RootLayout {
        fields,
        sampler_table: None,
        dwords: 4,
    })
}

fn graphics_bound(fields: Vec<Field>) -> Bound {
    Bound {
        pipeline: BoundPipeline::Graphics(GraphicsPipelineId::new(0, 0)),
        signature: RootSignatureId::new(0, 0),
        layout: layout(fields),
        tables: 0,
        heaps: Default::default(),
    }
}

/// `bound` once `set_descriptor_table` wrote the table parameters whose bits
/// `tables` holds.
fn with_tables(bound: &Bound, tables: u64) -> Bound {
    Bound {
        tables,
        ..bound.clone()
    }
}

fn constants_only() -> Vec<Field> {
    vec![Field::Constants { at: 0, count: 4 }]
}

fn table() -> Vec<Field> {
    vec![Field::Table {
        at: 0,
        ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
    }]
}

/// A list inside a pass that matches [`outputs`], with a viewport, a
/// scissor, slot 0 bound and the index buffer's nine indices bound.
fn ready() -> DrawState {
    let mut state = DrawState {
        pass: Some(Pass {
            colors: vec![Some(Format::R8G8B8A8Unorm)],
            depth: Some(Format::D32Float),
            depth_read_only: false,
            stencil_read_only: false,
            samples: 1,
            attachments: Attachments::default(),
        }),
        viewports: 1,
        scissors: 1,
        index: Some(IndexBufferView::whole(buffer(1), 18, IndexFormat::Uint16)),
        ..DrawState::default()
    };
    state.set_vertex_buffers(0, &[vertices(12)], 8).unwrap();
    state
}

fn quad() -> DrawIndexedArgs {
    DrawIndexedArgs {
        first_index: 3,
        base_vertex: 8,
        ..DrawIndexedArgs::new(6)
    }
}

/// `check_draw` with the pipeline [`outputs`] (or `target`) and caps `caps`.
fn draw_with(
    state: &DrawState,
    bound: Option<&Bound>,
    target: &Outputs,
    texture_set: bool,
    draw: Draw,
    caps: &DrawCaps,
) -> GpuResult<DrawPlan> {
    let pipeline = |id: GraphicsPipelineId| {
        if id.generation() != 0 {
            return Err(GpuError::InvalidHandle);
        }
        Ok(Target {
            outputs: target,
            texture_set,
            mesh: false,
        })
    };
    check_draw(state, bound, pipeline, draw, caps, buffers)
}

#[test]
fn a_ready_draw_binds_only_the_slots_its_pipeline_reads() {
    let (caps, outputs) = (caps(), outputs());
    let bound = graphics_bound(constants_only());
    let mut state = ready();
    state.set_vertex_buffers(3, &[vertices(48)], 8).unwrap();
    let draw = |draw| draw_with(&state, Some(&bound), &outputs, false, draw, &caps);
    let binding = VertexBinding {
        buffer: buffer(0),
        offset: 0,
        size: 144,
        stride: 12,
    };
    assert_eq!(
        draw(Draw::Plain(DrawArgs::new(3))),
        Ok(DrawPlan {
            vertex: vec![(0, binding)],
            index: None,
            texture_set: false,
        })
    );
    // The last index the view holds.
    assert_eq!(
        draw(Draw::Indexed(quad())),
        Ok(DrawPlan {
            vertex: vec![(0, binding)],
            index: state.index,
            texture_set: false,
        })
    );
    // A pipeline that reads no vertex buffer binds none.
    let none = Outputs {
        reads: Vec::new(),
        ..outputs.clone()
    };
    assert_eq!(
        draw_with(
            &state,
            Some(&bound),
            &none,
            false,
            Draw::Plain(DrawArgs::new(3)),
            &caps
        )
        .map(|plan| plan.vertex),
        Ok(vec![])
    );
}

#[test]
fn draw_rows_follow_mocks_order() {
    let (caps, outputs) = (caps(), outputs());
    let bound = graphics_bound(constants_only());
    let plain = Draw::Plain(DrawArgs::new(3));
    let check = |state: &DrawState, bound: Option<&Bound>, draw| {
        draw_with(state, bound, &outputs, false, draw, &caps)
    };
    let outside = DrawState {
        pass: None,
        ..ready()
    };
    assert_eq!(
        check(&outside, None, plain),
        invalid("draw needs an active render pass")
    );
    assert_eq!(
        check(&ready(), None, plain),
        invalid("draw needs a bound pipeline")
    );
    let compute = Bound {
        pipeline: BoundPipeline::Compute(ComputePipelineId::new(0, 0)),
        ..bound.clone()
    };
    assert_eq!(
        check(&ready(), Some(&compute), plain),
        invalid("draw needs a bound pipeline")
    );
    let stale = Bound {
        pipeline: BoundPipeline::Graphics(GraphicsPipelineId::new(0, 1)),
        ..bound.clone()
    };
    assert_eq!(
        check(&ready(), Some(&stale), plain),
        Err(GpuError::InvalidHandle)
    );
    let mut four_samples = ready();
    if let Some(pass) = &mut four_samples.pass {
        pass.samples = 4;
    }
    assert_eq!(
        check(&four_samples, Some(&bound), plain),
        invalid("draw sample count does not match the pass")
    );
    let mut colour_only = ready();
    if let Some(pass) = &mut colour_only.pass {
        pass.depth = None;
    }
    assert_eq!(
        check(&colour_only, Some(&bound), plain),
        invalid("draw attachments do not match the pipeline")
    );
    let mut srgb = ready();
    if let Some(pass) = &mut srgb.pass {
        pass.colors = vec![Some(Format::R8G8B8A8UnormSrgb)];
    }
    assert_eq!(
        check(&srgb, Some(&bound), plain),
        invalid("draw attachments do not match the pipeline")
    );
    for args in [
        DrawArgs::new(0),
        DrawArgs {
            instance_count: 0,
            ..DrawArgs::new(3)
        },
    ] {
        assert_eq!(
            check(&ready(), Some(&bound), Draw::Plain(args)),
            invalid("zero draw")
        );
    }
    // The mock's zero row comes before VkHost's viewport row.
    let bare = DrawState {
        viewports: 0,
        ..ready()
    };
    assert_eq!(
        check(&bare, Some(&bound), Draw::Plain(DrawArgs::new(0))),
        invalid("zero draw")
    );
}

#[test]
fn indexed_draws_are_bounded_by_the_bound_view() {
    let (caps, outputs) = (caps(), outputs());
    let bound = graphics_bound(constants_only());
    let check = |state: &DrawState, args| {
        draw_with(
            state,
            Some(&bound),
            &outputs,
            false,
            Draw::Indexed(args),
            &caps,
        )
    };
    for args in [
        DrawIndexedArgs::new(0),
        DrawIndexedArgs {
            instance_count: 0,
            ..quad()
        },
    ] {
        assert_eq!(check(&ready(), args), invalid("zero indexed draw"));
    }
    let unbound = DrawState {
        index: None,
        ..ready()
    };
    assert_eq!(check(&unbound, quad()), invalid("no index buffer bound"));
    let dead = DrawState {
        index: Some(IndexBufferView::whole(
            BufferId::new(1, 1),
            18,
            IndexFormat::Uint16,
        )),
        ..ready()
    };
    assert_eq!(check(&dead, quad()), Err(GpuError::InvalidHandle));
    // The view holds nine indices: 3 + 6 ends at its last, 4 + 6 one past.
    assert!(check(&ready(), quad()).is_ok());
    assert_eq!(
        check(
            &ready(),
            DrawIndexedArgs {
                first_index: 4,
                ..quad()
            }
        ),
        invalid("indexed draw exceeds the bound index buffer")
    );
    assert_eq!(
        check(
            &ready(),
            DrawIndexedArgs {
                first_index: u32::MAX,
                ..quad()
            }
        ),
        Err(GpuError::OutOfRange)
    );
    // A size that is not whole indices holds only the whole ones.
    let odd = DrawState {
        index: Some(IndexBufferView::whole(buffer(1), 19, IndexFormat::Uint16)),
        ..ready()
    };
    assert!(check(&odd, quad()).is_ok());
    let empty = DrawState {
        index: Some(IndexBufferView {
            offset: 20,
            ..IndexBufferView::whole(buffer(1), 0, IndexFormat::Uint16)
        }),
        ..ready()
    };
    assert_eq!(
        check(&empty, DrawIndexedArgs::new(1)),
        invalid("indexed draw exceeds the bound index buffer")
    );
}

#[test]
fn draw_rows_then_need_every_table_a_viewport_and_every_slot_read() {
    let (caps, outputs) = (caps(), outputs());
    let plain = Draw::Plain(DrawArgs::new(3));
    let bound = graphics_bound(constants_only());
    let check = |state: &DrawState| draw_with(state, Some(&bound), &outputs, false, plain, &caps);
    // (#177) A table no binding wrote is refused, never read at address 0,
    // even when the pipeline also declares RFC 0005's set.
    let with_table = graphics_bound(table());
    for texture_set in [false, true] {
        assert_eq!(
            draw_with(
                &ready(),
                Some(&with_table),
                &outputs,
                texture_set,
                plain,
                &caps
            ),
            Err(UNBOUND_TABLE)
        );
    }
    // Once the table is written the draw runs the same rows as a signature
    // without one, and plans the same bindings.
    let written = with_tables(&with_table, 1);
    assert_eq!(
        draw_with(&ready(), Some(&written), &outputs, true, plain, &caps),
        Ok(DrawPlan {
            texture_set: true,
            ..check(&ready()).unwrap()
        })
    );
    // A bit for another parameter does not count for this one.
    assert_eq!(
        draw_with(
            &ready(),
            Some(&with_tables(&with_table, 2)),
            &outputs,
            false,
            plain,
            &caps
        ),
        Err(UNBOUND_TABLE)
    );
    // (#168) RFC 0005's set is not refused: the plan binds it, and every
    // other row still applies.
    let textured = draw_with(&ready(), Some(&bound), &outputs, true, plain, &caps);
    assert_eq!(
        textured,
        Ok(DrawPlan {
            texture_set: true,
            ..check(&ready()).unwrap()
        })
    );
    let bare = DrawState {
        viewports: 0,
        ..ready()
    };
    assert_eq!(
        draw_with(&bare, Some(&bound), &outputs, true, plain, &caps),
        unsupported("draw without a viewport and scissor")
    );
    // The heap row follows the mock's rows.
    assert_eq!(
        draw_with(
            &ready(),
            Some(&with_table),
            &outputs,
            true,
            Draw::Plain(DrawArgs::new(0)),
            &caps
        ),
        invalid("zero draw")
    );
    for (viewports, scissors) in [(0, 1), (1, 0), (0, 0)] {
        let state = DrawState {
            viewports,
            scissors,
            ..ready()
        };
        assert_eq!(
            check(&state),
            unsupported("draw without a viewport and scissor")
        );
    }
    let state = DrawState {
        viewports: 2,
        scissors: 1,
        ..ready()
    };
    assert_eq!(
        check(&state),
        unsupported("viewport and scissor counts differ")
    );
    let fragile = DrawCaps {
        robust_vertex_fetch: false,
        ..caps
    };
    assert_eq!(
        draw_with(&ready(), Some(&bound), &outputs, false, plain, &fragile),
        unsupported("vertex input without robust buffer access")
    );
    let none = Outputs {
        reads: Vec::new(),
        ..outputs.clone()
    };
    assert!(draw_with(&ready(), Some(&bound), &none, false, plain, &fragile).is_ok());
    let unbound = DrawState {
        vertex: Vec::new(),
        ..ready()
    };
    assert_eq!(
        check(&unbound),
        invalid("draw reads an unbound vertex buffer slot")
    );
    let bound_to = |view: VertexBufferView| {
        let mut state = ready();
        state.set_vertex_buffers(0, &[view], 8).unwrap();
        state
    };
    let dead = bound_to(VertexBufferView {
        buffer: BufferId::new(0, 1),
        ..vertices(12)
    });
    assert_eq!(check(&dead), Err(GpuError::InvalidHandle));
    let empty = bound_to(VertexBufferView {
        offset: 144,
        size: 0,
        ..vertices(12)
    });
    assert_eq!(check(&empty), unsupported("empty vertex buffer view"));
    let narrow = bound_to(vertices(11));
    assert_eq!(
        check(&narrow),
        unsupported("vertex stride below the attributes")
    );
}

#[test]
fn every_vertex_fetch_lands_on_a_component_boundary() {
    let caps = caps();
    let bound = graphics_bound(constants_only());
    let check = |reads: &[VertexRead], view: VertexBufferView| {
        let mut state = ready();
        state.set_vertex_buffers(0, &[view], 8).unwrap();
        let outputs = Outputs {
            reads: reads.to_vec(),
            ..outputs()
        };
        let plain = Draw::Plain(DrawArgs::new(3));
        draw_with(&state, Some(&bound), &outputs, false, plain, &caps).map(|_| ())
    };
    let at = |offset: u64, stride| VertexBufferView {
        offset,
        size: 144 - offset,
        ..vertices(stride)
    };
    const MISALIGNED: GpuResult<()> = Err(GpuError::Unsupported("vertex fetch alignment"));
    // A position at attribute offset 0: the view offset and the stride must
    // both be multiples of 4.
    let position = [read(12, 1)];
    for (offset, stride) in [(0, 12), (4, 12), (8, 16), (0, 2048)] {
        assert_eq!(check(&position, at(offset, stride)), Ok(()));
    }
    for (offset, stride) in [(1, 12), (2, 12), (3, 12), (0, 13), (0, 14), (4, 15)] {
        assert_eq!(check(&position, at(offset, stride)), MISALIGNED);
    }
    // An attribute 2 bytes past the boundary needs a view offset 2 past one.
    let shifted = [read(14, 1 << 2)];
    assert_eq!(check(&shifted, at(0, 16)), MISALIGNED);
    assert_eq!(check(&shifted, at(2, 16)), Ok(()));
    assert_eq!(check(&shifted, at(6, 16)), Ok(()));
    assert_eq!(check(&shifted, at(2, 18)), MISALIGNED);
    // Attributes at offsets 0 and 2 of one slot: no view offset suits both.
    let mixed = [read(16, 0)];
    for offset in 0..4 {
        assert_eq!(check(&mixed, at(offset, 16)), MISALIGNED);
    }
    // 2-byte component alignment (`Float16x2` / `Sint16x2`): offset+attr must
    // be even and stride must be even, so stride 6 and offset 2 pass.
    let half = [VertexRead {
        slot: 0,
        span: 6,
        stride_align: 2,
        valid_offsets: 0b0101,
    }];
    assert_eq!(check(&half, at(0, 6)), Ok(()));
    assert_eq!(check(&half, at(2, 6)), Ok(()));
    assert_eq!(check(&half, at(1, 6)), MISALIGNED);
    assert_eq!(check(&half, at(0, 7)), MISALIGNED);
    // 1-byte component alignment (`Unorm8x4` / `Unorm8x2`): any offset and
    // stride >= span pass.
    let byte = [VertexRead {
        slot: 0,
        span: 5,
        stride_align: 1,
        valid_offsets: 0b1111,
    }];
    for (offset, stride) in [(0, 5), (1, 5), (2, 7), (3, 9)] {
        assert_eq!(check(&byte, at(offset, stride)), Ok(()));
    }
    // The earlier rows keep their order: an empty view, then a stride below
    // the attributes, each refused before the alignment.
    let empty = VertexBufferView {
        offset: 1,
        size: 0,
        ..vertices(13)
    };
    assert_eq!(
        check(&position, empty),
        unsupported("empty vertex buffer view")
    );
    assert_eq!(
        check(&position, at(1, 11)),
        unsupported("vertex stride below the attributes")
    );
}

#[test]
fn outputs_span_each_slot_read() {
    let words = [0x0723_0203u32];
    let vertices = [
        VertexElement::new(0, 2, 16, VertexFormat::Float32x4),
        VertexElement::new(1, 0, 0, VertexFormat::Float32x3),
        VertexElement::new(2, 2, 0, VertexFormat::Uint32),
        VertexElement::new(3, 0, 12, VertexFormat::Float32x2),
        VertexElement::new(4, 2, 6, VertexFormat::Uint32),
    ];
    let targets = [
        RenderTargetState::new(Format::R8G8B8A8Unorm),
        RenderTargetState::new(Format::R32Float),
    ];
    let desc = GraphicsPipelineDesc {
        root_signature: RootSignatureId::new(0, 0),
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&words), "main"),
        vertices: &vertices,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 4,
    };
    assert_eq!(
        Outputs::of(&desc),
        Outputs {
            colors: vec![Some(Format::R8G8B8A8Unorm), Some(Format::R32Float)],
            depth: None,
            writes_depth: false,
            writes_stencil: false,
            samples: 4,
            // Slot 2's attribute at offset 6 is 2 past a multiple of 4.
            reads: vec![
                VertexRead {
                    slot: 0,
                    span: 20,
                    stride_align: 4,
                    valid_offsets: 0b0001,
                },
                VertexRead {
                    slot: 2,
                    span: 32,
                    stride_align: 4,
                    valid_offsets: 0,
                },
            ],
        }
    );

    // Mixed 1-, 2-, and 4-byte formats compute exact stride_align and
    // valid_offsets per slot.
    let packed = [
        VertexElement::new(0, 0, 0, VertexFormat::Unorm8x2),
        VertexElement::new(1, 0, 2, VertexFormat::Float16x2),
        VertexElement::new(2, 1, 0, VertexFormat::Unorm8x4),
        VertexElement::new(3, 1, 4, VertexFormat::Sint16),
        VertexElement::new(4, 2, 0, VertexFormat::Unorm10_10_10_2),
        VertexElement::new(5, 2, 4, VertexFormat::Sint32x2),
    ];
    let packed_desc = GraphicsPipelineDesc {
        vertices: &packed,
        ..desc
    };
    assert_eq!(
        Outputs::of(&packed_desc).reads,
        vec![
            VertexRead {
                slot: 0,
                span: 6,
                stride_align: 2,
                valid_offsets: 0b0101,
            },
            VertexRead {
                slot: 1,
                span: 6,
                stride_align: 2,
                valid_offsets: 0b0101,
            },
            VertexRead {
                slot: 2,
                span: 12,
                stride_align: 4,
                valid_offsets: 0b0001,
            },
        ]
    );
}

fn compute_bound(fields: Vec<Field>, generation: u32) -> Bound {
    Bound {
        pipeline: BoundPipeline::Compute(ComputePipelineId::new(0, generation)),
        signature: RootSignatureId::new(0, 0),
        layout: layout(fields),
        tables: 0,
        heaps: Default::default(),
    }
}

#[test]
fn dispatch_rows_follow_mocks_order_then_vulkans() {
    let max = caps().max_dispatch;
    let check = |bound: Option<&Bound>, texture_set: bool, args| {
        let pipeline = |id: ComputePipelineId| {
            if id.generation() == 0 {
                Ok(texture_set)
            } else {
                Err(GpuError::InvalidHandle)
            }
        };
        check_dispatch(bound, pipeline, args, max)
    };
    let bound = compute_bound(constants_only(), 0);
    let one = DispatchArgs::new(1, 1, 1);
    assert_eq!(check(Some(&bound), false, one), Ok(false));
    assert_eq!(
        check(None, false, one),
        invalid("dispatch needs a bound pipeline")
    );
    assert_eq!(
        check(Some(&graphics_bound(constants_only())), false, one),
        invalid("dispatch needs a bound pipeline")
    );
    let stale = compute_bound(constants_only(), 1);
    assert_eq!(
        check(Some(&stale), false, DispatchArgs::new(0, 1, 1)),
        Err(GpuError::InvalidHandle)
    );
    for args in [
        DispatchArgs::new(0, 1, 1),
        DispatchArgs::new(1, 0, 1),
        DispatchArgs::new(1, 1, 0),
    ] {
        assert_eq!(check(Some(&bound), true, args), invalid("zero dispatch"));
    }
    // The device's last group on each axis, and one past it.
    assert_eq!(
        check(
            Some(&bound),
            false,
            DispatchArgs::new(u32::MAX, 65535, 65535)
        ),
        Ok(false)
    );
    assert_eq!(
        check(Some(&bound), true, DispatchArgs::new(1, 65536, 1)),
        unsupported("dispatch group count")
    );
    assert_eq!(
        check(Some(&bound), false, DispatchArgs::new(1, 1, 65536)),
        unsupported("dispatch group count")
    );
    // (#177) A table no binding wrote is refused, with or without RFC
    // 0005's set; a written one dispatches.
    let tabled = compute_bound(table(), 0);
    for texture_set in [false, true] {
        assert_eq!(check(Some(&tabled), texture_set, one), Err(UNBOUND_TABLE));
        assert_eq!(
            check(Some(&with_tables(&tabled, 1)), texture_set, one),
            Ok(texture_set)
        );
    }
    // The table row follows the group-count row.
    assert_eq!(
        check(Some(&tabled), false, DispatchArgs::new(1, 1, 65536)),
        unsupported("dispatch group count")
    );
    // (#168) The set is bound, not refused, after the same rows.
    assert_eq!(check(Some(&bound), true, one), Ok(true));
    assert_eq!(
        check(Some(&bound), true, DispatchArgs::new(1, 1, 65536)),
        unsupported("dispatch group count")
    );
}

fn list(commands: &mut Commands<&'static str, u32>) -> CommandListId {
    let list = commands.create_list("list", CommandListKind::Graphics);
    commands.begun(list, None);
    list
}

#[test]
fn begin_and_reset_clear_the_draw_state() {
    let mut commands = Commands::new();
    let id = list(&mut commands);
    assert!(!commands.in_pass(id));
    {
        let (kind, _, state) = commands.state(id).unwrap();
        assert_eq!(kind, CommandListKind::Graphics);
        *state = ready();
    }
    assert!(commands.in_pass(id));
    commands.ended(id, true);
    commands.submitted(&gantry_host_api::command::SubmitDesc::new(&[id]), 1);
    commands.begun(id, None);
    assert!(!commands.in_pass(id));
    assert_eq!(commands.state(id).unwrap().2, &DrawState::default());
    *commands.state(id).unwrap().2 = ready();
    commands.reset(id).unwrap();
    assert_eq!(commands.state(id).unwrap().2, &DrawState::default());
    // (#360) The defaults a recording begins in: the stencil reference 0
    // and the whole depth bounds range, both kept until set.
    let fresh = DrawState::default();
    assert_eq!(fresh.stencil_reference, 0);
    assert_eq!(fresh.depth_bounds, (0.0, 1.0));
    // A stale list has no pass and no state.
    let stale = CommandListId::new(id.index(), id.generation() + 1);
    assert!(!commands.in_pass(stale));
    assert_eq!(commands.state(stale).err(), Some(GpuError::InvalidHandle));
}

#[test]
fn a_destroyed_attachment_view_invalidates_the_recording() {
    let mut commands = Commands::new();
    let id = list(&mut commands);
    let (attachment, other) = (view(0), view(1));
    commands.uses(
        id,
        &[Used::View(attachment), Used::Texture(TextureId::new(0, 0))],
    );
    let live = |dead: TextureViewId| move |used: Used| used != Used::View(dead);
    assert_eq!(commands.recording(id, live(other)), Ok("list"));
    assert_eq!(
        commands.recording(id, live(attachment)),
        Err(GpuError::InvalidHandle)
    );
}

#[test]
fn indirect_draws_and_dispatches_validate_caps_alignment_usage_and_bounds() {
    let caps = caps();
    let outputs = outputs();
    let bound = graphics_bound(constants_only());
    let arg_buf = buffer(5);
    let cnt_buf = buffer(6);
    let base_arg = 0x1_0000_u64;
    let base_cnt = 0x2_0000_u64;
    let indirect_desc = BufferDesc::new(
        128,
        BufferUsage {
            indirect: true,
            ..BufferUsage::NONE
        },
    );
    let resolve = |addr: u64| {
        if (base_arg..base_arg + 128).contains(&addr) {
            Some((arg_buf, addr - base_arg, indirect_desc))
        } else if (base_cnt..base_cnt + 16).contains(&addr) {
            Some((
                cnt_buf,
                addr - base_cnt,
                BufferDesc::new(
                    16,
                    BufferUsage {
                        indirect: true,
                        ..BufferUsage::NONE
                    },
                ),
            ))
        } else {
            None
        }
    };
    let pipeline = |_: GraphicsPipelineId| {
        Ok(Target {
            outputs: &outputs,
            texture_set: false,
            mesh: false,
        })
    };
    let live_buf = |_id: BufferId| Ok(BufferDesc::new(64, BufferUsage::INDEX));

    // Happy paths: plain, indexed, counted, zero-count no-op.
    assert!(check_draw_indirect(
        &ready(),
        Some(&bound),
        pipeline,
        false,
        IndirectArgs::draws(base_arg, 2),
        &caps,
        live_buf,
        resolve
    )
    .is_ok());
    assert!(check_draw_indirect(
        &ready(),
        Some(&bound),
        pipeline,
        true,
        IndirectArgs::indexed_draws(base_arg, 2).counted_by(base_cnt),
        &caps,
        live_buf,
        resolve
    )
    .is_ok());
    let noop = check_draw_indirect(
        &ready(),
        Some(&bound),
        pipeline,
        false,
        IndirectArgs::draws(base_arg, 0),
        &caps,
        live_buf,
        resolve,
    )
    .unwrap();
    assert!(!noop.record);

    // Alignment and stride checks.
    assert_eq!(
        check_draw_indirect(
            &ready(),
            Some(&bound),
            pipeline,
            false,
            IndirectArgs::draws(base_arg + 2, 1),
            &caps,
            live_buf,
            resolve
        ),
        invalid("indirect draw address alignment")
    );
    assert_eq!(
        check_draw_indirect(
            &ready(),
            Some(&bound),
            pipeline,
            true,
            IndirectArgs::indexed_draws(base_arg, 1).with_stride(16),
            &caps,
            live_buf,
            resolve
        ),
        invalid("indirect draw stride smaller than record")
    );
    assert_eq!(
        check_draw_indirect(
            &ready(),
            Some(&bound),
            pipeline,
            false,
            IndirectArgs::draws(base_arg, 1).with_stride(18),
            &caps,
            live_buf,
            resolve
        ),
        invalid("indirect draw stride alignment")
    );
    assert_eq!(
        check_draw_indirect(
            &ready(),
            Some(&bound),
            pipeline,
            false,
            IndirectArgs::draws(base_arg, 1).counted_by(base_cnt + 2),
            &caps,
            live_buf,
            resolve
        ),
        invalid("indirect count address alignment")
    );

    // Capability gating refuses cleanly by name.
    let no_multi = DrawCaps {
        multi_draw_indirect: false,
        ..caps
    };
    assert_eq!(
        check_draw_indirect(
            &ready(),
            Some(&bound),
            pipeline,
            false,
            IndirectArgs::draws(base_arg, 2),
            &no_multi,
            live_buf,
            resolve
        ),
        unsupported("multi draw indirect")
    );
    assert!(check_draw_indirect(
        &ready(),
        Some(&bound),
        pipeline,
        false,
        IndirectArgs::draws(base_arg, 1),
        &no_multi,
        live_buf,
        resolve
    )
    .is_ok());

    let no_count = DrawCaps {
        draw_indirect_count: false,
        ..caps
    };
    assert_eq!(
        check_draw_indirect(
            &ready(),
            Some(&bound),
            pipeline,
            false,
            IndirectArgs::draws(base_arg, 1).counted_by(base_cnt),
            &no_count,
            live_buf,
            resolve
        ),
        unsupported("draw indirect count")
    );

    // Missing usage and bounds.
    assert_eq!(
        check_draw_indirect(
            &ready(),
            Some(&bound),
            pipeline,
            false,
            IndirectArgs::draws(base_arg, 1),
            &caps,
            live_buf,
            |_| Some((arg_buf, 0, BufferDesc::new(64, BufferUsage::VERTEX)))
        ),
        invalid("indirect draw buffer lacks INDIRECT usage")
    );
    assert_eq!(
        check_draw_indirect(
            &ready(),
            Some(&bound),
            pipeline,
            false,
            IndirectArgs::draws(base_arg + 116, 1),
            &caps,
            live_buf,
            resolve
        ),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        check_draw_indirect(
            &ready(),
            Some(&bound),
            pipeline,
            false,
            IndirectArgs::draws(base_arg, 1).counted_by(base_cnt + 14),
            &caps,
            live_buf,
            resolve
        ),
        invalid("indirect count address alignment")
    );
    assert_eq!(
        check_draw_indirect(
            &ready(),
            Some(&bound),
            pipeline,
            false,
            IndirectArgs::draws(base_arg, 1).counted_by(base_cnt + 16),
            &caps,
            live_buf,
            resolve
        ),
        Err(GpuError::InvalidArgument(
            "count address is not in a buffer"
        ))
    );

    // Indexed indirect requires a bound index buffer.
    let no_index = DrawState {
        index: None,
        ..ready()
    };
    assert_eq!(
        check_draw_indirect(
            &no_index,
            Some(&bound),
            pipeline,
            true,
            IndirectArgs::indexed_draws(base_arg, 1),
            &caps,
            live_buf,
            resolve
        ),
        invalid("no index buffer bound")
    );

    // Dispatch indirect checks alignment, usage, unbound tables, and 12-byte bounds.
    let compute = compute_bound(constants_only(), 0);
    let compute_tabled = compute_bound(table(), 0);
    assert!(check_dispatch_indirect(Some(&compute), |_| Ok(false), base_arg, resolve).is_ok());
    assert_eq!(
        check_dispatch_indirect(Some(&compute_tabled), |_| Ok(false), base_arg, resolve),
        Err(UNBOUND_TABLE)
    );
    // (RFC 0013 VH1) A heap root of a class with no heap set is refused by
    // the indirect forms too, after the unbound-table row and before the
    // arguments are looked at.
    let heap_root = vec![Field::Heap {
        at: 0,
        class: HeapClass::Resource,
    }];
    let heap_compute = compute_bound(heap_root.clone(), 0);
    let heap_graphics = graphics_bound(heap_root);
    let resource = HeapPair {
        resource: Some(HeapRef {
            id: gantry_host_api::DescriptorHeapId::new(0, 0),
            address: 0x1000,
            size: 320,
        }),
        sampler: None,
    };
    assert_eq!(
        check_dispatch_indirect(Some(&heap_compute), |_| Ok(false), base_arg + 2, resolve),
        Err(UNSET_HEAP)
    );
    assert!(check_dispatch_indirect(
        Some(&Bound {
            heaps: resource,
            ..heap_compute
        }),
        |_| Ok(false),
        base_arg,
        resolve
    )
    .is_ok());
    let draw_indirect = |bound: &Bound| {
        check_draw_indirect(
            &ready(),
            Some(bound),
            pipeline,
            false,
            IndirectArgs::draws(base_arg, 2),
            &caps,
            live_buf,
            resolve,
        )
    };
    assert_eq!(draw_indirect(&heap_graphics), Err(UNSET_HEAP));
    assert!(draw_indirect(&Bound {
        heaps: resource,
        ..heap_graphics
    })
    .is_ok());
    assert_eq!(
        check_dispatch_indirect(Some(&compute), |_| Ok(false), base_arg + 2, resolve),
        invalid("indirect dispatch address alignment")
    );
    assert_eq!(
        check_dispatch_indirect(Some(&compute), |_| Ok(false), base_arg + 120, resolve),
        Err(GpuError::OutOfRange)
    );
}

#[test]
fn selective_depth_stencil_clear_checks_planes_format_and_scope() {
    let caps = caps();
    let d32_tex = TextureId::new(1, 0);
    let d32 = Attached {
        view: TextureViewDesc::level_zero(d32_tex, Format::D32Float),
        desc: TextureDesc::texture_2d(16, 16, Format::D32Float, DEPTH_TARGET),
        usage: DEPTH,
    };
    let d32s8 = Attached {
        view: TextureViewDesc::level_zero(TextureId::new(2, 0), Format::D32FloatS8Uint),
        desc: TextureDesc::texture_2d(16, 16, Format::D32FloatS8Uint, DEPTH_TARGET),
        usage: DEPTH,
    };

    assert!(check_clear_depth_planes(&d32, None, Some(1.0), None, &caps).is_ok());
    assert_eq!(
        check_clear_depth_planes(&d32, None, None, Some(0), &caps),
        invalid("depth format has no stencil plane")
    );
    assert_eq!(
        check_clear_depth_planes(&d32s8, Some(&ready().pass.unwrap()), Some(1.0), None, &caps),
        invalid("clear inside a render pass")
    );
    let depth_only = check_clear_depth_planes(&d32s8, None, Some(0.5), None, &caps).unwrap();
    assert!(depth_only.has_depth && !depth_only.has_stencil);
    let stencil_only = check_clear_depth_planes(&d32s8, None, None, Some(7), &caps).unwrap();
    assert!(!stencil_only.has_depth && stencil_only.has_stencil);
    let noop = check_clear_depth_planes(&d32s8, None, None, None, &caps).unwrap();
    assert!(!noop.has_depth && !noop.has_stencil);
}

#[test]
fn a_heap_root_needs_its_class_set_before_a_draw_or_dispatch() {
    // RFC 0013 section 10.2: the check is at the draw or dispatch, and only
    // for the classes the signature has a heap root of.
    let (caps, outputs) = (caps(), outputs());
    let heap_ref = |index| HeapRef {
        id: gantry_host_api::DescriptorHeapId::new(index, 0),
        address: 0x1000,
        size: 320,
    };
    let resource_root = vec![Field::Heap {
        at: 0,
        class: HeapClass::Resource,
    }];
    let sampler_root = vec![Field::Heap {
        at: 0,
        class: HeapClass::Sampler,
    }];
    let resource_only = HeapPair {
        resource: Some(heap_ref(0)),
        sampler: None,
    };
    let sampler_only = HeapPair {
        resource: None,
        sampler: Some(heap_ref(1)),
    };
    let plain = Draw::Plain(DrawArgs::new(3));
    let one = DispatchArgs::new(1, 1, 1);
    for (fields, set, unset) in [
        (resource_root, resource_only, sampler_only),
        (sampler_root, sampler_only, resource_only),
    ] {
        let graphics = graphics_bound(fields.clone());
        let compute = compute_bound(fields, 0);
        let both = |bound: &Bound, heaps| Bound {
            heaps,
            ..bound.clone()
        };
        // Nothing set, or only the other class: refused.
        for heaps in [HeapPair::default(), unset] {
            assert_eq!(
                draw_with(
                    &ready(),
                    Some(&both(&graphics, heaps)),
                    &outputs,
                    false,
                    plain,
                    &caps
                ),
                Err(UNSET_HEAP)
            );
            assert_eq!(
                check_dispatch(
                    Some(&both(&compute, heaps)),
                    |_| Ok(false),
                    one,
                    caps.max_dispatch
                ),
                Err(UNSET_HEAP)
            );
        }
        // The class set: the same plan as a signature with no heap root.
        let plan = draw_with(
            &ready(),
            Some(&both(&graphics, set)),
            &outputs,
            false,
            plain,
            &caps,
        );
        assert_eq!(
            plan,
            draw_with(
                &ready(),
                Some(&graphics_bound(constants_only())),
                &outputs,
                false,
                plain,
                &caps
            )
        );
        assert!(plan.is_ok());
        assert_eq!(
            check_dispatch(
                Some(&both(&compute, set)),
                |_| Ok(false),
                one,
                caps.max_dispatch
            ),
            Ok(false)
        );
        // Both set is also fine.
        let both_set = HeapPair {
            resource: Some(heap_ref(0)),
            sampler: Some(heap_ref(1)),
        };
        assert!(check_dispatch(
            Some(&both(&compute, both_set)),
            |_| Ok(false),
            one,
            caps.max_dispatch
        )
        .is_ok());
    }
    // A signature with no heap root never needs one.
    assert_eq!(
        check_dispatch(
            Some(&compute_bound(constants_only(), 0)),
            |_| Ok(false),
            one,
            caps.max_dispatch
        ),
        Ok(false)
    );
    // The earlier rows keep their place: a zero dispatch and an unbound table
    // answer first.
    let unset_compute = compute_bound(
        vec![Field::Heap {
            at: 0,
            class: HeapClass::Resource,
        }],
        0,
    );
    assert_eq!(
        check_dispatch(
            Some(&unset_compute),
            |_| Ok(false),
            DispatchArgs::new(0, 1, 1),
            caps.max_dispatch
        ),
        invalid("zero dispatch")
    );
    let tabled_and_heap = compute_bound(
        vec![
            Field::Heap {
                at: 0,
                class: HeapClass::Resource,
            },
            Field::Table {
                at: 4,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
        ],
        0,
    );
    assert_eq!(
        check_dispatch(
            Some(&tabled_and_heap),
            |_| Ok(false),
            one,
            caps.max_dispatch
        ),
        Err(UNBOUND_TABLE)
    );
}

// ── RFC 0014 H3: mesh draws (sections 7.4 and 7.5) ───────────────────────────

/// A mesh pipeline's outputs: the attachments of [`outputs`] and no vertex
/// reads.
fn mesh_outputs() -> Outputs {
    Outputs {
        reads: Vec::new(),
        ..outputs()
    }
}

/// `draw` on a pipeline that is a mesh pipeline when `mesh` holds, in a list
/// whose pass matches it.
fn on_pipeline(
    state: &DrawState,
    bound: &Bound,
    mesh: bool,
    draw: Draw,
    caps: &DrawCaps,
) -> GpuResult<DrawPlan> {
    let outputs = if mesh { mesh_outputs() } else { outputs() };
    let pipeline = |_: GraphicsPipelineId| {
        Ok(Target {
            outputs: &outputs,
            texture_set: false,
            mesh,
        })
    };
    check_draw(state, Some(bound), pipeline, draw, caps, buffers)
}

#[test]
fn a_mesh_draw_needs_a_mesh_pipeline_and_a_vertex_draw_needs_a_vertex_one() {
    let caps = caps();
    let bound = graphics_bound(constants_only());
    let state = ready();
    let groups = Draw::Mesh(DispatchArgs::new(2, 1, 1));
    let plain = Draw::Plain(DrawArgs::new(3));
    let indexed = Draw::Indexed(quad());
    assert_eq!(
        on_pipeline(&state, &bound, false, groups, &caps),
        Err(MESH_DRAW_ON_VERTEX)
    );
    assert_eq!(
        on_pipeline(&state, &bound, true, plain, &caps),
        Err(VERTEX_DRAW_ON_MESH)
    );
    assert_eq!(
        on_pipeline(&state, &bound, true, indexed, &caps),
        Err(VERTEX_DRAW_ON_MESH)
    );
    // The names are the RFC's section 7.7 strings.
    assert_eq!(
        MESH_DRAW_ON_VERTEX,
        GpuError::InvalidArgument("mesh draw on a vertex pipeline")
    );
    assert_eq!(
        VERTEX_DRAW_ON_MESH,
        GpuError::InvalidArgument("vertex draw on a mesh pipeline")
    );
    // Each draw runs on the pipeline of its own kind.
    assert!(on_pipeline(&state, &bound, true, groups, &caps).is_ok());
    assert!(on_pipeline(&state, &bound, false, plain, &caps).is_ok());
}

#[test]
fn a_mesh_draw_follows_the_graphics_rows_before_the_kind_row() {
    let caps = caps();
    let bound = graphics_bound(constants_only());
    let groups = Draw::Mesh(DispatchArgs::new(1, 1, 1));
    // No pass, no pipeline: the target rows come first, as for any draw.
    let mesh_target = mesh_outputs();
    assert_eq!(
        check_draw(
            &DrawState::default(),
            Some(&bound),
            |_| Ok(Target {
                outputs: &mesh_target,
                texture_set: false,
                mesh: true,
            }),
            groups,
            &caps,
            buffers
        ),
        invalid("draw needs an active render pass")
    );
    assert_eq!(
        check_draw(
            &ready(),
            None,
            |_| Err(GpuError::InvalidHandle),
            groups,
            &caps,
            buffers
        ),
        invalid("draw needs a bound pipeline")
    );
    // A pipeline whose attachments differ from the pass's is refused as such,
    // whatever its kind.
    let other = Outputs {
        colors: vec![Some(Format::R32Float)],
        ..mesh_outputs()
    };
    assert_eq!(
        check_draw(
            &ready(),
            Some(&bound),
            |_| Ok(Target {
                outputs: &other,
                texture_set: false,
                mesh: true,
            }),
            groups,
            &caps,
            buffers
        ),
        invalid("draw attachments do not match the pipeline")
    );
    // A destroyed pipeline is its own `InvalidHandle`.
    assert_eq!(
        check_draw(
            &ready(),
            Some(&bound),
            |_| Err(GpuError::InvalidHandle),
            groups,
            &caps,
            buffers
        ),
        Err(GpuError::InvalidHandle)
    );
}

#[test]
fn a_mesh_draw_names_its_group_count_refusals_at_both_sides_of_each_limit() {
    let caps = DrawCaps {
        max_mesh_group_count: [65535, 1024, 7],
        max_mesh_group_total_count: 1 << 22,
        ..caps()
    };
    let bound = graphics_bound(constants_only());
    let state = ready();
    let check = |x, y, z| {
        on_pipeline(
            &state,
            &bound,
            true,
            Draw::Mesh(DispatchArgs::new(x, y, z)),
            &caps,
        )
        .map(|_| ())
    };
    // Zero in any dimension, before the limits.
    for (x, y, z) in [(0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 0), (0, u32::MAX, 1)] {
        assert_eq!(check(x, y, z), invalid("zero mesh dispatch"), "{x} {y} {z}");
    }
    // Each limit exactly, and one past it.
    assert_eq!(check(1, 1, 1), Ok(()));
    assert_eq!(check(65535, 1, 1), Ok(()));
    assert_eq!(check(65536, 1, 1), unsupported("mesh group count"));
    assert_eq!(check(1, 1024, 1), Ok(()));
    assert_eq!(check(1, 1025, 1), unsupported("mesh group count"));
    assert_eq!(check(1, 1, 7), Ok(()));
    assert_eq!(check(1, 1, 8), unsupported("mesh group count"));
    // The caller's own counts: the largest a record could name.
    assert_eq!(check(u32::MAX, 1, 1), unsupported("mesh group count"));
    assert_eq!(
        check(u32::MAX, u32::MAX, u32::MAX),
        unsupported("mesh group count")
    );
    // The product against the total: each count within its own limit, their
    // product 2^22 + 1 (computed in 128 bits; 65535 * 1024 * 7 overflows u32).
    let tight = DrawCaps {
        max_mesh_group_total_count: 65535 * 7,
        ..caps
    };
    let check_tight = |x, y, z| {
        on_pipeline(
            &state,
            &bound,
            true,
            Draw::Mesh(DispatchArgs::new(x, y, z)),
            &tight,
        )
        .map(|_| ())
    };
    assert_eq!(check_tight(65535, 1, 7), Ok(()));
    assert_eq!(check_tight(65535, 2, 7), unsupported("mesh group count"));
    assert_eq!(check_tight(65535, 1024, 7), unsupported("mesh group count"));
    // No mesh stage on the device: every count is above its zero limit.
    let none = DrawCaps {
        max_mesh_group_count: [0; 3],
        max_mesh_group_total_count: 0,
        ..caps
    };
    assert_eq!(
        on_pipeline(
            &state,
            &bound,
            true,
            Draw::Mesh(DispatchArgs::new(1, 1, 1)),
            &none
        )
        .map(|_| ()),
        unsupported("mesh group count")
    );
}

#[test]
fn a_mesh_draw_reads_no_vertex_state_and_keeps_the_other_graphics_rows() {
    let caps = caps();
    let groups = Draw::Mesh(DispatchArgs::new(1, 1, 1));
    let bound = graphics_bound(constants_only());
    // Vertex buffers bound on the list are legal and unused: the plan names
    // none of them and no index buffer.
    let plan = on_pipeline(&ready(), &bound, true, groups, &caps).unwrap();
    assert!(plan.vertex.is_empty() && plan.index.is_none());
    // A list with no vertex buffer and no index buffer at all draws too.
    let bare = DrawState {
        vertex: Vec::new(),
        index: None,
        ..ready()
    };
    assert!(on_pipeline(&bare, &bound, true, groups, &caps).is_ok());
    // Vulkan has no default viewport or scissor, and the counts must agree.
    let no_viewport = DrawState {
        viewports: 0,
        ..ready()
    };
    assert_eq!(
        on_pipeline(&no_viewport, &bound, true, groups, &caps),
        unsupported("draw without a viewport and scissor")
    );
    let skewed = DrawState {
        viewports: 2,
        ..ready()
    };
    assert_eq!(
        on_pipeline(&skewed, &bound, true, groups, &caps),
        unsupported("viewport and scissor counts differ")
    );
    // A descriptor table nobody wrote is refused before it is read.
    let tabled = graphics_bound(table());
    assert_eq!(
        on_pipeline(&ready(), &tabled, true, groups, &caps),
        Err(UNBOUND_TABLE)
    );
    assert!(on_pipeline(&ready(), &with_tables(&tabled, 1), true, groups, &caps).is_ok());
    // A heap root with no heap set.
    let heap = graphics_bound(vec![Field::Heap {
        at: 0,
        class: HeapClass::Resource,
    }]);
    assert_eq!(
        on_pipeline(&ready(), &heap, true, groups, &caps),
        Err(UNSET_HEAP)
    );
    // The pipeline's texture-set flag still reaches the plan.
    let outputs = mesh_outputs();
    let with_set = check_draw(
        &ready(),
        Some(&bound),
        |_| {
            Ok(Target {
                outputs: &outputs,
                texture_set: true,
                mesh: true,
            })
        },
        groups,
        &caps,
        buffers,
    )
    .unwrap();
    assert!(with_set.texture_set);
}

/// The argument and count buffers the mesh indirect tests resolve addresses
/// against: 96 bytes of records at `ARGS` and 16 at `COUNT`.
const ARGS: u64 = 0x1_0000;
const COUNT: u64 = 0x2_0000;

fn indirect_buffer(size: u64) -> BufferDesc {
    BufferDesc::new(
        size,
        BufferUsage {
            indirect: true,
            ..BufferUsage::NONE
        },
    )
}

fn resolve_mesh_buffers(address: u64) -> Option<(BufferId, u64, BufferDesc)> {
    if (ARGS..ARGS + 96).contains(&address) {
        Some((buffer(5), address - ARGS, indirect_buffer(96)))
    } else if (COUNT..COUNT + 16).contains(&address) {
        Some((buffer(6), address - COUNT, indirect_buffer(16)))
    } else {
        None
    }
}

fn mesh_indirect(
    state: &DrawState,
    bound: &Bound,
    mesh: bool,
    args: IndirectArgs,
    caps: &DrawCaps,
) -> GpuResult<super::draws::IndirectDrawPlan> {
    let outputs = if mesh { mesh_outputs() } else { outputs() };
    let pipeline = |_: GraphicsPipelineId| {
        Ok(Target {
            outputs: &outputs,
            texture_set: false,
            mesh,
        })
    };
    check_mesh_draw_indirect(
        state,
        Some(bound),
        pipeline,
        args,
        caps,
        buffers,
        resolve_mesh_buffers,
    )
}

#[test]
fn an_indirect_mesh_draw_reads_twelve_byte_records_and_names_the_shared_rows() {
    let caps = caps();
    let bound = graphics_bound(constants_only());
    let state = ready();
    let check = |args| mesh_indirect(&state, &bound, true, args, &caps);

    // The plan names the argument buffer and offset, the count buffer and
    // offset, and records.
    let plan = check(IndirectArgs::mesh_draws(ARGS + 12, 3).counted_by(COUNT + 4)).unwrap();
    assert_eq!(
        (plan.buffer, plan.offset, plan.count_buffer, plan.record),
        (buffer(5), 12, Some((buffer(6), 4)), true)
    );
    assert!(plan.draw.vertex.is_empty() && plan.draw.index.is_none());
    // A zero count records nothing.
    assert!(!check(IndirectArgs::mesh_draws(ARGS, 0)).unwrap().record);

    // A record is 12 bytes: the stride may not be below it, and must be a
    // multiple of 4 (`VUID-vkCmdDrawMeshTasksIndirectEXT-stride-07088`).
    assert!(check(IndirectArgs::mesh_draws(ARGS, 2)).is_ok());
    assert!(check(IndirectArgs::mesh_draws(ARGS, 2).with_stride(16)).is_ok());
    assert_eq!(
        check(IndirectArgs::mesh_draws(ARGS, 2).with_stride(8)),
        invalid("indirect draw stride smaller than record")
    );
    assert_eq!(
        check(IndirectArgs::mesh_draws(ARGS, 2).with_stride(0)),
        invalid("indirect draw stride smaller than record")
    );
    assert_eq!(
        check(IndirectArgs::mesh_draws(ARGS, 2).with_stride(14)),
        invalid("indirect draw stride alignment")
    );
    // A plain draw's 16-byte record is not the mesh record.
    assert!(check(IndirectArgs::draws(ARGS, 2)).is_ok());
    let vertex_outputs = outputs();
    assert_eq!(
        check_draw_indirect(
            &state,
            Some(&bound),
            |_| Ok(Target {
                outputs: &vertex_outputs,
                texture_set: false,
                mesh: false,
            }),
            false,
            IndirectArgs::draws(ARGS, 1).with_stride(12),
            &caps,
            buffers,
            resolve_mesh_buffers
        ),
        invalid("indirect draw stride smaller than record")
    );

    // Alignment of the addresses.
    assert_eq!(
        check(IndirectArgs::mesh_draws(ARGS + 2, 1)),
        invalid("indirect draw address alignment")
    );
    assert_eq!(
        check(IndirectArgs::mesh_draws(ARGS, 1).counted_by(COUNT + 2)),
        invalid("indirect count address alignment")
    );

    // Ranges: the last record's 12 bytes must fit (84 + 12 = 96), a stride
    // between records counts, and a count address needs its four bytes.
    assert!(check(IndirectArgs::mesh_draws(ARGS + 84, 1)).is_ok());
    assert_eq!(
        check(IndirectArgs::mesh_draws(ARGS + 88, 1)),
        Err(GpuError::OutOfRange)
    );
    assert!(check(IndirectArgs::mesh_draws(ARGS, 8)).is_ok());
    assert_eq!(
        check(IndirectArgs::mesh_draws(ARGS, 9)),
        Err(GpuError::OutOfRange)
    );
    assert!(check(IndirectArgs::mesh_draws(ARGS, 3).with_stride(40)).is_ok());
    assert_eq!(
        check(IndirectArgs::mesh_draws(ARGS, 4).with_stride(40)),
        Err(GpuError::OutOfRange)
    );
    assert!(check(IndirectArgs::mesh_draws(ARGS, 1).counted_by(COUNT + 12)).is_ok());
    assert_eq!(
        check(IndirectArgs::mesh_draws(ARGS, 1).counted_by(COUNT + 16)),
        invalid("count address is not in a buffer")
    );
    assert_eq!(
        check(IndirectArgs::mesh_draws(0x9_0000, 1)),
        invalid("address is not in a buffer")
    );

    // Usage: both buffers need INDIRECT.
    let no_usage = |address: u64| {
        resolve_mesh_buffers(address).map(|(id, offset, desc)| {
            (
                id,
                offset,
                BufferDesc {
                    usage: BufferUsage::VERTEX,
                    ..desc
                },
            )
        })
    };
    let outputs = mesh_outputs();
    let pipeline = |_: GraphicsPipelineId| {
        Ok(Target {
            outputs: &outputs,
            texture_set: false,
            mesh: true,
        })
    };
    assert_eq!(
        check_mesh_draw_indirect(
            &state,
            Some(&bound),
            pipeline,
            IndirectArgs::mesh_draws(ARGS, 1),
            &caps,
            buffers,
            no_usage
        ),
        invalid("indirect draw buffer lacks INDIRECT usage")
    );
    let count_without = |address: u64| {
        resolve_mesh_buffers(address).map(|(id, offset, desc)| {
            if address >= COUNT {
                (
                    id,
                    offset,
                    BufferDesc {
                        usage: BufferUsage::VERTEX,
                        ..desc
                    },
                )
            } else {
                (id, offset, desc)
            }
        })
    };
    assert_eq!(
        check_mesh_draw_indirect(
            &state,
            Some(&bound),
            pipeline,
            IndirectArgs::mesh_draws(ARGS, 1).counted_by(COUNT),
            &caps,
            buffers,
            count_without
        ),
        invalid("indirect count buffer lacks INDIRECT usage")
    );
}

#[test]
fn an_indirect_mesh_draw_is_gated_by_the_devices_indirect_features() {
    let caps = caps();
    let bound = graphics_bound(constants_only());
    let state = ready();
    let with = |caps: &DrawCaps, args| mesh_indirect(&state, &bound, true, args, caps).map(|_| ());
    let no_multi = DrawCaps {
        multi_draw_indirect: false,
        ..caps
    };
    // `multiDrawIndirect`: more than one record needs it, one does not.
    assert_eq!(
        with(&no_multi, IndirectArgs::mesh_draws(ARGS, 2)),
        unsupported("multi draw indirect")
    );
    assert_eq!(with(&no_multi, IndirectArgs::mesh_draws(ARGS, 1)), Ok(()));
    // A count buffer takes the count form, which does not need it.
    assert_eq!(
        with(
            &no_multi,
            IndirectArgs::mesh_draws(ARGS, 2).counted_by(COUNT)
        ),
        Ok(())
    );
    // `drawIndirectCount`.
    let no_count = DrawCaps {
        draw_indirect_count: false,
        ..caps
    };
    assert_eq!(
        with(
            &no_count,
            IndirectArgs::mesh_draws(ARGS, 1).counted_by(COUNT)
        ),
        unsupported("draw indirect count")
    );
    assert_eq!(with(&no_count, IndirectArgs::mesh_draws(ARGS, 2)), Ok(()));
    // `maxDrawIndirectCount`, one past it and at it.
    let limited = DrawCaps {
        max_draw_indirect_count: 4,
        ..caps
    };
    assert_eq!(
        with(
            &limited,
            IndirectArgs::mesh_draws(ARGS, 5).counted_by(COUNT)
        ),
        unsupported("indirect draw count")
    );
    assert_eq!(
        with(
            &limited,
            IndirectArgs::mesh_draws(ARGS, 4).counted_by(COUNT)
        ),
        Ok(())
    );
    assert_eq!(
        with(&limited, IndirectArgs::mesh_draws(ARGS, 5)),
        unsupported("indirect draw count")
    );
}

#[test]
fn an_indirect_draw_of_the_wrong_kind_is_refused_both_ways() {
    let caps = caps();
    let bound = graphics_bound(constants_only());
    let state = ready();
    // A mesh draw on a vertex pipeline.
    assert_eq!(
        mesh_indirect(
            &state,
            &bound,
            false,
            IndirectArgs::mesh_draws(ARGS, 1),
            &caps
        )
        .map(|_| ()),
        Err(MESH_DRAW_ON_VERTEX)
    );
    // A vertex draw, plain or indexed, on a mesh pipeline.
    let outputs = mesh_outputs();
    for indexed in [false, true] {
        let args = if indexed {
            IndirectArgs::indexed_draws(ARGS, 1)
        } else {
            IndirectArgs::draws(ARGS, 1)
        };
        assert_eq!(
            check_draw_indirect(
                &state,
                Some(&bound),
                |_| Ok(Target {
                    outputs: &outputs,
                    texture_set: false,
                    mesh: true,
                }),
                indexed,
                args,
                &caps,
                buffers,
                resolve_mesh_buffers
            )
            .map(|_| ()),
            Err(VERTEX_DRAW_ON_MESH),
            "indexed {indexed}"
        );
    }
}

#[test]
fn an_indirect_mesh_draw_keeps_the_graphics_rows() {
    let caps = caps();
    let args = IndirectArgs::mesh_draws(ARGS, 1);
    let bound = graphics_bound(constants_only());
    let run = |state: &DrawState, bound: &Bound| {
        mesh_indirect(state, bound, true, args, &caps).map(|_| ())
    };
    assert_eq!(
        run(&DrawState::default(), &bound),
        invalid("draw needs an active render pass")
    );
    assert_eq!(
        run(
            &DrawState {
                scissors: 0,
                ..ready()
            },
            &bound
        ),
        unsupported("draw without a viewport and scissor")
    );
    assert_eq!(run(&ready(), &graphics_bound(table())), Err(UNBOUND_TABLE));
    assert_eq!(
        run(
            &ready(),
            &graphics_bound(vec![Field::Heap {
                at: 0,
                class: HeapClass::Sampler,
            }])
        ),
        Err(UNSET_HEAP)
    );
}

#[test]
fn read_only_depth_pass_refuses_writes_and_clears_and_allows_reads() {
    let caps = caps();
    let bound = graphics_bound(constants_only());
    let views = [color(0, 16), depth(1, 16, Format::D32FloatS8Uint)];
    let colors = [ColorAttachment::clear(view(0), [0.0; 4])];
    let pass_desc = RenderPassDesc::color(&colors).with_depth(DepthAttachment::read_only(view(1)));
    let planned = plan(&pass_desc, &views).unwrap();
    assert!(planned.depth_read_only);
    assert_eq!(
        planned.depth,
        Some((
            Ops {
                load: vk::AttachmentLoadOp::LOAD,
                store: vk::AttachmentStoreOp::NONE,
            },
            Some(Ops {
                load: vk::AttachmentLoadOp::LOAD,
                store: vk::AttachmentStoreOp::NONE,
            })
        ))
    );

    let ro_state = DrawState {
        pass: Some(planned.pass.clone()),
        viewports: 1,
        scissors: 1,
        ..DrawState::default()
    };
    assert_eq!(
        super::draws::check_clear(&views[1], Clear::Depth(1.0, 0), Some(&planned.pass), &caps),
        invalid("depth clear in a read-only depth pass")
    );

    let mut writes_depth = outputs();
    writes_depth.depth = Some(Format::D32FloatS8Uint);
    writes_depth.writes_depth = true;
    writes_depth.reads = Vec::new();
    assert_eq!(
        draw_with(
            &ro_state,
            Some(&bound),
            &writes_depth,
            false,
            Draw::Plain(DrawArgs::new(3)),
            &caps
        ),
        invalid("depth write in a read-only depth pass")
    );

    let writes_stencil = Outputs {
        writes_depth: false,
        writes_stencil: true,
        ..writes_depth.clone()
    };
    assert_eq!(
        draw_with(
            &ro_state,
            Some(&bound),
            &writes_stencil,
            false,
            Draw::Plain(DrawArgs::new(3)),
            &caps
        ),
        invalid("stencil write in a read-only depth pass")
    );

    let read_only_pipe = Outputs {
        writes_stencil: false,
        ..writes_stencil
    };
    assert!(draw_with(
        &ro_state,
        Some(&bound),
        &read_only_pipe,
        false,
        Draw::Plain(DrawArgs::new(3)),
        &caps
    )
    .is_ok());
}

#[test]
fn sparse_render_pass_ex_and_outputs_keep_slot_alignment() {
    use gantry_host_api::command::RenderPassDescEx;
    let views = [color(0, 16), color(1, 16)];
    let slots = [
        None,
        Some(ColorAttachment::clear(view(0), [0.0; 4])),
        None,
        Some(ColorAttachment::load(view(1))),
    ];
    let ex = RenderPassDescEx::new(&slots);
    let planned = super::draws::pass_plan_ex(&ex, &caps(), |id| {
        views
            .get(id.index() as usize)
            .cloned()
            .ok_or(GpuError::InvalidHandle)
    })
    .unwrap();
    assert_eq!(
        planned.pass.colors,
        vec![
            None,
            Some(Format::R8G8B8A8Unorm),
            None,
            Some(Format::R8G8B8A8Unorm)
        ]
    );
    assert!(planned.colors[0].is_none());
    assert!(planned.colors[1].is_some());
    assert!(planned.colors[2].is_none());
    assert!(planned.colors[3].is_some());
}

#[test]
fn dispatch_indirect_ex_checks_alignment_stride_count_and_count_address() {
    use super::draws::{check_dispatch_indirect_ex, MAX_COMPUTE_INDIRECT_DISPATCHES};
    let bound = Bound {
        pipeline: BoundPipeline::Compute(ComputePipelineId::new(0, 0)),
        signature: RootSignatureId::new(0, 0),
        layout: layout(constants_only()),
        tables: 0,
        heaps: Default::default(),
    };
    let indirect_usage = BufferUsage {
        indirect: true,
        ..BufferUsage::NONE
    };
    let resolve = |addr: u64| -> Option<(BufferId, u64, BufferDesc)> {
        if (0x1000..0x2000).contains(&addr) {
            Some((
                BufferId::new(0, 0),
                addr - 0x1000,
                BufferDesc::new(0x1000, indirect_usage),
            ))
        } else if (0x3000..0x3100).contains(&addr) {
            Some((
                BufferId::new(1, 0),
                addr - 0x3000,
                BufferDesc::new(0x100, indirect_usage),
            ))
        } else {
            None
        }
    };
    assert_eq!(
        check_dispatch_indirect_ex(
            Some(&bound),
            |_| Ok(false),
            IndirectArgs::dispatches(0x1002, 2, 16),
            resolve
        ),
        invalid("indirect dispatch address alignment")
    );
    assert_eq!(
        check_dispatch_indirect_ex(
            Some(&bound),
            |_| Ok(false),
            IndirectArgs::dispatches(0x1000, 2, 8),
            resolve
        ),
        invalid("indirect dispatch stride smaller than record")
    );
    assert_eq!(
        check_dispatch_indirect_ex(
            Some(&bound),
            |_| Ok(false),
            IndirectArgs::dispatches(0x1000, MAX_COMPUTE_INDIRECT_DISPATCHES + 1, 12),
            resolve
        ),
        unsupported("indirect dispatch count")
    );
    assert_eq!(
        check_dispatch_indirect_ex(
            Some(&bound),
            |_| Ok(false),
            IndirectArgs {
                count_address: Some(0x3002),
                ..IndirectArgs::dispatches(0x1000, 2, 16)
            },
            resolve
        ),
        invalid("indirect count address alignment")
    );
    let ok = check_dispatch_indirect_ex(
        Some(&bound),
        |_| Ok(false),
        IndirectArgs {
            count_address: Some(0x3000),
            ..IndirectArgs::dispatches(0x1000, 4, 16)
        },
        resolve,
    )
    .unwrap();
    assert_eq!(ok.count, 4);
    assert_eq!(ok.count_buffer, Some((BufferId::new(1, 0), 0)));
}

#[test]
fn attachmentless_render_pass_requires_explicit_non_empty_area_and_single_sample_match() {
    use gantry_host_api::command::RenderPassDescEx;
    let empty_views: [Attached; 0] = [];
    // No attachments and no explicit area stays refused.
    assert_eq!(
        plan(&RenderPassDesc::color(&[]), &empty_views),
        invalid("render pass has no attachments")
    );
    assert_eq!(
        super::draws::pass_plan_ex(&RenderPassDescEx::new(&[None, None]), &caps(), |_| {
            Err(GpuError::InvalidHandle)
        }),
        invalid("render pass has no attachments")
    );
    // Zero-dimension explicit areas are refused.
    assert_eq!(
        plan(
            &RenderPassDesc::color(&[]).in_area(Rect::new(0, 0, 0, 64)),
            &empty_views
        ),
        invalid("empty render area")
    );
    assert_eq!(
        plan(
            &RenderPassDesc::color(&[]).in_area(Rect::new(0, 0, 64, 0)),
            &empty_views
        ),
        invalid("empty render area")
    );
    // An explicit area exceeding framebuffer limits is refused.
    let small_fb = DrawCaps {
        max_framebuffer: [64, 64, 1],
        ..caps()
    };
    assert_eq!(
        super::draws::pass_plan(
            &RenderPassDesc::color(&[]).in_area(Rect::new(32, 0, 33, 16)),
            &small_fb,
            |_| Err(GpuError::InvalidHandle),
        ),
        unsupported("render area exceeds the framebuffer limits")
    );
    // Non-empty explicit area succeeds with sample count 1 and 1 layer.
    let planned = plan(
        &RenderPassDesc::color(&[]).in_area(Rect::new(0, 0, 64, 64)),
        &empty_views,
    )
    .unwrap();
    assert!(planned.pass.colors.is_empty());
    assert_eq!(planned.pass.depth, None);
    assert_eq!(planned.pass.samples, 1);
    assert_eq!(planned.area, Rect::new(0, 0, 64, 64));
    assert_eq!(planned.layers, 1);

    // Sparse all-None slots with an explicit area also succeed with sample count 1.
    let sparse_planned = super::draws::pass_plan_ex(
        &RenderPassDescEx::new(&[None, None]).with_area(Rect::new(0, 0, 32, 16)),
        &caps(),
        |_| Err(GpuError::InvalidHandle),
    )
    .unwrap();
    assert_eq!(sparse_planned.pass.colors, vec![None, None]);
    assert_eq!(sparse_planned.pass.depth, None);
    assert_eq!(sparse_planned.pass.samples, 1);

    // Draw validation against the attachment-less pass: 1-sample empty pipeline passes;
    // 4-sample or colour-target pipelines are refused.
    let mut state = DrawState {
        pass: Some(planned.pass),
        viewports: 1,
        scissors: 1,
        ..DrawState::default()
    };
    let bound = Bound {
        pipeline: BoundPipeline::Graphics(GraphicsPipelineId::new(0, 0)),
        signature: RootSignatureId::new(0, 0),
        layout: layout(constants_only()),
        tables: 0,
        heaps: Default::default(),
    };
    let empty_1 = Outputs {
        colors: Vec::new(),
        depth: None,
        writes_depth: false,
        writes_stencil: false,
        samples: 1,
        reads: Vec::new(),
    };
    let empty_4 = Outputs {
        samples: 4,
        ..empty_1.clone()
    };
    let color_1 = Outputs {
        colors: vec![Some(Format::R8G8B8A8Unorm)],
        ..empty_1.clone()
    };
    let draw_with = |outputs: &Outputs, state: &DrawState| {
        check_draw(
            state,
            Some(&bound),
            |_| {
                Ok(Target {
                    outputs,
                    texture_set: false,
                    mesh: false,
                })
            },
            Draw::Plain(DrawArgs::new(3)),
            &caps(),
            |_| Err(GpuError::InvalidHandle),
        )
    };
    assert!(draw_with(&empty_1, &state).is_ok());
    assert_eq!(
        draw_with(&empty_4, &state),
        invalid("draw sample count does not match the pass")
    );
    assert_eq!(
        draw_with(&color_1, &state),
        invalid("draw attachments do not match the pipeline")
    );
    state.pass = None;
}
