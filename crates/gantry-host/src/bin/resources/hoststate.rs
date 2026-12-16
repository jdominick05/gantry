//! Depth bounds test and conservative rasterization, `resources --vkhost`
//! (#360; D3D12's `DepthBoundsTestEnable` to `OMSetDepthBounds`, and its
//! `ConservativeRaster` rasterizer mode): `DepthState::depth_bounds_test`
//! with `HostGpu::set_depth_bounds`, and
//! `RasterState::conservative_raster`, on a real device and read back.
//!
//! Depth bounds: an 8x2 `R8G8B8A8Unorm` target over a `D32Float` plane whose
//! stored depth is prepared column by column (0, 1/8, 1/4, 3/8, 5/8, 3/4,
//! 7/8, 1) by scissored depth-only draws. One bounds pipeline then draws
//! the full target four times, the range changed between draws and never
//! set before the first: the default `[0, 1]` colours every column, then
//! `[1/4, 3/4]`, `[1/2, 1]` and `[0, 0]` each colour exactly the columns
//! whose stored depth lies in the range, endpoints included, so the
//! readback is the CPU model's colours byte for byte. Named refusals: a
//! bounds test with no depth attachment, a range outside `[0, 1]` or
//! inverted (between the draws, the list records on), the range on a
//! compute list and on a list that is not recording. A named `SKIPPED:`
//! line stands in where the device has no `depthBounds` feature, and the
//! bounds pipeline and the range are then refused by name instead.
//!
//! Conservative rasterization: a thin 16x16 triangle (no pixel centre lies
//! on an edge) drawn off and on. Off is the exact centre-inside rule. On
//! must generate every pixel whose square the triangle touches at all
//! (the overestimate rule at a base size of 0) and no pixel farther than
//! the device's reported `primitiveOverestimationSize` growth (plus the
//! pixel's half diagonal and half a pixel of latitude in how the growth
//! is applied) from the triangle; between those bounds the exact set is
//! the implementation's, so the demo asserts the documented bound and
//! prints the counts and the farthest pixel centre it observed. A named
//! `SKIPPED:` line stands in where the device has no
//! `VK_EXT_conservative_rasterization`, and a conservative pipeline is
//! then refused by name instead.
//!
//! The mesh variants are in `mesh.rs`, beside the mesh stencil section.

use anyhow::{ensure, Result};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, ColorAttachment, CommandListKind, DepthAttachment, DrawArgs, Extent3, LoadOp,
    RenderPassDesc, RootConstants, ScissorRect, StoreOp, SubmitDesc, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::CompareOp;
use gantry_host_api::pipeline::{
    ColorWriteMask, ConservativeRaster, DepthState, GraphicsPipelineDesc, PrimitiveTopology,
    RasterState, RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
    ShaderStage, VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{GpuError, HostGpu, RootSignatureId};

use super::vkhost::{at, fill, read, rows, spirv, DEADLINE_NS};

/// The root signature both halves draw through: the colour constants.
fn signature(host: &dyn HostGpu, dwords: u32) -> Result<RootSignatureId> {
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: dwords,
    }];
    Ok(host.create_root_signature(&RootSignatureDesc::new(&params))?)
}

fn unorm(rgba: [u8; 4]) -> [f32; 4] {
    rgba.map(|c| f32::from(c) / 255.0)
}

const WRONG_KIND: GpuError = GpuError::InvalidArgument("command list kind does not allow this");
const NOT_RECORDING: GpuError = GpuError::InvalidArgument("command list is not recording");

// ── depth bounds ─────────────────────────────────────────────────────────────

const BOUNDS_WIDTH: u32 = 8;
const BOUNDS_HEIGHT: u32 = 2;
/// The stored depth of each column, prepared by the depth-only draws.
/// Every value is exact in binary floating point, and the ranges below
/// meet several of them exactly, so inclusivity is read back too.
const COLUMN_DEPTHS: [f32; BOUNDS_WIDTH as usize] =
    [0.0, 0.125, 0.25, 0.375, 0.625, 0.75, 0.875, 1.0];
const BOUNDS_CLEAR: [u8; 4] = [51, 102, 204, 85];
const DEFAULT_COLOUR: [u8; 4] = [250, 250, 250, 255];
const RED: [u8; 4] = [250, 0, 0, 255];
const GREEN: [u8; 4] = [0, 250, 0, 255];
const BLUE: [u8; 4] = [0, 0, 250, 255];

/// One full-target draw of the bounds pipeline. `range: None` sets nothing:
/// the list's current range (the default `[0, 1]` for the first draw).
struct BoundsStep {
    range: Option<(f32, f32)>,
    colour: [u8; 4],
}

fn bounds_script() -> [BoundsStep; 4] {
    [
        BoundsStep {
            range: None,
            colour: DEFAULT_COLOUR,
        },
        BoundsStep {
            range: Some((0.25, 0.75)),
            colour: RED,
        },
        BoundsStep {
            range: Some((0.5, 1.0)),
            colour: GREEN,
        },
        BoundsStep {
            range: Some((0.0, 0.0)),
            colour: BLUE,
        },
    ]
}

/// The colour target after `steps`, by the bounds rule: a pixel keeps its
/// colour unless its column's stored depth is in the step's range.
fn bounds_model(steps: &[BoundsStep]) -> Vec<[u8; 4]> {
    let mut pixels = vec![BOUNDS_CLEAR; (BOUNDS_WIDTH * BOUNDS_HEIGHT) as usize];
    let mut range = (0.0f32, 1.0f32);
    for step in steps {
        if let Some(next) = step.range {
            range = next;
        }
        for y in 0..BOUNDS_HEIGHT {
            for x in 0..BOUNDS_WIDTH {
                let depth = COLUMN_DEPTHS[x as usize];
                if range.0 <= depth && depth <= range.1 {
                    pixels[(y * BOUNDS_WIDTH + x) as usize] = step.colour;
                }
            }
        }
    }
    pixels
}

fn depth_bounds(host: &dyn HostGpu) -> Result<String> {
    let signature = signature(host, 4)?;
    let members: [spirv::Member; 4] = [(0, 1), (4, 1), (8, 1), (12, 1)];
    let vertex_words = spirv::position(&members);
    let fragment_words = spirv::constant_colour(&members);
    let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
    let make = |depth_format: Option<Format>, depth: DepthState, colour: bool| {
        let write_mask = if colour {
            ColorWriteMask::ALL
        } else {
            ColorWriteMask::NONE
        };
        let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm).with_write_mask(write_mask)];
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&vertex_words),
                "main",
            ),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&fragment_words),
                "main",
            ),
            vertices: &vertices,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format,
            depth,
            raster: RasterState::default(),
            sample_count: 1,
        })
    };
    let write_depth = DepthState {
        test: true,
        write: true,
        compare: CompareOp::Always,
        stencil: None,
        depth_bounds_test: false,
    };
    let bounded = DepthState {
        write: false,
        depth_bounds_test: true,
        ..write_depth
    };

    // A bounds test needs a depth attachment: refused by name with none,
    // accepted on a depth-only format. The same pipeline with the bounds
    // test off is accepted with none.
    let refused_bounds = make(None, bounded, true);
    ensure!(
        refused_bounds
            == Err(GpuError::InvalidArgument(
                "depth bounds without a depth format"
            )),
        "a bounds pipeline with no depth attachment: {refused_bounds:?}"
    );
    host.destroy_graphics_pipeline(make(None, DepthState::disabled(), true)?);

    if !host.features().depth_bounds {
        // The range is the capability's name on every call, and the list
        // records on after it.
        let list = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(list)?;
        let refused = host.set_depth_bounds(list, 0.25, 0.75);
        ensure!(
            refused == Err(GpuError::Unsupported("depth bounds")),
            "the depth bounds range without the feature: {refused:?}"
        );
        host.end_command_list(list)?;
        host.destroy_command_list(list);
        host.destroy_root_signature(signature);
        return Ok(
            "SKIPPED: the device has no depthBounds feature (a bounds pipeline with no \
             depth attachment is refused by name, and the range answers \
             Unsupported(\"depth bounds\"))"
                .to_string(),
        );
    }

    let steps = bounds_script();
    let expected = bounds_model(&steps);
    // The model must exercise what the demo claims: the default range
    // recolours nothing (every column is in `[0, 1]` and the first draw
    // colours them all), each later range recolours some columns and
    // discards the rest, and the endpoint-only range keeps column 0.
    let col = |pixels: &[[u8; 4]], x: u32| pixels[x as usize];
    ensure!(
        col(&expected, 0) == BLUE
            && col(&expected, 1) == DEFAULT_COLOUR
            && col(&expected, 2) == RED
            && col(&expected, 3) == RED
            && col(&expected, 4) == GREEN
            && col(&expected, 7) == GREEN,
        "the bounds model is {expected:?}"
    );

    let writer = make(Some(Format::D32Float), write_depth, false)?;
    let bounds = make(Some(Format::D32Float), bounded, true)?;

    let target_usage = TextureUsage {
        render_target: true,
        copy_source: true,
        ..TextureUsage::NONE
    };
    let target = host.create_texture(
        &TextureDesc::texture_2d(
            BOUNDS_WIDTH,
            BOUNDS_HEIGHT,
            Format::R8G8B8A8Unorm,
            target_usage,
        )
        .starting_in(ResourceState::RenderTarget),
    )?;
    let target_view =
        host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;
    let depth_usage = TextureUsage {
        depth_stencil: true,
        ..TextureUsage::NONE
    };
    let depth = host.create_texture(
        &TextureDesc::texture_2d(BOUNDS_WIDTH, BOUNDS_HEIGHT, Format::D32Float, depth_usage)
            .starting_in(ResourceState::DepthStencilWrite),
    )?;
    let depth_view =
        host.create_texture_view(&TextureViewDesc::level_zero(depth, Format::D32Float))?;

    // One full-screen triangle per column depth, so a scissored draw over
    // a column stores exactly that depth there.
    let mut depth_buffers = Vec::new();
    for &z in &COLUMN_DEPTHS {
        let positions: [[f32; 3]; 3] = [[-1.0, -1.0, z], [3.0, -1.0, z], [-1.0, 3.0, z]];
        let bytes: Vec<u8> = positions
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let buffer = host.create_buffer(
            &BufferDesc::new(bytes.len() as u64, BufferUsage::VERTEX)
                .in_memory(MemoryClass::Upload),
        )?;
        fill(host, buffer, &bytes)?;
        depth_buffers.push((buffer, bytes.len() as u64));
    }
    let row_bytes = u64::from(BOUNDS_WIDTH) * 4;
    let readback_bytes = row_bytes * u64::from(BOUNDS_HEIGHT);
    let readback = host.create_buffer(
        &BufferDesc::new(readback_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    fill(host, readback, &vec![0xee; readback_bytes as usize])?;

    let list = host.create_command_list(CommandListKind::Graphics)?;
    host.begin_command_list(list)?;
    let clear = [ColorAttachment::clear(target_view, unorm(BOUNDS_CLEAR))];
    let attachment = DepthAttachment {
        view: depth_view,
        depth_load: LoadOp::Clear,
        depth_store: StoreOp::Store,
        stencil_load: LoadOp::Clear,
        stencil_store: StoreOp::Discard,
        clear_depth: 1.0,
        clear_stencil: 0,
        read_only: false,
        stencil_read_only: None,
    };
    host.begin_render_pass(list, &RenderPassDesc::color(&clear).with_depth(attachment))?;
    host.set_viewports(
        list,
        &[Viewport::new(
            0.0,
            0.0,
            BOUNDS_WIDTH as f32,
            BOUNDS_HEIGHT as f32,
        )],
    )?;
    // Prepare the stored depths, one scissored column at a time. The
    // writer pipeline writes no colour, so its constants are never read.
    host.bind_graphics_pipeline(list, writer)?;
    for (x, &(buffer, size)) in depth_buffers.iter().enumerate() {
        host.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer,
                offset: 0,
                stride: 12,
                size,
            }],
        )?;
        host.set_scissors(list, &[ScissorRect::new(x as i32, 0, 1, BOUNDS_HEIGHT)])?;
        host.draw(list, DrawArgs::new(3))?;
    }
    // The bounds draws: full target, one pipeline, the range changed
    // between draws (and never set before the first).
    host.set_scissors(list, &[ScissorRect::new(0, 0, BOUNDS_WIDTH, BOUNDS_HEIGHT)])?;
    host.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: depth_buffers[4].0,
            offset: 0,
            stride: 12,
            size: depth_buffers[4].1,
        }],
    )?;
    host.bind_graphics_pipeline(list, bounds)?;
    for (index, step) in steps.iter().enumerate() {
        if let Some((min_depth, max_depth)) = step.range {
            host.set_depth_bounds(list, min_depth, max_depth)?;
        }
        if index == 2 {
            // An inverted range and a NaN range are refused by name and
            // record nothing: the draws around them still land.
            for (min_depth, max_depth) in [(0.75, 0.25), (0.0, f32::NAN)] {
                let refused = host.set_depth_bounds(list, min_depth, max_depth);
                ensure!(
                    refused == Err(GpuError::InvalidArgument("depth bounds range")),
                    "the range {min_depth}..={max_depth}: {refused:?}"
                );
            }
        }
        host.set_root_constants(
            list,
            RootConstants::new(0, &unorm(step.colour).map(f32::to_bits)),
        )?;
        host.draw(list, DrawArgs::new(3))?;
    }
    host.end_render_pass(list)?;
    host.barriers(
        list,
        &[
            Barrier::texture(
                target,
                SubresourceRange::single(TextureAspect::Color),
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ),
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    host.copy_texture_to_buffer(
        list,
        &rows(
            readback,
            0,
            row_bytes as u32,
            at(target, TextureAspect::Color, 0, 0, 0, 0),
            Extent3::texture_2d(BOUNDS_WIDTH, BOUNDS_HEIGHT),
        ),
    )?;
    host.end_command_list(list)?;
    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    host.destroy_fence(fence);

    let got = read(host, readback, readback_bytes)?;
    for (index, want) in expected.iter().enumerate() {
        let pixel = &got[index * 4..index * 4 + 4];
        ensure!(
            pixel == want,
            "depth bounds pixel ({}, {}): got {pixel:?}, expected {want:?} (stored depth {})",
            index as u32 % BOUNDS_WIDTH,
            index as u32 / BOUNDS_WIDTH,
            COLUMN_DEPTHS[index % BOUNDS_WIDTH as usize],
        );
    }

    // The range is graphics list state: refused by name elsewhere.
    host.destroy_command_list(list);
    let compute = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(compute)?;
    let refused = host.set_depth_bounds(compute, 0.25, 0.75);
    ensure!(
        refused == Err(WRONG_KIND),
        "a range on a compute list: {refused:?}"
    );
    host.end_command_list(compute)?;
    let idle = host.create_command_list(CommandListKind::Graphics)?;
    let refused = host.set_depth_bounds(idle, 0.25, 0.75);
    ensure!(
        refused == Err(NOT_RECORDING),
        "a range on a list that is not recording: {refused:?}"
    );
    host.destroy_command_list(idle);
    host.destroy_command_list(compute);

    for (buffer, _) in depth_buffers {
        host.destroy_buffer(buffer);
    }
    host.destroy_buffer(readback);
    host.destroy_texture_view(depth_view);
    host.destroy_texture(depth);
    host.destroy_texture_view(target_view);
    host.destroy_texture(target);
    host.destroy_graphics_pipeline(bounds);
    host.destroy_graphics_pipeline(writer);
    host.destroy_root_signature(signature);

    let coloured: Vec<&str> = ["default", "red", "green", "blue"]
        .into_iter()
        .filter(|name| {
            let colour = match *name {
                "default" => DEFAULT_COLOUR,
                "red" => RED,
                "green" => GREEN,
                _ => BLUE,
            };
            expected.iter().any(|&pixel| pixel == colour)
        })
        .collect();
    Ok(format!(
        "{} draws through one pipeline over prepared depths {COLUMN_DEPTHS:?} exact \
         (the {} range, endpoints included, discards exactly the columns outside it; \
         the first draw read the default range; a bounds test with no depth attachment, \
         inverted and NaN ranges, a compute list and a closed list are refused by name)",
        steps.len(),
        coloured.join(", "),
    ))
}

// ── conservative rasterization ───────────────────────────────────────────────

/// A triangle in pixel coordinates (`x` right, `y` down from the top).
pub(crate) type Triangle = [[f64; 2]; 3];

const CONS_WIDTH: u32 = 16;
const CONS_HEIGHT: u32 = 16;
/// The thin triangle: pixel corners (2, 2), (14, 5), (4, 14). No pixel
/// centre lies on an edge (each edge's cross product at a centre is a
/// half-integer that cannot vanish), so the off rule is exact.
pub(crate) const CONS_TRIANGLE: Triangle = [[2.0, 2.0], [14.0, 5.0], [4.0, 14.0]];
const CONS_CLEAR: [u8; 4] = [10, 20, 30, 40];
const CONS_DRAW: [u8; 4] = [240, 200, 40, 255];

fn edge(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

/// Whether pixel centre `(x + 0.5, y + 0.5)` is strictly inside `tri`:
/// the exact (non-conservative) coverage rule.
pub(crate) fn center_inside(tri: &Triangle, x: u32, y: u32) -> bool {
    let p = [f64::from(x) + 0.5, f64::from(y) + 0.5];
    let e = [
        edge(tri[0], tri[1], p),
        edge(tri[1], tri[2], p),
        edge(tri[2], tri[0], p),
    ];
    e.iter().all(|&v| v > 0.0) || e.iter().all(|&v| v < 0.0)
}

/// Whether the pixel square `[x, x+1] x [y, y+1]` meets `tri` at all,
/// edges and corners included: the overestimate rule at a base size of 0.
/// Both are convex, so a separating-axis test over the square's axes and
/// the triangle's edge normals decides it.
pub(crate) fn square_intersects(tri: &Triangle, x: u32, y: u32) -> bool {
    let square = [
        [f64::from(x), f64::from(y)],
        [f64::from(x) + 1.0, f64::from(y)],
        [f64::from(x) + 1.0, f64::from(y) + 1.0],
        [f64::from(x), f64::from(y) + 1.0],
    ];
    let overlaps = |axis: [f64; 2]| {
        let span = |points: &[[f64; 2]]| {
            points
                .iter()
                .map(|point| point[0] * axis[0] + point[1] * axis[1])
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), value| {
                    (lo.min(value), hi.max(value))
                })
        };
        let (square_lo, square_hi) = span(&square);
        let (tri_lo, tri_hi) = span(tri);
        // Touching counts: the rule includes the primitive's edges and the
        // pixel's sides and corners.
        square_lo <= tri_hi && tri_lo <= square_hi
    };
    let mut axes = vec![[1.0, 0.0], [0.0, 1.0]];
    for i in 0..3 {
        let (a, b) = (tri[i], tri[(i + 1) % 3]);
        axes.push([-(b[1] - a[1]), b[0] - a[0]]);
    }
    axes.iter().all(|&axis| overlaps(axis))
}

fn dist_point_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (ab, ap) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
    let length2 = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if length2 == 0.0 {
        0.0
    } else {
        ((ap[0] * ab[0] + ap[1] * ab[1]) / length2).clamp(0.0, 1.0)
    };
    let closest = [a[0] + t * ab[0], a[1] + t * ab[1]];
    (p[0] - closest[0]).hypot(p[1] - closest[1])
}

/// The distance from pixel centre `(x + 0.5, y + 0.5)` to `tri` (0 inside).
pub(crate) fn center_distance(tri: &Triangle, x: u32, y: u32) -> f64 {
    let p = [f64::from(x) + 0.5, f64::from(y) + 0.5];
    if center_inside(tri, x, y) {
        return 0.0;
    }
    (0..3)
        .map(|i| dist_point_segment(p, tri[i], tri[(i + 1) % 3]))
        .fold(f64::INFINITY, f64::min)
}

/// The pixel-coordinate triangle as NDC positions for a `width` x `height`
/// viewport (`y = -1` at the top row, as the host maps viewports).
fn ndc_positions(width: u32, height: u32) -> [[f32; 3]; 3] {
    CONS_TRIANGLE.map(|[px, py]| {
        [
            (2.0 * px / f64::from(width) - 1.0) as f32,
            (2.0 * py / f64::from(height) - 1.0) as f32,
            0.0,
        ]
    })
}

/// One frame of the conservative section: `pipeline` draws the thin
/// triangle into a cleared target, read back.
#[allow(clippy::too_many_arguments)]
fn conservative_frame(
    host: &dyn HostGpu,
    pipeline: gantry_host_api::GraphicsPipelineId,
    vertex_buffer: gantry_host_api::BufferId,
    vertex_size: u64,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    use ResourceState::{Common, CopyDest, CopySource, RenderTarget};
    let usage = TextureUsage {
        render_target: true,
        copy_source: true,
        ..TextureUsage::NONE
    };
    let target = host.create_texture(
        &TextureDesc::texture_2d(width, height, Format::R8G8B8A8Unorm, usage)
            .starting_in(RenderTarget),
    )?;
    let view =
        host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;
    let bytes = u64::from(width * height * 4);
    let readback = host.create_buffer(
        &BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    fill(host, readback, &vec![0xee; bytes as usize])?;
    let list = host.create_command_list(CommandListKind::Graphics)?;
    host.begin_command_list(list)?;
    let clear = [ColorAttachment::clear(view, unorm(CONS_CLEAR))];
    host.begin_render_pass(list, &RenderPassDesc::color(&clear))?;
    host.set_viewports(
        list,
        &[Viewport::new(0.0, 0.0, width as f32, height as f32)],
    )?;
    host.set_scissors(list, &[ScissorRect::new(0, 0, width, height)])?;
    host.bind_graphics_pipeline(list, pipeline)?;
    host.set_root_constants(
        list,
        RootConstants::new(0, &unorm(CONS_DRAW).map(f32::to_bits)),
    )?;
    host.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vertex_buffer,
            offset: 0,
            stride: 12,
            size: vertex_size,
        }],
    )?;
    host.draw(list, DrawArgs::new(3))?;
    host.end_render_pass(list)?;
    host.barriers(
        list,
        &[
            Barrier::texture(
                target,
                SubresourceRange::single(TextureAspect::Color),
                RenderTarget,
                CopySource,
            ),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    host.copy_texture_to_buffer(
        list,
        &rows(
            readback,
            0,
            width * 4,
            at(target, TextureAspect::Color, 0, 0, 0, 0),
            Extent3::texture_2d(width, height),
        ),
    )?;
    host.end_command_list(list)?;
    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    let pixels = read(host, readback, bytes)?;
    host.destroy_fence(fence);
    host.destroy_command_list(list);
    host.destroy_buffer(readback);
    host.destroy_texture_view(view);
    host.destroy_texture(target);
    Ok(pixels)
}

/// Assert the two documented bounds of an overestimate draw of `tri` into a
/// `width` x `height` target: every pixel whose square the triangle touches
/// is drawn, and no drawn pixel's centre is farther than the device's base
/// overestimation `size` (plus the pixel half diagonal and half a pixel of
/// growth latitude) from the triangle. `draw` and `clear` are the pixel
/// colours. Returns `(drawn, touched, farthest centre distance drawn)`.
pub(crate) fn check_overestimate(
    what: &str,
    pixels: &[u8],
    tri: &Triangle,
    width: u32,
    height: u32,
    draw: [u8; 4],
    clear: [u8; 4],
    size: f32,
) -> Result<(usize, usize, f64)> {
    let bound = f64::from(size) + std::f64::consts::FRAC_1_SQRT_2 + 0.5 + 1e-9;
    let (mut drawn, mut touched, mut farthest) = (0usize, 0usize, 0.0f64);
    for y in 0..height {
        for x in 0..width {
            let at = ((y * width + x) * 4) as usize;
            let pixel: [u8; 4] = pixels[at..at + 4].try_into().unwrap();
            ensure!(
                pixel == draw || pixel == clear,
                "{what}: pixel ({x}, {y}) is {pixel:?}, neither the draw nor the clear colour"
            );
            if square_intersects(tri, x, y) {
                touched += 1;
                ensure!(
                    pixel == draw,
                    "{what}: pixel ({x}, {y}) touches the triangle but was not drawn"
                );
            }
            if pixel == draw {
                drawn += 1;
                let distance = center_distance(tri, x, y);
                farthest = farthest.max(distance);
                ensure!(
                    distance <= bound,
                    "{what}: pixel ({x}, {y}) drawn at centre distance {distance} from the triangle, past the bound {bound} (base size {size})"
                );
            }
        }
    }
    Ok((drawn, touched, farthest))
}

fn conservative(host_vk: &VkHost) -> Result<String> {
    let host: &dyn HostGpu = host_vk;
    let size = host_vk
        .context()
        .features
        .conservative_raster_limits
        .primitive_overestimation_size;
    let signature = signature(host, 4)?;
    let members: [spirv::Member; 4] = [(0, 1), (4, 1), (8, 1), (12, 1)];
    let vertex_words = spirv::position(&members);
    let fragment_words = spirv::constant_colour(&members);
    let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
    let make = |mode: ConservativeRaster| {
        let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: signature,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&vertex_words),
                "main",
            ),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&fragment_words),
                "main",
            ),
            vertices: &vertices,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default().with_conservative_raster(mode),
            sample_count: 1,
        })
    };

    if !host.features().conservative_rasterization {
        let refused = make(ConservativeRaster::Overestimate);
        ensure!(
            refused == Err(GpuError::Unsupported("conservative rasterization")),
            "a conservative pipeline without the extension: {refused:?}"
        );
        host.destroy_root_signature(signature);
        return Ok(
            "SKIPPED: the device has no VK_EXT_conservative_rasterization (a conservative \
             pipeline is refused by name)"
                .to_string(),
        );
    }

    let off = make(ConservativeRaster::Off)?;
    let on = make(ConservativeRaster::Overestimate)?;

    let positions = ndc_positions(CONS_WIDTH, CONS_HEIGHT);
    let bytes: Vec<u8> = positions
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let vertex_size = bytes.len() as u64;
    let vertex_buffer = host.create_buffer(
        &BufferDesc::new(vertex_size, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    fill(host, vertex_buffer, &bytes)?;

    // Off is the exact centre-inside rule, and the model must show the
    // triangle is thin enough that the any-part rule draws strictly more:
    // a pixel centre outside but whose square the triangle touches.
    let mut off_count = 0usize;
    let mut touched_count = 0usize;
    for y in 0..CONS_HEIGHT {
        for x in 0..CONS_WIDTH {
            off_count += center_inside(&CONS_TRIANGLE, x, y) as usize;
            touched_count += square_intersects(&CONS_TRIANGLE, x, y) as usize;
        }
    }
    ensure!(
        touched_count > off_count,
        "the model draws {off_count} pixels off and {touched_count} touching: the thin triangle does not separate them"
    );

    let got_off = conservative_frame(
        host,
        off,
        vertex_buffer,
        vertex_size,
        CONS_WIDTH,
        CONS_HEIGHT,
    )?;
    for y in 0..CONS_HEIGHT {
        for x in 0..CONS_WIDTH {
            let at = ((y * CONS_WIDTH + x) * 4) as usize;
            let want = if center_inside(&CONS_TRIANGLE, x, y) {
                CONS_DRAW
            } else {
                CONS_CLEAR
            };
            ensure!(
                &got_off[at..at + 4] == want,
                "conservative off: pixel ({x}, {y}) is {:?}, expected {want:?}",
                &got_off[at..at + 4]
            );
        }
    }

    let got_on = conservative_frame(
        host,
        on,
        vertex_buffer,
        vertex_size,
        CONS_WIDTH,
        CONS_HEIGHT,
    )?;
    let (drawn, touched, farthest) = check_overestimate(
        "conservative on",
        &got_on,
        &CONS_TRIANGLE,
        CONS_WIDTH,
        CONS_HEIGHT,
        CONS_DRAW,
        CONS_CLEAR,
        size,
    )?;
    ensure!(
        drawn > off_count,
        "conservative on drew {drawn} pixels, no more than off's {off_count}"
    );
    ensure!(
        touched == touched_count,
        "the model touched {touched} pixels, counted {touched_count} before"
    );

    host.destroy_buffer(vertex_buffer);
    host.destroy_graphics_pipeline(on);
    host.destroy_graphics_pipeline(off);
    host.destroy_root_signature(signature);

    Ok(format!(
        "thin triangle exact off ({off_count} pixels by the centre rule) and on \
         ({drawn} pixels: every one of the {touched} pixels whose square the triangle \
         touches, none past centre distance {farthest:.3} from it; the bound asserted is \
         the device base overestimation size {size} plus a pixel half diagonal and half \
         a pixel, inside which the exact set is the implementation's)"
    ))
}

/// Both halves, as one fragment of the `resources --vkhost` line.
pub fn run(host: &VkHost) -> Result<String> {
    let host_dyn: &dyn HostGpu = host;
    let bounds = depth_bounds(host_dyn)?;
    let conservative = conservative(host)?;
    Ok(format!(
        "depth bounds: {bounds} | conservative raster: {conservative}"
    ))
}
