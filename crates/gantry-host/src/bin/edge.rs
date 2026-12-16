//! V3d: adversarial boundaries of the command list: buffer and image copies,
//! clears, dynamic rendering, indexed draws, barriers, descriptor buffers and
//! dispatch.
//!
//! Every case is either refused with an `anyhow` error before the failing
//! command is recorded, or recorded and verified by readback. `--validation`
//! turns any Vulkan validation error into a failed run.
//!
//! `cargo run --release --bin edge -- [--device N] [--validation]`

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::barriers::{Barriers, ResourceState};
use gantry_host::command::CommandList;
use gantry_host::context::Context;
use gantry_host::descriptors::{DescriptorBuffer, Heap};
use gantry_host::graphics::{quad_vertices, GraphicsPipeline, QUAD_INDICES};
use gantry_host::pipeline::{
    Binding, BindingKind, ComputePipeline, DescriptorLayout, DescriptorPool, SetWriter,
};
use gantry_host::resources::{Allocator, Buffer, MemoryKind};
use gantry_host::sync::Frames;

/// The image side of every copy and render case.
const SIZE: u32 = 8;
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const PIXEL_BYTES: usize = (SIZE * SIZE * 4) as usize;
const PIXEL_COUNT: usize = (SIZE * SIZE) as usize;
const BUFFER_BYTES: u64 = 64;
const UPLOAD_PIXELS: u64 = 128;
/// Exact in UNORM.
const CLEAR: [f32; 4] = [16.0 / 255.0, 32.0 / 255.0, 48.0 / 255.0, 1.0];
const CLEAR_BYTES: [u8; 4] = [16, 32, 48, 255];
const RENDER_CLEAR: [f32; 4] = [1.0, 128.0 / 255.0, 64.0 / 255.0, 1.0];
const RENDER_BYTES: [u8; 4] = [255, 128, 64, 255];
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const RED_BYTES: [u8; 4] = [255, 0, 0, 255];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const GREEN_BYTES: [u8; 4] = [0, 255, 0, 255];
const QUAD_COLOR: [f32; 3] = [64.0 / 255.0, 128.0 / 255.0, 1.0];
const QUAD_BYTES: [u8; 4] = [64, 128, 255, 255];
const COUNT: u32 = 64;
const COUNT_BYTES: u64 = COUNT as u64 * 4;
const SENTINEL: u32 = 0xefef_efef;

const COMPUTE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < 64u) {
        data[i] = i * 9u + 5u;
    }
}
"#;

#[derive(Default)]
struct Tally {
    recorded: u32,
    refused: u32,
    value: u64,
}

fn expect_refused<T>(tally: &mut Tally, result: Result<T>, needle: &str) -> Result<()> {
    match result {
        Ok(_) => Err(anyhow!(
            "expected a refusal containing {needle:?}, but the call succeeded"
        )),
        Err(error) if error.to_string().contains(needle) => {
            tally.refused += 1;
            Ok(())
        }
        Err(error) => Err(anyhow!(
            "expected a refusal containing {needle:?}, got: {error}"
        )),
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    let tally = run(&context)?;
    context.finish()?;
    let value = tally.value;
    println!(
        "device: {} | command-list boundaries: {} recorded, {} refused | copies, clears, rendering, indexed draws, barriers, descriptor sets/buffers, dispatch | timeline value {value}",
        context.name, tally.recorded, tally.refused
    );
    Ok(())
}

fn run(context: &Context) -> Result<Tally> {
    let device = &context.device;
    let mem = unsafe {
        context
            .instance
            .get_physical_device_memory_properties(context.pd)
    };
    let allocator = Allocator::new(
        context.device.clone(),
        mem,
        context.limits.buffer_image_granularity as u64,
    );
    let mut frames = Frames::new(device, context.family, 2)?;
    let mut tally = Tally::default();

    tally.value = buffer_copies(context, &allocator, &mut frames, &mut tally)?;
    tally.value = image_copies(context, &allocator, &mut frames, &mut tally)?;
    tally.value = indexed_draws(context, &allocator, &mut frames, &mut tally)?;
    tally.value = compute_set(context, &allocator, &mut frames, &mut tally)?;
    tally.value = descriptor_buffer(context, &allocator, &mut frames, &mut tally)?;

    frames.destroy(device);
    Ok(tally)
}

fn full_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}

fn color_layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1)
}

fn extent(width: u32, height: u32) -> vk::Extent3D {
    vk::Extent3D {
        width,
        height,
        depth: 1,
    }
}

fn offset(x: i32, y: i32) -> vk::Offset3D {
    vk::Offset3D { x, y, z: 0 }
}

fn buffer_image_region(
    buffer_offset: u64,
    image_offset: vk::Offset3D,
    image_extent: vk::Extent3D,
    row_length: u32,
    image_height: u32,
) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(buffer_offset)
        .buffer_row_length(row_length)
        .buffer_image_height(image_height)
        .image_offset(image_offset)
        .image_extent(image_extent)
        .image_subresource(color_layers())
}

fn image_region(
    src_offset: vk::Offset3D,
    dst_offset: vk::Offset3D,
    image_extent: vk::Extent3D,
) -> vk::ImageCopy {
    vk::ImageCopy::default()
        .src_offset(src_offset)
        .dst_offset(dst_offset)
        .extent(image_extent)
        .src_subresource(color_layers())
        .dst_subresource(color_layers())
}

fn write_buffer(buffer: &Buffer, bytes: &[u8]) -> Result<()> {
    unsafe { buffer.allocation.write(bytes) }
        .ok_or_else(|| anyhow!("buffer at {} is not mapped", buffer.address))
}

fn read_buffer<'a>(buffer: &'a Buffer, len: usize) -> Result<&'a [u8]> {
    unsafe { buffer.allocation.read(len) }.ok_or_else(|| anyhow!("readback buffer is not mapped"))
}

fn verify_pixels(name: &str, bytes: &[u8], expected: &[[u8; 4]]) -> Result<()> {
    for (index, pixel) in bytes.chunks_exact(4).enumerate() {
        let got: [u8; 4] = pixel.try_into().expect("four-byte pixel");
        if got != expected[index] {
            return Err(anyhow!(
                "{name} pixel {index} is {got:?}, expected {:?}",
                expected[index]
            ));
        }
    }
    Ok(())
}

fn texel(pattern: &[u8], index: usize) -> [u8; 4] {
    let base = index * 4;
    [
        pattern[base],
        pattern[base + 1],
        pattern[base + 2],
        pattern[base + 3],
    ]
}

/// Zero-size and overlapping copies, copies at and past the end, unaligned
/// offsets, and a same-state barrier between writes.
fn buffer_copies(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
    tally: &mut Tally,
) -> Result<u64> {
    let device = &context.device;
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let src = allocator.create_buffer(BUFFER_BYTES, usage, MemoryKind::Upload)?;
    let dst = allocator.create_buffer(BUFFER_BYTES, usage, MemoryKind::Upload)?;
    let readback = allocator.create_buffer(
        BUFFER_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let pattern: Vec<u8> = (0..BUFFER_BYTES as usize)
        .map(|index| (index as u8).wrapping_mul(5).wrapping_add(1))
        .collect();
    write_buffer(&src, &pattern)?;
    write_buffer(&dst, &[0xaa; BUFFER_BYTES as usize])?;

    let copy = |src_offset, dst_offset, size| {
        vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(size)
    };

    let mut cmd = CommandList::begin(device, frames)?;
    expect_refused(
        tally,
        cmd.copy_buffer(&src, &dst, &[]),
        "needs at least one region",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer(&src, &dst, &[copy(0, 0, 0)]),
        "size is zero",
    )?;
    // Same buffer, source and destination sharing bytes.
    expect_refused(
        tally,
        cmd.copy_buffer(&src, &src, &[copy(0, 8, 16)]),
        "overlaps destination",
    )?;
    // Two destinations sharing bytes.
    expect_refused(
        tally,
        cmd.copy_buffer(&src, &dst, &[copy(0, 0, 16), copy(16, 8, 16)]),
        "destination regions 0 and 1 overlap",
    )?;
    // Past the end on either side.
    expect_refused(
        tally,
        cmd.copy_buffer(&src, &dst, &[copy(61, 0, 4)]),
        "exceeds the 64-byte buffer",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer(&src, &dst, &[copy(0, 61, 4)]),
        "exceeds the 64-byte buffer",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer(&src, &dst, &[copy(u64::MAX, 0, 4)]),
        "overflows",
    )?;

    // The last four bytes of both buffers fit exactly; a byte offset that is
    // not four-aligned is legal for VkBufferCopy.
    cmd.copy_buffer(&src, &dst, &[copy(60, 56, 4)])?;
    tally.recorded += 1;
    cmd.copy_buffer(&src, &dst, &[copy(1, 8, 4)])?;
    tally.recorded += 1;
    // Two copies overwrite the same destination bytes. The second must land
    // last, so the same-state barrier between the writes is load-bearing: the
    // readback asserts the second pattern, and sync validation would flag the
    // write-after-write without it.
    cmd.copy_buffer(&src, &dst, &[copy(0, 16, 16)])?;
    tally.recorded += 1;
    cmd.transition_buffer(dst.buffer, ResourceState::CopyDest, ResourceState::CopyDest);
    cmd.barrier();
    tally.recorded += 1;
    cmd.copy_buffer(&src, &dst, &[copy(16, 16, 16)])?;
    tally.recorded += 1;
    cmd.transition_buffer(
        dst.buffer,
        ResourceState::CopyDest,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_buffer(&dst, &readback, &[copy(0, 0, BUFFER_BYTES)])?;
    cmd.memory_barrier(
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );

    let value = cmd.submit(context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;

    let mut want = [0xaa; BUFFER_BYTES as usize];
    want[56..60].copy_from_slice(&pattern[60..64]);
    want[8..12].copy_from_slice(&pattern[1..5]);
    want[16..32].copy_from_slice(&pattern[16..32]);
    let got = read_buffer(&readback, BUFFER_BYTES as usize)?;
    ensure!(
        got == want,
        "buffer copy readback differs from the expected end, unaligned and overwritten bytes"
    );

    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(dst);
    allocator.destroy_buffer(src);
    Ok(value)
}

/// Clears, buffer-to-image and image-to-image copies at the image boundary,
/// a dropped barrier batch, and dynamic rendering with an empty render area.
fn image_copies(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
    tally: &mut Tally,
) -> Result<u64> {
    let device = &context.device;
    let image_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST;
    let rows_image =
        allocator.create_image(extent(SIZE, SIZE), FORMAT, image_usage, MemoryKind::Device)?;
    let column_image =
        allocator.create_image(extent(SIZE, SIZE), FORMAT, image_usage, MemoryKind::Device)?;
    let render_image =
        allocator.create_image(extent(SIZE, SIZE), FORMAT, image_usage, MemoryKind::Device)?;
    let dst_image =
        allocator.create_image(extent(SIZE, SIZE), FORMAT, image_usage, MemoryKind::Device)?;
    let upload = allocator.create_buffer(
        UPLOAD_PIXELS,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let readback_rows = allocator.create_buffer(
        PIXEL_BYTES as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let readback_column = allocator.create_buffer(
        PIXEL_BYTES as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let readback_render = allocator.create_buffer(
        PIXEL_BYTES as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let readback_dst = allocator.create_buffer(
        PIXEL_BYTES as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let pattern: Vec<u8> = (0..UPLOAD_PIXELS as usize)
        .map(|index| (index as u8).wrapping_mul(3).wrapping_add(7))
        .collect();
    write_buffer(&upload, &pattern)?;

    let mut rows_expected = vec![CLEAR_BYTES; PIXEL_COUNT];
    for x in 0..SIZE as usize {
        rows_expected[2 * SIZE as usize + x] = texel(&pattern, x);
        rows_expected[7 * SIZE as usize + x] = texel(&pattern, 8 + x);
    }
    let mut column_expected = vec![CLEAR_BYTES; PIXEL_COUNT];
    for y in 0..SIZE as usize {
        column_expected[y * SIZE as usize + 7] = texel(&pattern, 16 + y);
    }

    let mut cmd = CommandList::begin(device, frames)?;

    // Clear with the full extent, then two buffer-to-image rows.
    cmd.transition_image(&rows_image, ResourceState::Common, ResourceState::CopyDest);
    cmd.barrier();
    expect_refused(
        tally,
        cmd.clear_color_image(
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ClearColorValue { float32: CLEAR },
            &[],
        ),
        "needs at least one range",
    )?;
    expect_refused(
        tally,
        cmd.clear_color_image(
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ClearColorValue { float32: CLEAR },
            &[full_range().level_count(0)],
        ),
        "addresses mips or layers",
    )?;
    expect_refused(
        tally,
        cmd.clear_color_image(
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ClearColorValue { float32: CLEAR },
            &[full_range().layer_count(0)],
        ),
        "addresses mips or layers",
    )?;
    expect_refused(
        tally,
        cmd.clear_color_image(
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ClearColorValue { float32: CLEAR },
            &[full_range().aspect_mask(vk::ImageAspectFlags::empty())],
        ),
        "not exactly the colour aspect",
    )?;
    cmd.clear_color_image(
        &rows_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ClearColorValue { float32: CLEAR },
        &[full_range()],
    )?;
    tally.recorded += 1;
    cmd.transition_image(
        &rows_image,
        ResourceState::CopyDest,
        ResourceState::CopyDest,
    );
    cmd.barrier();

    // Refusals: all of these are checked before recording.
    let one_row = extent(SIZE, 1);
    expect_refused(
        tally,
        cmd.copy_buffer_to_image(
            &upload,
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[],
        ),
        "needs at least one region",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer_to_image(
            &upload,
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[buffer_image_region(0, offset(0, 0), extent(SIZE, 0), 0, 0)],
        ),
        "image extent is empty",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer_to_image(
            &upload,
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[buffer_image_region(
                0,
                offset(0, SIZE as i32),
                one_row,
                0,
                0,
            )],
        ),
        "exceeds the image extent",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer_to_image(
            &upload,
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[buffer_image_region(
                0,
                offset(0, 0),
                extent(SIZE + 1, 1),
                0,
                0,
            )],
        ),
        "exceeds the image extent",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer_to_image(
            &upload,
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[buffer_image_region(0, offset(0, 0), one_row, 4, 0)],
        ),
        "row length 4 is shorter",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer_to_image(
            &upload,
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[buffer_image_region(
                0,
                offset(0, 0),
                extent(SIZE, 2),
                SIZE,
                1,
            )],
        ),
        "image height 1 is shorter",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer_to_image(
            &upload,
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[
                buffer_image_region(0, offset(0, 0), one_row, 0, 0).image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH)
                        .layer_count(1),
                ),
            ],
        ),
        "must name exactly one aspect",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer_to_image(
            &upload,
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[buffer_image_region(2, offset(0, 0), one_row, 0, 0)],
        ),
        "not aligned",
    )?;
    expect_refused(
        tally,
        cmd.copy_buffer_to_image(
            &upload,
            &rows_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[buffer_image_region(
                0,
                offset(0, 0),
                extent(SIZE, SIZE),
                0,
                0,
            )],
        ),
        "exceeds the 128-byte buffer",
    )?;

    // A row at the top of the buffer and the image's last row.
    cmd.copy_buffer_to_image(
        &upload,
        &rows_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        &[buffer_image_region(0, offset(0, 2), one_row, 0, 0)],
    )?;
    tally.recorded += 1;
    cmd.transition_image(
        &rows_image,
        ResourceState::CopyDest,
        ResourceState::CopyDest,
    );
    cmd.barrier();
    cmd.copy_buffer_to_image(
        &upload,
        &rows_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        &[buffer_image_region(
            32,
            offset(0, (SIZE - 1) as i32),
            one_row,
            0,
            0,
        )],
    )?;
    tally.recorded += 1;

    // A queued batch that is never recorded must not move the stored layout;
    // the next batch still sees the layout the device is in.
    let mut dropped = Barriers::new();
    dropped.transition_image(
        &rows_image,
        ResourceState::CopyDest,
        ResourceState::CopySource,
    );
    drop(dropped);
    ensure!(
        *rows_image.layout.lock().expect("image layout") == vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        "a dropped barrier batch changed the stored layout"
    );
    cmd.transition_image(
        &rows_image,
        ResourceState::CopyDest,
        ResourceState::CopySource,
    );
    cmd.barrier();
    tally.recorded += 1;
    ensure!(
        *rows_image.layout.lock().expect("image layout") == vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        "recording a batch did not commit the new layout"
    );
    cmd.copy_image_to_buffer(
        &rows_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &readback_rows,
        &[buffer_image_region(
            0,
            offset(0, 0),
            extent(SIZE, SIZE),
            0,
            0,
        )],
    )?;
    tally.recorded += 1;

    // One full-height column at the image's right edge.
    cmd.transition_image(
        &column_image,
        ResourceState::Common,
        ResourceState::CopyDest,
    );
    cmd.barrier();
    cmd.clear_color_image(
        &column_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ClearColorValue { float32: CLEAR },
        &[full_range()],
    )?;
    cmd.transition_image(
        &column_image,
        ResourceState::CopyDest,
        ResourceState::CopyDest,
    );
    cmd.barrier();
    cmd.copy_buffer_to_image(
        &upload,
        &column_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        &[buffer_image_region(
            64,
            offset((SIZE - 1) as i32, 0),
            extent(1, SIZE),
            1,
            0,
        )],
    )?;
    tally.recorded += 1;
    cmd.transition_image(
        &column_image,
        ResourceState::CopyDest,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_image_to_buffer(
        &column_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &readback_column,
        &[buffer_image_region(
            0,
            offset(0, 0),
            extent(SIZE, SIZE),
            0,
            0,
        )],
    )?;
    tally.recorded += 1;

    // Dynamic rendering: an empty render area is refused; the full extent
    // clears and stores the attachment. Seed the image with a known colour
    // first, so a rendering pass that did nothing cannot read back as the
    // expected clear.
    cmd.transition_image(
        &render_image,
        ResourceState::Common,
        ResourceState::CopyDest,
    );
    cmd.barrier();
    cmd.clear_color_image(
        &render_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ClearColorValue { float32: CLEAR },
        &[full_range()],
    )?;
    cmd.transition_image(
        &render_image,
        ResourceState::CopyDest,
        ResourceState::RenderTarget,
    );
    cmd.barrier();
    let attachment = [vk::RenderingAttachmentInfo::default()
        .image_view(render_image.view)
        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(vk::ClearValue {
            color: vk::ClearColorValue {
                float32: RENDER_CLEAR,
            },
        })];
    let full_area = vk::Rect2D::default().extent(vk::Extent2D {
        width: SIZE,
        height: SIZE,
    });
    let empty_area = vk::Rect2D::default().extent(vk::Extent2D {
        width: 0,
        height: 0,
    });
    let empty = vk::RenderingInfo::default()
        .render_area(empty_area)
        .layer_count(1)
        .color_attachments(&attachment);
    expect_refused(tally, cmd.begin_rendering(&empty), "render area")?;
    let full = vk::RenderingInfo::default()
        .render_area(full_area)
        .layer_count(1)
        .color_attachments(&attachment);
    cmd.begin_rendering(&full)?;
    cmd.end_rendering();
    tally.recorded += 1;
    cmd.transition_image(
        &render_image,
        ResourceState::RenderTarget,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_image_to_buffer(
        &render_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &readback_render,
        &[buffer_image_region(
            0,
            offset(0, 0),
            extent(SIZE, SIZE),
            0,
            0,
        )],
    )?;
    tally.recorded += 1;

    // Image-to-image copies: full extent, one row, the last row and a column.
    cmd.transition_image(&dst_image, ResourceState::Common, ResourceState::CopyDest);
    cmd.barrier();
    cmd.clear_color_image(
        &dst_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ClearColorValue { float32: CLEAR },
        &[full_range()],
    )?;
    cmd.transition_image(&dst_image, ResourceState::CopyDest, ResourceState::CopyDest);
    cmd.barrier();
    expect_refused(
        tally,
        cmd.copy_image(
            &rows_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[],
        ),
        "needs at least one region",
    )?;
    expect_refused(
        tally,
        cmd.copy_image(
            &rows_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[image_region(offset(0, 0), offset(0, 0), extent(SIZE, 0))],
        ),
        "image extent is empty",
    )?;
    expect_refused(
        tally,
        cmd.copy_image(
            &rows_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[image_region(offset(0, 0), offset(0, SIZE as i32), one_row)],
        ),
        "exceeds the image extent",
    )?;
    expect_refused(
        tally,
        cmd.copy_image(
            &rows_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[
                image_region(offset(0, 0), offset(0, 0), one_row),
                image_region(offset(0, 1), offset(0, 0), one_row),
            ],
        ),
        "destination regions 0 and 1 overlap",
    )?;
    expect_refused(
        tally,
        cmd.copy_image(
            &dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[image_region(offset(0, 0), offset(0, 0), one_row)],
        ),
        "overlaps destination region",
    )?;

    cmd.copy_image(
        &rows_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &dst_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        &[image_region(offset(0, 0), offset(0, 0), extent(SIZE, SIZE))],
    )?;
    tally.recorded += 1;
    cmd.transition_image(&dst_image, ResourceState::CopyDest, ResourceState::CopyDest);
    cmd.barrier();
    cmd.copy_image(
        &rows_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &dst_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        &[image_region(offset(0, 2), offset(0, 5), one_row)],
    )?;
    tally.recorded += 1;
    cmd.transition_image(&dst_image, ResourceState::CopyDest, ResourceState::CopyDest);
    cmd.barrier();
    // Source row 2 into the destination's last row: the full copy above put
    // source row 7 there, so this command has to change the readback.
    cmd.copy_image(
        &rows_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &dst_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        &[image_region(
            offset(0, 2),
            offset(0, (SIZE - 1) as i32),
            one_row,
        )],
    )?;
    tally.recorded += 1;
    cmd.transition_image(&dst_image, ResourceState::CopyDest, ResourceState::CopyDest);
    cmd.barrier();
    cmd.copy_image(
        &rows_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &dst_image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        &[image_region(offset(3, 0), offset(4, 0), extent(1, SIZE))],
    )?;
    tally.recorded += 1;
    cmd.transition_image(
        &dst_image,
        ResourceState::CopyDest,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_image_to_buffer(
        &dst_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &readback_dst,
        &[buffer_image_region(
            0,
            offset(0, 0),
            extent(SIZE, SIZE),
            0,
            0,
        )],
    )?;
    tally.recorded += 1;
    cmd.memory_barrier(
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );

    let value = cmd.submit(context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;

    verify_pixels(
        "cleared rows image",
        read_buffer(&readback_rows, PIXEL_BYTES)?,
        &rows_expected,
    )?;
    verify_pixels(
        "column image",
        read_buffer(&readback_column, PIXEL_BYTES)?,
        &column_expected,
    )?;
    verify_pixels(
        "dynamic rendering clear",
        read_buffer(&readback_render, PIXEL_BYTES)?,
        &vec![RENDER_BYTES; PIXEL_COUNT],
    )?;

    let mut dst_expected = rows_expected.clone();
    for x in 0..SIZE as usize {
        dst_expected[5 * SIZE as usize + x] = rows_expected[2 * SIZE as usize + x];
        dst_expected[7 * SIZE as usize + x] = rows_expected[2 * SIZE as usize + x];
    }
    for y in 0..SIZE as usize {
        dst_expected[y * SIZE as usize + 4] = rows_expected[y * SIZE as usize + 3];
    }
    verify_pixels(
        "image copy destination",
        read_buffer(&readback_dst, PIXEL_BYTES)?,
        &dst_expected,
    )?;

    allocator.destroy_buffer(readback_dst);
    allocator.destroy_buffer(readback_render);
    allocator.destroy_buffer(readback_column);
    allocator.destroy_buffer(readback_rows);
    allocator.destroy_buffer(upload);
    allocator.destroy_image(dst_image);
    allocator.destroy_image(render_image);
    allocator.destroy_image(column_image);
    allocator.destroy_image(rows_image);
    Ok(value)
}

/// Indexed draws: no bound buffer, unaligned and past-the-end offsets, counts
/// past the buffer, zero indices, and a first index at the end.
fn indexed_draws(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
    tally: &mut Tally,
) -> Result<u64> {
    let device = &context.device;
    let index_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            QUAD_INDICES.as_ptr() as *const u8,
            std::mem::size_of_val(&QUAD_INDICES),
        )
    };
    let index_buffer = allocator.create_buffer(
        index_bytes.len() as u64,
        vk::BufferUsageFlags::INDEX_BUFFER,
        MemoryKind::Upload,
    )?;
    write_buffer(&index_buffer, index_bytes)?;
    let vertices = quad_vertices(QUAD_COLOR);
    let vertex_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            vertices.as_ptr() as *const u8,
            std::mem::size_of_val(&vertices),
        )
    };
    let vertex_buffer = allocator.create_buffer(
        vertex_bytes.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        MemoryKind::Upload,
    )?;
    write_buffer(&vertex_buffer, vertex_bytes)?;
    let draw_image = allocator.create_image(
        extent(SIZE, SIZE),
        FORMAT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback_zero = allocator.create_buffer(
        PIXEL_BYTES as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let readback = allocator.create_buffer(
        PIXEL_BYTES as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    // Each submission copies into its own readback: a cross-submission
    // write-after-write into one buffer is a synchronization hazard.
    let readback_quad = allocator.create_buffer(
        PIXEL_BYTES as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let (vertex_spirv, fragment_spirv) = gantry_host::graphics::triangle_shaders()?;
    let graphics = GraphicsPipeline::new(device, &vertex_spirv, &fragment_spirv, FORMAT)?;
    let area = vk::Extent2D {
        width: SIZE,
        height: SIZE,
    };
    let viewport = [vk::Viewport::default()
        .width(SIZE as f32)
        .height(SIZE as f32)
        .max_depth(1.0)];
    let scissor = [vk::Rect2D::default().extent(area)];

    let mut cmd = CommandList::begin(device, frames)?;
    cmd.transition_image(
        &draw_image,
        ResourceState::Common,
        ResourceState::RenderTarget,
    );
    cmd.barrier();

    expect_refused(
        tally,
        cmd.draw_indexed(0, 1, 0, 0, 0),
        "needs a bound index buffer",
    )?;
    expect_refused(
        tally,
        cmd.bind_index_buffer(&index_buffer, 1, vk::IndexType::UINT16),
        "not aligned",
    )?;
    // VUID-vkCmdBindIndexBuffer-offset-08782: the offset is not the size.
    expect_refused(
        tally,
        cmd.bind_index_buffer(&index_buffer, 12, vk::IndexType::UINT16),
        "not inside the 12-byte buffer",
    )?;
    cmd.bind_index_buffer(&index_buffer, 0, vk::IndexType::UINT16)?;
    tally.recorded += 1;
    expect_refused(
        tally,
        cmd.draw_indexed(7, 1, 0, 0, 0),
        "indexed draw needs 14 bytes",
    )?;
    // One index starting past the last one.
    expect_refused(
        tally,
        cmd.draw_indexed(1, 1, 6, 0, 0),
        "indexed draw needs 14 bytes",
    )?;
    // The graphics helper refuses the same range before it begins rendering.
    expect_refused(
        tally,
        graphics.draw_indexed(
            &mut cmd,
            draw_image.view,
            area,
            vertex_buffer.buffer,
            &index_buffer,
            vk::IndexType::UINT16,
            7,
            RED,
        ),
        "indexed draw needs 14 bytes",
    )?;

    let begin = |cmd: &mut CommandList<'_>, clear: [f32; 4]| -> Result<()> {
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(draw_image.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue { float32: clear },
            })];
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D::default().extent(area))
            .layer_count(1)
            .color_attachments(&attachment);
        cmd.begin_rendering(&rendering)?;
        cmd.bind_graphics(graphics.pipeline);
        cmd.set_viewport(&viewport);
        cmd.set_scissor(&scissor);
        cmd.bind_vertex_buffer(0, vertex_buffer.buffer, 0);
        Ok(())
    };

    // Zero indices, with the first index at the end: valid and a no-op. Read
    // the attachment back before the next pass clears it, so a zero-count
    // draw that wrote something fails here.
    begin(&mut cmd, RED)?;
    cmd.draw_indexed(0, 1, 6, 0, 0)?;
    cmd.end_rendering();
    tally.recorded += 1;
    cmd.transition_image(
        &draw_image,
        ResourceState::RenderTarget,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_image_to_buffer(
        &draw_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &readback_zero,
        &[buffer_image_region(
            0,
            offset(0, 0),
            extent(SIZE, SIZE),
            0,
            0,
        )],
    )?;
    cmd.memory_barrier(
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );
    let zero = cmd.submit(context.queue, &[], &[])?;
    frames.timeline().wait(device, zero)?;
    verify_pixels(
        "zero index draw",
        read_buffer(&readback_zero, PIXEL_BYTES)?,
        &vec![RED_BYTES; PIXEL_COUNT],
    )?;

    // One index at the end: valid, but it cannot complete a triangle, so the
    // readback is the green clear.
    let mut cmd = CommandList::begin(device, frames)?;
    cmd.transition_image(
        &draw_image,
        ResourceState::CopySource,
        ResourceState::RenderTarget,
    );
    cmd.barrier();
    cmd.bind_index_buffer(&index_buffer, 0, vk::IndexType::UINT16)?;
    begin(&mut cmd, GREEN)?;
    cmd.draw_indexed(1, 1, 5, 0, 0)?;
    cmd.end_rendering();
    tally.recorded += 1;
    cmd.transition_image(
        &draw_image,
        ResourceState::RenderTarget,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_image_to_buffer(
        &draw_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &readback,
        &[buffer_image_region(
            0,
            offset(0, 0),
            extent(SIZE, SIZE),
            0,
            0,
        )],
    )?;
    cmd.memory_barrier(
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );
    let first = cmd.submit(context.queue, &[], &[])?;
    frames.timeline().wait(device, first)?;
    verify_pixels(
        "single index at the end",
        read_buffer(&readback, PIXEL_BYTES)?,
        &vec![GREEN_BYTES; PIXEL_COUNT],
    )?;

    // A real indexed quad still renders through the same path.
    let mut cmd = CommandList::begin(device, frames)?;
    cmd.transition_image(
        &draw_image,
        ResourceState::CopySource,
        ResourceState::RenderTarget,
    );
    cmd.barrier();
    graphics.draw_indexed(
        &mut cmd,
        draw_image.view,
        area,
        vertex_buffer.buffer,
        &index_buffer,
        vk::IndexType::UINT16,
        QUAD_INDICES.len() as u32,
        [0.0, 0.0, 0.0, 1.0],
    )?;
    tally.recorded += 1;
    cmd.transition_image(
        &draw_image,
        ResourceState::RenderTarget,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_image_to_buffer(
        &draw_image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &readback_quad,
        &[buffer_image_region(
            0,
            offset(0, 0),
            extent(SIZE, SIZE),
            0,
            0,
        )],
    )?;
    cmd.memory_barrier(
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );
    let value = cmd.submit(context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;
    verify_pixels(
        "indexed quad",
        read_buffer(&readback_quad, PIXEL_BYTES)?,
        &vec![QUAD_BYTES; PIXEL_COUNT],
    )?;

    graphics.destroy(device);
    allocator.destroy_buffer(readback_quad);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(readback_zero);
    allocator.destroy_image(draw_image);
    allocator.destroy_buffer(vertex_buffer);
    allocator.destroy_buffer(index_buffer);
    Ok(value)
}

/// A zero-group dispatch, a real dispatch, and a descriptor set that was
/// never written.
fn compute_set(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
    tally: &mut Tally,
) -> Result<u64> {
    let device = &context.device;
    let upload = allocator.create_buffer(
        COUNT_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let out = allocator.create_buffer(
        COUNT_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Device,
    )?;
    let zero_readback = allocator.create_buffer(
        COUNT_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let readback = allocator.create_buffer(
        COUNT_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    write_buffer(
        &upload,
        &vec![SENTINEL.to_ne_bytes(); COUNT as usize].concat(),
    )?;

    let bindings = [Binding::new(0, BindingKind::StorageBuffer)];
    let layout = DescriptorLayout::new(device, &bindings)?;
    let pool = DescriptorPool::new(device, &layout, 2)?;
    let mut set = pool.allocate(device, &layout)?;
    SetWriter::new(device, &mut set, &layout).buffer(0, out.buffer, 0, COUNT_BYTES)?;
    // Never written: binding it must be refused before recording.
    let unwritten = pool.allocate(device, &layout)?;
    let spirv = gantry_host::pipeline::wgsl_to_spirv(COMPUTE_WGSL)?;
    let pipeline = ComputePipeline::new(
        context,
        Some(layout.layout),
        &spirv,
        0,
        context.limits.max_push_constants_size,
        None,
        0,
        false,
    )?;

    let mut cmd = CommandList::begin(device, frames)?;
    cmd.copy_buffer(
        &upload,
        &out,
        &[vk::BufferCopy::default().size(COUNT_BYTES)],
    )?;
    cmd.transition_buffer(
        out.buffer,
        ResourceState::CopyDest,
        ResourceState::UnorderedAccess,
    );
    cmd.barrier();
    expect_refused(
        tally,
        pipeline.bind(device, cmd.command_buffer(), &unwritten, &[]),
        "was not written",
    )?;
    pipeline.bind(device, cmd.command_buffer(), &set, &[])?;
    tally.recorded += 1;
    cmd.dispatch(0, 0, 0);
    tally.recorded += 1;
    cmd.transition_buffer(
        out.buffer,
        ResourceState::UnorderedAccess,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_buffer(
        &out,
        &zero_readback,
        &[vk::BufferCopy::default().size(COUNT_BYTES)],
    )?;
    cmd.memory_barrier(
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );
    let zero_value = cmd.submit(context.queue, &[], &[])?;
    frames.timeline().wait(device, zero_value)?;
    // The zero-group dispatch must not have run the shader: the copy of its
    // output is still the sentinel. The real dispatch below overwrites it, so
    // this readback is the only observation of the zero-group case.
    verify_sentinel(read_buffer(&zero_readback, COUNT_BYTES as usize)?)?;

    let mut cmd = CommandList::begin(device, frames)?;
    cmd.transition_buffer(
        out.buffer,
        ResourceState::CopySource,
        ResourceState::UnorderedAccess,
    );
    cmd.barrier();
    pipeline.bind(device, cmd.command_buffer(), &set, &[])?;
    cmd.dispatch(1, 1, 1);
    tally.recorded += 1;
    cmd.transition_buffer(
        out.buffer,
        ResourceState::UnorderedAccess,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_buffer(
        &out,
        &readback,
        &[vk::BufferCopy::default().size(COUNT_BYTES)],
    )?;
    cmd.memory_barrier(
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );
    let value = cmd.submit(context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;
    verify_count(read_buffer(&readback, COUNT_BYTES as usize)?)?;

    pipeline.destroy(device);
    pool.destroy(device);
    layout.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(zero_readback);
    allocator.destroy_buffer(out);
    allocator.destroy_buffer(upload);
    Ok(value)
}

fn verify_sentinel(bytes: &[u8]) -> Result<()> {
    for (index, chunk) in bytes.chunks_exact(4).enumerate() {
        let got = u32::from_ne_bytes(chunk.try_into().expect("four-byte count"));
        if got != SENTINEL {
            return Err(anyhow!(
                "zero-group dispatch at {index} wrote {got:#x}, expected the {SENTINEL:#x} sentinel"
            ));
        }
    }
    Ok(())
}

fn verify_count(bytes: &[u8]) -> Result<()> {
    for (index, chunk) in bytes.chunks_exact(4).enumerate() {
        let got = u32::from_ne_bytes(chunk.try_into().expect("four-byte count"));
        let want = index as u32 * 9 + 5;
        if got != want {
            return Err(anyhow!("compute mismatch at {index}: {got} != {want}"));
        }
    }
    Ok(())
}

/// Descriptor-buffer offsets at the heap end and crossing it.
fn descriptor_buffer(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
    tally: &mut Tally,
) -> Result<u64> {
    ensure!(
        context.features.descriptor_buffer,
        "VK_EXT_descriptor_buffer is not available on {}",
        context.name
    );
    let device = &context.device;
    let upload = allocator.create_buffer(
        COUNT_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let out = allocator.create_buffer(
        COUNT_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        COUNT_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    write_buffer(
        &upload,
        &vec![SENTINEL.to_ne_bytes(); COUNT as usize].concat(),
    )?;

    let bindings = [Binding::new(0, BindingKind::StorageBuffer)];
    let layout = DescriptorLayout::new_descriptor_buffer(device, &bindings)?;
    let descriptor_buffer = DescriptorBuffer::new(context)?;
    let mut heap = Heap::new(&descriptor_buffer, allocator, &layout, 2)?;
    heap.write_storage_buffer(&descriptor_buffer, 1, 0, &out, COUNT_BYTES)?;
    let spirv = gantry_host::pipeline::wgsl_to_spirv(COMPUTE_WGSL)?;
    let pipeline = ComputePipeline::new(
        context,
        Some(layout.layout),
        &spirv,
        0,
        context.limits.max_push_constants_size,
        None,
        0,
        true,
    )?;

    let mut cmd = CommandList::begin(device, frames)?;
    cmd.copy_buffer(
        &upload,
        &out,
        &[vk::BufferCopy::default().size(COUNT_BYTES)],
    )?;
    cmd.transition_buffer(
        out.buffer,
        ResourceState::CopyDest,
        ResourceState::UnorderedAccess,
    );
    cmd.barrier();
    cmd.bind_compute(pipeline.pipeline);
    heap.bind(&descriptor_buffer, cmd.command_buffer());
    tally.recorded += 1;
    // A set index outside the heap, an offset at the heap end and one that
    // crosses it are all refused before recording.
    expect_refused(
        tally,
        heap.bind_set(
            &descriptor_buffer,
            cmd.command_buffer(),
            vk::PipelineBindPoint::COMPUTE,
            pipeline.layout,
            0,
            2,
        ),
        "outside the heap",
    )?;
    let heap_end = heap.byte_size();
    expect_refused(
        tally,
        heap.bind_set_at(
            &descriptor_buffer,
            cmd.command_buffer(),
            vk::PipelineBindPoint::COMPUTE,
            pipeline.layout,
            0,
            heap_end,
        ),
        "does not fit in the",
    )?;
    expect_refused(
        tally,
        heap.bind_set_at(
            &descriptor_buffer,
            cmd.command_buffer(),
            vk::PipelineBindPoint::COMPUTE,
            pipeline.layout,
            0,
            heap_end - 1,
        ),
        "does not fit in the",
    )?;
    heap.bind_set(
        &descriptor_buffer,
        cmd.command_buffer(),
        vk::PipelineBindPoint::COMPUTE,
        pipeline.layout,
        0,
        1,
    )?;
    tally.recorded += 1;
    cmd.dispatch(1, 1, 1);
    tally.recorded += 1;
    cmd.transition_buffer(
        out.buffer,
        ResourceState::UnorderedAccess,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_buffer(
        &out,
        &readback,
        &[vk::BufferCopy::default().size(COUNT_BYTES)],
    )?;
    cmd.memory_barrier(
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );
    let value = cmd.submit(context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;
    verify_count(read_buffer(&readback, COUNT_BYTES as usize)?)?;

    pipeline.destroy(device);
    heap.destroy(allocator);
    layout.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(out);
    allocator.destroy_buffer(upload);
    Ok(value)
}
