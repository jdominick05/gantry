//! V3d: one command buffer records a compute dispatch, a buffer copy, a
//! barrier and an indexed dynamic-rendering pass, submits once, and verifies
//! both readbacks.
//!
//! `cargo run --release --bin commands -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::barriers::ResourceState;
use gantry_host::command::{index_bytes as index_buffer_bytes, CommandList};
use gantry_host::context::Context;
use gantry_host::graphics::{quad_vertices, GraphicsPipeline, QUAD_INDICES};
use gantry_host::pipeline::{
    Binding, BindingKind, ComputePipeline, DescriptorLayout, DescriptorPool, SetWriter,
};
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::Frames;

const COUNT: u32 = 64;
const BYTES: u64 = COUNT as u64 * 4;
const SIZE: u32 = 64;
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// Exact in UNORM.
const COLOR: [f32; 3] = [64.0 / 255.0, 128.0 / 255.0, 1.0];
const EXPECTED_PIXEL: [u8; 4] = [64, 128, 255, 255];

const COMPUTE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < 64u) {
        data[i] = i * 7u + 3u;
    }
}
"#;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    run(&context)?;
    context.finish()
}

fn run(context: &Context) -> Result<()> {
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
    let mut frames = Frames::new(device, context.family, 1)?;

    let storage = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let vertices = quad_vertices(COLOR);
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
    unsafe { vertex_buffer.allocation.write(vertex_bytes) }
        .ok_or_else(|| anyhow!("vertex buffer is not mapped"))?;

    let index_buffer_size = index_buffer_bytes(QUAD_INDICES.len() as u32, vk::IndexType::UINT16);
    let index_data: &[u8] = unsafe {
        std::slice::from_raw_parts(
            QUAD_INDICES.as_ptr() as *const u8,
            index_buffer_size as usize,
        )
    };
    let index_buffer = allocator.create_buffer(
        index_buffer_size,
        vk::BufferUsageFlags::INDEX_BUFFER,
        MemoryKind::Upload,
    )?;
    unsafe { index_buffer.allocation.write(index_data) }
        .ok_or_else(|| anyhow!("index buffer is not mapped"))?;

    let extent = vk::Extent3D {
        width: SIZE,
        height: SIZE,
        depth: 1,
    };
    let image = allocator.create_image(
        extent,
        FORMAT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let pixel_bytes = SIZE as u64 * SIZE as u64 * 4;
    let pixel_readback = allocator.create_buffer(
        pixel_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let (vertex_spirv, fragment_spirv) = gantry_host::graphics::triangle_shaders()?;
    let graphics = GraphicsPipeline::new(device, &vertex_spirv, &fragment_spirv, FORMAT)?;

    let bindings = [Binding::new(0, BindingKind::StorageBuffer)];
    let layout = DescriptorLayout::new(device, &bindings)?;
    let pool = DescriptorPool::new(device, &layout, 1)?;
    let mut set = pool.allocate(device, &layout)?;
    SetWriter::new(device, &mut set, &layout).buffer(0, storage.buffer, 0, BYTES)?;
    let compute_spirv = gantry_host::pipeline::wgsl_to_spirv(COMPUTE_WGSL)?;
    let compute = ComputePipeline::new(
        context,
        Some(layout.layout),
        &compute_spirv,
        0,
        context.limits.max_push_constants_size,
        None,
        0,
        false,
    )?;

    let mut cmd = CommandList::begin(device, &mut frames)?;
    cmd.transition_buffer(
        storage.buffer,
        ResourceState::Common,
        ResourceState::UnorderedAccess,
    );
    cmd.transition_image(&image, ResourceState::Common, ResourceState::RenderTarget);
    cmd.barrier();

    cmd.bind_compute(compute.pipeline);
    cmd.bind_descriptor_sets(
        vk::PipelineBindPoint::COMPUTE,
        compute.layout,
        0,
        &[set],
        &[],
    )?;
    cmd.dispatch(1, 1, 1);

    cmd.transition_buffer(
        storage.buffer,
        ResourceState::UnorderedAccess,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_buffer(
        &storage,
        &readback,
        &[vk::BufferCopy::default().size(BYTES)],
    )?;

    graphics.draw_indexed(
        &mut cmd,
        image.view,
        vk::Extent2D {
            width: SIZE,
            height: SIZE,
        },
        vertex_buffer.buffer,
        &index_buffer,
        vk::IndexType::UINT16,
        QUAD_INDICES.len() as u32,
        [0.0, 0.0, 0.0, 1.0],
    )?;

    cmd.transition_image(
        &image,
        ResourceState::RenderTarget,
        ResourceState::CopySource,
    );
    cmd.barrier();
    cmd.copy_image_to_buffer(
        &image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        &pixel_readback,
        &[vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(extent)],
    )?;
    cmd.memory_barrier(
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );

    let value = cmd.submit(context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;

    let data = unsafe { readback.allocation.read(BYTES as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let data: &[u32] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u32, COUNT as usize) };
    if let Some(index) = data
        .iter()
        .enumerate()
        .position(|(index, value)| *value != index as u32 * 7 + 3)
    {
        return Err(anyhow!(
            "compute mismatch at {index}: {} != {}",
            data[index],
            index as u32 * 7 + 3
        ));
    }

    let pixels = unsafe { pixel_readback.allocation.read(pixel_bytes as usize) }
        .ok_or_else(|| anyhow!("pixel readback buffer is not mapped"))?;
    if let Some(index) = pixels
        .chunks_exact(4)
        .position(|pixel| pixel != EXPECTED_PIXEL)
    {
        return Err(anyhow!(
            "pixel {index} is {:?}, expected {EXPECTED_PIXEL:?}",
            &pixels[index * 4..index * 4 + 4]
        ));
    }

    println!(
        "device: {} | {COUNT} u32 verified | {SIZE}x{SIZE} indexed quad (4 vertices, 6 indices) {} pixels {EXPECTED_PIXEL:?} | timeline value {value}",
        context.name,
        SIZE * SIZE
    );

    compute.destroy(device);
    pool.destroy(device);
    layout.destroy(device);
    graphics.destroy(device);
    allocator.destroy_buffer(pixel_readback);
    allocator.destroy_image(image);
    allocator.destroy_buffer(index_buffer);
    allocator.destroy_buffer(vertex_buffer);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(storage);
    frames.destroy(device);
    Ok(())
}
