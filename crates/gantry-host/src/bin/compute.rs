//! V2c/V3a: a compute dispatch through the host's own descriptor and pipeline
//! layer.
//!
//! Uploads 4096 floats, scales them by a uniform parameter, and reads the
//! result back. Small enough to verify exactly, large enough to exercise a real
//! pipeline: descriptors, barriers, dispatch, readback. `--descriptor-buffer`
//! runs the same dispatch through a descriptor buffer instead of a set.
//!
//! `cargo run --release --bin compute -- [--device N] [--validation] [--descriptor-buffer]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::barriers::{Barriers, ResourceState};
use gantry_host::context::Context;
use gantry_host::descriptors::{DescriptorBuffer, Heap};
use gantry_host::pipeline::{
    Binding, BindingKind, ComputePipeline, DescriptorLayout, DescriptorPool, SetWriter,
};
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const COUNT: u32 = 4096;
const BYTES: u64 = COUNT as u64 * 4;
const SCALE: f32 = 3.0;

const WGSL: &str = r#"
struct Params {
    scale: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&src)) {
        return;
    }
    dst[i] = src[i] * params.scale.x;
}
"#;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let use_descriptor_buffer = args.iter().any(|arg| arg == "--descriptor-buffer");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    run(&context, use_descriptor_buffer)?;
    context.finish()
}

fn run(context: &Context, use_descriptor_buffer: bool) -> Result<()> {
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

    let upload = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let src = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Device,
    )?;
    let dst = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let params =
        allocator.create_buffer(16, vk::BufferUsageFlags::UNIFORM_BUFFER, MemoryKind::Upload)?;

    let input: Vec<f32> = (0..COUNT).map(|i| i as f32).collect();
    unsafe {
        upload.allocation.write(std::slice::from_raw_parts(
            input.as_ptr() as *const u8,
            input.len() * 4,
        ))
    }
    .ok_or_else(|| anyhow!("upload buffer is not mapped"))?;
    let mut param_bytes = [0u8; 16];
    param_bytes[..4].copy_from_slice(&SCALE.to_ne_bytes());
    unsafe { params.allocation.write(&param_bytes) }
        .ok_or_else(|| anyhow!("param buffer is not mapped"))?;

    let bindings = [
        Binding::new(0, BindingKind::StorageBuffer),
        Binding::new(1, BindingKind::StorageBuffer),
        Binding::new(2, BindingKind::UniformBuffer),
    ];
    if use_descriptor_buffer && !context.features.descriptor_buffer {
        return Err(anyhow!(
            "VK_EXT_descriptor_buffer is not available on {}",
            context.name
        ));
    }
    let layout = if use_descriptor_buffer {
        DescriptorLayout::new_descriptor_buffer(device, &bindings)?
    } else {
        DescriptorLayout::new(device, &bindings)?
    };
    let pool = if use_descriptor_buffer {
        None
    } else {
        Some(DescriptorPool::new(device, &layout, 2)?)
    };
    let set = match &pool {
        Some(pool) => {
            let mut set = pool.allocate(device, &layout)?;
            let mut writer = SetWriter::new(device, &mut set, &layout);
            writer.buffer(0, src.buffer, 0, BYTES)?;
            writer.buffer(1, dst.buffer, 0, BYTES)?;
            writer.buffer(2, params.buffer, 0, 16)?;
            Some(set)
        }
        None => None,
    };
    let heap_set = 1;
    let descriptor_buffer = if use_descriptor_buffer {
        let descriptor_buffer = DescriptorBuffer::new(context)?;
        let mut heap = Heap::new(&descriptor_buffer, &allocator, &layout, 2)?;

        heap.write_storage_buffer(&descriptor_buffer, heap_set, 0, &src, BYTES)?;
        heap.write_storage_buffer(&descriptor_buffer, heap_set, 1, &dst, BYTES)?;
        heap.write_uniform_buffer(&descriptor_buffer, heap_set, 2, &params, 16)?;
        Some((descriptor_buffer, heap))
    } else {
        None
    };

    let spirv = gantry_host::pipeline::wgsl_to_spirv(WGSL)?;
    let pipeline = ComputePipeline::new(
        context,
        Some(layout.layout),
        &spirv,
        0,
        context.limits.max_push_constants_size,
        None,
        0,
        use_descriptor_buffer,
    )?;

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    if let Some((descriptor_buffer, heap)) = &descriptor_buffer {
        unsafe { device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline) };
        heap.bind(descriptor_buffer, cmd);
        heap.bind_set(
            descriptor_buffer,
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipeline.layout,
            0,
            heap_set,
        )?;
    } else if let Some(set) = &set {
        pipeline.bind(device, cmd, set, &[])?;
    }
    let mut barriers = Barriers::new();
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            upload.buffer,
            src.buffer,
            &[vk::BufferCopy::default().size(BYTES)],
        );
    }
    barriers.transition_buffer(
        src.buffer,
        ResourceState::CopyDest,
        ResourceState::NonPixelShaderResource,
    );
    barriers.record(device, cmd);
    unsafe { device.cmd_dispatch(cmd, COUNT.div_ceil(64), 1, 1) };
    barriers.transition_buffer(
        dst.buffer,
        ResourceState::UnorderedAccess,
        ResourceState::CopySource,
    );
    barriers.record(device, cmd);

    unsafe {
        device.cmd_copy_buffer(
            cmd,
            dst.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(BYTES)],
        );
        // Execution ordering is not memory visibility for the host.
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            )]),
        );
    }

    let value = frames.submit(device, context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;

    let got = unsafe { readback.allocation.read(BYTES as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: &[f32] =
        unsafe { std::slice::from_raw_parts(got.as_ptr() as *const f32, COUNT as usize) };
    if let Some(index) = got
        .iter()
        .enumerate()
        .position(|(index, value)| *value != index as f32 * SCALE)
    {
        return Err(anyhow!(
            "dispatch mismatch at {index}: {} != {}",
            got[index],
            index as f32 * SCALE
        ));
    }

    let (reserved, _) = allocator.stats();
    println!(
        "device: {} | {COUNT} elems x{SCALE} verified via {} | blocks {} | reserved {} KiB | timeline value {value}",
        context.name,
        if use_descriptor_buffer {
            "descriptor buffer"
        } else {
            "descriptor set"
        },
        allocator.block_count(),
        reserved / 1024,
    );

    pipeline.destroy(device);
    if let Some(pool) = pool {
        pool.destroy(device);
    }
    if let Some((_, heap)) = descriptor_buffer {
        heap.destroy(&allocator);
    }
    layout.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(params);
    allocator.destroy_buffer(dst);
    allocator.destroy_buffer(src);
    allocator.destroy_buffer(upload);
    frames.destroy(device);
    Ok(())
}
