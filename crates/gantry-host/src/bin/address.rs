//! S3b1: a compute module that loads and stores through a raw device address.
//!
//! The module reads a buffer's 64-bit device address from an 8-byte push
//! constant, converts it with `OpConvertUToPtr`, adds one to the `u32` stored
//! there and writes it back. This is the shape RFC 0004 gives every later
//! memory instruction: descriptors are bytes, addresses are values.
//!
//! `cargo run --release --bin address -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const INITIAL: u32 = 41;
const EXPECTED: u32 = 42;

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
    let mut frames = Frames::new(device, context.family, 2)?;

    let upload =
        allocator.create_buffer(4, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload)?;
    let target = allocator.create_buffer(
        4,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback =
        allocator.create_buffer(4, vk::BufferUsageFlags::TRANSFER_DST, MemoryKind::Readback)?;
    unsafe { upload.allocation.write(&INITIAL.to_ne_bytes()) }
        .ok_or_else(|| anyhow!("upload buffer is not mapped"))?;

    let spirv = gfx10_spv::spirv::emit_address_probe().words;
    let pipeline = ComputePipeline::new(
        context,
        None,
        &spirv,
        8,
        context.limits.max_push_constants_size,
        None,
        0,
        false,
    )?;

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            upload.buffer,
            target.buffer,
            &[vk::BufferCopy::default().size(4)],
        );
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            )]),
        );
    }
    pipeline.bind_only(device, cmd, &target.address.to_ne_bytes())?;
    unsafe {
        device.cmd_dispatch(cmd, 1, 1, 1);
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            )]),
        );
        device.cmd_copy_buffer(
            cmd,
            target.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(4)],
        );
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

    let bytes = unsafe { readback.allocation.read(4) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if got != EXPECTED {
        return Err(anyhow!(
            "address load/store produced {got}, expected {EXPECTED}"
        ));
    }

    println!(
        "device: {} | address {:#x}: {INITIAL} -> {got} via OpConvertUToPtr | timeline value {value}",
        context.name, target.address
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(upload);
    frames.destroy(device);
    Ok(())
}
