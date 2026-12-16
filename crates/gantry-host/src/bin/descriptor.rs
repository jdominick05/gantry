//! S3b2b: read a V# from memory and load through the address it describes.
//!
//! Console program:
//! ```text
//!   v_lshlrev_b32 v1, 2, v0        ; per-lane byte offset
//!   s_load_dwordx2 s[4:5], s[0:1], null ; the descriptor's base (dwords 0-1)
//!   global_load_dword v2, v1, s[4:5]  ; target[thread]
//!   global_store_dword v1, v2, s[2:3] ; out[thread]
//!   s_endpgm
//! ```
//!
//! `s[0:1]` points at a 32-byte V# the host wrote as raw bytes; dword 0 is the
//! base address low half, dword 1 the high half. This is the bindless shape
//! from RFC 0004 without yet decoding stride/format.
//!
//! `cargo run --release --bin descriptor -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const THREADS: u32 = 4;
const BYTES: u64 = THREADS as u64 * 4;
const VALUES: [u32; THREADS as usize] = [10, 20, 30, 40];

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

    let upload = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let target = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let output = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let descriptor =
        allocator.create_buffer(32, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryKind::Upload)?;
    let readback = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let values: Vec<u8> = VALUES
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    unsafe { upload.allocation.write(&values) }
        .ok_or_else(|| anyhow!("upload buffer is not mapped"))?;
    // The V# the way the console formats it: base low, base high, size, format.
    let mut descriptor_bytes = [0u8; 32];
    descriptor_bytes[0..4].copy_from_slice(&(target.address as u32).to_ne_bytes());
    descriptor_bytes[4..8]
        .copy_from_slice(&(((target.address >> 32) & 0xFFFF) as u32).to_ne_bytes());
    descriptor_bytes[8..12].copy_from_slice(&THREADS.to_ne_bytes());
    unsafe { descriptor.allocation.write(&descriptor_bytes) }
        .ok_or_else(|| anyhow!("descriptor buffer is not mapped"))?;

    let words = [
        0x3402_0082u32, // v_lshlrev_b32 v1, 2, v0
        0xF404_0100,    // s_load_dwordx2 s[4:5], s[0:1], null
        0xFA00_0000,
        0xDC30_8000, // global_load_dword v2, v1, s[4:5]
        0x0204_0001,
        0xDC70_8000, // global_store_dword v1, v2, s[2:3]
        0x0002_0201,
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    let thread_value = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("v0 is not an input"))?;
    let io = gfx10_spv::io::Io {
        inputs: vec![(thread_value, gfx10_spv::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 4, [THREADS, 1, 1])?;

    let pipeline = ComputePipeline::new(
        context,
        None,
        &spirv.words,
        16,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )?;

    let mut push = [0u8; 16];
    push[0..4].copy_from_slice(&(descriptor.address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((descriptor.address >> 32) as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(output.address as u32).to_ne_bytes());
    push[12..16].copy_from_slice(&((output.address >> 32) as u32).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            upload.buffer,
            target.buffer,
            &[vk::BufferCopy::default().size(BYTES)],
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
    pipeline.bind_only(device, cmd, &push)?;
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
            output.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(BYTES)],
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

    let bytes = unsafe { readback.allocation.read(BYTES as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    if got != VALUES {
        return Err(anyhow!("descriptor load gave {got:?}, expected {VALUES:?}"));
    }

    println!(
        "device: {} | V# at {:#x} -> {got:?} | timeline value {value}",
        context.name, descriptor.address
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(descriptor);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(upload);
    frames.destroy(device);
    Ok(())
}
