//! S4b: EXEC as a per-lane mask, with a guard, a body and a restore.
//!
//! Four threads run
//! ```text
//!   v0 = lane_id * 4 ; v1 = 0 ; vcc = (lanes 0, 1) ;
//!   s[12:13] = exec ; exec &= vcc ;              // guard, save the mask
//!   if (!exec) goto store ;                      // s_cbranch_execz
//!   v1 = 7 ;                                     // body under EXEC
//!   exec = (v0 == 0) ; v1 = 9 ;                  // v_cmpx narrows to lane 0
//!   exec = (v0 == 4) ; v1 = 11 ;                 // must not reactivate lane 1
//!   exec = s[12:13] ;                            // restore the saved mask
//! store: global_store_dword v0, v1, s[0:1]
//! ```
//! so lane 0 stores 9, lane 1 keeps 7 (the first v_cmpx masked its 9 and the
//! second compare only matches lane 1, which the first one had cleared), and
//! lanes 2 and 3 store the 0 written before the guard. Every VGPR write is
//! `OpSelect(exec, new, old)`, and a compare into EXEC is ANDed with the
//! incoming mask; the readback proves both.
//!
//! `cargo run --release --bin execguard -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const THREADS: usize = 4;
const EXPECTED: [u32; THREADS] = [9, 7, 0, 0];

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

    let size = (THREADS * 4) as u64;
    let zeros =
        allocator.create_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload)?;
    let target = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let zeros_data = vec![0u8; size as usize];
    unsafe { zeros.allocation.write(&zeros_data) }
        .ok_or_else(|| anyhow!("zero buffer is not mapped"))?;

    let words = [
        0x3400_0082u32, // v_lshlrev_b32 v0, 2, v0
        0x7E02_0280,    // v_mov_b32 v1, 0
        0x7D88_0088,    // v_cmp_gt_u32 vcc, 8, v0 (v0 < 8: lanes 0 and 1)
        0xBE8C_246A,    // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0006,    // s_cbranch_execz -> 44
        0x7E02_0287,    // 20: v_mov_b32 v1, 7
        0x7DA4_0080,    // v_cmpx_eq_u32 0, v0 (lane 0 only)
        0x7E02_0289,    // v_mov_b32 v1, 9
        0x7DA4_0084,    // v_cmpx_eq_u32 4, v0 (lane 1, already masked off)
        0x7E02_028B,    // v_mov_b32 v1, 11
        0xBEFE_040C,    // s_mov_b64 exec, s[12:13]
        0xDC70_8000,    // 44: global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000, // 52: s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 256)?;
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("v0 is not an input"))?;
    let io = gfx10_spv::io::Io {
        inputs: vec![(thread, gfx10_spv::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 2, [THREADS as u32, 1, 1])?;

    let pipeline = ComputePipeline::new(
        context,
        None,
        &spirv.words,
        8,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )?;

    let mut push = [0u8; 8];
    push[0..4].copy_from_slice(&(target.address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((target.address >> 32) as u32).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            zeros.buffer,
            target.buffer,
            &[vk::BufferCopy::default().size(size)],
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
            target.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(size)],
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

    let bytes = unsafe { readback.allocation.read(size as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    if got != EXPECTED {
        return Err(anyhow!(
            "EXEC guard produced {got:?}, expected {EXPECTED:?}"
        ));
    }

    println!(
        "device: {} | EXEC guard/body/restore stored {got:?} | timeline value {value}",
        context.name
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    frames.destroy(device);
    Ok(())
}
