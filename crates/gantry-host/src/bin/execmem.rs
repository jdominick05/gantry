//! S4c: EXEC predicates global loads and stores.
//!
//! Four threads run
//!   v0 = lane_id * 4 ; v1 = 0 ; v2 = 0xDEAD ;
//!   vcc = (lanes 0, 1) ; saved1 = exec ; exec &= vcc ;
//!   v1 = 7 ; store v1 to dst + v0 ;            // only lanes 0 and 1 write
//!   vcc = (lane 0) ; saved2 = exec ; exec &= vcc ;
//!   v2 = load src + v0 ;                       // only lane 0 loads
//!   exec = saved2 ; store v2 to out + v0 ;     // lanes 0 and 1 write
//!   s_endpgm
//! Both buffers are pre-filled with 0xCC, so a store from a masked-off lane
//! would be visible: `dst` must read [7, 7, 0xCC, 0xCC] and `out` must read
//! [111, 0xDEAD, 0xCC, 0xCC]. Lane 1 never loads (the second compare clears
//! it), so its destination keeps 0xDEAD; lanes 2 and 3 are outside the
//! restored mask, so they keep their 0xCC fill in both buffers.
//!
//! `cargo run --release --bin execmem -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const THREADS: usize = 4;
const FILL: u32 = 0xCCCC_CCCC;
const LOADED: u32 = 0xDEAD;
const SOURCE: [u32; THREADS] = [111, 222, 333, 444];
const EXPECTED_DST: [u32; THREADS] = [7, 7, FILL, FILL];
const EXPECTED_OUT: [u32; THREADS] = [111, LOADED, FILL, FILL];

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
    let upload_source =
        allocator.create_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload)?;
    let upload_fill = allocator.create_buffer(
        2 * size,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let source = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Device,
    )?;
    let destination = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let output = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        2 * size,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let source_data: Vec<u8> = SOURCE
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    unsafe { upload_source.allocation.write(&source_data) }
        .ok_or_else(|| anyhow!("source upload is not mapped"))?;
    let fill_data: Vec<u8> = std::iter::repeat_n(FILL.to_ne_bytes(), 2 * THREADS)
        .flatten()
        .collect();
    unsafe { upload_fill.allocation.write(&fill_data) }
        .ok_or_else(|| anyhow!("fill upload is not mapped"))?;

    // The console program, encoded by the decoder's own field layout:
    //   v0 = lane*4 ; v1 = 0 ; v2 = 0xDEAD ;
    //   v_cmp_gt vcc, 8, v0 ; saveexec s[12:13], vcc ; v1 = 7 ;
    //   store v0, v1, s[2:3] ; v_cmp_gt vcc, 4, v0 ;
    //   saveexec s[14:15], vcc ; load v2, v0, s[0:1] ;
    //   exec = s[14:15] ; store v0, v2, s[4:5] ; s_endpgm
    let words = [
        0x3400_0082u32, // v_lshlrev_b32 v0, 2, v0
        0x7E02_0280,    // v_mov_b32 v1, 0
        0x7E04_02FF,    // v_mov_b32 v2, lit
        0x0000_DEAD,
        0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (v0 < 8: lanes 0 and 1)
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x7E02_0287, // v_mov_b32 v1, 7
        0xDC70_8000, // global_store_dword v0, v1, s[2:3]
        0x0002_0100,
        0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0 (v0 < 4: lane 0)
        0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
        0xDC30_8000, // global_load_dword v2, v0, s[0:1]
        0x0200_0000,
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xDC70_8000, // global_store_dword v0, v2, s[4:5]
        0x0004_0200,
        0xBF81_0000, // s_endpgm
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
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 6, [THREADS as u32, 1, 1])?;

    let pipeline = ComputePipeline::new(
        context,
        None,
        &spirv.words,
        24,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )?;

    let mut push = [0u8; 24];
    push[0..4].copy_from_slice(&(source.address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((source.address >> 32) as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(destination.address as u32).to_ne_bytes());
    push[12..16].copy_from_slice(&((destination.address >> 32) as u32).to_ne_bytes());
    push[16..20].copy_from_slice(&(output.address as u32).to_ne_bytes());
    push[20..24].copy_from_slice(&((output.address >> 32) as u32).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            upload_source.buffer,
            source.buffer,
            &[vk::BufferCopy::default().size(size)],
        );
        device.cmd_copy_buffer(
            cmd,
            upload_fill.buffer,
            destination.buffer,
            &[vk::BufferCopy::default().size(size)],
        );
        device.cmd_copy_buffer(
            cmd,
            upload_fill.buffer,
            output.buffer,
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
            destination.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(size)],
        );
        device.cmd_copy_buffer(
            cmd,
            output.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().dst_offset(size).size(size)],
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

    let bytes = unsafe { readback.allocation.read(2 * size as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    let got_dst = &got[..THREADS];
    let got_out = &got[THREADS..];
    if got_dst != EXPECTED_DST {
        return Err(anyhow!(
            "masked store wrote {got_dst:?}, expected {EXPECTED_DST:?}"
        ));
    }
    if got_out != EXPECTED_OUT {
        return Err(anyhow!(
            "masked load/store wrote {got_out:?}, expected {EXPECTED_OUT:?}"
        ));
    }

    println!(
        "device: {} | EXEC-masked store {got_dst:?} | masked load {got_out:?} | timeline value {value}",
        context.name
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(destination);
    allocator.destroy_buffer(source);
    allocator.destroy_buffer(upload_fill);
    allocator.destroy_buffer(upload_source);
    frames.destroy(device);
    Ok(())
}
