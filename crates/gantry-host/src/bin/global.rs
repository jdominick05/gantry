//! S3b2a: a compute shader that copies memory with real `global_load_dword`
//! and `global_store_dword` instructions.
//!
//! The console code is `v_mov_b32 v5, 0 ; global_load_dword v6, v5, s[0:1] ;
//! global_store_dword v5, v6, s[2:3] ; s_endpgm`. Its SGPRs are the push
//! block: s0:s1 is the source address, s2:s3 the destination.
//!
//! `cargo run --release --bin global -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const PAYLOAD: u32 = 0xDEAD_BEEF;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    run(&context)?;
    run_vec(&context)?;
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
    let source = allocator.create_buffer(
        4,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let destination = allocator.create_buffer(
        4,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback =
        allocator.create_buffer(8, vk::BufferUsageFlags::TRANSFER_DST, MemoryKind::Readback)?;
    unsafe { upload.allocation.write(&PAYLOAD.to_ne_bytes()) }
        .ok_or_else(|| anyhow!("upload buffer is not mapped"))?;

    // The console program, encoded by the decoder's own field layout.
    let words = [
        0x7E0A_0280u32, // v_mov_b32 v5, 0
        0xDC30_8000,    // global_load_dword v6, v5, s[0:1]
        0x0600_0005,
        0xDC70_8000, // global_store_dword v5, v6, s[2:3]
        0x0002_0605,
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    let io = gfx10_spv::io::Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 4, [1, 1, 1])?;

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
    push[0..4].copy_from_slice(&(source.address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((source.address >> 32) as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(destination.address as u32).to_ne_bytes());
    push[12..16].copy_from_slice(&((destination.address >> 32) as u32).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            upload.buffer,
            source.buffer,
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
            source.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(4).dst_offset(0)],
        );
        device.cmd_copy_buffer(
            cmd,
            destination.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(4).dst_offset(4)],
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

    let bytes = unsafe { readback.allocation.read(8) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let copied = u32::from_ne_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if copied != PAYLOAD {
        return Err(anyhow!(
            "global store wrote {copied:#x}, expected {PAYLOAD:#x}"
        ));
    }

    println!(
        "device: {} | global_load/store copied {PAYLOAD:#x} to {:#x} | timeline value {value}",
        context.name, destination.address
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(destination);
    allocator.destroy_buffer(source);
    allocator.destroy_buffer(upload);
    frames.destroy(device);
    Ok(())
}

fn run_vec(context: &Context) -> Result<()> {
    const SRC_DWORDS: usize = 16;
    const DST_DWORDS: usize = 96;
    const OVERLAP_DWORDS: usize = 4;
    const SRC_BYTES: u64 = (SRC_DWORDS * 4) as u64;
    const DST_BYTES: u64 = (DST_DWORDS * 4) as u64;
    const OVERLAP_BYTES: u64 = (OVERLAP_DWORDS * 4) as u64;
    const UPLOAD_BYTES: u64 = SRC_BYTES + DST_BYTES + OVERLAP_BYTES;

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
        UPLOAD_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let buf_usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let source = allocator.create_buffer(SRC_BYTES, buf_usage, MemoryKind::Device)?;
    let destination = allocator.create_buffer(DST_BYTES, buf_usage, MemoryKind::Device)?;
    let overlap = allocator.create_buffer(OVERLAP_BYTES, buf_usage, MemoryKind::Device)?;
    let readback = allocator.create_buffer(
        DST_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let mut init = Vec::with_capacity(UPLOAD_BYTES as usize);
    for i in 0..SRC_DWORDS {
        init.extend_from_slice(&(0xA000_0000u32 + i as u32).to_ne_bytes());
    }
    for i in 0..DST_DWORDS {
        init.extend_from_slice(&(0xCAFE_0000u32 + i as u32).to_ne_bytes());
    }
    let overlap_vals = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    for val in overlap_vals {
        init.extend_from_slice(&val.to_ne_bytes());
    }
    unsafe { upload.allocation.write(&init) }
        .ok_or_else(|| anyhow!("upload buffer is not mapped"))?;

    // Mirrored word-for-word in `spirv/tests/memory.rs::global_demo_multi_width_matches_model`.
    let words = [
        0x7E02_0290u32, // v_mov_b32 v1, 16
        0x3404_0086,    // v_lshlrev_b32 v2, 6, v0
        0xDC34_8FF4,    // global_load_dwordx2 v[3:4], v1, s[0:1] offset:-12
        0x0300_0001,
        0xDC3C_8004, // global_load_dwordx3 v[5:7], v1, s[0:1] offset:4
        0x0500_0001,
        0xDC38_8010, // global_load_dwordx4 v[9:12], v1, s[0:1] offset:16
        0x0900_0001,
        0x7E1A_0204, // v_mov_b32 v13, s4
        0x7E1C_0205, // v_mov_b32 v14, s5
        0xDC34_8008, // global_load_dwordx2 v[13:14], v[13:14], off offset:8
        0x0D7D_000D,
        0x7E1E_02B0, // v_mov_b32 v15, 48
        0xDC38_8FF0, // global_load_dwordx4 v[15:18], v15, s[0:1] offset:-16
        0x0F00_000F,
        0xDC74_8000, // global_store_dwordx2 v2, v[3:4], s[2:3] offset:0
        0x0002_0302,
        0xDC7C_8008, // global_store_dwordx3 v2, v[5:7], s[2:3] offset:8
        0x0002_0502,
        0xDC78_8014, // global_store_dwordx4 v2, v[9:12], s[2:3] offset:20
        0x0002_0902,
        0xDC74_8024, // global_store_dwordx2 v2, v[13:14], s[2:3] offset:36
        0x0002_0D02,
        0xDC78_802C, // global_store_dwordx4 v2, v[15:18], s[2:3] offset:44
        0x0002_0F02,
        0x7E28_02FF,
        0xDEAD_0001, // v_mov_b32 v20, 0xDEAD_0001
        0x7E2A_02FF,
        0xDEAD_0002, // v_mov_b32 v21, 0xDEAD_0002
        0x7E2C_02FF,
        0xDEAD_0003, // v_mov_b32 v22, 0xDEAD_0003
        0x7E2E_02FF,
        0xDEAD_0004, // v_mov_b32 v23, 0xDEAD_0004
        0x3438_0084, // v_lshlrev_b32 v28, 4, v0
        0x4A38_38FF,
        256,         // v_add_nc_u32 v28, 256, v28
        0xD70F_6A1A, // v_add_co_u32 v26, vcc, s2, v28
        0x0002_3802,
        0x7E36_0203, // v_mov_b32 v27, s3
        0x5036_3680, // v_add_co_ci_u32 v27, vcc, 0, v27, vcc
        0x7D88_0082, // v_cmp_gt_u32 vcc, 2, v0
        0x7E30_0204, // v_mov_b32 v24, s4
        0x7E32_0205, // v_mov_b32 v25, s5
        0x0230_3080, // v_cndmask_b32 v24, 0, v24, vcc
        0x0232_3280, // v_cndmask_b32 v25, 0, v25, vcc
        0x0234_3480, // v_cndmask_b32 v26, 0, v26, vcc
        0x0236_3680, // v_cndmask_b32 v27, 0, v27, vcc
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xDC38_8000, // global_load_dwordx4 v[20:23], v[24:25], off
        0x147D_0018,
        0xDC78_8000, // global_store_dwordx4 v[26:27], v[20:23], off
        0x007D_141A,
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0xDC78_8040, // global_store_dwordx4 v28, v[20:23], s[2:3] offset:64
        0x0002_141C,
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    let tid = program
        .inputs
        .iter()
        .find(|(r, _)| *r == gfx10_spv::ir::Reg::V(0))
        .map(|&(_, v)| v)
        .ok_or_else(|| anyhow!("missing thread id input"))?;
    let io = gfx10_spv::io::Io {
        inputs: vec![(tid, gfx10_spv::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 6, [4, 1, 1])?;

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
    push[16..20].copy_from_slice(&(overlap.address as u32).to_ne_bytes());
    push[20..24].copy_from_slice(&((overlap.address >> 32) as u32).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            upload.buffer,
            source.buffer,
            &[vk::BufferCopy::default().src_offset(0).size(SRC_BYTES)],
        );
        device.cmd_copy_buffer(
            cmd,
            upload.buffer,
            destination.buffer,
            &[vk::BufferCopy::default()
                .src_offset(SRC_BYTES)
                .size(DST_BYTES)],
        );
        device.cmd_copy_buffer(
            cmd,
            upload.buffer,
            overlap.buffer,
            &[vk::BufferCopy::default()
                .src_offset(SRC_BYTES + DST_BYTES)
                .size(OVERLAP_BYTES)],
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
            &[vk::BufferCopy::default().size(DST_BYTES)],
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

    let bytes = unsafe { readback.allocation.read(DST_BYTES as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut expected: Vec<u32> = (0..DST_DWORDS).map(|i| 0xCAFE_0000u32 + i as u32).collect();
    for lane in 0..4 {
        let base = lane * 16;
        expected[base..base + 2].copy_from_slice(&[0xA000_0001, 0xA000_0002]);
        expected[base + 2..base + 5].copy_from_slice(&[0xA000_0005, 0xA000_0006, 0xA000_0007]);
        expected[base + 5..base + 9].copy_from_slice(&[
            0xA000_0008,
            0xA000_0009,
            0xA000_000A,
            0xA000_000B,
        ]);
        expected[base + 9..base + 11].copy_from_slice(&[0x99AA_BBCC, 0xDDEE_FF00]);
        expected[base + 11..base + 15].copy_from_slice(&[
            0xA000_0008,
            0xA000_0009,
            0xA000_000A,
            0xA000_000B,
        ]);
    }
    expected[64..68].copy_from_slice(&overlap_vals);
    expected[68..72].copy_from_slice(&overlap_vals);
    expected[80..84].copy_from_slice(&overlap_vals);
    expected[84..88].copy_from_slice(&overlap_vals);
    let sentinel = [0xDEAD_0001u32, 0xDEAD_0002, 0xDEAD_0003, 0xDEAD_0004];
    expected[88..92].copy_from_slice(&sentinel);
    expected[92..96].copy_from_slice(&sentinel);

    if got != expected {
        for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            if g != e {
                return Err(anyhow!(
                    "global vec mismatch at dword {i}: got {g:#x}, expected {e:#x}"
                ));
            }
        }
    }

    println!(
        "device: {} | global_vec x2/x3/x4 ({DST_DWORDS} dwords, overlap + exec-masked) PASS | timeline value {value}",
        context.name
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(overlap);
    allocator.destroy_buffer(destination);
    allocator.destroy_buffer(source);
    allocator.destroy_buffer(upload);
    frames.destroy(device);
    Ok(())
}
