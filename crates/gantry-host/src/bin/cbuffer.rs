//! S5b: constant-buffer dwords through a decoded V# descriptor.
//!
//! Console program:
//! ```text
//!   s_load_dwordx4 s[8:11],  s[0:1], null offset:0   ; V# constant buffer
//!   s_load_dwordx4 s[12:15], s[0:1], null offset:16  ; V# stride 1
//!   s_load_dwordx4 s[20:23], s[0:1], null offset:32  ; V# size 0
//!   s_load_dwordx4 s[24:27], s[0:1], null offset:48  ; V# size 3
//!   s_load_dwordx4 s[28:31], s[0:1], null offset:64  ; V# unaligned base
//!   s_buffer_load_dword   s40,       s[8:11], null          ; table[0]
//!   s_buffer_load_dwordx2 s[42:43],  s[8:11], null offset:4 ; table[1..3)
//!   s_buffer_load_dwordx4 s[44:47],  s[8:11], null offset:12; table[3..7)
//!   s_buffer_load_dword   s48,       s[8:11], null offset:64; one past size
//!   s_buffer_load_dword   s49,       s[12:15], null         ; stride 1
//!   s_buffer_load_dword   s50,       s[20:23], null         ; size 0
//!   s_buffer_load_dword   s51,       s[24:27], null offset:3; size 3, raw offset 3
//!   s_buffer_load_dword   s52,       s[28:31], null         ; unaligned base
//!   v_mov_b32 v0, 4*i ; v_mov_b32 v1, s(src) ; global_store_dword v0, v1, s[2:3]
//!   s_endpgm
//! ```
//!
//! The six descriptors are 16 bytes each in one buffer: base low, base high
//! in word 1 bits 15:0 with the stride in bits 29:16, the byte size in word 2
//! and the format/OOB word 3. The first descriptor's word 3 is junk, which the
//! raw dword form must ignore. `s[0:1]` points at the descriptor buffer and
//! `s[2:3]` at the output.
//!
//! The table holds 100..115. The constant-buffer loads read 100..106 and the
//! dword at the 64-byte size boundary as 0. The stride-16 (4-record)
//! structured descriptor reads 104 at offset 16 and 0 at offset 64. The size-0
//! descriptor reads 0.
//! The size-3 descriptor's load at offset 3 reads 0: the address is aligned
//! to 0 but the ISA checks the raw byte offset 3 against size 3. The
//! descriptor with base|2 reads 100 after the V# base's low bits are ignored.
//! The 48-bit carry guard is asserted by the unit tests; its out-of-space
//! address is omitted here because older lavapipe revisions fault on it even
//! behind the branch.
//!
//! `cargo run --release --bin cbuffer -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const TABLE_WORDS: usize = 16;
const TABLE_BYTES: u32 = TABLE_WORDS as u32 * 4;
const OUTPUT_WORDS: usize = 13;
const DESCRIPTOR_BYTES: usize = 5 * 16;
const JUNK_WORD: u32 = 0xDEAD_BEEF;

/// `table[0]`, `table[1..3)`, `table[3..7)`, the dword at the 64-byte boundary,
/// the structured stride-16 descriptor at offset 16, the size-0 descriptor,
/// the size-3 raw-offset descriptor, the unaligned base, and the structured
/// descriptor at offset 64 (OOB).
const EXPECTED: [u32; OUTPUT_WORDS] = [100, 101, 102, 103, 104, 105, 106, 0, 104, 0, 0, 100, 0];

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

/// One V#: base low, base high in bits 15:0 of word 1 with the stride in
/// bits 29:16, the byte size and the format/OOB word.
fn vsharp(base: u64, stride: u32, size: u32, word3: u32) -> [u32; 4] {
    [
        base as u32,
        (((base >> 32) as u32) & 0xFFFF) | (stride << 16) | 0x4000_0000,
        size,
        word3,
    ]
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

    let table = allocator.create_buffer(
        TABLE_BYTES as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let descriptor = allocator.create_buffer(
        DESCRIPTOR_BYTES as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        MemoryKind::Upload,
    )?;
    let output = allocator.create_buffer(
        OUTPUT_WORDS as u64 * 4,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        OUTPUT_WORDS as u64 * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let values: Vec<u8> = (100..100 + TABLE_WORDS as u32)
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    unsafe { table.allocation.write(&values) }
        .ok_or_else(|| anyhow!("table buffer is not mapped"))?;

    // The V#s: a constant buffer with junk in word 3; structured stride 16 (4
    // records); size 0; size 3; and a base with its low two bits set.
    let descriptors = [
        vsharp(table.address, 0, TABLE_BYTES, JUNK_WORD),
        vsharp(table.address, 16, 4, 0),
        vsharp(table.address, 0, 0, 0),
        vsharp(table.address, 0, 3, 0),
        vsharp(table.address | 2, 0, TABLE_BYTES, 0),
    ];
    let mut bytes = Vec::with_capacity(DESCRIPTOR_BYTES);
    for descriptor in descriptors {
        for word in descriptor {
            bytes.extend_from_slice(&word.to_ne_bytes());
        }
    }
    unsafe { descriptor.allocation.write(&bytes) }
        .ok_or_else(|| anyhow!("descriptor buffer is not mapped"))?;

    let mut words = vec![
        0xF408_0200u32, // s_load_dwordx4 s[8:11], s[0:1], null offset:0
        0xFA00_0000,    //
        0xF408_0300,    // s_load_dwordx4 s[12:15], s[0:1], null offset:16
        0xFA00_0010,    //
        0xF408_0500,    // s_load_dwordx4 s[20:23], s[0:1], null offset:32
        0xFA00_0020,    //
        0xF408_0600,    // s_load_dwordx4 s[24:27], s[0:1], null offset:48
        0xFA00_0030,    //
        0xF408_0700,    // s_load_dwordx4 s[28:31], s[0:1], null offset:64
        0xFA00_0040,    //
        0xF420_0A04,    // s_buffer_load_dword s40, s[8:11], null
        0xFA00_0000,    //
        0xF424_0A84,    // s_buffer_load_dwordx2 s[42:43], s[8:11], null
        0xFA00_0004,    //   offset:4
        0xF428_0B04,    // s_buffer_load_dwordx4 s[44:47], s[8:11], null
        0xFA00_000C,    //   offset:12
        0xF420_0C04,    // s_buffer_load_dword s48, s[8:11], null
        0xFA00_0040,    //   offset:64 (== size)
        0xF420_0C46,    // s_buffer_load_dword s49, s[12:15], null
        0xFA00_0010,    //   offset:16 (structured stride=16, records=4 -> 104)
        0xF420_0C8A,    // s_buffer_load_dword s50, s[20:23], null
        0xFA00_0000,    //
        0xF420_0CCC,    // s_buffer_load_dword s51, s[24:27], null
        0xFA00_0003,    //   offset:3 (size 3: raw offset 3 is out of bounds)
        0xF420_0D0E,    // s_buffer_load_dword s52, s[28:31], null
        0xFA00_0000,    //
        0xF420_0D46,    // s_buffer_load_dword s53, s[12:15], null
        0xFA00_0040,    //   offset:64 (== 4 * 16 -> OOB)
    ];
    // The aligned destinations, in output order.
    let sources = [40u32, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53];
    for (i, source) in sources.iter().enumerate() {
        words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4*i)
        words.push(4 * i as u32);
        words.push(0x7E02_0200 | *source); // v_mov_b32 v1, s(source)
        words.push(0xDC70_8000); // global_store_dword v0, v1, s[2:3]
        words.push(0x0002_0100);
    }
    words.push(0xBF81_0000); // s_endpgm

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
    push[0..4].copy_from_slice(&(descriptor.address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((descriptor.address >> 32) as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(output.address as u32).to_ne_bytes());
    push[12..16].copy_from_slice(&((output.address >> 32) as u32).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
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
            &[vk::BufferCopy::default().size(OUTPUT_WORDS as u64 * 4)],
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

    let bytes = unsafe { readback.allocation.read(OUTPUT_WORDS * 4) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    if got != EXPECTED {
        return Err(anyhow!(
            "constant-buffer bounds loads gave {got:?}, expected {EXPECTED:?}"
        ));
    }

    println!(
        "device: {} | s_buffer_load bounds {got:?} | timeline value {value}",
        context.name
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(descriptor);
    allocator.destroy_buffer(table);
    frames.destroy(device);
    Ok(())
}
