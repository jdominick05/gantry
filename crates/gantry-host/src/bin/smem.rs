//! S5a/S5b: load constant-buffer dwords with `s_load_dwordx4`/`s_load_dwordx8`
//! and `s_buffer_load_dwordx8`/`s_buffer_load_dwordx16`.
//!
//! Console program:
//! ```text
//!   s_load_dwordx4 s[16:19], s[0:1], null offset:0   ; dwords 0-3
//!   s_load_dwordx8 s[24:31], s[0:1], null offset:32  ; dwords 8-15
//!   s_load_dwordx4 s[32:35], s[0:1], null offset:48  ; dwords 12-15 (last x4)
//!   s_load_dwordx4 s[36:39], s[0:1], null offset:64  ; dwords 16-19 (one past)
//!   s_load_dwordx4 s[40:43], s[4:5], null offset:-4  ; negative immediate
//!   s_load_dwordx4 s[44:47], s[6:7], null offset:0   ; unaligned base, ignored bits
//!   s_load_dwordx2 s[48:49], s[0:1], s8              ; real soffset 8
//!   s_load_dwordx4 s[12:15], s[10:11], null offset:0  ; V# 96 bytes
//!   s_load_dwordx4 s[52:55], s[10:11], null offset:16 ; V# 44 bytes
//!   s_buffer_load_dwordx8 s[56:63], s[12:15], null offset:0  ; in-bounds
//!   s_buffer_load_dwordx8 s[64:71], s[52:55], null offset:28 ; straddling 44B
//!   s_buffer_load_dwordx16 s[80:95], s[12:15], null offset:32 ; in-bounds
//!   s_buffer_load_dwordx16 s[80:95], s[52:55], null offset:20 ; straddling 44B
//!   v_mov_b32 v0, 4*i ; v_mov_b32 v1, s(src) ; global_store_dword v0, v1, s[2:3]
//!   s_endpgm
//! ```
//!
//! The immediate offset is a signed byte offset added to the 64-bit SGPR
//! address pair, with every address component's low two bits ignored. The
//! host fills a 24-dword table with 100..123; `s[0:1]` points at it, `s[2:3]`
//! at the output, `s[4:5]` at table+4 (so offset -4 reads the first dword),
//! `s[6:7]` at table|2 (the same first dwords after alignment) and `s8` holds
//! the soffset 8. Raw SMEM has no descriptor, so the offset-64 load is a raw
//! address into the table's last four dwords, not a bounds refusal. A second
//! section (#359) loads through `s_buffer_load_*` with real soffsets; the
//! checked offset is OFFSET + SOFFSET (section 7.2.1), so soffset 200 at
//! imm 0 is past the 64-byte size and reads 0.
//!
//! `--heap` runs a different program instead, RFC 0013 G1's guarded
//! `s_load_dword*` through a descriptor-heap root (see `smem/heap.rs`): reads
//! at, past and before a heap's size against a CPU model of the rule, in both
//! the one-SGPR and the two-SGPR form.
//!
//! `--rodata` runs `smem/rodata.rs`, verifying PC-relative `.rodata` SMEM/VMEM loads
//! (static constants, dynamic `soffset`/scaled-add/signed displacements,
//! `vcc_lo` scratch, mask flag clearing, `s_cselect`, and vector loads).
//!
//! `cargo run --release --bin smem -- [--heap | --rodata] [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

#[path = "smem/heap.rs"]
mod heap;
#[path = "smem/rodata.rs"]
mod rodata;

const TABLE_WORDS: usize = 24;
const OUTPUT_WORDS: usize = 78;
const PUSH_WORDS: usize = 12;
const DESCRIPTOR_BYTES: u64 = 2 * 16;

/// table[0..4), table[8..16), table[12..16), table[16..20), the first dwords
/// again through the negative immediate and the unaligned base, table[2..4)
/// through the real soffset, then `s_buffer_load_dwordx8` (in-bounds and
/// straddling 44-byte bound) and `s_buffer_load_dwordx16` (in-bounds and
/// straddling 44-byte bound).
const EXPECTED: [u32; OUTPUT_WORDS] = [
    100, 101, 102, 103, // s_load_dwordx4 at offset 0
    108, 109, 110, 111, 112, 113, 114, 115, // s_load_dwordx8 at offset 32
    112, 113, 114, 115, // s_load_dwordx4 at offset 48
    116, 117, 118, 119, // s_load_dwordx4 at offset 64 (one past the first 16)
    100, 101, 102, 103, // base table+4, offset -4
    100, 101, 102, 103, // base table|2, low bits ignored
    102, 103, // soffset 8
    100, 101, 102, 103, 104, 105, 106, 107, // s_buffer_load_dwordx8 offset 0, size 96
    107, 108, 109, 110, 0, 0, 0, 0, // s_buffer_load_dwordx8 offset 28, size 44
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122,
    123, // s_buffer_load_dwordx16 offset 32, size 96
    105, 106, 107, 108, 109, 110, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, // s_buffer_load_dwordx16 offset 20, size 44
];

fn vsharp(base: u64, stride: u32, size: u32) -> [u32; 4] {
    [
        base as u32,
        (((base >> 32) as u32) & 0xFFFF) | (stride << 16) | 0x4000_0000,
        size,
        0,
    ]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    if args.iter().any(|arg| arg == "--heap") {
        heap::run(&context)?;
    } else if args.iter().any(|arg| arg == "--rodata") {
        rodata::run(&context)?;
    } else {
        run(&context)?;
    }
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

    let table = allocator.create_buffer(
        TABLE_WORDS as u64 * 4,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let descriptor = allocator.create_buffer(
        DESCRIPTOR_BYTES,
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

    let descriptors = [
        vsharp(table.address, 0, TABLE_WORDS as u32 * 4),
        vsharp(table.address, 0, 44),
    ];
    let mut desc_bytes = Vec::with_capacity(DESCRIPTOR_BYTES as usize);
    for desc in descriptors {
        for word in desc {
            desc_bytes.extend_from_slice(&word.to_ne_bytes());
        }
    }
    unsafe { descriptor.allocation.write(&desc_bytes) }
        .ok_or_else(|| anyhow!("descriptor buffer is not mapped"))?;

    // The four address pairs, the soffset and the descriptor buffer pointer in
    // s[10:11]. A table address is 64-byte aligned, so `| 2` is a genuinely
    // unaligned base whose low bits the ISA ignores.
    let unaligned = table.address | 2;
    let mut words = vec![
        0xF408_0400u32, // s_load_dwordx4 s[16:19], s[0:1], null
        0xFA00_0000,    //   offset:0
        0xF40C_0600,    // s_load_dwordx8 s[24:31], s[0:1], null
        0xFA00_0020,    //   offset:32
        0xF408_0800,    // s_load_dwordx4 s[32:35], s[0:1], null
        0xFA00_0030,    //   offset:48
        0xF408_0900,    // s_load_dwordx4 s[36:39], s[0:1], null
        0xFA00_0040,    //   offset:64
        0xF408_0A02,    // s_load_dwordx4 s[40:43], s[4:5], null
        0xFA1F_FFFC,    //   offset:-4
        0xF408_0B03,    // s_load_dwordx4 s[44:47], s[6:7], null
        0xFA00_0000,    //   offset:0 (base is unaligned)
        0xF404_0C00,    // s_load_dwordx2 s[48:49], s[0:1], s8
        0x1000_0000,    //
        0xF408_0305,    // s_load_dwordx4 s[12:15], s[10:11], null offset:0 (V# 96 bytes)
        0xFA00_0000,    //
        0xF408_0D05,    // s_load_dwordx4 s[52:55], s[10:11], null offset:16 (V# 44 bytes)
        0xFA00_0010,    //
        0xF42C_0E06,    // s_buffer_load_dwordx8 s[56:63], s[12:15], null offset:0
        0xFA00_0000,    //
        0xF42C_101A,    // s_buffer_load_dwordx8 s[64:71], s[52:55], null offset:28
        0xFA00_001C,    //
        0xF430_1406,    // s_buffer_load_dwordx16 s[80:95], s[12:15], null offset:32
        0xFA00_0020,    //
    ];
    let mut sources: Vec<u32> = [
        16u32, 17, 18, 19, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
        42, 43, 44, 45, 46, 47, 48, 49,
    ]
    .into_iter()
    .chain(56..64)
    .chain(64..72)
    .chain(80..96)
    .collect();
    for (i, source) in sources.iter().enumerate() {
        words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4*i)
        words.push(4 * i as u32);
        words.push(0x7E02_0200 | *source); // v_mov_b32 v1, s(source)
        words.push(0xDC70_8000); // global_store_dword v0, v1, s[2:3]
        words.push(0x0002_0100);
    }
    let base_out = sources.len();
    words.push(0xF430_141A); // s_buffer_load_dwordx16 s[80:95], s[52:55], null offset:20
    words.push(0xFA00_0014);
    sources.clear();
    sources.extend(80..96);
    for (i, source) in sources.iter().enumerate() {
        words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4*(base_out+i))
        words.push(4 * (base_out + i) as u32);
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
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, PUSH_WORDS as u32, [1, 1, 1])?;

    let pipeline = ComputePipeline::new(
        context,
        None,
        &spirv.words,
        4 * PUSH_WORDS as u32,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )?;

    let mut push = [0u8; 4 * PUSH_WORDS];
    push[0..4].copy_from_slice(&(table.address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((table.address >> 32) as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(output.address as u32).to_ne_bytes());
    push[12..16].copy_from_slice(&((output.address >> 32) as u32).to_ne_bytes());
    push[16..20].copy_from_slice(&((table.address + 4) as u32).to_ne_bytes());
    push[20..24].copy_from_slice(&(((table.address + 4) >> 32) as u32).to_ne_bytes());
    push[24..28].copy_from_slice(&(unaligned as u32).to_ne_bytes());
    push[28..32].copy_from_slice(&((unaligned >> 32) as u32).to_ne_bytes());
    push[32..36].copy_from_slice(&8u32.to_ne_bytes());
    push[40..44].copy_from_slice(&(descriptor.address as u32).to_ne_bytes());
    push[44..48].copy_from_slice(&((descriptor.address >> 32) as u32).to_ne_bytes());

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
            "smem bounds loads gave {got:?}, expected {EXPECTED:?}"
        ));
    }

    println!(
        "device: {} | smem bounds x4/x8 and s_buffer_load x8/x16 {got:?} | timeline value {value}",
        context.name
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(descriptor);
    allocator.destroy_buffer(table);
    run_buffer_soffset(context, &allocator, &mut frames)?;
    frames.destroy(device);
    Ok(())
}

/// #359's `s_buffer_load` soffset section: the same words as
/// `spirv/tests/mem_sweep.rs`'s `s_buffer_soffset_words`. Descriptor in
/// s0..s3 (size 64), output pair s4..s5, soffsets s6=8 and s7=200; the
/// backing table is 256 bytes of 1000+i. Expected reads: imm 4 + soff 8,
/// soff 200 (bounds see imm 0), imm 60 straddling, imm -4 (zero), imm 5.
fn run_buffer_soffset(context: &Context, allocator: &Allocator, frames: &mut Frames) -> Result<()> {
    let device = &context.device;
    let table = allocator.create_buffer(
        256,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let output = allocator.create_buffer(
        28,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback =
        allocator.create_buffer(28, vk::BufferUsageFlags::TRANSFER_DST, MemoryKind::Readback)?;
    let values: Vec<u8> = (0..64u32)
        .map(|i| 1000 + i)
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    unsafe { table.allocation.write(&values) }.ok_or_else(|| anyhow!("table"))?;

    let smem_buf = |op: u32, sdata: u32, soffset: u32, imm: i32| -> [u32; 2] {
        [
            0xF400_0000 | (op << 18) | (sdata << 6),
            (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
        ]
    };
    let mut words = Vec::new();
    words.extend(smem_buf(9, 8, 6, 4)); // s_buffer_load_dwordx2 s[8:9], s6 off:4
    words.extend(smem_buf(8, 10, 7, 0)); // s_buffer_load_dword s10, s7
    words.extend(smem_buf(9, 12, 6, 60)); // s_buffer_load_dwordx2 s[12:13], s6 off:60
    words.extend(smem_buf(8, 14, 6, -4)); // s_buffer_load_dword s14, s6 off:-4
    words.extend(smem_buf(8, 16, 6, 5)); // s_buffer_load_dword s16, s6 off:5
    for (i, src) in [8u32, 9, 10, 12, 13, 14, 16].iter().enumerate() {
        words.push(0x7E00_02FF);
        words.push(4 * i as u32);
        words.push(0x7E02_0200 | *src); // v_mov_b32 v1, s<src>
        words.extend([0xDC70_8000, (4 << 16) | (1 << 8)]); // global_store v1, v0, s[4:5]
    }
    words.push(0xBF81_0000);

    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    let io = gfx10_spv::io::Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 8, [1, 1, 1])?;
    let pipeline = ComputePipeline::new(
        context,
        None,
        &spirv.words,
        32,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )?;
    let mut push = [0u8; 32];
    for (i, word) in [
        table.address as u32,
        ((table.address >> 32) as u32) & 0xFFFF,
        64,
        0,
        output.address as u32,
        (output.address >> 32) as u32,
        8,
        200,
    ]
    .into_iter()
    .enumerate()
    {
        push[4 * i..4 * i + 4].copy_from_slice(&word.to_ne_bytes());
    }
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
            &[vk::BufferCopy::default().size(28)],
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
    let bytes = unsafe { readback.allocation.read(28) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    // offset = OFFSET + SOFFSET (section 7.2.1): soffset 200 at imm 0 and
    // soffset 8 at imm 60 are past the 64-byte size and read 0.
    assert_eq!(got, [1003, 1004, 0, 0, 0, 0, 1003], "s_buffer soffset");
    println!(
        "device: {} | smem s_buffer_load soffset {got:?} PASS | timeline value {value}",
        context.name
    );
    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(table);
    Ok(())
}
