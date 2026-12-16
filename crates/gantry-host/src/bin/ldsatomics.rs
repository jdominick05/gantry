//! S7b: LDS dword atomics and the M0 add-tid address (RFC 0007).
//!
//! Console program (v0 is the workgroup thread id):
//! ```text
//!   v_mov_b32 v1, 0
//!   v_mov_b32 v2, 1
//!   ds_add_rtn_u32 v3, v1, v2          ; old = atomic_add(LDS[0], 1)
//!   v_add_nc_u32 v4, 1, v3             ; the cell's value after this lane
//!   v_lshlrev_b32 v6, 2, v0
//!   v_readfirstlane_b32 m0, v0         ; the wave's first thread id
//!   s_lshl_b32 m0, m0, 2               ; the wave's base byte
//!   s_add_u32 m0, m0, 256
//!   ds_write_addtid_b32 v0             ; LDS[(m0 + 4*lane)/4] = tid
//!   v_add_nc_u32 v7, 256, v6
//!   ds_read_b32 v5, v7                 ; read the same slot by plain vaddr
//!   v_add_nc_u32 v10, 512, v6
//!   ds_write_b32 v10, v0               ; a plain write at 512 + 4*tid
//!   s_add_u32 m0, m0, 256              ; 512 + the wave's base byte
//!   ds_read_addtid_b32 v11             ; read that slot through M0
//!   v_lshlrev_b32 v8, 4, v0
//!   global_store_dword v8, v3, s[0:1]
//!   global_store_dword v8, v4, s[0:1] offset:4
//!   global_store_dword v8, v5, s[0:1] offset:8
//!   global_store_dword v8, v11, s[0:1] offset:12
//!   s_endpgm
//! ```
//!
//! The 64 lanes contend on one cell without a barrier (the barrier is S7d).
//! LDS is undefined at dispatch start (RFC 0007 section 5.1), so the absolute
//! cell value is not known; the proof is the returned-old-value set: atomics
//! serialise on that address, so the 64 returned values are 64 consecutive
//! integers in some order, their successors are the same range plus one, and
//! the cell's value relative to the range's base is 64 (the range may wrap
//! through zero, so the host normalises with wrapping subtraction).
//!
//! The add-tid pair proves M0 in both directions. The add-tid write puts `tid`
//! at `m0 + 4*lane`, and the plain `ds_read_b32` at `256 + 4*tid` reads it
//! back; a lowering that ignored M0 would write `4*lane` and read 0 in every
//! wave after the first. The plain write puts `tid` at `512 + 4*tid`, and the
//! add-tid read at `m0 + 4*lane` reads it back; a read that ignored M0 would
//! read the wrong wave's slots. `m0` is one scalar (`v_readfirstlane` plus two
//! scalar adds), not a per-lane address.
//!
//! The module requests the exact 32-lane subgroup because the add-tid address
//! reads `SubgroupLocalInvocationId`, and `v_readfirstlane` is an S6b wave op,
//! so the script runs it behind the wave-state guard.
//!
//! `cargo run --release --bin ldsatomics -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};
use std::collections::HashSet;

/// A workgroup of 64 lanes; each lane owns one 32-bit region per M0 phase.
const THREADS: u32 = 64;
/// One dword for the contended atomic cell, the add-tid write region
/// (`256..256 + 256` bytes) and the plain write region (`512..768`).
const LDS_BYTES: u32 = 1024;
const OUTPUT_WORDS: usize = 4 * THREADS as usize;
const BYTES: u64 = OUTPUT_WORDS as u64 * 4;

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

    let output = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    // The hand-encoded program in the module doc comment; `s[0:1]` is the
    // output address pushed by the host.
    let words = [
        0x7E02_0280u32, // v_mov_b32 v1, 0
        0x7E04_0281,    // v_mov_b32 v2, 1
        0xD880_0000,    // ds_add_rtn_u32 v3, v1, v2
        0x0300_0201,
        0x4A08_0681, // v_add_nc_u32 v4, 1, v3
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0x7EF8_0500, // v_readfirstlane_b32 m0, v0
        0x8F7C_827C, // s_lshl_b32 m0, m0, 2
        0x807C_FF7C, // s_add_u32 m0, m0, 256
        0x0000_0100,
        0xDAC0_0000, // ds_write_addtid_b32 v0
        0x0000_0000,
        0x4A0E_0CFF, // v_add_nc_u32 v7, 256, v6
        0x0000_0100,
        0xD8D8_0000, // ds_read_b32 v5, v7
        0x0500_0007,
        0x4A14_0CFF, // v_add_nc_u32 v10, 512, v6
        0x0000_0200,
        0xD834_0000, // ds_write_b32 v10, v0
        0x0000_000A,
        0x807C_FF7C, // s_add_u32 m0, m0, 256
        0x0000_0100,
        0xDAC4_0000, // ds_read_addtid_b32 v11
        0x0B00_0000,
        0x3410_0084, // v_lshlrev_b32 v8, 4, v0
        0xDC70_8000, // global_store_dword v8, v3, s[0:1]
        0x0000_0308,
        0xDC70_8004, // global_store_dword v8, v4, s[0:1] offset:4
        0x0000_0408,
        0xDC70_8008, // global_store_dword v8, v5, s[0:1] offset:8
        0x0000_0508,
        0xDC70_800C, // global_store_dword v8, v11, s[0:1] offset:12
        0x0000_0B08,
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
    let spirv =
        gfx10_spv::spirv::emit_compute_with_lds(&program, &io, 2, [THREADS, 1, 1], LDS_BYTES)?;
    if spirv.lds_array_bytes != LDS_BYTES {
        return Err(anyhow!(
            "module declares {} LDS bytes, expected {LDS_BYTES}",
            spirv.lds_array_bytes
        ));
    }
    if spirv.required_subgroup_size.is_none() {
        return Err(anyhow!(
            "the add-tid module must request the exact subgroup width"
        ));
    }

    let pipeline = ComputePipeline::new(
        context,
        None,
        &spirv.words,
        // The push block is `s[0:1]`, the output address.
        8,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )?;

    let mut push = [0u8; 8];
    push[0..4].copy_from_slice(&(output.address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((output.address >> 32) as u32).to_ne_bytes());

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
    let old: Vec<u32> = got.iter().step_by(4).copied().collect();
    let new: Vec<u32> = got.iter().skip(1).step_by(4).copied().collect();
    let plain: Vec<u32> = got.iter().skip(2).step_by(4).copied().collect();
    let addtid: Vec<u32> = got.iter().skip(3).step_by(4).copied().collect();

    // The console does not define the order of concurrent atomics, and LDS is
    // undefined at dispatch start (RFC 0007 section 5.1), so the proof is the
    // returned-value set: 64 serialised adds return 64 consecutive integers in
    // some order. The initial cell can be any u32, so the range may wrap
    // through zero; normalise with wrapping subtraction from whichever end of
    // the sorted set is the cycle base. Their successors are the same range
    // shifted by one, and the cell's value relative to the base is 64.
    let expected: Vec<u32> = (0..THREADS).collect();
    let mut sorted_old = old.clone();
    sorted_old.sort_unstable();
    // The 64 returned values are a cyclic run of 64 integers: the base is the
    // one value whose predecessor modulo 2^32 is not in the set. Normalise
    // every value from it with wrapping subtraction; the sorted result must be
    // exactly 0..=63.
    let set: HashSet<u32> = old.iter().copied().collect();
    let base = old
        .iter()
        .copied()
        .find(|value| !set.contains(&value.wrapping_sub(1)))
        .ok_or_else(|| {
            anyhow!("atomic returned old values {sorted_old:?} are not 64 consecutive integers")
        })?;
    let mut normalized_old: Vec<u32> = old.iter().map(|value| value.wrapping_sub(base)).collect();
    normalized_old.sort_unstable();
    if set.len() != THREADS as usize || normalized_old != expected {
        return Err(anyhow!(
            "atomic returned old values {sorted_old:?} normalised to {normalized_old:?}, not 0..={}",
            THREADS - 1
        ));
    }
    if new
        .iter()
        .zip(&old)
        .any(|(next, previous)| *next != previous.wrapping_add(1))
    {
        return Err(anyhow!(
            "the successor column is not old + 1 (wrapping): {new:?}"
        ));
    }
    let mut normalized_new: Vec<u32> = new.iter().map(|value| value.wrapping_sub(base)).collect();
    normalized_new.sort_unstable();
    let expected_new: Vec<u32> = (1..=THREADS).collect();
    if normalized_new != expected_new {
        return Err(anyhow!(
            "atomic new values {sorted_old:?} are not the old range plus one"
        ));
    }
    if plain != expected {
        return Err(anyhow!(
            "the plain read of the add-tid write gave {plain:?}, expected {expected:?}"
        ));
    }
    if addtid != expected {
        return Err(anyhow!(
            "the add-tid read of the plain write gave {addtid:?}, expected {expected:?}"
        ));
    }
    let cell = normalized_new[THREADS as usize - 1];
    debug_assert_eq!(cell, THREADS);

    println!(
        "device: {} | ldsatomics: 64 serialised adds, returned old values normalised 0..={} (base {base}), relative cell {cell}, m0 write/read [{}, .., {}] | timeline value {value}",
        context.name,
        THREADS - 1,
        plain[0],
        plain[THREADS as usize - 1],
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    frames.destroy(device);
    Ok(())
}
