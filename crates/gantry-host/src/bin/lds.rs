//! S7a/S7d: LDS load/store and workgroup barriers through one `Workgroup`
//! array (RFC 0007).
//!
//! Three hand-encoded programs run in one dispatch each, because their
//! workgroup sizes differ. `v0` is always the workgroup thread id and
//! `s[0:1]` the output address pushed by the host.
//!
//! A1 write/readback (64 lanes; S7a, no barrier). Each lane owns one 16-byte
//! region:
//! ```text
//!   v_lshlrev_b32 v2, 4, v0                  ; the lane's own 16-byte region
//!   ds_write_b32 v2, v0                      ; LDS[tid*4] = tid
//!   v_add_nc_u32 v1, v0, 64                  ; a distinct second value
//!   ds_write2_b32 v2, v[0:1] offset1:1       ; LDS[tid*4+1] = tid + 64
//!   ds_read_b32 v3, v2                       ; read the single slot back
//!   ds_read2_b32 v[4:5], v2 offset1:1         ; read the pair back
//!   v_add_nc_u32 v6, v0, v0
//!   v_add_nc_u32 v6, v6, v0
//!   v_lshlrev_b32 v6, 2, v6                  ; 12 * tid bytes
//!   global_store_dword v6, v3, s[0:1]
//!   global_store_dword v6, v4, s[0:1] offset:4
//!   global_store_dword v6, v5, s[0:1] offset:8
//!   s_endpgm
//! ```
//! Readback: `[tid, tid, tid + 64]` per lane. No barrier is needed because
//! each lane reads only the slots it wrote; the pair distinguishes the two
//! offset fields.
//!
//! D1 transpose (4 lanes; `s_barrier`). Lane `i` writes the consecutive
//! values `9 + 4i` through `12 + 4i` into row `i` (dwords `4i..4i+3`), waits,
//! then reads column `c` (dwords `c`, `4+c`, `8+c`, `12+c`) and sums it:
//! ```text
//!   v_lshlrev_b32 v1, 4, v0                  ; tid * 16, the row
//!   v_lshlrev_b32 v2, 2, v0                  ; tid * 4
//!   v_add_nc_u32 v2, v2, 9                   ; 9 + 4 * tid
//!   v_add_nc_u32 v3, v2, 1
//!   v_add_nc_u32 v4, v2, 2
//!   v_add_nc_u32 v5, v2, 3
//!   ds_write_b32 v1, v2
//!   ds_write_b32 v1, v3 offset:4
//!   ds_write_b32 v1, v4 offset:8
//!   ds_write_b32 v1, v5 offset:12
//!   s_barrier
//!   v_lshlrev_b32 v6, 2, v0                  ; tid * 4, the column
//!   ds_read_b32 v7, v6
//!   ds_read_b32 v8, v6 offset:16
//!   ds_read_b32 v9, v6 offset:32
//!   ds_read_b32 v10, v6 offset:48
//!   v_add_nc_u32 v7, v7, v8
//!   v_add_nc_u32 v9, v9, v10
//!   v_add_nc_u32 v7, v7, v9
//!   global_store_dword v6, v7, s[0:1]
//!   s_endpgm
//! ```
//! Column `c` sums to `60 + 4c`, so the readback is `[60, 64, 68, 72]`.
//! Without the barrier a lane could read a row another lane has not written
//! yet; reading rows instead of columns would give very different numbers.
//!
//! D2 reduction (16 lanes; two `s_barrier`s). Lane 0 zeroes the cell under a
//! saved EXEC, every lane adds its id, and lane 0 reads the sum:
//! ```text
//!   v_cmp_eq_u32 vcc, 0, v0
//!   s_and_saveexec_b64 s[12:13], vcc         ; only lane 0
//!   v_mov_b32 v1, 0
//!   ds_write_b32 v1, v1                      ; LDS[0] = 0
//!   s_mov_b64 exec, s[12:13]                 ; every lane again
//!   v_mov_b32 v1, 0
//!   s_barrier                                ; the zero is visible
//!   ds_add_u32 v1, v0                        ; LDS[0] += tid
//!   s_barrier                                ; every add is visible
//!   v_cmpx_eq_u32 0, v0                      ; only lane 0
//!   ds_read_b32 v2, v1
//!   v_lshlrev_b32 v3, 2, v0
//!   global_store_dword v3, v2, s[0:1]
//!   s_endpgm
//! ```
//! The first barrier orders the zero before the adds; the second orders all
//! sixteen adds before lane 0's read. `0 + 1 + ... + 15 = 120`, so the
//! readback is `120` at lane 0.
//!
//! `cargo run --release --bin lds -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::{Context, SubgroupOps};
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, Buffer, MemoryKind};
use gantry_host::sync::{barrier, Frames};

/// A1: a workgroup of 64 lanes; each lane owns one 16-byte LDS region.
const THREADS: u32 = 64;
const LDS_BYTES: u32 = THREADS * 16;
const OUTPUT_WORDS: usize = 3 * THREADS as usize;
const BYTES: u64 = OUTPUT_WORDS as u64 * 4;

/// D1: four lanes, one row of four dwords each.
const TRANSPOSE_THREADS: u32 = 4;
const TRANSPOSE_LDS_BYTES: u32 = 64;
const TRANSPOSE_BYTES: u64 = TRANSPOSE_THREADS as u64 * 4;

/// D2: sixteen lanes, one contended dword.
const REDUCTION_THREADS: u32 = 16;
const REDUCTION_LDS_BYTES: u32 = 4;
const REDUCTION_BYTES: u64 = 4;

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
    let transpose_output = allocator.create_buffer(
        TRANSPOSE_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let transpose_readback = allocator.create_buffer(
        TRANSPOSE_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let reduction_output = allocator.create_buffer(
        REDUCTION_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let reduction_readback = allocator.create_buffer(
        REDUCTION_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    // The hand-encoded programs in the module doc comment; `s[0:1]` is the
    // output address pushed by the host.
    let a1_words = [
        0x3404_0084u32, // v_lshlrev_b32 v2, 4, v0
        0xD834_0000,    // ds_write_b32 v2, v0
        0x0000_0002,
        0x4A02_00C0, // v_add_nc_u32 v1, v0, 64
        0xD838_0100, // ds_write2_b32 v2, v[0:1] offset0:0 offset1:1
        0x0001_0002,
        0xD8D8_0000, // ds_read_b32 v3, v2
        0x0300_0002,
        0xD8DC_0100, // ds_read2_b32 v[4:5], v2 offset0:0 offset1:1
        0x0400_0002,
        0x4A0C_0100, // v_add_nc_u32 v6, v0, v0
        0x4A0C_0106, // v_add_nc_u32 v6, v6, v0
        0x340C_0C82, // v_lshlrev_b32 v6, 2, v6
        0xDC70_8000, // global_store_dword v6, v3, s[0:1]
        0x0000_0306,
        0xDC70_8004, // global_store_dword v6, v4, s[0:1] offset:4
        0x0000_0406,
        0xDC70_8008, // global_store_dword v6, v5, s[0:1] offset:8
        0x0000_0506,
        0xBF81_0000, // s_endpgm
    ];
    let transpose_words = [
        0x3402_0084u32, // v_lshlrev_b32 v1, 4, v0       ; tid * 16, the row
        0x3404_0082,    // v_lshlrev_b32 v2, 2, v0       ; tid * 4
        0x4A04_0489,    // v_add_nc_u32 v2, v2, 9        ; 9 + 4 * tid
        0x4A06_0481,    // v_add_nc_u32 v3, v2, 1
        0x4A08_0482,    // v_add_nc_u32 v4, v2, 2
        0x4A0A_0483,    // v_add_nc_u32 v5, v2, 3
        0xD834_0000,    // ds_write_b32 v1, v2
        0x0000_0201,
        0xD834_0004, // ds_write_b32 v1, v3 offset:4
        0x0000_0301,
        0xD834_0008, // ds_write_b32 v1, v4 offset:8
        0x0000_0401,
        0xD834_000C, // ds_write_b32 v1, v5 offset:12
        0x0000_0501,
        0xBF8A_0000, // s_barrier
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0       ; tid * 4, the column
        0xD8D8_0000, // ds_read_b32 v7, v6
        0x0700_0006,
        0xD8D8_0010, // ds_read_b32 v8, v6 offset:16
        0x0800_0006,
        0xD8D8_0020, // ds_read_b32 v9, v6 offset:32
        0x0900_0006,
        0xD8D8_0030, // ds_read_b32 v10, v6 offset:48
        0x0A00_0006,
        0x4A0E_1107, // v_add_nc_u32 v7, v7, v8
        0x4A12_1509, // v_add_nc_u32 v9, v9, v10
        0x4A0E_1307, // v_add_nc_u32 v7, v7, v9
        0xDC70_8000, // global_store_dword v6, v7, s[0:1]
        0x0000_0706,
        0xBF81_0000, // s_endpgm
    ];
    let reduction_words = [
        0x7D84_0080u32, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A,    // s_and_saveexec_b64 s[12:13], vcc
        0x7E02_0280,    // v_mov_b32 v1, 0
        0xD834_0000,    // ds_write_b32 v1, v1        ; LDS[0] = 0, lane 0 only
        0x0000_0101,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]  ; every lane again
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF8A_0000, // s_barrier
        0xD800_0000, // ds_add_u32 v1, v0          ; LDS[0] += tid
        0x0000_0001,
        0xBF8A_0000, // s_barrier
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0        ; lane 0
        0xD8D8_0000, // ds_read_b32 v2, v1
        0x0200_0001,
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000, // global_store_dword v3, v2, s[0:1]
        0x0000_0203,
        0xBF81_0000, // s_endpgm
    ];

    let a1 = compute_pipeline(context, &a1_words, LDS_BYTES, THREADS)?;
    let transpose = compute_pipeline(
        context,
        &transpose_words,
        TRANSPOSE_LDS_BYTES,
        TRANSPOSE_THREADS,
    )?;
    let reduction = compute_pipeline(
        context,
        &reduction_words,
        REDUCTION_LDS_BYTES,
        REDUCTION_THREADS,
    )?;

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    a1.bind_only(device, cmd, &push_address(output.address))?;
    unsafe {
        device.cmd_dispatch(cmd, 1, 1, 1);
    }
    transpose.bind_only(device, cmd, &push_address(transpose_output.address))?;
    unsafe {
        device.cmd_dispatch(cmd, 1, 1, 1);
    }
    reduction.bind_only(device, cmd, &push_address(reduction_output.address))?;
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
        device.cmd_copy_buffer(
            cmd,
            transpose_output.buffer,
            transpose_readback.buffer,
            &[vk::BufferCopy::default().size(TRANSPOSE_BYTES)],
        );
        device.cmd_copy_buffer(
            cmd,
            reduction_output.buffer,
            reduction_readback.buffer,
            &[vk::BufferCopy::default().size(REDUCTION_BYTES)],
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

    let got = words(&readback, BYTES)?;
    let expected: Vec<u32> = (0..THREADS)
        .flat_map(|tid| [tid, tid, tid + THREADS])
        .collect();
    if got != expected {
        return Err(anyhow!(
            "lds write/read pair gave {got:?}, expected {expected:?}"
        ));
    }

    let got_transpose = words(&transpose_readback, TRANSPOSE_BYTES)?;
    let expected_transpose: Vec<u32> = (0..TRANSPOSE_THREADS).map(|c| 60 + 4 * c).collect();
    if got_transpose != expected_transpose {
        return Err(anyhow!(
            "lds transpose gave {got_transpose:?}, expected {expected_transpose:?}"
        ));
    }

    let got_reduction = words(&reduction_readback, REDUCTION_BYTES)?;
    let expected_reduction = [REDUCTION_THREADS * (REDUCTION_THREADS - 1) / 2];
    if got_reduction != expected_reduction {
        return Err(anyhow!(
            "lds reduction gave {got_reduction:?}, expected {expected_reduction:?}"
        ));
    }

    println!(
        "device: {} | lds A1 [{}, {}, {}] per lane, D1 transpose {:?}, D2 reduction {} | timeline value {value}",
        context.name, expected[0], expected[1], expected[2], got_transpose, got_reduction[0]
    );

    reduction.destroy(device);
    transpose.destroy(device);
    a1.destroy(device);
    allocator.destroy_buffer(reduction_readback);
    allocator.destroy_buffer(reduction_output);
    allocator.destroy_buffer(transpose_readback);
    allocator.destroy_buffer(transpose_output);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    run_sweep(context, &allocator, &mut frames)?;
    verify_lds_d16_sweep(context, &allocator, &mut frames)?;
    verify_lds_waitcnt_reduction(context, &allocator, &mut frames)?;
    frames.destroy(device);
    Ok(())
}

fn run_sweep(context: &Context, allocator: &Allocator, frames: &mut Frames) -> Result<()> {
    let device = &context.device;
    const SWEEP_THREADS: u32 = 4;
    const SWEEP_LDS_BYTES: u32 = 4096;
    const SWEEP_WORDS: usize = 64;
    const SWEEP_BYTES: u64 = SWEEP_WORDS as u64 * 4;

    let sweep_out = allocator.create_buffer(
        SWEEP_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let sweep_readback = allocator.create_buffer(
        SWEEP_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let enc_ds = |op: u32, vdst: u8, vaddr: u8, d0: u8, d1: u8, o0: u8, o1: u8| -> [u32; 2] {
        [
            0xD800_0000 | ((op & 0xFF) << 18) | (u32::from(o1) << 8) | u32::from(o0),
            (u32::from(vdst) << 24)
                | (u32::from(d1) << 16)
                | (u32::from(d0) << 8)
                | u32::from(vaddr),
        ]
    };
    let enc_scratch = |op: u32, vdst: u8, vaddr: u8, vdata: u8, off: i16| -> [u32; 2] {
        [
            0xDC00_0000 | ((op & 0x7F) << 18) | (1 << 14) | ((off as u32) & 0xFFF),
            (u32::from(vdst) << 24)
                | (u32::from(gfx10_spv::gfx10::NULL) << 16)
                | (u32::from(vdata) << 8)
                | u32::from(vaddr),
        ]
    };

    let mut lds_words = vec![
        0x7E02_0280u32, // v1 = 0
        0x7E04_028B,    // v2 = 11
        0x7E06_0296,    // v3 = 22
        0x7E08_02A1,    // v4 = 33
        0x7E0A_02AC,    // v5 = 44
        0x7E0C_02B7,    // v6 = 55
        0x7E0E_02FF,
        66, // v7 = 66
        0x7E10_02FF,
        77, // v8 = 77
        0x7E12_02FF,
        88,          // v9 = 88
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    ];
    lds_words.extend(enc_ds(0x0DF, 0, 1, 2, 0, 0, 0)); // ds_write_b128 v1, v[2:5]
    lds_words.extend(enc_ds(0x04F, 0, 1, 6, 8, 2, 3)); // ds_write2st64_b64 v1, v[6:7], v[8:9] offset0:2 offset1:3
    lds_words.extend([0x7E14_02FF, 100, 0x7E16_02FF, 30]); // v10 = 100, v11 = 30
    lds_words.extend(enc_ds(0x00D, 0, 1, 11, 0, 80, 0)); // ds_write_b32 LDS[80] = 30
    lds_words.extend(enc_ds(0x022, 12, 1, 10, 0, 80, 0)); // ds_rsub_rtn_u32 v12 = 30, LDS[80] = 70
    lds_words.extend(enc_ds(0x02D, 13, 1, 11, 0, 80, 0)); // ds_wrxchg_rtn_b32 v13 = 70, LDS[80] = 30
    lds_words.extend(enc_ds(0x030, 14, 1, 11, 10, 80, 0)); // ds_cmpst_rtn_b32 v14 = 30, LDS[80] = 100
    lds_words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    lds_words.extend([0x4A20_00FF, 0x0000_00F0]); // v16 = v0 + 0xF0
    lds_words.extend(enc_ds(0x01E, 0, 0, 16, 0, 64, 0)); // ds_write_b8 v0, v16 offset:64
    lds_words.push(0xBF8A_0000); // s_barrier
    lds_words.extend([0x7D84_0080, 0xBE8C_246A, 0x7E22_02FF, 0x0000_8123]); // v17 = 0x8123
    lds_words.extend(enc_ds(0x01F, 0, 1, 17, 0, 67, 0)); // ds_write_b16 v1, v17 offset:67
    lds_words.push(0xBEFE_040C);
    lds_words.push(0xBF8A_0000);
    lds_words.extend(enc_ds(0x0FF, 20, 1, 0, 0, 0, 0)); // ds_read_b128 v[20:23]
    lds_words.extend(enc_ds(0x078, 24, 1, 0, 0, 2, 3)); // ds_read2st64_b64 v[24:27]
    lds_words.extend(enc_ds(0x039, 28, 0, 0, 0, 64, 0)); // ds_read_i8 v28
    lds_words.extend(enc_ds(0x03B, 29, 1, 0, 0, 67, 0)); // ds_read_i16 v29
    lds_words.extend(enc_ds(0x036, 30, 1, 0, 0, 80, 0)); // ds_read_b32 v30
                                                         // Per-lane private scratch round-trip in the same kernel:
    lds_words.extend([
        0x4A40_00FF,
        100, // v32 = v0 + 100
        0x4A42_00FF,
        200,
        0x4A44_00FF,
        300,
        0x4A46_00FF,
        400,
        0x3648_0081, // v36 = v0 & 1
        0x3448_4882, // v36 = (v0 & 1) << 2
        0x4A4A_00FF,
        0x0000_9080, // v37 = v0 + 0x9080
    ]);
    lds_words.extend(enc_scratch(0x01E, 0, 1, 32, 0)); // scratch_store_dwordx4 v1, v[32:35], off
    lds_words.extend(enc_scratch(0x018, 0, 1, 32, 16)); // scratch_store_byte v1, v32, off offset:16
    lds_words.extend(enc_scratch(0x01A, 0, 1, 37, 19)); // scratch_store_short v1, v37, off offset:19
    lds_words.extend(enc_scratch(0x00C, 38, 36, 0, 0)); // scratch_load_dword v38, v36, off
    lds_words.extend(enc_scratch(0x00B, 39, 1, 0, 19)); // scratch_load_sshort v39, v1, off offset:19
    lds_words.extend(enc_scratch(0x008, 40, 1, 0, 16)); // scratch_load_ubyte v40, v1, off offset:16
    lds_words.extend(enc_scratch(0x00E, 41, 1, 0, 0)); // scratch_load_dwordx4 v[41:44], v1, off
                                                       // Store per-lane results to sweep_out + lane * 64:
    lds_words.extend([
        0x343E_0086, // v31 = v0 << 6
        0xDC70_8000,
        0x0000_171F, // +0 = v23 (44)
        0xDC70_8004,
        0x0000_1B1F, // +4 = v27 (88)
        0xDC70_8008,
        0x0000_1C1F, // +8 = v28 (i8)
        0xDC70_800C,
        0x0000_1D1F, // +12 = v29 (i16 = 0xFFFF_8123)
        0xDC70_8010,
        0x0000_1E1F, // +16 = v30 (100)
        0xDC70_8020,
        0x0000_261F, // +32 = v38 (scratch indexed dword)
        0xDC70_8024,
        0x0000_271F, // +36 = v39 (scratch sshort)
        0xDC70_8028,
        0x0000_281F, // +40 = v40 (scratch ubyte)
        0xDC70_802C,
        0x0000_2C1F, // +44 = v44 (scratch x4 lane 3 = 400+lane)
        0x7D84_0080,
        0xBE8C_246A,
        0xDC70_8014,
        0x0000_0C1F, // +20 = v12 (30)
        0xDC70_8018,
        0x0000_0D1F, // +24 = v13 (70)
        0xDC70_801C,
        0x0000_0E1F, // +28 = v14 (30)
        0xBEFE_040C,
        0xBF81_0000,
    ]);

    let sweep_pipe = compute_pipeline(context, &lds_words, SWEEP_LDS_BYTES, SWEEP_THREADS)?;
    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    sweep_pipe.bind_only(device, cmd, &push_address(sweep_out.address))?;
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
            sweep_out.buffer,
            sweep_readback.buffer,
            &[vk::BufferCopy::default().size(SWEEP_BYTES)],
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

    let got = words(&sweep_readback, SWEEP_BYTES)?;
    for lane in 0u32..4 {
        let base = lane as usize * 16;
        assert_eq!(got[base], 44, "lane {lane} b128");
        assert_eq!(got[base + 1], 88, "lane {lane} st64_b64");
        let exp_i8 = if lane < 3 {
            0xFFFF_FFF0 + lane
        } else {
            0x0000_0023
        };
        assert_eq!(got[base + 2], exp_i8, "lane {lane} ds_read_i8");
        assert_eq!(got[base + 3], 0xFFFF_8123, "lane {lane} ds_read_i16");
        assert_eq!(got[base + 4], 100, "lane {lane} ds_read_b32");
        if lane == 0 {
            assert_eq!(got[base + 5], 30, "ds_rsub_rtn_u32");
            assert_eq!(got[base + 6], 70, "ds_wrxchg_rtn_b32");
            assert_eq!(got[base + 7], 30, "ds_cmpst_rtn_b32");
        }
        let exp_scr = if (lane & 1) == 0 {
            100 + lane
        } else {
            200 + lane
        };
        assert_eq!(got[base + 8], exp_scr, "lane {lane} scratch indexed dword");
        assert_eq!(
            got[base + 9],
            0xFFFF_9080 + lane,
            "lane {lane} scratch cross-dword sshort"
        );
        assert_eq!(got[base + 10], 100 + lane, "lane {lane} scratch ubyte");
        assert_eq!(got[base + 11], 400 + lane, "lane {lane} scratch x4");
    }

    println!(
        "device: {} | lds sweep (b128, st64_b64, b8/b16 CAS, rsub/wrxchg/cmpst, scratch x4/subword) PASS | timeline value {value}",
        context.name
    );

    sweep_pipe.destroy(device);
    allocator.destroy_buffer(sweep_readback);
    allocator.destroy_buffer(sweep_out);
    Ok(())
}

fn verify_lds_d16_sweep(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let device = &context.device;
    const D16_THREADS: u32 = 4;
    const D16_LDS_BYTES: u32 = 64;
    const D16_BYTES: u64 = (D16_THREADS as u64) * 32;

    let d16_out = allocator.create_buffer(
        D16_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let d16_readback = allocator.create_buffer(
        D16_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let enc_ds = |op: u32, vdst: u8, vaddr: u8, d0: u8, d1: u8, o0: u8, o1: u8| -> [u32; 2] {
        [
            0xD800_0000 | ((op & 0xFF) << 18) | (u32::from(o1) << 8) | u32::from(o0),
            (u32::from(vdst) << 24)
                | (u32::from(d1) << 16)
                | (u32::from(d0) << 8)
                | u32::from(vaddr),
        ]
    };

    let mut d16_words = vec![
        0x7E02_0280u32, // v1 = 0
        // v2 = ((0xF0 + v0) << 16) | 0xABCD
        0x4A04_00FF,
        0x0000_00F0, // v2 = v0 + 0xF0
        0x3404_0490, // v2 = v2 << 16
        0x3804_04FF,
        0x0000_ABCD, // v2 = ((0xF0 + v0) << 16) | 0xABCD
    ];
    // All 4 lanes write high byte (0xF0 + lane) to LDS[lane] via Workgroup CAS.
    d16_words.extend(enc_ds(0x0A0, 0, 0, 2, 0, 0, 0)); // ds_write_b8_d16_hi v0, v2
    d16_words.push(0xBF8A_0000); // s_barrier

    // Lane 0 writes cross-dword high short 0x8123 at byte 3 (bytes 3..4 = 0x23, 0x81).
    d16_words.extend([
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x7E06_02FF,
        0x8123_4567, // v3 = 0x8123_4567
    ]);
    d16_words.extend(enc_ds(0x0A1, 0, 1, 3, 0, 3, 0)); // ds_write_b16_d16_hi v1, v3 offset:3
    d16_words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    d16_words.push(0xBF8A_0000); // s_barrier

    // Pre-fill v4..v10 with distinct sentinels and run all 6 ds_read_*_d16[_hi] ops.
    for (vreg, lit) in [
        (4u32, 0x1111_2222u32),
        (5, 0x3333_4444),
        (6, 0x5555_6666),
        (7, 0x7777_8888),
        (8, 0x9999_AAAA),
        (9, 0xBBBB_CCCC),
        (10, 0xDEAD_BEEF),
    ] {
        d16_words.extend([0x7E00_02FF | (vreg << 17), lit]);
    }
    d16_words.extend(enc_ds(0x0A2, 4, 0, 0, 0, 0, 0)); // ds_read_u8_d16 v4, v0
    d16_words.extend(enc_ds(0x0A3, 5, 0, 0, 0, 0, 0)); // ds_read_u8_d16_hi v5, v0
    d16_words.extend(enc_ds(0x0A4, 6, 0, 0, 0, 0, 0)); // ds_read_i8_d16 v6, v0
    d16_words.extend(enc_ds(0x0A5, 7, 0, 0, 0, 0, 0)); // ds_read_i8_d16_hi v7, v0
    d16_words.extend(enc_ds(0x0A6, 8, 1, 0, 0, 3, 0)); // ds_read_u16_d16 v8, v1 offset:3
    d16_words.extend(enc_ds(0x0A7, 9, 1, 0, 0, 3, 0)); // ds_read_u16_d16_hi v9, v1 offset:3

    // EXEC-masked ds_read_u8_d16 on lanes 0..2: lanes 2..3 preserve 0xDEAD_BEEF.
    d16_words.extend([
        0x7D88_0082, // v_cmp_gt_u32 vcc, 2, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    ]);
    d16_words.extend(enc_ds(0x0A2, 10, 0, 0, 0, 0, 0));
    d16_words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]

    // Store v4..v10 per lane at d16_out + lane * 32.
    d16_words.extend([
        0x3416_0085, // v11 = v0 << 5
        0xDC70_8000,
        0x0000_040B,
        0xDC70_8004,
        0x0000_050B,
        0xDC70_8008,
        0x0000_060B,
        0xDC70_800C,
        0x0000_070B,
        0xDC70_8010,
        0x0000_080B,
        0xDC70_8014,
        0x0000_090B,
        0xDC70_8018,
        0x0000_0A0B,
        0xBF81_0000,
    ]);

    let d16_pipe = compute_pipeline(context, &d16_words, D16_LDS_BYTES, D16_THREADS)?;
    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    d16_pipe.bind_only(device, cmd, &push_address(d16_out.address))?;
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
            d16_out.buffer,
            d16_readback.buffer,
            &[vk::BufferCopy::default().size(D16_BYTES)],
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

    let got = words(&d16_readback, D16_BYTES)?;
    for lane in 0u32..4 {
        let base = lane as usize * 8;
        let byte = if lane < 3 { 0xF0 + lane } else { 0x23 };
        let s_byte = if lane < 3 { 0xFF00 | byte } else { byte };
        assert_eq!(got[base], 0x1111_0000 | byte, "lane {lane} ds_read_u8_d16");
        assert_eq!(
            got[base + 1],
            (byte << 16) | 0x4444,
            "lane {lane} ds_read_u8_d16_hi"
        );
        assert_eq!(
            got[base + 2],
            0x5555_0000 | s_byte,
            "lane {lane} ds_read_i8_d16"
        );
        assert_eq!(
            got[base + 3],
            (s_byte << 16) | 0x8888,
            "lane {lane} ds_read_i8_d16_hi"
        );
        assert_eq!(got[base + 4], 0x9999_8123, "lane {lane} ds_read_u16_d16");
        assert_eq!(got[base + 5], 0x8123_CCCC, "lane {lane} ds_read_u16_d16_hi");
        let exp_masked = if lane < 2 {
            0xDEAD_0000 | byte
        } else {
            0xDEAD_BEEF
        };
        assert_eq!(got[base + 6], exp_masked, "lane {lane} masked d16");
    }

    println!(
        "device: {} | lds d16 sweep (write b8/b16_d16_hi, read u8/i8/u16_d16[_hi], cross-dword + EXEC mask) PASS | timeline value {value}",
        context.name
    );

    d16_pipe.destroy(device);
    allocator.destroy_buffer(d16_readback);
    allocator.destroy_buffer(d16_out);
    Ok(())
}

/// Issue #311: single-wave LDS max reduction using `s_waitcnt lgkmcnt(0)` and
/// no `s_barrier` (lane 0 writes `LDS[0] = 0`, wait, all lanes `ds_max_u32`,
/// wait, lane 0 reads `LDS[0]` and stores it). Runs Wave32 unconditionally and
/// Wave64 (`LocalSize 8x8x1`) when the device can provide a 64-lane subgroup.
fn verify_lds_waitcnt_reduction(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let device = &context.device;
    let out = allocator.create_buffer(
        4,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback =
        allocator.create_buffer(4, vk::BufferUsageFlags::TRANSFER_DST, MemoryKind::Readback)?;

    for (label, wave64, local_size, expected_max) in [
        ("wave32 32x1x1", false, [32u32, 1, 1], 31u32),
        ("wave64 8x8x1", true, [8u32, 8, 1], 63u32),
    ] {
        let width = if wave64 { 64 } else { 32 };
        if wave64
            && context
                .compute_subgroup_size_plan_ops(width, SubgroupOps::default())
                .is_err()
        {
            println!(
                "SKIPPED: lds waitcnt lgkmcnt(0) reduction ({label}): device '{}' lacks exact {width}-lane compute subgroup",
                context.name
            );
            continue;
        }
        let (save_exec, restore_exec) = if wave64 {
            (0xBE8C_246Au32, 0xBEFE_040Cu32)
        } else {
            (0xBE8C_3C6Au32, 0xBEFE_030Cu32)
        };
        let mut words = Vec::new();
        if wave64 {
            // 8x8x1: flatten (tid.x, tid.y) in (v0, v4) into v0 = x | (y << 3).
            words.extend([
                0x3408_0883u32, // v_lshlrev_b32 v4, 3, v4
                0x3800_0104,    // v_or_b32 v0, v4, v0
            ]);
        }
        words.extend([
            0x7D84_0080u32, // v_cmp_eq_u32 vcc, 0, v0
            save_exec,      // only lane 0
            0x7E02_0280,    // v_mov_b32 v1, 0
            0xD834_0000,    // ds_write_b32 v1, v1 (LDS[0] = 0)
            0x0000_0101,
            restore_exec, // all lanes
            0x7E02_0280,  // v_mov_b32 v1, 0
            0xBF8C_C07F,  // s_waitcnt lgkmcnt(0)
            0xD820_0000,  // ds_max_u32 v1, v0
            0x0000_0001,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0 (lane 0)
            0xD8D8_0000, // ds_read_b32 v2, v1
            0x0200_0001,
            0x3406_0082, // v_lshlrev_b32 v3, 2, v0
            0xDC70_8000, // global_store_dword v3, v2, s[0:1]
            0x0000_0203,
            0xBF81_0000, // s_endpgm
        ]);
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let program = gfx10_spv::ir::build(&code, wave64, 5)?;
        let thread_x = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
            .map(|(_, value)| *value)
            .ok_or_else(|| anyhow!("v0 is not an input"))?;
        let mut inputs = vec![(thread_x, gfx10_spv::io::Input::ThreadIdInGroup(0))];
        if wave64 {
            let thread_y = program
                .inputs
                .iter()
                .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(4))
                .map(|(_, value)| *value)
                .ok_or_else(|| anyhow!("v4 is not an input"))?;
            inputs.push((thread_y, gfx10_spv::io::Input::ThreadIdInGroup(1)));
        }
        let io = gfx10_spv::io::Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let spirv = gfx10_spv::spirv::emit_compute_with_lds(&program, &io, 2, local_size, 4)?;
        if spirv.required_subgroup_size != Some(width) {
            return Err(anyhow!(
                "{label}: expected required_subgroup_size=Some({width}), got {:?}",
                spirv.required_subgroup_size
            ));
        }
        let pipe = ComputePipeline::new_with_subgroup_ops(
            context,
            None,
            &spirv.words,
            8,
            context.limits.max_push_constants_size,
            spirv.required_subgroup_size,
            spirv.lds_array_bytes,
            false,
            SubgroupOps::default(),
        )?;
        let frame = frames.begin(device)?;
        let cmd = frame.cmd;
        pipe.bind_only(device, cmd, &push_address(out.address))?;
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
                out.buffer,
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
        let got = self::words(&readback, 4)?;
        if got != [expected_max] {
            pipe.destroy(device);
            allocator.destroy_buffer(readback);
            allocator.destroy_buffer(out);
            return Err(anyhow!(
                "lds waitcnt lgkmcnt(0) reduction ({label}) gave {got:?}, expected [{expected_max}]"
            ));
        }
        println!(
            "device: {} | lds waitcnt lgkmcnt(0) reduction ({label}): max={} PASS | timeline value {value}",
            context.name, got[0]
        );
        pipe.destroy(device);
    }

    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(out);
    Ok(())
}

/// Build one compute pipeline from hand-encoded words and its own LDS
/// allocation. `threads` is the x local size; the LDS array is the program's
/// allocation (RFC 0007 section 5.2).
fn compute_pipeline(
    context: &Context,
    words: &[u32],
    lds_bytes: u32,
    threads: u32,
) -> Result<ComputePipeline> {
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
        gfx10_spv::spirv::emit_compute_with_lds(&program, &io, 2, [threads, 1, 1], lds_bytes)?;
    if spirv.lds_array_bytes != lds_bytes {
        return Err(anyhow!(
            "module declares {} LDS bytes, expected {lds_bytes}",
            spirv.lds_array_bytes
        ));
    }

    ComputePipeline::new(
        context,
        None,
        &spirv.words,
        // The push block is `s[0:1]`, the output address.
        8,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )
}

/// The two dwords of the push block: the output buffer's device address.
fn push_address(address: u64) -> [u8; 8] {
    let mut push = [0u8; 8];
    push[0..4].copy_from_slice(&(address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((address >> 32) as u32).to_ne_bytes());
    push
}

/// Read a mapped readback buffer back as dwords.
fn words(buffer: &Buffer, bytes: u64) -> Result<Vec<u32>> {
    let bytes = unsafe { buffer.allocation.read(bytes as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}
