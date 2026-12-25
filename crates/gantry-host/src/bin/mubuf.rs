//! S5c: raw MUBUF dword loads and stores through a decoded V#.
//!
//! Console program:
//! ```text
//!   s_load_dwordx4 s[8:11],  s[0:1], null offset:0   ; raw V#
//!   s_load_dwordx4 s[12:15], s[0:1], null offset:16  ; unaligned base
//!   s_load_dwordx4 s[16:19], s[0:1], null offset:32  ; structured (stride 4)
//!   s_load_dwordx4 s[20:23], s[0:1], null offset:48  ; size 0
//!   s_load_dwordx4 s[24:27], s[0:1], null offset:64  ; 48-bit carry
//!   s_load_dwordx4 s[28:31], s[0:1], null offset:80  ; page edge
//!   s_load_dwordx4 s[32:35], s[0:1], null offset:96  ; 59-byte size (limit - 11)
//!   v_mov_b32 v2, ... ; buffer_load_dword/x2/x3/x4 ...
//!   buffer_store_dword/x2/x3/x4 ... ; s_endpgm
//! ```
//!
//! The table holds 16 dwords (0..15) and the first V# is raw: word 0 is the
//! base low, word 1's low 16 bits the base high and bits 29:16 the stride
//! (zero), word 2 the 64-byte size, and word 3 is junk. The loads read dword
//! 0, dword 1, a pair at 8, a four-dword range at 12 + 8, the last dword at 60
//! (60 + 4 == 64, the inclusive boundary), one past the size, a negative
//! vaddr, and a pair at 60 that straddles the end. A two-bit junk vaddr, a
//! four-dword range at 48 (the last full quad) and a four-dword range at 60
//! (wholly dropped) follow. The remaining descriptors prove the defined
//! zero/drop cases: a stride-4 structured descriptor whose offset exceeds its
//! stride, size 0, a base whose +8 carries out of the V#'s 48 bits, a base at
//! the last bytes of a 4 KiB page whose pair crosses the page, and a base with
//! its low two bits set.
//!
//! The 48-bit carry descriptor and the negative-offset cases (`v_mov_b32 v2, -4`
//! in `run()` and inline `soffset` `Const(208)` / `-16` in
//! `run_inline_soffset()`, both zero-extended to `+4 GiB` by `mubuf_address`)
//! are hardware evidence: AMD/RADV and every other non-software driver run the
//! real out-of-space addresses and the readback proves the guard returned 0 and
//! dropped the OOB store/atomic. lavapipe's llvmpipe JIT speculatively
//! dereferences those out-of-space addresses behind the bounds guard, so on a
//! device named `llvmpipe`/`lavapipe` the demo substitutes in-space OOB cases
//! (a size-0 descriptor for the 48-bit carry and `Const(192)` / `+64` inside
//! the 256-byte backing table for `-4` and `-16`, producing the same dropped
//! accesses and the same readback) and prints lines naming
//! <https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16515>. The
//! emitted-module guards stay asserted by `gfx10-spv` unit tests (including
//! `a_wrapped_mubuf_address_is_out_of_bounds`) on every platform.
//!
//! The stores overwrite 0..5 with 200..206 and 6..8 with 207..209 (via
//! `buffer_store_dwordx3`); a pair at 60, `x3` partial-OOB stores at
//! `limit - 8` and `limit - 11`, a structured store and a size-0 store are
//! dropped, so dwords 9..15 stay as they were. The loaded output and the
//! modified table are copied to one readback buffer. A further section
//! follows the sweep (#359): `soffset` loads/stores through a raw
//! OOB_SELECT 3 descriptor, where num_records is reduced by sgpr_offset,
//! so the soffset-200 access is past the size and reads 0.
//!
//! `--tbuffer` runs a different program instead, RFC 0012 TV1's
//! `tbuffer_{load,store}_format_*` table (see `mubuf/tbuffer.rs`): typed
//! stores and loads of the eight format classes against an independent CPU
//! reference. `--tbuffer --vkhost` (`mubuf/vkhost.rs`, RFC 0012 TV3) writes
//! all 39 buffer-capable formats through `VkHost::write_descriptors`, executes
//! `buffer_{store,load}_format_xyzw` and 64-lane `buffer_atomic_add`, and
//! asserts every section 8 refusal by name.
//!
//! `cargo run --release --bin mubuf -- [--tbuffer [--vkhost]] [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

#[path = "mubuf/tbuffer.rs"]
mod tbuffer;

const TABLE_WORDS: usize = 16;
const TABLE_BYTES: u32 = TABLE_WORDS as u32 * 4;
/// Backing allocation size for `table` in `run()` so small positive OOB
/// accesses (and lavapipe's `+64` substitute) stay strictly inside the buffer
/// while the V# size and readback stay at `TABLE_BYTES` (64 B).
const TABLE_BACKING_WORDS: usize = 64;
const TABLE_BACKING_BYTES: u64 = TABLE_BACKING_WORDS as u64 * 4;
const LOAD_WORDS: usize = 40;
const EDGE_WORDS: usize = 1088;
const EDGE_BYTES: usize = EDGE_WORDS * 4;
const PAGE_OFFSET: u64 = 4092;
const DESCRIPTOR_BYTES: usize = 7 * 16;
const JUNK_WORD: u32 = 0xDEAD_BEEF;

/// The in-bounds reads and the defined zero/drop cases in program order:
/// `table[0]`, `table[1]`, `table[2..4)`, `table[5..9)`, `table[15]`; then the
/// past-size, negative-vaddr and straddling-pair zeros; the junk-vaddr
/// `table[0]`; the last full quad `table[12..16)`; the straddling quad; the
/// structured, size-0 and 48-bit-carry zeros; the page-edge pair; the
/// unaligned-base `table[0]`; and `buffer_load_dwordx3` at 4, at `limit - 12`,
/// and partial-OOB at `limit - 8` and `limit - 11`.
const EXPECTED_LOADS: [u32; LOAD_WORDS] = [
    0, 1, 2, 3, 5, 6, 7, 8, 15, 0, 0, 0, 0, // table
    0, // vaddr 2 reads table[0] after dword alignment
    12, 13, 14, 15, // x4 at 48
    0, 0, 0, 0, // x4 at 60 straddles the end
    0, // structured (stride 4)
    0, // size 0
    0, // 48-bit carry (hardware) or lavapipe's size-0 substitute
    1023, 1024, // page-edge pair
    0,    // unaligned base reads table[0]
    1, 2, 3, // x3 at 4
    13, 14, 15, // x3 at 52 (limit - 12, inclusive boundary)
    0, 0, 0, // x3 at 56 (limit - 8, partial-OOB)
    0, 0, 0, // x3 at 48 against size 59 (limit - 11, partial-OOB)
];

/// The table after the stores: 0..5 overwritten with 200..206 and 6..8 with
/// 207..209, while the out-of-bounds pair, partial-OOB `x3` stores,
/// structured store and size-0 store are dropped.
const EXPECTED_TABLE: [u32; TABLE_WORDS] = [
    200, 201, 203, 204, 205, 206, 207, 208, 209, 9, 10, 11, 12, 13, 14, 15,
];

/// MUBUF opcodes used by the demo (AMD's names).
const BUFFER_LOAD_DWORD: u32 = 0x00C;
const BUFFER_LOAD_DWORDX2: u32 = 0x00D;
const BUFFER_LOAD_DWORDX4: u32 = 0x00E;
const BUFFER_LOAD_DWORDX3: u32 = 0x00F;
const BUFFER_STORE_DWORD: u32 = 0x01C;
const BUFFER_STORE_DWORDX2: u32 = 0x01D;
const BUFFER_STORE_DWORDX4: u32 = 0x01E;
const BUFFER_STORE_DWORDX3: u32 = 0x01F;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    if args.iter().any(|arg| arg == "--tbuffer") {
        if args.iter().any(|arg| arg == "--vkhost") {
            return tbuffer::run_vkhost(context);
        }
        tbuffer::run(&context)?;
    } else {
        run(&context)?;
    }
    context.finish()
}

/// A raw MUBUF word pair: `buffer_<op> vdata, vaddr, s[base:base+4], null
/// offen offset:<offset>`. The immediate is a 12-bit byte offset and `offen`
/// adds the per-lane VGPR.
fn buffer_io(opcode: u32, data: u32, addr: u32, base: u32, offset: u32) -> [u32; 2] {
    let word0 = 0xE000_0000 | (opcode << 18) | offset | (1 << 12);
    let word1 = (u32::from(gfx10_spv::gfx10::NULL) << 24) | ((base / 4) << 16) | (data << 8) | addr;
    [word0, word1]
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

/// True for the software Vulkan driver: lavapipe reports itself as
/// `llvmpipe (LLVM ..., ... bits)`. Its JIT speculatively dereferences
/// out-of-space addresses (the 48-bit carry base and `+4 GiB` zero-extended
/// negative offsets `-4`/`-16`) behind the MUBUF bounds guard, so the demo
/// substitutes in-space OOB cases on it (Mesa issue 16515).
fn is_lavapipe(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.contains("llvmpipe") || name.contains("lavapipe")
}

fn run(context: &Context) -> Result<()> {
    let device = &context.device;
    let lavapipe = is_lavapipe(&context.name);
    if lavapipe {
        println!(
            "lavapipe: substituting in-space OOB cases for V# 48-bit carry and vaddr -4 (Const(192) = +64 inside 256 B backing table; llvmpipe dereferences out-of-space addresses behind the guard; https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16515)"
        );
    }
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
        TABLE_BACKING_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let edge = allocator.create_buffer(
        EDGE_BYTES as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let descriptor = allocator.create_buffer(
        DESCRIPTOR_BYTES as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        MemoryKind::Upload,
    )?;
    let output = allocator.create_buffer(
        LOAD_WORDS as u64 * 4,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        (LOAD_WORDS + TABLE_WORDS) as u64 * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let values: Vec<u8> = (0..TABLE_BACKING_WORDS as u32)
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    unsafe { table.allocation.write(&values) }
        .ok_or_else(|| anyhow!("table buffer is not mapped"))?;
    let edge_values: Vec<u8> = (0..EDGE_WORDS as u32)
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    unsafe { edge.allocation.write(&edge_values) }
        .ok_or_else(|| anyhow!("edge buffer is not mapped"))?;

    // The V#s: raw with a junk word 3; unaligned base; stride 4; size 0; a
    // base whose +8 carries out of the 48-bit field; a base at the last four
    // bytes of a 4 KiB page; and a 59-byte raw descriptor for limit - 11
    // partial-OOB x3 checks. The 48-bit carry case only runs on hardware:
    // lavapipe gets an in-space, size-0 descriptor that produces the same
    // dropped load instead of its JIT fault.
    let page_base = edge.address + PAGE_OFFSET;
    let carry_base = if lavapipe {
        table.address
    } else {
        0x0000_FFFF_FFFF_FFFC
    };
    let carry_size = if lavapipe { 0 } else { TABLE_BYTES };
    let descriptors = [
        vsharp(table.address, 0, TABLE_BYTES, JUNK_WORD),
        vsharp(table.address | 2, 0, TABLE_BYTES, 0),
        vsharp(table.address, 4, TABLE_BYTES, 0),
        vsharp(table.address, 0, 0, 0),
        vsharp(carry_base, 0, carry_size, 0),
        vsharp(page_base, 0, 16, 0),
        vsharp(table.address, 0, 59, 0),
    ];
    let mut bytes = Vec::with_capacity(DESCRIPTOR_BYTES);
    for descriptor in descriptors {
        for word in descriptor {
            bytes.extend_from_slice(&word.to_ne_bytes());
        }
    }
    unsafe { descriptor.allocation.write(&bytes) }
        .ok_or_else(|| anyhow!("descriptor buffer is not mapped"))?;

    // The seven V#s, then every access. s[0:1] is the descriptor buffer and
    // s[2:3] the output.
    let mut words = vec![
        0xF408_0200u32, // s_load_dwordx4 s[8:11], s[0:1], null offset:0
        0xFA00_0000,    //
        0xF408_0300,    // s_load_dwordx4 s[12:15], s[0:1], null offset:16
        0xFA00_0010,    //
        0xF408_0400,    // s_load_dwordx4 s[16:19], s[0:1], null offset:32
        0xFA00_0020,    //
        0xF408_0500,    // s_load_dwordx4 s[20:23], s[0:1], null offset:48
        0xFA00_0030,    //
        0xF408_0600,    // s_load_dwordx4 s[24:27], s[0:1], null offset:64
        0xFA00_0040,    //
        0xF408_0700,    // s_load_dwordx4 s[28:31], s[0:1], null offset:80
        0xFA00_0050,    //
        0xF408_0800,    // s_load_dwordx4 s[32:35], s[0:1], null offset:96
        0xFA00_0060,    //
        0x7E04_0280,    // v_mov_b32 v2, 0
    ];
    // dword 0, dword 1, a pair at 8, and four dwords at 12 + 8.
    words.extend(buffer_io(BUFFER_LOAD_DWORD, 4, 2, 8, 0));
    words.push(0x7E04_0284); // v_mov_b32 v2, 4
    words.extend(buffer_io(BUFFER_LOAD_DWORD, 5, 2, 8, 0));
    words.push(0x7E04_0288); // v_mov_b32 v2, 8
    words.extend(buffer_io(BUFFER_LOAD_DWORDX2, 6, 2, 8, 0));
    words.push(0x7E04_028C); // v_mov_b32 v2, 12
    words.extend(buffer_io(BUFFER_LOAD_DWORDX4, 8, 2, 8, 8));
    // The last dword (60 + 4 == 64, the boundary), one past it, a negative
    // vaddr, and a pair at 60 that runs past the end.
    words.push(0x7E04_0280); // v_mov_b32 v2, 0
    words.extend(buffer_io(BUFFER_LOAD_DWORD, 12, 2, 8, 60));
    words.extend(buffer_io(BUFFER_LOAD_DWORD, 13, 2, 8, 64));
    if lavapipe {
        // Const(192) (+64): OOB against V# size 64, strictly inside the 256 B
        // backing table, exercising the voffset guard without a +4 GiB
        // speculative dereference on llvmpipe (Mesa issue 16515).
        words.push(0x7E04_02C0); // v_mov_b32 v2, 64
    } else {
        words.push(0x7E04_02C4); // v_mov_b32 v2, -4
    }
    words.extend(buffer_io(BUFFER_LOAD_DWORD, 14, 2, 8, 0));
    words.push(0x7E04_02BC); // v_mov_b32 v2, 60
    words.extend(buffer_io(BUFFER_LOAD_DWORDX2, 15, 2, 8, 0));
    // A junk vaddr whose low bits are ignored, the last full quad at 48, a
    // quad at 60 that straddles the end, the structured and size-0 zeros, a
    // 48-bit address carry, the page-edge pair and the unaligned base.
    words.push(0x7E04_0282); // v_mov_b32 v2, 2
    words.extend(buffer_io(BUFFER_LOAD_DWORD, 17, 2, 8, 0));
    words.push(0x7E04_02B0); // v_mov_b32 v2, 48
    words.extend(buffer_io(BUFFER_LOAD_DWORDX4, 18, 2, 8, 0));
    words.push(0x7E04_02BC); // v_mov_b32 v2, 60
    words.extend(buffer_io(BUFFER_LOAD_DWORDX4, 22, 2, 8, 0));
    words.push(0x7E04_0284); // v_mov_b32 v2, 4 (offset+4=8 exceeds stride=4)
    words.extend(buffer_io(BUFFER_LOAD_DWORD, 26, 2, 16, 0));
    words.push(0x7E04_0280); // v_mov_b32 v2, 0
    words.extend(buffer_io(BUFFER_LOAD_DWORD, 27, 2, 20, 0));
    words.push(0x7E04_0288); // v_mov_b32 v2, 8
    words.extend(buffer_io(BUFFER_LOAD_DWORD, 28, 2, 24, 0));
    words.push(0x7E04_0280); // v_mov_b32 v2, 0
    words.extend(buffer_io(BUFFER_LOAD_DWORDX2, 29, 2, 28, 0));
    words.extend(buffer_io(BUFFER_LOAD_DWORD, 31, 2, 12, 0));
    // 3-dword loads: in-bounds at 4, inclusive limit - 12 at 52, partial-OOB
    // at 56 (limit - 8) and at 48 against size 59 (limit - 11).
    words.push(0x7E04_0284); // v_mov_b32 v2, 4
    words.extend(buffer_io(BUFFER_LOAD_DWORDX3, 32, 2, 8, 0));
    words.push(0x7E04_02B4); // v_mov_b32 v2, 52
    words.extend(buffer_io(BUFFER_LOAD_DWORDX3, 35, 2, 8, 0));
    words.push(0x7E04_02B8); // v_mov_b32 v2, 56
    words.extend(buffer_io(BUFFER_LOAD_DWORDX3, 38, 2, 8, 0));
    words.push(0x7E04_02B0); // v_mov_b32 v2, 48
    words.extend(buffer_io(BUFFER_LOAD_DWORDX3, 41, 2, 32, 0));

    // The stored values: 200..209 in v50..v59, 99 in v60 and 98 in v61.
    for (reg, value) in (50..=59).zip(200..=209u32) {
        words.push(0x7E00_0200 | (reg << 17) | 0x2FF); // v_mov_b32 v(reg), lit(value)
        words.push(value);
    }
    for (reg, value) in [(60u32, 99u32), (61, 98)] {
        words.push(0x7E00_0200 | (reg << 17) | 0x2FF);
        words.push(value);
    }
    // Overwrite dwords 0..5 and 6..8, then attempt the dropped stores: a pair
    // at 60, partial-OOB x3 stores at limit - 8 (56) and limit - 11 (48 on
    // size 59), the structured descriptor and the size-0 descriptor.
    words.push(0x7E04_0280); // v_mov_b32 v2, 0
    words.extend(buffer_io(BUFFER_STORE_DWORD, 50, 2, 8, 0));
    words.push(0x7E04_0284); // v_mov_b32 v2, 4
    words.extend(buffer_io(BUFFER_STORE_DWORDX2, 51, 2, 8, 0));
    words.push(0x7E04_0288); // v_mov_b32 v2, 8
    words.extend(buffer_io(BUFFER_STORE_DWORDX4, 53, 2, 8, 0));
    words.push(0x7E04_0298); // v_mov_b32 v2, 24
    words.extend(buffer_io(BUFFER_STORE_DWORDX3, 57, 2, 8, 0));
    words.push(0x7E04_02BC); // v_mov_b32 v2, 60
    words.extend(buffer_io(BUFFER_STORE_DWORDX2, 50, 2, 8, 0));
    words.push(0x7E04_02B8); // v_mov_b32 v2, 56
    words.extend(buffer_io(BUFFER_STORE_DWORDX3, 57, 2, 8, 0));
    words.push(0x7E04_02B0); // v_mov_b32 v2, 48
    words.extend(buffer_io(BUFFER_STORE_DWORDX3, 57, 2, 32, 0));
    words.push(0x7E04_0284); // v_mov_b32 v2, 4 (offset+4=8 exceeds stride=4)
    words.extend(buffer_io(BUFFER_STORE_DWORD, 60, 2, 16, 0));
    words.push(0x7E04_0280); // v_mov_b32 v2, 0
    words.extend(buffer_io(BUFFER_STORE_DWORD, 61, 2, 20, 0));

    // The loaded dwords, in order, at output + 4*i.
    for (i, source) in (4u32..44).enumerate() {
        words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4*i)
        words.push(4 * i as u32);
        words.push(0x7E02_0200 | (0x100 + source)); // v_mov_b32 v1, v(source)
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
            &[vk::BufferCopy::default().size(LOAD_WORDS as u64 * 4)],
        );
        device.cmd_copy_buffer(
            cmd,
            table.buffer,
            readback.buffer,
            &[vk::BufferCopy::default()
                .dst_offset(LOAD_WORDS as u64 * 4)
                .size(TABLE_BYTES as u64)],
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

    let bytes = unsafe { readback.allocation.read((LOAD_WORDS + TABLE_WORDS) * 4) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    let got_loads = &got[..LOAD_WORDS];
    let got_table = &got[LOAD_WORDS..];
    if got_loads != EXPECTED_LOADS {
        return Err(anyhow!(
            "MUBUF loads gave {got_loads:?}, expected {EXPECTED_LOADS:?}"
        ));
    }
    if got_table != EXPECTED_TABLE {
        return Err(anyhow!(
            "MUBUF stores gave {got_table:?}, expected {EXPECTED_TABLE:?}"
        ));
    }

    println!(
        "device: {} | mubuf bounds loads {got_loads:?} | table {got_table:?} | timeline value {value}",
        context.name
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(descriptor);
    allocator.destroy_buffer(edge);
    allocator.destroy_buffer(table);
    run_sweep(context, &allocator, &mut frames)?;
    run_soffset(context, &allocator, &mut frames)?;
    run_inline_soffset(context, &allocator, &mut frames)?;
    run_rodata(context, &allocator, &mut frames)?;
    frames.destroy(device);
    Ok(())
}

fn buffer_io_flags(
    opcode: u32,
    data: u32,
    addr: u32,
    base: u32,
    offset: u32,
    glc: bool,
) -> [u32; 2] {
    let word0 = 0xE000_0000 | (opcode << 18) | (u32::from(glc) << 14) | (1 << 12) | offset;
    let word1 = (u32::from(gfx10_spv::gfx10::NULL) << 24) | ((base / 4) << 16) | (data << 8) | addr;
    [word0, word1]
}

fn run_sweep(context: &Context, allocator: &Allocator, frames: &mut Frames) -> Result<()> {
    const BUFFER_LOAD_UBYTE: u32 = 0x008;
    const BUFFER_LOAD_SBYTE: u32 = 0x009;
    const BUFFER_LOAD_USHORT: u32 = 0x00A;
    const BUFFER_LOAD_SSHORT: u32 = 0x00B;
    const BUFFER_STORE_BYTE: u32 = 0x018;
    const BUFFER_STORE_SHORT: u32 = 0x01A;
    const BUFFER_ATOMIC_CMPSWAP: u32 = 0x031;
    const BUFFER_ATOMIC_ADD: u32 = 0x032;

    let device = &context.device;
    let sweep_buf = allocator.create_buffer(
        16,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let sweep_glb = allocator.create_buffer(
        8,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    // Over-allocate sweep_ro to 16 B while keeping its V# size at 8 B so the
    // OOB ubyte read at offset 8 stays strictly inside the backing buffer.
    let sweep_ro =
        allocator.create_buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryKind::Upload)?;
    let sweep_desc =
        allocator.create_buffer(32, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryKind::Upload)?;
    let sweep_out = allocator.create_buffer(
        160,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let sweep_readback = allocator.create_buffer(
        16 + 8 + 160,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let init_buf: Vec<u8> = [0x0000_0000u32, 0x2233_4455, 10, 0xCAFE_BABE]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect();
    unsafe { sweep_buf.allocation.write(&init_buf) }.ok_or_else(|| anyhow!("sweep_buf"))?;
    let init_glb: Vec<u8> = [0x1234_5678u32, 0x1122_3344]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect();
    unsafe { sweep_glb.allocation.write(&init_glb) }.ok_or_else(|| anyhow!("sweep_glb"))?;
    let init_ro: Vec<u8> = [0x80F1_7F12u32, 0x9080_4455, 0xA5A5_A5A5, 0xA5A5_A5A5]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect();
    unsafe { sweep_ro.allocation.write(&init_ro) }.ok_or_else(|| anyhow!("sweep_ro"))?;
    let descs: [u32; 8] = [
        vsharp(sweep_buf.address, 0, 16, 0),
        vsharp(sweep_ro.address, 0, 8, 0),
    ]
    .concat()
    .try_into()
    .unwrap();
    let desc_bytes: Vec<u8> = descs.into_iter().flat_map(u32::to_ne_bytes).collect();
    unsafe { sweep_desc.allocation.write(&desc_bytes) }.ok_or_else(|| anyhow!("sweep_desc"))?;

    // Push: s[0:1]=desc, s[2:3]=out, s[4:5]=glb. v0=tid (0..3).
    let mut words = vec![
        0xF408_0200u32,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], null offset:0 (sweep_buf V#)
        0xF408_0300,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[0:1], null offset:16 (sweep_ro V#)
        // Subword stores: all 4 lanes write byte (0x80+v0) at byte v0
        0x4A02_00FF,
        0x0000_0080, // v1 = v0 + 0x80
        0x7E04_0280, // v2 = 0
    ];
    words.extend(buffer_io_flags(BUFFER_STORE_BYTE, 1, 0, 8, 0, false));
    // Subword loads from sweep_ro:
    words.extend(buffer_io_flags(BUFFER_LOAD_SBYTE, 3, 0, 12, 0, false)); // v3 = sbyte[v0]
    words.extend(buffer_io_flags(BUFFER_LOAD_UBYTE, 4, 0, 12, 0, false)); // v4 = ubyte[v0]
    words.extend(buffer_io_flags(BUFFER_LOAD_SSHORT, 5, 0, 12, 3, false)); // v5 = sshort[v0+3]
    words.extend(buffer_io_flags(BUFFER_LOAD_USHORT, 6, 0, 12, 3, false)); // v6 = ushort[v0+3]
    words.extend(buffer_io_flags(BUFFER_LOAD_UBYTE, 7, 0, 12, 8, false)); // v7 = OOB -> 0
                                                                          // Atomics on sweep_buf[8]: add 1 (glc=1) -> old in v8, then add 1 (glc=0) on v9=77 -> v9 stays 77
    words.extend([0x7E10_0281, 0x7E12_02FF, 77]); // v8 = 1, v9 = 77
    words.extend(buffer_io_flags(BUFFER_ATOMIC_ADD, 8, 2, 8, 8, true));
    words.extend(buffer_io_flags(BUFFER_ATOMIC_ADD, 9, 2, 8, 8, false));
    // Lane 0 only: cross-dword short store 0x89AB @ byte 3, cmpswap miss+hit @ byte 12,
    // global_atomic_swap @ sweep_glb[0], global_store_byte 0xF1 @ sweep_glb[5].
    words.extend([
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE90_246A, // s_and_saveexec_b64 s[16:17], vcc
        0x7E14_02FF,
        0x0000_89AB, // v10 = 0x89AB
    ]);
    words.extend(buffer_io_flags(BUFFER_STORE_SHORT, 10, 2, 8, 3, false));
    words.extend([
        0x7E16_02FF,
        0x1111_2222, // v11 = new (miss)
        0x7E18_0281, // v12 = 1 (wrong cmp)
    ]);
    words.extend(buffer_io_flags(BUFFER_ATOMIC_CMPSWAP, 11, 2, 8, 12, true));
    words.extend([
        0x7E1A_02FF,
        0x3333_4444, // v13 = new (hit)
        0x7E1C_02FF,
        0xCAFE_BABE, // v14 = cmp
    ]);
    words.extend(buffer_io_flags(BUFFER_ATOMIC_CMPSWAP, 13, 2, 8, 12, true));
    words.extend([
        0x7E1E_02FF,
        0x7777_8888, // v15 = swap new
        0xDCC1_8000,
        (16 << 24) | (4 << 16) | (15 << 8) | 2, // global_atomic_swap v16, v2, v15, s[4:5] glc
        0x7E22_02FF,
        0x0000_00F1, // v17 = 0xF1
        0xDC00_0000 | (0x18 << 18) | (2 << 14) | 5,
        (4 << 16) | (17 << 8) | 2, // global_store_byte v2, v17, s[4:5] offset:5
        0xBEFE_0410,               // s_mov_b64 exec, s[16:17]
    ]);
    // Write per-lane outputs at out + v0 * 32
    words.extend([
        0x3424_0085, // v_lshlrev_b32 v18, 5, v0
        0xDC70_8000,
        0x0002_0312, // +0 = v3 (sbyte)
        0xDC70_8004,
        0x0002_0412, // +4 = v4 (ubyte)
        0xDC70_8008,
        0x0002_0512, // +8 = v5 (sshort)
        0xDC70_800C,
        0x0002_0612, // +12 = v6 (ushort)
        0xDC70_8010,
        0x0002_0712, // +16 = v7 (OOB ubyte -> 0)
        0xDC70_8014,
        0x0002_0812, // +20 = v8 (atomic add glc=1 old)
        0xDC70_8018,
        0x0002_0912, // +24 = v9 (atomic add glc=0 sentinel 77)
        // Lane 0 stores cmpswap & global_atomic_swap old into out + 128..140
        0x7D84_0080,
        0xBE90_246A,
        0xDC70_8080,
        0x0002_0B12, // +128 = v11 (cmpswap miss)
        0xDC70_8084,
        0x0002_0D12, // +132 = v13 (cmpswap hit)
        0xDC70_8088,
        0x0002_1012, // +136 = v16 (global_atomic_swap old)
        0xBEFE_0410,
        0xBF81_0000,
    ]);

    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    let tid = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|&(_, v)| v)
        .ok_or_else(|| anyhow!("v0 is not an input"))?;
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
    push[0..8].copy_from_slice(&sweep_desc.address.to_ne_bytes());
    push[8..16].copy_from_slice(&sweep_out.address.to_ne_bytes());
    push[16..24].copy_from_slice(&sweep_glb.address.to_ne_bytes());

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
            sweep_buf.buffer,
            sweep_readback.buffer,
            &[vk::BufferCopy::default().size(16)],
        );
        device.cmd_copy_buffer(
            cmd,
            sweep_glb.buffer,
            sweep_readback.buffer,
            &[vk::BufferCopy::default().dst_offset(16).size(8)],
        );
        device.cmd_copy_buffer(
            cmd,
            sweep_out.buffer,
            sweep_readback.buffer,
            &[vk::BufferCopy::default().dst_offset(24).size(160)],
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

    let bytes = unsafe { sweep_readback.allocation.read(16 + 8 + 160) }
        .ok_or_else(|| anyhow!("sweep_readback not mapped"))?;
    let got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        got[0], 0xAB82_8180,
        "buffer_store_byte CAS + cross-dword short"
    );
    assert_eq!(got[1], 0x2233_4489, "cross-dword short upper byte");
    assert_eq!(got[2], 322, "buffer_atomic_add 10 + 4*1 + 4*77");
    assert_eq!(got[3], 0x3333_4444, "buffer_atomic_cmpswap final");
    assert_eq!(got[4], 0x7777_8888, "global_atomic_swap final");
    assert_eq!(got[5], 0x1122_F144, "global_store_byte CAS");

    let out = &got[6..];
    let expected_sbytes = [0x12u32, 0x7F, 0xFFFF_FFF1, 0xFFFF_FF80];
    let expected_ubytes = [0x12u32, 0x7F, 0xF1, 0x80];
    let expected_sshorts = [0x5580u32, 0x4455, 0xFFFF_8044, 0xFFFF_9080];
    let expected_ushorts = [0x5580u32, 0x4455, 0x8044, 0x9080];
    let mut seen_adds = [0u32; 4];
    for lane in 0..4 {
        let base = lane * 8;
        assert_eq!(out[base], expected_sbytes[lane], "lane {lane} sbyte");
        assert_eq!(out[base + 1], expected_ubytes[lane], "lane {lane} ubyte");
        assert_eq!(out[base + 2], expected_sshorts[lane], "lane {lane} sshort");
        assert_eq!(out[base + 3], expected_ushorts[lane], "lane {lane} ushort");
        assert_eq!(out[base + 4], 0, "lane {lane} OOB ubyte");
        seen_adds[lane] = out[base + 5];
        assert_eq!(out[base + 6], 77, "lane {lane} glc=0 kept v9=77");
    }
    seen_adds.sort_unstable();
    assert_eq!(
        seen_adds,
        [10, 11, 12, 13],
        "buffer_atomic_add glc=1 old values"
    );
    assert_eq!(out[32], 0xCAFE_BABE, "cmpswap miss old");
    assert_eq!(out[33], 0xCAFE_BABE, "cmpswap hit old");
    assert_eq!(out[34], 0x1234_5678, "global_atomic_swap old");

    println!(
        "device: {} | mubuf sweep (subword CAS/sext, cross-dword short, glc=0/1, cmpswap, global subword/atomic) PASS | timeline value {value}",
        context.name
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(sweep_readback);
    allocator.destroy_buffer(sweep_out);
    allocator.destroy_buffer(sweep_desc);
    allocator.destroy_buffer(sweep_ro);
    allocator.destroy_buffer(sweep_glb);
    allocator.destroy_buffer(sweep_buf);
    Ok(())
}

/// `buffer_<op> vdata, vaddr, s[base:base+4], s<soffset> offen offset:<imm>`.
fn buffer_io_soff(
    opcode: u32,
    data: u32,
    addr: u32,
    base: u32,
    soffset: u32,
    offset: u32,
) -> [u32; 2] {
    let word0 = 0xE000_0000 | (opcode << 18) | offset | (1 << 12);
    let word1 = (soffset << 24) | ((base / 4) << 16) | (data << 8) | addr;
    [word0, word1]
}

fn dispatch_and_copy(
    context: &Context,
    frames: &mut Frames,
    words: &[u32],
    push: &[u8],
    local: [u32; 3],
    copies: &[(ash::vk::Buffer, ash::vk::Buffer, u64, u64)],
    readback: &gantry_host::resources::Buffer,
    readback_bytes: usize,
) -> Result<Vec<u32>> {
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    let mut inputs = Vec::new();
    if local[0] > 1 {
        if let Some(&(_, tid)) = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        {
            inputs.push((tid, gfx10_spv::io::Input::ThreadIdInGroup(0)));
        }
    }
    let io = gfx10_spv::io::Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, (push.len() / 4) as u32, local)?;
    let pipeline = ComputePipeline::new(
        context,
        None,
        &spirv.words,
        push.len() as u32,
        context.limits.max_push_constants_size,
        spirv.required_subgroup_size,
        spirv.lds_array_bytes,
        false,
    )?;
    let device = &context.device;
    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    pipeline.bind_only(device, cmd, push)?;
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            )]),
        );
        device.cmd_dispatch(cmd, 1, 1, 1);
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[
                barrier(
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                ),
                barrier(
                    vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST,
                    vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::HOST_READ,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                ),
            ]),
        );
        for (src, dst, size, dst_offset) in copies {
            device.cmd_copy_buffer(
                cmd,
                *src,
                *dst,
                &[vk::BufferCopy::default()
                    .size(*size)
                    .dst_offset(*dst_offset)],
            );
        }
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
    let bytes = unsafe { readback.allocation.read(readback_bytes) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    pipeline.destroy(device);
    println!(
        "device: {} | dispatch readback {got:?} | timeline value {value}",
        context.name
    );
    Ok(got)
}

/// #359's MUBUF soffset section: the same words as
/// `spirv/tests/mem_sweep.rs`'s `mubuf_soffset_words`. Descriptor in
/// s0..s3 (size 64), output pair s4..s5, soffsets s6=8 and s7=200 in the
/// push block; the backing table is 256 bytes of 1000+i.
fn run_soffset(context: &Context, allocator: &Allocator, frames: &mut Frames) -> Result<()> {
    let table = allocator.create_buffer(
        256,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let output = allocator.create_buffer(
        20,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        276,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let values: Vec<u8> = (0..64u32)
        .map(|i| 1000 + i)
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    unsafe { table.allocation.write(&values) }.ok_or_else(|| anyhow!("table"))?;

    // v0 = 0 ; v2 = 0 ; loads at imm 4 / 60 (x2) / 0 (soff B) / 5, stores
    // 99 at imm 8 + soff A and 77 at soff B, then the five loads to OUT.
    let mut words = vec![0x7E00_0280u32, 0x7E04_0280];
    words.extend(buffer_io_soff(BUFFER_LOAD_DWORD, 4, 2, 0, 6, 4));
    words.extend(buffer_io_soff(BUFFER_LOAD_DWORDX2, 5, 2, 0, 6, 60));
    words.extend(buffer_io_soff(BUFFER_LOAD_DWORD, 7, 2, 0, 7, 0));
    words.extend(buffer_io_soff(BUFFER_LOAD_DWORD, 8, 2, 0, 6, 5));
    for (reg, value) in [(10u32, 99u32), (11, 77)] {
        words.push(0x7E00_0200 | (reg << 17) | 0x2FF);
        words.push(value);
    }
    words.extend(buffer_io_soff(BUFFER_STORE_DWORD, 10, 2, 0, 6, 8));
    words.extend(buffer_io_soff(BUFFER_STORE_DWORD, 11, 2, 0, 7, 0));
    for (i, reg) in [4u32, 5, 6, 7, 8].iter().enumerate() {
        words.extend([0xDC70_8000 | (4 * i) as u32, (4 << 16) | (reg << 8)]);
    }
    words.push(0xBF81_0000);

    let mut push = [0u8; 32];
    // Descriptor word 3 is OOB_SELECT 3: raw mode, where num_records is
    // reduced by sgpr_offset, so the soffset-200 load/store are past the
    // 64-byte size and read 0 / write nothing.
    for (i, word) in [
        table.address as u32,
        ((table.address >> 32) as u32) & 0xFFFF,
        64,
        3 << 28,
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
    let got = dispatch_and_copy(
        context,
        frames,
        &words,
        &push,
        [1, 1, 1],
        &[
            (output.buffer, readback.buffer, 20, 0),
            (table.buffer, readback.buffer, 256, 20),
        ],
        &readback,
        276,
    )?;
    assert_eq!(&got[..5], &[1003, 0, 0, 0, 1003][..], "soffset loads");
    assert_eq!(got[5 + 4], 99, "store at imm 8 + soffset 8");
    assert_eq!(got[5 + 50], 1050, "store at soffset 200 dropped");
    println!(
        "device: {} | mubuf soffset loads {:?} table[4]={} table[50]={} PASS",
        context.name,
        &got[..5],
        got[9],
        got[55]
    );
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(table);
    Ok(())
}

/// #415's inline integer constant `soffset` section: `Const(128)` (`0`),
/// `Const(132)` (`4`), `Const(144)` (`16`), and `Const(208)` (`-16` /
/// `0xFFFF_FFF0`, OOB under raw `OOB_SELECT = 3`; substituted on lavapipe with
/// `Const(192)` / `+64` inside the 256-byte backing table for Mesa issue 16515)
/// across MUBUF load/store/atomic, runtime-format `buffer_load_format_x`, and
/// MTBUF `tbuffer_store_format_x`.
fn run_inline_soffset(context: &Context, allocator: &Allocator, frames: &mut Frames) -> Result<()> {
    const BUFFER_LOAD_FORMAT_X: u32 = 0x000;
    const BUFFER_ATOMIC_ADD: u32 = 0x032;

    let lavapipe = is_lavapipe(&context.name);
    let oob_soff = if lavapipe {
        println!(
            "lavapipe: substituting inline soffset Const(192) (+64) for Const(208) (-16) in run_inline_soffset (llvmpipe dereferences out-of-space addresses behind the guard; https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16515)"
        );
        192
    } else {
        208
    };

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
    let readback = allocator.create_buffer(
        284,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let values: Vec<u8> = (0..64u32)
        .map(|i| 1000 + i)
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    unsafe { table.allocation.write(&values) }.ok_or_else(|| anyhow!("table"))?;

    let mut words = vec![
        0x7E00_0280u32, // v0 = 0
        0x7E04_0280,    // v2 = 0
        0x8703_FF03, // s_and_b32 s3, s3, 0xFF7F_FFFF (clear ADD_TID_ENABLE so no subgroup size is required)
        0xFF7F_FFFF,
    ];
    words.extend(buffer_io_soff(BUFFER_LOAD_DWORD, 4, 2, 0, 128, 0)); // soff = 0 -> 1000
    words.extend(buffer_io_soff(BUFFER_LOAD_DWORD, 5, 2, 0, 132, 0)); // soff = 4 -> 1001
    words.extend(buffer_io_soff(BUFFER_LOAD_DWORD, 6, 2, 0, 144, 0)); // soff = 16 -> 1004
    words.extend(buffer_io_soff(BUFFER_LOAD_DWORD, 7, 2, 0, oob_soff, 0)); // soff = -16 (or +64 on lavapipe) -> 0 (OOB)
    words.extend(buffer_io_soff(BUFFER_LOAD_FORMAT_X, 8, 2, 0, 144, 0)); // fmt load soff = 16 -> 1004
    for (reg, value) in [(10u32, 91u32), (11, 5), (12, 7), (13, 77)] {
        words.push(0x7E00_0200 | (reg << 17) | 0x2FF);
        words.push(value);
    }
    words.extend(buffer_io_soff(BUFFER_STORE_DWORD, 10, 2, 0, 132, 0)); // table[1] = 91
    words.extend(buffer_io_soff(BUFFER_STORE_DWORD, 10, 2, 0, oob_soff, 0)); // OOB dropped
    words.extend([
        0xE000_0000 | (BUFFER_ATOMIC_ADD << 18) | (1 << 14) | (1 << 12),
        (132 << 24) | (11 << 8) | 2, // atomic_add v11, soff=4 glc -> old 91, table[1] = 96
    ]);
    words.extend([
        0xE000_0000 | (BUFFER_ATOMIC_ADD << 18) | (1 << 14) | (1 << 12),
        (oob_soff << 24) | (12 << 8) | 2, // OOB atomic_add -> returns 0
    ]);
    // tbuffer_store_format_x v13, v2, s[0:3], 16 offen format:[32_UINT] (op=4, fmt=20)
    words.extend([
        0xE800_0000 | (20 << 19) | (4 << 16) | (1 << 12),
        (144 << 24) | (13 << 8) | 2,
    ]);
    for (i, reg) in [4u32, 5, 6, 7, 8, 11, 12].iter().enumerate() {
        words.extend([0xDC70_8000 | (4 * i) as u32, (4 << 16) | (reg << 8)]);
    }
    words.push(0xBF81_0000);

    let mut push = [0u8; 24];
    for (i, word) in [
        table.address as u32,
        ((table.address >> 32) as u32) & 0xFFFF,
        64,
        (3 << 28) | (20 << 12) | 0xFAC,
        output.address as u32,
        (output.address >> 32) as u32,
    ]
    .into_iter()
    .enumerate()
    {
        push[4 * i..4 * i + 4].copy_from_slice(&word.to_ne_bytes());
    }
    let got = dispatch_and_copy(
        context,
        frames,
        &words,
        &push,
        [1, 1, 1],
        &[
            (output.buffer, readback.buffer, 28, 0),
            (table.buffer, readback.buffer, 256, 28),
        ],
        &readback,
        284,
    )?;
    assert_eq!(
        &got[..7],
        &[1000, 1001, 1004, 0, 1004, 91, 0][..],
        "inline soffset loads"
    );
    assert_eq!(got[7 + 1], 96, "store 91 + atomic_add 5 at soffset 4");
    assert_eq!(got[7 + 4], 77, "tbuffer_store_format_x at soffset 16");
    assert_eq!(
        got[7 + 16],
        1016,
        "OOB inline soffset store/atomic at +64 dropped"
    );
    println!(
        "device: {} | mubuf inline soffset loads {:?} table[1]={} table[4]={} PASS",
        context.name,
        &got[..7],
        got[8],
        got[11]
    );
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(table);
    Ok(())
}

/// SW-C2: PC-relative V# `.rodata` `buffer_load_*` (`dword`, `dwordx2`, subwords,
/// `_d16[_hi]`, raw and structured `s_or_b32` stride, `OOB_SELECT = 2` clamped
/// to `.rodata`, and narrowed EXEC sentinel preservation). Compatible with both
/// hardware drivers and `llvmpipe`.
fn run_rodata(context: &Context, allocator: &Allocator, frames: &mut Frames) -> Result<()> {
    const BUFFER_LOAD_UBYTE_D16: u32 = 0x020;
    const BUFFER_LOAD_SBYTE_D16_HI: u32 = 0x023;
    const BUFFER_LOAD_SHORT_D16: u32 = 0x024;
    const BUFFER_LOAD_SHORT_D16_HI: u32 = 0x025;
    const BUFFER_LOAD_UBYTE: u32 = 0x008;
    const BUFFER_LOAD_SBYTE: u32 = 0x009;
    const BUFFER_LOAD_USHORT: u32 = 0x00A;
    const BUFFER_LOAD_SSHORT: u32 = 0x00B;
    const NULL: u32 = 125;
    const RODATA: [u32; 8] = [
        0x80F1_7F12,
        0x9080_4455,
        0xCA00_0002,
        0xCA00_0003,
        0xCA00_0004,
        0xCA00_0005,
        0xCA00_0006,
        0xCA00_0007,
    ];
    const STRIDE_WORDS: usize = 32;

    const fn buf_load(
        opcode: u32,
        vdata: u32,
        vaddr: u32,
        srsrc: u32,
        imm: u32,
        offen: bool,
        idxen: bool,
    ) -> [u32; 2] {
        [
            0xE000_0000
                | (opcode << 18)
                | ((idxen as u32) << 13)
                | ((offen as u32) << 12)
                | (imm & 0x0FFF),
            (NULL << 24) | ((srsrc / 4) << 16) | (vdata << 8) | vaddr,
        ]
    }

    let mut words = Vec::new();
    words.push(0xBE84_1F00u32); // off 0: s_getpc_b64 s[4:5] -> pc4 = 4
    let add_lit_idx = words.len() + 1;
    words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <rel>
    words.push(0x8207_8005); // s_addc_u32 s7, s5, 0

    // Raw V# in s[8:11]: base = rodata, NUM_RECORDS = 28 bytes, OOB_SELECT = 0.
    words.extend([0xBE88_0306, 0xBE89_0307, 0xBE8A_039C, 0xBE8B_0380]);
    // Structured V# in s[12:15]: STRIDE = 8 via s_or_b32, NUM_RECORDS = 3, OOB_SELECT = 2.
    words.extend([
        0xBE8C_0306,
        0x880D_FF07,
        0x0008_0000,
        0xBE8E_0383,
        0xBE8F_03FF,
        0x2000_0000,
    ]);

    words.push(0x3402_0082); // v1 = v0 * 4
                             // Raw buffer_load_dword at voff = v1 + 16 (lanes 0,1,2 in V# 28B -> dwords 4,5,6; lane 3 OOB -> 0).
    words.extend(buf_load(BUFFER_LOAD_DWORD, 2, 1, 8, 16, true, false));
    // Structured buffer_load_dwordx2 (idxen=1, OOB_SELECT=2 allows idx=3 -> dwords 6,7; idx=4 -> 0 via .rodata bound).
    words.extend(buf_load(BUFFER_LOAD_DWORDX2, 3, 0, 12, 0, false, true));
    words.push(0x4A0A_0084); // v_add_nc_u32 v5, 4, v0 -> v5 = 4..7
    words.extend(buf_load(BUFFER_LOAD_DWORD, 6, 5, 12, 0, false, true)); // all lanes -> 0 (.rodata OOB)

    // Subwords on raw V# s[8:11]:
    words.extend(buf_load(BUFFER_LOAD_UBYTE, 7, 0, 8, 0, true, false));
    words.extend(buf_load(BUFFER_LOAD_SBYTE, 8, 0, 8, 0, true, false));
    words.extend(buf_load(BUFFER_LOAD_USHORT, 9, 0, 8, 3, true, false)); // cross-dword at byte 3
    words.extend(buf_load(BUFFER_LOAD_SSHORT, 10, 0, 8, 3, true, false));

    // D16 half loads with preserved other halves:
    words.extend([0x7E16_02FF, 0xAAAA_BBBB]); // v11 = 0xAAAA_BBBB
    words.extend([0x7E18_02FF, 0x1111_2222]); // v12 = 0x1111_2222
    words.extend([0x7E1A_02FF, 0x3333_4444]); // v13 = 0x3333_4444
    words.extend([0x7E1C_02FF, 0x5555_6666]); // v14 = 0x5555_6666
    words.extend(buf_load(BUFFER_LOAD_UBYTE_D16, 11, 0, 8, 0, true, false)); // low half <- ubyte[v0]
    words.extend(buf_load(BUFFER_LOAD_SBYTE_D16_HI, 12, 0, 8, 0, true, false)); // hi half <- sbyte[v0] & FFFF
    words.extend(buf_load(BUFFER_LOAD_SHORT_D16, 13, 0, 8, 3, true, false)); // low half <- ushort[v0+3]
    words.extend(buf_load(
        BUFFER_LOAD_SHORT_D16_HI,
        14,
        0,
        8,
        28,
        true,
        false,
    )); // OOB -> hi=0, keep low 0x6666

    // Narrowed EXEC sentinel preservation: odd lanes {1, 3} load; {0, 2} keep 0xDEAD_BEEF.
    words.extend([0x7E1E_02FF, 0xDEAD_BEEF]); // v15 = 0xDEAD_BEEF
    words.push(0x3620_0081); // v_and_b32 v16, 1, v0
    words.push(0x7D84_2081); // v_cmp_eq_u32 vcc, 1, v16 -> odd lanes {1, 3}
    words.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
    words.extend(buf_load(BUFFER_LOAD_DWORD, 15, 1, 8, 0, true, false));
    words.push(0xBEFE_0410); // s_mov_b64 exec, s[16:17]

    // Dynamic-stride V# via s_lshl_b32 (push[2] << 18) + s_or_b32 -> s[20:23], reading v19 = RODATA[2 * lane].
    words.push(0x8F12_9202); // s_lshl_b32 s18, s2, 18 -> 0x0008_0000 (low16_zero)
    words.extend([
        0xBE94_0306,
        0x8815_1207,
        0xBE96_0383,
        0xBE97_03FF,
        0x2000_0000,
    ]);
    words.extend(buf_load(BUFFER_LOAD_DWORD, 19, 0, 20, 0, false, true));

    // Reuse-overwriting narrowed-EXEC VGPR PC write, v_lshl_add_u32, v_sub_co/co_ci_u32,
    // v_cndmask_b32, in-place global_load_dwordx2, and dead-PC VGPR float VALU reuse
    // (non-wave-state, compatible with llvmpipe).
    words.extend([0x7E28_02FF, 0xDEAD_C0DE]); // v20 = 0xDEAD_C0DE (inactive sentinel)
    words.extend([0x7E38_02FF, 0xCAFE_0000]); // v28 = 0xCAFE_0000 (in-place lo sentinel)
    words.extend([0x7E3A_02FF, 0xCAFE_0001]); // v29 = 0xCAFE_0001 (in-place hi sentinel)
    words.extend([0x7E3E_02FF, 0xDEAD_F00D]); // v31 = 0xDEAD_F00D (VALU sentinel)
    words.push(0x7E2C_0280); // v22 = 0 (prior non-entry write)
    words.push(0x7E2E_0280); // v23 = 0
    words.push(0x8012_9406); // s_add_u32 s18, s6, 20 (&RODATA[5])
    words.push(0x8213_8007); // s_addc_u32 s19, s7, 0
    words.push(0x3634_0081); // v_and_b32 v26, 1, v0
    words.push(0x7D84_3481); // v_cmp_eq_u32 vcc, 1, v26 -> odd lanes {1, 3}
    words.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
    words.extend([0xD746_0016, 0x0049_0282]); // v_lshl_add_u32 v22, 2, 1, s18 (&RODATA[6])
    words.push(0x7E2E_0213); // v_mov_b32 v23, s19
    words.extend([0xD710_6A18, (136 << 9) | 278]); // v_sub_co_u32 v24, vcc, v22, 8 (&RODATA[4])
    words.push(0x7E34_0280); // v_mov_b32 v26, 0
    words.push(0x5232_3517); // v_sub_co_ci_u32 v25, vcc, v23, v26
    words.push(0x3634_0082); // v_and_b32 v26, 2, v0
    words.push(0x7D84_3482); // v_cmp_eq_u32 vcc, 2, v26 (lane 3 -> 1, lane 1 -> 0)
    words.push(0x022C_2D18); // v_cndmask_b32 v22, v24, v22, vcc
    words.push(0x022E_2F19); // v_cndmask_b32 v23, v25, v23, vcc
    words.extend([0xDC00_8000 | (0x0C << 18), (20 << 24) | (NULL << 16) | 22]);
    words.push(0x7E34_0316); // v_mov_b32 v26, v22
    words.push(0x7E36_0317); // v_mov_b32 v27, v23
    words.extend([0xDC00_8000 | (0x0D << 18), (26 << 24) | (NULL << 16) | 26]); // global_load_dwordx2 v[26:27], v[26:27], off
    words.push(0x7E38_031A); // v_mov_b32 v28, v26
    words.push(0x7E3A_031B); // v_mov_b32 v29, v27
    words.push(0x7E2C_0B00); // v_cvt_f32_i32 v22, v0 (overwrites dead PC low VGPR)
    words.push(0x0E2C_2CF4); // v_mul_legacy_f32 v22, 2.0, v22
    words.push(0x7E3E_0316); // v_mov_b32 v31, v22
    words.push(0xBEFE_0410); // s_mov_b64 exec, s[16:17]

    // Store 18 values per lane at s[0:1] + tid * 128.
    words.push(0x3424_0087); // v_lshlrev_b32 v18, 7, v0
    let regs = [
        2u32, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20, 28, 29, 31,
    ];
    for (slot, reg) in regs.iter().enumerate() {
        words.extend([0xDC70_8000 | (4 * slot as u32), (reg << 8) | 18]);
    }
    words.push(0xBF81_0000);
    let rodata_off = words.len() * 4;
    words[add_lit_idx] = (rodata_off - 4) as u32;
    words.extend(RODATA);

    let out_bytes = (4 * STRIDE_WORDS * 4) as u64;
    let output = allocator.create_buffer(
        out_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        out_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let mut rodata_push = [0u8; 12];
    rodata_push[0..8].copy_from_slice(&output.address.to_ne_bytes());
    rodata_push[8..12].copy_from_slice(&2u32.to_ne_bytes());
    let got = dispatch_and_copy(
        context,
        frames,
        &words,
        &rodata_push,
        [4, 1, 1],
        &[(output.buffer, readback.buffer, out_bytes, 0)],
        &readback,
        out_bytes as usize,
    )?;
    let exp_ub = [0x12u32, 0x7F, 0xF1, 0x80];
    let exp_sb = [0x12u32, 0x7F, 0xFFFF_FFF1, 0xFFFF_FF80];
    let exp_us = [0x5580u32, 0x4455, 0x8044, 0x9080];
    let exp_ss = [0x5580u32, 0x4455, 0xFFFF_8044, 0xFFFF_9080];
    for lane in 0..4usize {
        let base = lane * STRIDE_WORDS;
        let expected = [
            if lane < 3 { RODATA[4 + lane] } else { 0 },
            RODATA[2 * lane],
            RODATA[2 * lane + 1],
            0,
            exp_ub[lane],
            exp_sb[lane],
            exp_us[lane],
            exp_ss[lane],
            0xAAAA_0000 | (exp_ub[lane] & 0xFFFF),
            ((exp_sb[lane] & 0xFFFF) << 16) | 0x2222,
            0x3333_0000 | (exp_us[lane] & 0xFFFF),
            0x0000_6666,
            if lane % 2 == 1 {
                RODATA[lane]
            } else {
                0xDEAD_BEEF
            },
            RODATA[2 * lane],
            match lane {
                1 => RODATA[4],
                3 => RODATA[6],
                _ => 0xDEAD_C0DE,
            },
            match lane {
                1 => RODATA[4],
                3 => RODATA[6],
                _ => 0xCAFE_0000,
            },
            match lane {
                1 => RODATA[5],
                3 => RODATA[7],
                _ => 0xCAFE_0001,
            },
            match lane {
                1 => 2.0f32.to_bits(),
                3 => 6.0f32.to_bits(),
                _ => 0xDEAD_F00D,
            },
        ];
        assert_eq!(
            &got[base..base + 18],
            &expected[..],
            "mubuf --rodata lane {lane}"
        );
    }
    println!(
        "device: {} | mubuf pc-rel .rodata (raw/structured/dyn-stride s_or_b32, OOB_SELECT=2, subwords, d16/d16_hi, reuse narrowed EXEC + v_sub_co/v_cndmask + in-place x2 + dead-PC VALU) PASS",
        context.name
    );

    if let Err(err) = context.require_compute_subgroup_size(32) {
        println!(
            "device: {} | mubuf pc-rel .rodata v_readfirstlane_b32 SKIPPED: {err}",
            context.name
        );
    } else {
        let mut rfl_words = Vec::new();
        rfl_words.push(0xBE84_1F00u32); // s_getpc_b64 s[4:5] -> pc4 = 4
        let rfl_lit_idx = rfl_words.len() + 1;
        rfl_words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <rel>
        rfl_words.push(0x8207_8005); // s_addc_u32 s7, s5, 0
        rfl_words.push(0x3602_0081); // v_and_b32 v1, 1, v0
        rfl_words.push(0x7D84_0281); // v_cmp_eq_u32 vcc, 1, v1 -> odd lanes {1, 3}
        rfl_words.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
        rfl_words.push(0xBE98_0380); // s_mov_b32 s24, 0
        rfl_words.push(0xBF88_0007); // s_cbranch_execz +7 (prove EXEC != 0 for readfirstlane)
        rfl_words.push(0x7E04_0206); // v_mov_b32 v2, s6
        rfl_words.push(0x7E06_0207); // v_mov_b32 v3, s7
        rfl_words.push(0x4A04_0490); // v_add_nc_u32 v2, 16, v2 (&RODATA[4])
        rfl_words.push(0x7E30_0502); // v_readfirstlane_b32 s24, v2
        rfl_words.push(0x7E32_0503); // v_readfirstlane_b32 s25, v3
        rfl_words.extend([0xF400_060C, NULL << 25]); // s_load_dword s24, s[24:25], null
        rfl_words.push(0xBEFE_0410); // s_mov_b64 exec, s[16:17]
        rfl_words.push(0x340A_0082); // v_lshlrev_b32 v5, 2, v0
        rfl_words.push(0x7E08_0218); // v_mov_b32 v4, s24
        rfl_words.extend([0xDC70_8000, (4 << 8) | 5]);
        rfl_words.push(0xBF81_0000);
        let rfl_rodata_off = rfl_words.len() * 4;
        rfl_words[rfl_lit_idx] = (rfl_rodata_off - 4) as u32;
        rfl_words.extend(RODATA);

        let rfl_got = dispatch_and_copy(
            context,
            frames,
            &rfl_words,
            &output.address.to_ne_bytes(),
            [4, 1, 1],
            &[(output.buffer, readback.buffer, 16, 0)],
            &readback,
            16,
        )?;
        assert_eq!(
            &rfl_got[..4],
            &[RODATA[4]; 4],
            "mubuf --rodata v_readfirstlane_b32"
        );
        println!(
            "device: {} | mubuf pc-rel .rodata v_readfirstlane_b32 scalarization PASS",
            context.name
        );
    }
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    Ok(())
}
