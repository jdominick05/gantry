//! TV1 (RFC 0012): `tbuffer_{load,store}_format_*` with a static `FORMAT`,
//! the `mubuf --tbuffer` mode.
//!
//! Console program, one block per row of the table below:
//! ```text
//!   s_load_dwordx4 s[8:11], s[0:1], null offset:0   ; raw V#, 192 bytes
//!   v_mov_b32 v1, <16 * row> ; v_mov_b32 v10.., <source bits>
//!   tbuffer_store_format_x{,y,z,w} v[10:], v1, s[8:11] format:<code> offen
//!   tbuffer_load_format_x{,y,z,w}  v[20:], v1, s[8:11] format:<code> offen
//!   global_store_dword <each loaded component> -> output[4 * (4 * row + i)]
//!   s_endpgm
//! ```
//!
//! Every row stores known source values into its own 16-byte slot of a table
//! pre-filled with `0xA5`, loads them back and writes the loaded VGPR bits to
//! an output buffer. The table is read back raw as well, so a store is judged
//! on the bytes it wrote and on the bytes next to them that it must not touch.
//! The rows are the eight classes the slice names (`8_UNORM`, `8_SNORM`,
//! `8_8_UINT`, `16_FLOAT`, `16_16_SINT`, `32_FLOAT`, `8_8_8_8_UNORM`,
//! `32_32_32_32_UINT`), RFC 0012 section 6.2's three worked `f16` cases, and
//! the rounding and clamping edges of the other classes.
//!
//! The expected bytes and VGPR bits come from `reference_*` below: exact `f64`
//! arithmetic and a search over the finite `f16` values, written from the RFC's
//! section 6 and sharing no code or constants with the emitter's integer
//! lowering. Stored bytes are exact on every device. Loads are exact on the
//! AMD devices; a CPU-type device may be one ULP off for `UNORM`/`SNORM` (the
//! `OpFDiv` allowance, RFC 0012 section 6.1), accepted only when the value
//! still converts back to the stored field.
//!
//! `cargo run --release --bin mubuf -- --tbuffer [--device N] [--validation]`

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::context::{Context, SubgroupOps};
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

mod vkhost;
pub(crate) use vkhost::run as run_vkhost;

const FILL: u8 = 0xA5;
const SLOT_BYTES: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// One row: a format code from RFC 0012 section 7.1 and the source VGPR bits.
struct Row {
    name: &'static str,
    code: u32,
    class: Class,
    bits: u32,
    comps: usize,
    source: [u32; 4],
}

const fn row(
    name: &'static str,
    code: u32,
    class: Class,
    bits: u32,
    comps: usize,
    source: [u32; 4],
) -> Row {
    Row {
        name,
        code,
        class,
        bits,
        comps,
        source,
    }
}

/// `f32` bits: 0.5, -0.5, 2.0, 1.0, 0.25, pi.
const HALF: u32 = 0x3F00_0000;
const NEG_HALF: u32 = 0xBF00_0000;
const TWO: u32 = 0x4000_0000;
const ONE: u32 = 0x3F80_0000;
const PI: u32 = 0x4049_0FDB;

fn rows() -> Vec<Row> {
    use Class::*;
    vec![
        row("8_UNORM", 1, Unorm, 8, 1, [HALF, 0, 0, 0]),
        row("8_SNORM", 2, Snorm, 8, 1, [NEG_HALF, 0, 0, 0]),
        row("8_8_UINT", 18, Uint, 8, 2, [300, 7, 0, 0]),
        row("16_FLOAT", 13, Float, 16, 1, [PI, 0, 0, 0]),
        row(
            "16_16_SINT",
            28,
            Sint,
            16,
            2,
            [(-40_000i32) as u32, 5, 0, 0],
        ),
        row("32_FLOAT", 22, Float, 32, 1, [PI, 0, 0, 0]),
        row("8_8_8_8_UNORM", 56, Unorm, 8, 4, [ONE, 0, HALF, TWO]),
        row(
            "32_32_32_32_UINT",
            75,
            Uint,
            32,
            4,
            [1, 0xFFFF_FFFF, 0x8000_0000, 0x1234_5678],
        ),
        // Section 6.2's worked cases: round toward zero, not to nearest even.
        row("16_FLOAT 6.2 a", 13, Float, 16, 1, [0x3F80_1001, 0, 0, 0]),
        row("16_FLOAT 6.2 b", 13, Float, 16, 1, [0x477F_F000, 0, 0, 0]),
        row("16_FLOAT 6.2 c", 13, Float, 16, 1, [ONE, 0, 0, 0]),
        // The nearest f32 to a 16-bit UNORM tie (1.5 / 65535), then a source below
        // -1 and a NaN for a 16-bit SNORM pair.
        row(
            "16_UNORM tie",
            7,
            Unorm,
            16,
            1,
            [(3.0f32 / 131_070.0).to_bits(), 0, 0, 0],
        ),
        row(
            "16_16_SNORM edges",
            24,
            Snorm,
            16,
            2,
            [0xC000_0000, 0x7FC0_0000, 0, 0],
        ),
        // Scaled classes: round to nearest even, clamp to the field.
        row(
            "16_16_USCALED",
            25,
            Uscaled,
            16,
            2,
            [0x4020_0000, 0x4789_B000, 0, 0],
        ),
        row(
            "8_8_8_8_SSCALED",
            59,
            Sscaled,
            8,
            4,
            [0x4020_0000, 0xC020_0000, 0x4348_0000, 0xC348_0000],
        ),
    ]
}

// --- RFC 0012 section 6, written independently of the emitter ---------------

fn mask(bits: u32) -> u32 {
    if bits == 32 {
        u32::MAX
    } else {
        (1 << bits) - 1
    }
}

fn sign_extend(field: u32, bits: u32) -> i32 {
    if bits == 32 {
        field as i32
    } else {
        ((field << (32 - bits)) as i32) >> (32 - bits)
    }
}

/// The value of finite non-negative `f16` bits.
fn f16_value(half: u32) -> f64 {
    let (exponent, fraction) = ((half >> 10) & 31, half & 0x3FF);
    if exponent == 0 {
        f64::from(fraction) * 2f64.powi(-24)
    } else {
        f64::from(1024 + fraction) * 2f64.powi(exponent as i32 - 25)
    }
}

/// `f32` bits to `f16` bits rounding toward zero: the largest finite `f16`
/// whose magnitude does not exceed the source's.
fn f16_toward_zero(source: u32) -> u32 {
    let x = f32::from_bits(source);
    let sign = (source >> 16) & 0x8000;
    if x.is_nan() {
        return 0x7E00;
    }
    if x.is_infinite() {
        return sign | 0x7C00;
    }
    let magnitude = f64::from(x).abs();
    let (mut low, mut high) = (0u32, 0x7BFFu32);
    while low < high {
        let mid = (low + high).div_ceil(2);
        if f16_value(mid) <= magnitude {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    sign | low
}

/// Section 6.2: the field a source's 32 bits store as.
fn reference_store(class: Class, bits: u32, source: u32) -> u32 {
    let x = f32::from_bits(source);
    match class {
        Class::Unorm => {
            if x.is_nan() {
                return 0;
            }
            (f64::from(x).clamp(0.0, 1.0) * f64::from(mask(bits)) + 0.5).floor() as u32
        }
        Class::Snorm => {
            if x.is_nan() {
                return 0;
            }
            let scaled = f64::from(x).clamp(-1.0, 1.0) * f64::from((1u32 << (bits - 1)) - 1);
            let rounded = if scaled >= 0.0 {
                (scaled + 0.5).floor()
            } else {
                (scaled - 0.5).ceil()
            };
            (rounded as i32 as u32) & mask(bits)
        }
        Class::Uscaled | Class::Sscaled => {
            if x.is_nan() {
                return 0;
            }
            let (low, high) = if class == Class::Uscaled {
                (0.0, f64::from(mask(bits)))
            } else {
                (
                    -f64::from(1u32 << (bits - 1)),
                    f64::from((1u32 << (bits - 1)) - 1),
                )
            };
            (f64::from(x).clamp(low, high).round_ties_even() as i32 as u32) & mask(bits)
        }
        Class::Uint => source.min(mask(bits)),
        Class::Sint if bits == 32 => source,
        Class::Sint => {
            let high = (1i64 << (bits - 1)) - 1;
            (i64::from(source as i32).clamp(-high - 1, high) as u32) & mask(bits)
        }
        Class::Float if bits == 32 => source,
        Class::Float => f16_toward_zero(source),
    }
}

/// Section 6.1: the VGPR bits a raw field loads as.
fn reference_load(class: Class, bits: u32, field: u32) -> u32 {
    let signed = sign_extend(field, bits);
    match class {
        Class::Unorm => ((f64::from(field) / f64::from(mask(bits))) as f32).to_bits(),
        Class::Snorm => {
            let top = f64::from((1u32 << (bits - 1)) - 1);
            let quotient = (f64::from(signed) / top) as f32;
            quotient.max(-1.0).to_bits()
        }
        Class::Uscaled => (field as f32).to_bits(),
        Class::Sscaled => (signed as f32).to_bits(),
        Class::Uint => field,
        Class::Sint => signed as u32,
        Class::Float if bits == 32 => field,
        Class::Float => {
            let sign = (field >> 15) << 31;
            if (field >> 10) & 31 == 31 {
                sign | if field & 0x3FF == 0 {
                    0x7F80_0000
                } else {
                    0x7FC0_0000
                }
            } else {
                sign | (f16_value(field & 0x7FFF) as f32).to_bits()
            }
        }
    }
}

/// The texel bytes of `fields`, `bits` wide each, packed little endian.
fn texel_bytes(bits: u32, fields: &[u32]) -> Vec<u8> {
    let mut bytes = vec![0u8; (bits as usize * fields.len()).div_ceil(8)];
    for (i, field) in fields.iter().enumerate() {
        for bit in 0..bits {
            let at = i as u32 * bits + bit;
            if field >> bit & 1 != 0 {
                bytes[(at / 8) as usize] |= 1 << (at % 8);
            }
        }
    }
    bytes
}

struct Expected {
    fields: Vec<u32>,
    loads: Vec<u32>,
    table: Vec<u8>,
}

fn expected(rows: &[Row]) -> Expected {
    let mut table = vec![FILL; rows.len() * SLOT_BYTES];
    let (mut fields, mut loads) = (Vec::new(), Vec::new());
    for (index, row) in rows.iter().enumerate() {
        let stored: Vec<u32> = (0..row.comps)
            .map(|i| reference_store(row.class, row.bits, row.source[i]))
            .collect();
        let bytes = texel_bytes(row.bits, &stored);
        table[index * SLOT_BYTES..index * SLOT_BYTES + bytes.len()].copy_from_slice(&bytes);
        for field in stored {
            fields.push(field);
            loads.push(reference_load(row.class, row.bits, field));
        }
    }
    Expected {
        fields,
        loads,
        table,
    }
}

// --- the program ------------------------------------------------------------

/// `v_mov_b32 v<dst>, literal`.
fn v_mov_literal(dst: u32, value: u32) -> [u32; 2] {
    [0x7E00_02FF | dst << 17, value]
}

/// An MTBUF word pair: `op` 0..=3 loads x..xyzw, 4..=7 stores them; the
/// descriptor is `s[base..base+4]`, `offen` is set and `soffset` is null.
fn tbuffer(op: u32, format: u32, vdata: u32, vaddr: u32, base: u32) -> [u32; 2] {
    [
        0xE800_0000 | format << 19 | (op & 7) << 16 | 1 << 12,
        u32::from(gfx10_spv::gfx10::NULL) << 24
            | (op >> 3 & 1) << 21
            | (base / 4) << 16
            | vdata << 8
            | vaddr,
    ]
}

/// `global_store_dword v0, v<data>, s[2:3] offset:<offset>`.
fn global_store(data: u32, offset: u32) -> [u32; 2] {
    [0xDC70_8000 | offset, 0x0002_0000 | data << 8]
}

fn program(rows: &[Row]) -> Vec<u32> {
    let mut words = vec![
        0xF408_0200u32, // s_load_dwordx4 s[8:11], s[0:1], null offset:0
        0xFA00_0000,
        0x7E00_0280, // v_mov_b32 v0, 0
    ];
    for (index, row) in rows.iter().enumerate() {
        let comps = row.comps as u32;
        words.extend(v_mov_literal(1, (index * SLOT_BYTES) as u32));
        for i in 0..comps {
            words.extend(v_mov_literal(10 + i, row.source[i as usize]));
        }
        words.extend(tbuffer(4 + comps - 1, row.code, 10, 1, 8));
        words.extend(tbuffer(comps - 1, row.code, 20, 1, 8));
        for i in 0..comps {
            words.extend(global_store(20 + i, (index * SLOT_BYTES) as u32 + 4 * i));
        }
    }
    words.push(0xBF81_0000); // s_endpgm
    words
}

/// One ULP between two `f32` bit patterns of equal sign.
fn within_one_ulp(got: u32, want: u32) -> bool {
    got.abs_diff(want) <= 1 && got >> 31 == want >> 31
}

pub fn run(context: &Context) -> Result<()> {
    let device = &context.device;
    let software = unsafe { context.instance.get_physical_device_properties(context.pd) }
        .device_type
        == vk::PhysicalDeviceType::CPU;
    let rows = rows();
    let want = expected(&rows);
    let table_bytes = rows.len() * SLOT_BYTES;
    let load_words = rows.len() * 4;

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
        table_bytes as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let descriptor =
        allocator.create_buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryKind::Upload)?;
    let output = allocator.create_buffer(
        load_words as u64 * 4,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        (load_words * 4 + table_bytes) as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    unsafe { table.allocation.write(&vec![FILL; table_bytes]) }
        .ok_or_else(|| anyhow!("table buffer is not mapped"))?;
    // A raw V# (stride 0) over the table; the format field of word 3 is not
    // read by a `tbuffer_*` access, which carries its own.
    let v_sharp = [
        table.address as u32,
        ((table.address >> 32) as u32) & 0xFFFF,
        table_bytes as u32,
        0,
    ];
    let bytes: Vec<u8> = v_sharp.iter().flat_map(|word| word.to_ne_bytes()).collect();
    unsafe { descriptor.allocation.write(&bytes) }
        .ok_or_else(|| anyhow!("descriptor buffer is not mapped"))?;

    let words = program(&rows);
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
            &[vk::BufferCopy::default().size(load_words as u64 * 4)],
        );
        device.cmd_copy_buffer(
            cmd,
            table.buffer,
            readback.buffer,
            &[vk::BufferCopy::default()
                .dst_offset(load_words as u64 * 4)
                .size(table_bytes as u64)],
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

    let raw = unsafe { readback.allocation.read(load_words * 4 + table_bytes) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let loaded: Vec<u32> = raw[..load_words * 4]
        .chunks_exact(4)
        .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    let stored = &raw[load_words * 4..];

    // The raw table: exact bytes on every device, the 0xA5 fill intact next to
    // every texel.
    ensure!(
        stored == want.table.as_slice(),
        "mubuf --tbuffer stores wrote {stored:02x?}, expected {:02x?}",
        want.table
    );

    // The loaded components, row by row.
    let mut readback_line = Vec::new();
    let mut tolerated = 0usize;
    let mut next = 0usize;
    for (index, row) in rows.iter().enumerate() {
        for i in 0..row.comps {
            let got = loaded[index * 4 + i];
            let exact = want.loads[next];
            if got != exact {
                let normalised = matches!(row.class, Class::Unorm | Class::Snorm);
                let round_trips = reference_store(row.class, row.bits, got) == want.fields[next];
                if software && normalised && within_one_ulp(got, exact) && round_trips {
                    tolerated += 1;
                } else {
                    return Err(anyhow!(
                        "mubuf --tbuffer row {} ({}) component {i} loaded {got:#010x}, expected {exact:#010x} from field {:#x}",
                        index,
                        row.name,
                        want.fields[next]
                    ));
                }
            }
            next += 1;
        }
        let shown: Vec<String> = loaded[index * 4..index * 4 + row.comps]
            .iter()
            .map(|bits| format!("{bits:#010x}"))
            .collect();
        readback_line.push(format!(
            "{} stored {:02x?} loaded [{}]",
            row.name,
            &stored[index * SLOT_BYTES
                ..index * SLOT_BYTES + (row.bits as usize * row.comps).div_ceil(8)],
            shown.join(", ")
        ));
    }

    println!(
        "device: {} | mubuf --tbuffer {} rows, {} loaded components ({tolerated} within 1 ulp on a CPU device) | {} | timeline value {value}",
        context.name,
        rows.len(),
        next,
        readback_line.join(" ; ")
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(descriptor);
    allocator.destroy_buffer(table);

    run_runtime_format(context, &allocator, &mut frames, software)?;

    frames.destroy(device);
    Ok(())
}

/// `buffer_{load,store}_format_*` encoding (MUBUF word pair).
fn mubuf_format(op: u32, vdata: u32, vaddr: u32, base: u32, offen: bool, idxen: bool) -> [u32; 2] {
    [
        0xE000_0000 | (op << 18) | (u32::from(idxen) << 13) | (u32::from(offen) << 12),
        u32::from(gfx10_spv::gfx10::NULL) << 24 | ((base / 4) << 16) | (vdata << 8) | vaddr,
    ]
}

/// `s_load_dwordx4 s[dst..dst+4], s[0:1], null offset:<off>`.
fn s_load_x4(dst: u32, offset: u32) -> [u32; 2] {
    [0xF408_0000 | (dst << 6), 0xFA00_0000 | offset]
}

fn runtime_matrix_program() -> Vec<u32> {
    let mut words = vec![0x7E00_0280u32]; // v0 = 0 (global store base)
    let load_desc_and_addr = |words: &mut Vec<u32>, desc_index: u32, byte_off: u32| {
        words.extend(s_load_x4(8, desc_index * 16));
        // Clear ADD_TID_ENABLE (bit 23) so the matrix shader needs no subgroup width.
        words.extend([0x870B_FF0B, 0xFF7F_FFFF]); // s_and_b32 s11, s11, 0xFF7F_FFFF
        words.extend(v_mov_literal(1, byte_off));
    };

    // 0..3: packed codes 36 (xyz), 43 (xyz), 50 (xyzw), 44 (xyzw)
    let packed_cases: [(u32, u32, [u32; 4]); 4] = [
        (0, 3, [0x3FC0_0000, 0x3E80_0000, 0x4080_0000, 0]), // 36: 1.5, 0.25, 4.0
        (1, 3, [0x4080_0000, 0x3F00_0000, 0x3FA0_0000, 0]), // 43: 4.0, 0.5, 1.25
        (2, 4, [ONE, HALF, 0, ONE]),                        // 50: 1.0, 0.5, 0.0, 1.0
        (3, 4, [ONE, HALF, 0x3E80_0000, 0]),                // 44: 1.0, 0.5, 0.25, 0.0
    ];
    for (idx, comps, src) in packed_cases {
        load_desc_and_addr(&mut words, idx, idx * 16);
        for i in 0..comps {
            words.extend(v_mov_literal(10 + i, src[i as usize]));
        }
        words.extend(mubuf_format(4 + comps - 1, 10, 1, 8, true, false));
        words.extend(mubuf_format(comps - 1, 20, 1, 8, true, false));
        for i in 0..comps {
            words.extend(global_store(20 + i, idx * 16 + 4 * i));
        }
    }

    // 4: store with identity V#4 (8_8_8_8_UNORM), load with BGRA DST_SEL V#5 -> out[4*16..]
    load_desc_and_addr(&mut words, 4, 4 * 16);
    for (i, &val) in [ONE, HALF, 0x3E80_0000, 0].iter().enumerate() {
        words.extend(v_mov_literal(10 + i as u32, val));
    }
    words.extend(mubuf_format(7, 10, 1, 8, true, false)); // store xyzw
    load_desc_and_addr(&mut words, 5, 4 * 16);
    words.extend(mubuf_format(3, 20, 1, 8, true, false)); // load xyzw (BGRA)
    for i in 0..4 {
        words.extend(global_store(20 + i, 4 * 16 + 4 * i));
    }

    // 5: d16 format store xyzw (V#6: 16_16_16_16_FLOAT) + load d16_xyz keeping v21[31:16] = 0xCAFE
    load_desc_and_addr(&mut words, 6, 5 * 16);
    words.extend(v_mov_literal(10, 0x4000_3C00)); // 1.0h, 2.0h
    words.extend(v_mov_literal(11, 0xC400_4200)); // 3.0h, -4.0h
    words.extend(mubuf_format(0x87, 10, 1, 8, true, false)); // buffer_store_format_d16_xyzw
    words.extend(v_mov_literal(20, 0x1111_2222));
    words.extend(v_mov_literal(21, 0xCAFE_3333));
    words.extend(mubuf_format(0x82, 20, 1, 8, true, false)); // buffer_load_format_d16_xyz
    words.extend(global_store(20, 5 * 16));
    words.extend(global_store(21, 5 * 16 + 4));

    // 6: d16_hi_x format store + load (V#7: 16_FLOAT) + subword d16_hi store/load (slot 6)
    load_desc_and_addr(&mut words, 7, 6 * 16);
    words.extend(v_mov_literal(10, 0x4400_FFFF)); // 4.0h in high half
    words.extend(mubuf_format(0x27, 10, 1, 8, true, false)); // buffer_store_format_d16_hi_x
    words.extend(v_mov_literal(20, 0x0000_1234));
    words.extend(mubuf_format(0x26, 20, 1, 8, true, false)); // buffer_load_format_d16_hi_x
    words.extend(global_store(20, 6 * 16));
    // Subword: store short_d16_hi 0xABCD at byte offset 6*16 + 8, load ubyte_d16_hi at +9
    words.extend(v_mov_literal(1, 6 * 16 + 8));
    words.extend(v_mov_literal(10, 0xABCD_FFFF));
    words.extend(mubuf_format(0x1B, 10, 1, 8, true, false)); // buffer_store_short_d16_hi
    words.extend(v_mov_literal(1, 6 * 16 + 9));
    words.extend(v_mov_literal(20, 0x0000_5678));
    words.extend(mubuf_format(0x21, 20, 1, 8, true, false)); // buffer_load_ubyte_d16_hi
    words.extend(global_store(20, 6 * 16 + 4));

    // 7: Swizzled store + load (V#8: stride=16, SWIZZLE_ENABLE=1, INDEX_STRIDE=0 -> 8)
    // vindex=9, voffset=4 -> byte offset 164 inside swizzle region
    words.extend(s_load_x4(8, 8 * 16));
    words.extend([0x870B_FF0B, 0xFF7F_FFFF]);
    words.extend(v_mov_literal(1, 9));
    words.extend(v_mov_literal(2, 4));
    words.extend(v_mov_literal(10, 0xCAFE_BABE));
    words.extend(mubuf_format(4, 10, 1, 8, true, true)); // store_format_x idxen offen
    words.extend(mubuf_format(0, 20, 1, 8, true, true)); // load_format_x idxen offen
    words.extend(global_store(20, 7 * 16));

    // 8..10: OOB SEL_1 (V#9), Unbound FORMAT==0 (V#10), Unbound TYPE!=0 (V#11)
    for (row_idx, desc_idx) in [(8u32, 9u32), (9, 10), (10, 11)] {
        load_desc_and_addr(&mut words, desc_idx, 0);
        words.extend(mubuf_format(3, 20, 1, 8, true, false)); // load_format_xyzw
        for i in 0..4 {
            words.extend(global_store(20 + i, row_idx * 16 + 4 * i));
        }
    }

    // 11: Unbound FORMAT==0 store (V#10 -> slot 11, must drop);
    // 12: Dynamic BGRA DST_SEL store (V#12 -> slot 12, must write [3, 2, 1, 4]).
    for (slot_idx, desc_idx) in [(11u32, 10u32), (12, 12)] {
        load_desc_and_addr(&mut words, desc_idx, slot_idx * 16);
        for i in 0..4 {
            words.extend(v_mov_literal(10 + i, 1 + i));
        }
        words.extend(mubuf_format(7, 10, 1, 8, true, false)); // store_format_xyzw
    }

    words.push(0xBF81_0000);
    words
}

fn runtime_add_tid_program() -> Vec<u32> {
    vec![
        0xF408_0200, // s_load_dwordx4 s[8:11], s[0:1], null
        0xFA00_0000,
        0x7E02_0280, // v_mov_b32 v1, 0
        0x4A04_00FF, // v_add_nc_u32 v2, 100, v0
        100,
        mubuf_format(4, 2, 1, 8, false, true)[0], // buffer_store_format_x idxen
        mubuf_format(4, 2, 1, 8, false, true)[1],
        mubuf_format(0, 3, 1, 8, false, true)[0], // buffer_load_format_x idxen
        mubuf_format(0, 3, 1, 8, false, true)[1],
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0
        0xDC70_8000, // global_store_dword v4, v3, s[2:3]
        0x0002_0304,
        0xBF81_0000, // s_endpgm
    ]
}

fn run_runtime_format(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
    software: bool,
) -> Result<()> {
    let io_empty = gfx10_spv::io::Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let mat_words = runtime_matrix_program();
    let mat_code: Vec<u8> = mat_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mat_prog = gfx10_spv::ir::build(&mat_code, false, 1)?;
    let mat_spv = gfx10_spv::spirv::emit_compute(&mat_prog, &io_empty, 4, [1, 1, 1])?;

    let tid_words = runtime_add_tid_program();
    let tid_code: Vec<u8> = tid_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tid_prog = gfx10_spv::ir::build(&tid_code, false, 1)?;
    let v0 = tid_prog
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .ok_or_else(|| anyhow!("missing v0 input"))?
        .1;
    let tid_io = gfx10_spv::io::Io {
        inputs: vec![(v0, gfx10_spv::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let tid_spv = gfx10_spv::spirv::emit_compute(&tid_prog, &tid_io, 4, [32, 1, 1])?;

    let tid_allowed = match tid_spv.required_subgroup_size {
        Some(size) => {
            let ops = SubgroupOps {
                ballot: tid_spv.uses_subgroup_ballot,
                shuffle: tid_spv.uses_subgroup_shuffle,
                arithmetic: tid_spv.uses_subgroup_arithmetic,
                vote: tid_spv.uses_subgroup_vote,
                broadcast_dynamic_id: false,
            };
            match context.require_compute_subgroup_size_ops(size, ops) {
                Ok(()) => true,
                Err(error) => {
                    println!("SKIPPED: mubuf --tbuffer ADD_TID_ENABLE: {error}");
                    false
                }
            }
        }
        None => true,
    };

    let device = &context.device;
    let table_bytes = 13 * SLOT_BYTES;
    let swiz_bytes = 256usize;
    let tid_bytes = 32 * 4usize;
    let out_words = 12 * 4 + 32;

    let table = allocator.create_buffer(
        table_bytes as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let swiz_buf = allocator.create_buffer(
        swiz_bytes as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let tid_buf = allocator.create_buffer(
        tid_bytes as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let descriptors = allocator.create_buffer(
        14 * 16,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        MemoryKind::Upload,
    )?;
    let output = allocator.create_buffer(
        out_words as u64 * 4,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        (out_words * 4 + table_bytes + swiz_bytes + tid_bytes) as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    unsafe { table.allocation.write(&vec![FILL; table_bytes]) }
        .ok_or_else(|| anyhow!("rt table is not mapped"))?;
    unsafe { swiz_buf.allocation.write(&vec![FILL; swiz_bytes]) }
        .ok_or_else(|| anyhow!("rt swiz_buf is not mapped"))?;
    unsafe { tid_buf.allocation.write(&vec![FILL; tid_bytes]) }
        .ok_or_else(|| anyhow!("rt tid_buf is not mapped"))?;

    let vsharp = |addr: u64, stride: u32, records: u32, w3: u32| -> [u32; 4] {
        [
            addr as u32,
            (((addr >> 32) as u32) & 0xFFFF) | (stride << 16),
            records,
            w3,
        ]
    };
    let sel_bgra = 6 | (5 << 3) | (4 << 6) | (7 << 9);
    let sel_01x1 = 0 | (1 << 3) | (4 << 6) | (1 << 9);
    let sel_1111 = 1 | (1 << 3) | (1 << 6) | (1 << 9);
    let descs: Vec<[u32; 4]> = vec![
        vsharp(table.address, 0, table_bytes as u32, (36 << 12) | 0xFAC), // 0: 10_11_11_FLOAT
        vsharp(table.address, 0, table_bytes as u32, (43 << 12) | 0xFAC), // 1: 11_11_10_FLOAT
        vsharp(table.address, 0, table_bytes as u32, (50 << 12) | 0xFAC), // 2: 2_10_10_10_UNORM
        vsharp(table.address, 0, table_bytes as u32, (44 << 12) | 0xFAC), // 3: 10_10_10_2_UNORM
        vsharp(table.address, 0, table_bytes as u32, (56 << 12) | 0xFAC), // 4: 8_8_8_8_UNORM
        vsharp(table.address, 0, table_bytes as u32, (56 << 12) | sel_bgra), // 5: 8_8_8_8_UNORM BGRA
        vsharp(table.address, 0, table_bytes as u32, (71 << 12) | 0xFAC),    // 6: 16_16_16_16_FLOAT
        vsharp(table.address, 0, table_bytes as u32, (13 << 12) | 0xFAC),    // 7: 16_FLOAT
        [
            swiz_buf.address as u32,
            (((swiz_buf.address >> 32) as u32) & 0xFFFF) | (16 << 16) | (1 << 31),
            16,
            (20 << 12) | 0xFAC,
        ], // 8: swizzled 32_UINT
        vsharp(table.address, 0, 0, (56 << 12) | sel_01x1),                  // 9: OOB SEL_1
        vsharp(table.address, 0, table_bytes as u32, sel_1111), // 10: FORMAT==0 unbound
        vsharp(
            table.address,
            0,
            table_bytes as u32,
            (3 << 30) | (56 << 12) | sel_1111,
        ), // 11: TYPE!=0 unbound
        vsharp(table.address, 0, table_bytes as u32, (60 << 12) | sel_bgra), // 12: BGRA store
        vsharp(tid_buf.address, 4, 32, (1 << 23) | (20 << 12) | 0xFAC), // 13: ADD_TID_ENABLE
    ];
    let desc_bytes: Vec<u8> = descs
        .iter()
        .flat_map(|d| d.iter().flat_map(|w| w.to_ne_bytes()))
        .collect();
    unsafe { descriptors.allocation.write(&desc_bytes) }
        .ok_or_else(|| anyhow!("rt descriptors not mapped"))?;

    let mat_pipe = ComputePipeline::new(
        context,
        None,
        &mat_spv.words,
        16,
        context.limits.max_push_constants_size,
        mat_spv.required_subgroup_size,
        mat_spv.lds_array_bytes,
        false,
    )?;
    let tid_pipe = if tid_allowed {
        Some(ComputePipeline::new(
            context,
            None,
            &tid_spv.words,
            16,
            context.limits.max_push_constants_size,
            tid_spv.required_subgroup_size,
            tid_spv.lds_array_bytes,
            false,
        )?)
    } else {
        None
    };

    let mut push_mat = [0u8; 16];
    push_mat[0..8].copy_from_slice(&descriptors.address.to_ne_bytes());
    push_mat[8..16].copy_from_slice(&output.address.to_ne_bytes());

    let mut push_tid = [0u8; 16];
    push_tid[0..8].copy_from_slice(&(descriptors.address + 13 * 16).to_ne_bytes());
    push_tid[8..16].copy_from_slice(&(output.address + 12 * 16).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    mat_pipe.bind_only(device, cmd, &push_mat)?;
    unsafe { device.cmd_dispatch(cmd, 1, 1, 1) };
    if let Some(ref tid_pipe) = tid_pipe {
        tid_pipe.bind_only(device, cmd, &push_tid)?;
        unsafe { device.cmd_dispatch(cmd, 1, 1, 1) };
    }
    unsafe {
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
            &[vk::BufferCopy::default().size(out_words as u64 * 4)],
        );
        device.cmd_copy_buffer(
            cmd,
            table.buffer,
            readback.buffer,
            &[vk::BufferCopy::default()
                .dst_offset(out_words as u64 * 4)
                .size(table_bytes as u64)],
        );
        device.cmd_copy_buffer(
            cmd,
            swiz_buf.buffer,
            readback.buffer,
            &[vk::BufferCopy::default()
                .dst_offset((out_words * 4 + table_bytes) as u64)
                .size(swiz_bytes as u64)],
        );
        device.cmd_copy_buffer(
            cmd,
            tid_buf.buffer,
            readback.buffer,
            &[vk::BufferCopy::default()
                .dst_offset((out_words * 4 + table_bytes + swiz_bytes) as u64)
                .size(tid_bytes as u64)],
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

    let total = out_words * 4 + table_bytes + swiz_bytes + tid_bytes;
    let raw = unsafe { readback.allocation.read(total) }
        .ok_or_else(|| anyhow!("rt readback not mapped"))?;
    let out: Vec<u32> = raw[..out_words * 4]
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let tbl = &raw[out_words * 4..out_words * 4 + table_bytes];
    let swiz = &raw[out_words * 4 + table_bytes..out_words * 4 + table_bytes + swiz_bytes];
    let tid = &raw[out_words * 4 + table_bytes + swiz_bytes..];

    // Row 0 (code 36: 10_11_11_FLOAT): 1.5 (0x3E0), 0.25 (0x340), 4.0 (0x220)
    // packed: 0x3E0 | (0x340 << 11) | (0x220 << 22) = 0x881A_03E0
    ensure!(
        &tbl[0..4] == &0x881A_03E0u32.to_le_bytes(),
        "code 36 store bytes {:02x?}",
        &tbl[0..4]
    );
    ensure!(
        out[0..3] == [0x3FC0_0000, 0x3E80_0000, 0x4080_0000],
        "code 36 load {:08x?}",
        &out[0..3]
    );
    // Row 1 (code 43: 11_11_10_FLOAT): 4.0 (0x220, 10b), 0.5 (0x380, 11b), 1.25 (0x3D0, 11b)
    // packed: 0x220 | (0x380 << 10) | (0x3D0 << 21) = 0x7A0E_0220
    ensure!(
        &tbl[16..20] == &0x7A0E_0220u32.to_le_bytes(),
        "code 43 store bytes {:02x?}",
        &tbl[16..20]
    );
    ensure!(
        out[4..7] == [0x4080_0000, 0x3F00_0000, 0x3FA0_0000],
        "code 43 load {:08x?}",
        &out[4..7]
    );
    // Row 2 (code 50: 2_10_10_10_UNORM): 1.0 (1023), 0.5 (512), 0.0 (0), 1.0 (3)
    ensure!(
        &tbl[32..36] == &0xC008_03FFu32.to_le_bytes(),
        "code 50 store bytes {:02x?}",
        &tbl[32..36]
    );
    let r2_fields = [1023u32, 512, 0, 3];
    let r2_bits = [10u32, 10, 10, 2];
    let r2_want = [ONE, reference_load(Class::Unorm, 10, 512), 0, ONE];
    for i in 0..4 {
        let got = out[8 + i];
        let ok = got == r2_want[i]
            || (within_one_ulp(got, r2_want[i])
                && reference_store(Class::Unorm, r2_bits[i], got) == r2_fields[i]);
        ensure!(
            ok,
            "code 50 load[{i}] = {got:#010x} want {:#010x}",
            r2_want[i]
        );
    }
    // Row 3 (code 44: 10_10_10_2_UNORM): 1.0 (3), 0.5 (512), 0.25 (256), 0.0 (0)
    ensure!(
        &tbl[48..52] == &0x0010_0803u32.to_le_bytes(),
        "code 44 store bytes {:02x?}",
        &tbl[48..52]
    );
    let r3_fields = [3u32, 512, 256, 0];
    let r3_bits = [2u32, 10, 10, 10];
    let r3_want = [
        ONE,
        reference_load(Class::Unorm, 10, 512),
        reference_load(Class::Unorm, 10, 256),
        0,
    ];
    for i in 0..4 {
        let got = out[12 + i];
        let ok = got == r3_want[i]
            || (within_one_ulp(got, r3_want[i])
                && reference_store(Class::Unorm, r3_bits[i], got) == r3_fields[i]);
        ensure!(
            ok,
            "code 44 load[{i}] = {got:#010x} want {:#010x}",
            r3_want[i]
        );
    }
    // Row 4: 8_8_8_8_UNORM BGRA DST_SEL load
    ensure!(
        &tbl[64..68] == &[255, 128, 64, 0],
        "row 4 store {:02x?}",
        &tbl[64..68]
    );
    let r4_want = [
        reference_load(Class::Unorm, 8, 64),
        reference_load(Class::Unorm, 8, 128),
        ONE,
        0,
    ];
    for i in 0..4 {
        let ok = out[16 + i] == r4_want[i] || (software && within_one_ulp(out[16 + i], r4_want[i]));
        ensure!(ok, "row 4 BGRA load[{i}] = {:#010x}", out[16 + i]);
    }
    // Row 5: d16 format xyzw store + d16_xyz kept-half load
    ensure!(
        &tbl[80..88] == &[0x00, 0x3C, 0x00, 0x40, 0x00, 0x42, 0x00, 0xC4],
        "row 5 d16 store {:02x?}",
        &tbl[80..88]
    );
    ensure!(
        out[20] == 0x4000_3C00 && out[21] == 0xCAFE_4200,
        "row 5 d16_xyz kept half {:08x?}",
        &out[20..22]
    );
    // Row 6: d16_hi_x format + subword d16_hi
    ensure!(
        &tbl[96..98] == &[0x00, 0x44] && &tbl[104..106] == &[0xCD, 0xAB],
        "row 6 d16_hi store {:02x?}",
        &tbl[96..112]
    );
    ensure!(
        out[24] == 0x4400_1234 && out[25] == 0x00AB_5678,
        "row 6 d16_hi load {:08x?}",
        &out[24..26]
    );
    // Row 7: swizzled store + load at byte 164 (linear 148 untouched)
    ensure!(
        &swiz[164..168] == &0xCAFE_BABEu32.to_le_bytes()
            && &swiz[148..152] == &[FILL; 4]
            && out[28] == 0xCAFE_BABE,
        "row 7 swizzle out={:#010x} swiz[164]={:02x?}",
        out[28],
        &swiz[164..168]
    );
    // Row 8: OOB SEL_1
    ensure!(
        out[32..36] == [0, ONE, 0, ONE],
        "row 8 OOB {:08x?}",
        &out[32..36]
    );
    // Row 9 & 10: Unbound FORMAT==0 / TYPE!=0
    ensure!(
        out[36..40] == [0; 4],
        "row 9 unbound fmt0 {:08x?}",
        &out[36..40]
    );
    ensure!(
        out[40..44] == [0; 4],
        "row 10 unbound type {:08x?}",
        &out[40..44]
    );
    // Row 11: unbound store dropped; Row 12: dynamic BGRA DST_SEL store swizzles [1, 2, 3, 4] -> [3, 2, 1, 4]
    ensure!(
        &tbl[176..192] == &[FILL; 16],
        "row 11 unbound store {:02x?}",
        &tbl[176..192]
    );
    ensure!(
        &tbl[192..196] == &[3, 2, 1, 4],
        "row 12 BGRA store {:02x?}",
        &tbl[192..196]
    );
    // ADD_TID_ENABLE across 32 lanes (when device supports subgroup size 32)
    if tid_allowed {
        for l in 0..32usize {
            let got_buf =
                u32::from_ne_bytes([tid[4 * l], tid[4 * l + 1], tid[4 * l + 2], tid[4 * l + 3]]);
            let got_out = out[48 + l];
            let want = 100 + l as u32;
            ensure!(
                got_buf == want && got_out == want,
                "add_tid lane {l}: buf={got_buf} out={got_out} want={want}"
            );
        }
    }

    let tid_summary = if tid_allowed {
        "32 ADD_TID lanes"
    } else {
        "ADD_TID skipped"
    };
    println!(
        "device: {} | mubuf --tbuffer runtime-format: 12 matrix rows (incl. BGRA store [3,2,1,4]) + {tid_summary} (packed 36/43/50/44, BGRA swizzle, d16/hi_x/subword, swizzled=0x{:08x}, OOB/unbound exact) | timeline value {value}",
        context.name, out[28]
    );

    if let Some(tid_pipe) = tid_pipe {
        tid_pipe.destroy(device);
    }
    mat_pipe.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(descriptors);
    allocator.destroy_buffer(tid_buf);
    allocator.destroy_buffer(swiz_buf);
    allocator.destroy_buffer(table);
    Ok(())
}
