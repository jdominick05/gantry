//! The legacy multiply (`0.0 * anything` is `+0.0`) on the device, in the places where a
//! driver's compiler could simplify one writing of it into something else: a constant
//! operand, one that comes from `abs`, `neg` or a clamp, one that was compared with zero,
//! the same value twice, and a use that shows the sign of a zero.
//!
//! The guest program runs in both denormal modes of the translator. Where the device cannot
//! flush fp32 denormals (lavapipe), the hardware-mode module runs without its execution
//! mode and without the operand pairs that have a denormal: that still shows signs of zero,
//! NaN, infinity and constants, but not flushing.

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};
use gfx10_spv::spirv::{emit_compute_with_options, EmitOptions, F32DenormMode};

/// Operand pairs: every pair of these.
const VALUES: [u32; 26] = [
    0x7F80_0001,
    0xFF80_0001,
    0x0000_0000,
    0x8000_0000,
    0x3F80_0000,
    0xBF80_0000,
    0x4020_0000,
    0xC040_0000,
    0x7F80_0000,
    0xFF80_0000,
    0x7FC0_0000,
    0xFFC0_0000,
    0x0000_0001,
    0x8000_0001,
    0x007F_FFFF,
    0x807F_FFFF,
    0x0080_0000,
    0x8080_0000,
    0x7F7F_FFFF,
    0xFF7F_FFFF,
    0x1E3C_E508,
    0x9E3C_E508,
    0x60AD_78EC,
    0x3F00_0000,
    0x3EAA_AAAB,
    0x4049_0FDB,
];

/// What each result dword holds, in store order.
const NAMES: [&str; 22] = [
    "x * y",
    "x * 2.0",
    "x * -1.0",
    "x * 0.0",
    "x * -0.0",
    "x * 0.5",
    "|x| * y",
    "-x * y",
    "x * x",
    "x * copy of x",
    "x * register 2.0",
    "x * register -1.0",
    "x * register 0.0",
    "x * register -0.0",
    "1 / (x * y)",
    "x * max(|y|, 1)",
    "x == 0 ? 7 : x * y",
    "clamp(x) * y",
    "fma(x, y, 1.0)",
    "fma(x, 2.0, y)",
    "fma(x, x, y)",
    "fma(x, 0.0, y)",
];

const RESULTS: usize = NAMES.len();
/// The reciprocal may differ by its rounding.
const RECIPROCAL: usize = 14;
/// The first of the fused multiply-adds. The sign of a zero sum is not checked: the sum is
/// made without `SignedZeroInfNanPreserve`, and a compiler may drop an added zero.
const FIRST_FMA: usize = 18;
/// The first of the four registers the results are read from.
const FIRST_RESULT: u32 = 32;

/// The guest program: `s[0:1]` is the result address, `s2` and `s3` the operands. It runs
/// with `v1 = x`, `v2 = y`, and result `i` in `v[32 + i]`.
fn guest_words() -> Vec<u32> {
    const V: u32 = 256; // a VGPR in a 9-bit source field
    const ZERO: u32 = 128;
    const ONE: u32 = 242;
    const MINUS_ONE: u32 = 243;
    const TWO: u32 = 244;
    const LITERAL: u32 = 255;
    let out = |index: u32| FIRST_RESULT + index;
    let mov = |dst: u32, src: u32| 0x7E00_0200 | (dst << 17) | src;
    // v_mul_legacy_f32, VOP2.
    let mul = |dst: u32, src0: u32, vsrc1: u32| 0x0E00_0000 | (dst << 17) | (vsrc1 << 9) | src0;
    let vop3 = |op: u32, dst: u32| 0xD400_0000 | (op << 16) | dst;
    let srcs = |a: u32, b: u32, c: u32| a | (b << 9) | (c << 18);

    // v1 = x, v2 = y, v0 = 0 (the store offset).
    let mut words = vec![mov(1, 2), mov(2, 3), mov(0, ZERO)];
    words.extend([
        mul(out(0), V + 1, 2),
        mul(out(1), TWO, 1),
        mul(out(2), MINUS_ONE, 1),
        mul(out(3), ZERO, 1),
        mul(out(4), LITERAL, 1),
        0x8000_0000,
        mul(out(5), LITERAL, 1),
        0x3F00_0000,
    ]);
    // v_mul_legacy_f32 (VOP3) with abs on, then with neg on, the first source.
    words.extend([vop3(0x107, out(6)) | (1 << 8), srcs(V + 1, V + 2, 0)]);
    words.extend([vop3(0x107, out(7)), srcs(V + 1, V + 2, 0) | (1 << 29)]);
    words.extend([
        mul(out(8), V + 1, 1),
        mov(18, V + 1),
        mul(out(9), V + 1, 18),
    ]);
    for (index, constant) in [0x4000_0000, 0xBF80_0000, 0, 0x8000_0000]
        .into_iter()
        .enumerate()
    {
        words.extend([
            mov(18, LITERAL),
            constant,
            mul(out(10 + index as u32), V + 1, 18),
        ]);
    }
    // v_rcp_f32 of x * y.
    words.extend([mul(19, V + 1, 2), 0x7E00_5400 | (out(14) << 17) | (V + 19)]);
    // v_max_f32 v19, |v2|, 1.0
    words.extend([vop3(0x110, 19) | (1 << 8), srcs(V + 2, ONE, 0)]);
    words.push(mul(out(15), V + 1, 19));
    words.extend([
        mov(19, LITERAL),
        7.0f32.to_bits(),
        // v_cmp_eq_f32 vcc, 0.0, v1
        0x7C04_0000 | (1 << 9) | ZERO,
        mul(20, V + 1, 2),
        // v_cndmask_b32 out, v20, v19, vcc
        0x0200_0000 | (out(16) << 17) | (19 << 9) | (V + 20),
    ]);
    // v_add_f32 v19, v1, 0.0 with clamp.
    words.extend([vop3(0x103, 19) | (1 << 15), srcs(V + 1, ZERO, 0)]);
    words.push(mul(out(17), V + 19, 2));
    // v_fma_legacy_f32
    words.extend([vop3(0x140, out(18)), srcs(V + 1, V + 2, ONE)]);
    words.extend([vop3(0x140, out(19)), srcs(V + 1, TWO, V + 2)]);
    words.extend([vop3(0x140, out(20)), srcs(V + 1, V + 1, V + 2)]);
    words.extend([vop3(0x140, out(21)), srcs(V + 1, ZERO, V + 2)]);
    for index in 0..RESULTS as u32 {
        // global_store_dword v0, v[32 + index], s[0:1], offset
        words.extend([0xDC70_8000 | (4 * index), out(index) << 8]);
    }
    words.push(0xBF81_0000); // s_endpgm
    words
}

/// How a device may compute the `GLSL.std.450 Fma` of a fused multiply-add. The console
/// rounds once. Vulkan gives `fma()` the precision "Inherited from OpFMul followed by
/// OpFAdd", so a device may round the product first, and may then flush or keep a denormal
/// product.
#[derive(Clone, Copy, PartialEq)]
enum Rounding {
    Fused,
    Separate,
    SeparateFlushed,
}

const ROUNDINGS: [Rounding; 3] = [
    Rounding::Fused,
    Rounding::Separate,
    Rounding::SeparateFlushed,
];

/// The results the guest gives when the legacy multiply flushes if `legacy` and the other
/// float instructions flush if `mode`.
fn expected(x: u32, y: u32, legacy: bool, mode: bool, rounding: Rounding) -> [u32; RESULTS] {
    let flush_if = |on: bool, v: f32| {
        if on && v != 0.0 && v.abs() < f32::MIN_POSITIVE {
            0.0f32.copysign(v)
        } else {
            v
        }
    };
    let mul = |a: f32, b: f32| {
        let (a, b) = (flush_if(legacy, a), flush_if(legacy, b));
        if a == 0.0 || b == 0.0 {
            0.0
        } else {
            flush_if(legacy, a * b)
        }
    };
    // A zero factor gives `+0.0 + c`.
    let fma = |a: f32, b: f32, c: f32| {
        let (a, b, c) = (
            flush_if(legacy, a),
            flush_if(legacy, b),
            flush_if(legacy, c),
        );
        if a == 0.0 || b == 0.0 {
            0.0 + c
        } else {
            let sum = match rounding {
                Rounding::Fused => a.mul_add(b, c),
                Rounding::Separate => a * b + c,
                Rounding::SeparateFlushed => flush_if(true, a * b) + c,
            };
            flush_if(legacy, sum)
        }
    };
    let (x, y) = (f32::from_bits(x), f32::from_bits(y));
    let magnitude = |v: f32| f32::from_bits(v.to_bits() & 0x7FFF_FFFF);
    let negated = |v: f32| f32::from_bits(v.to_bits() ^ 0x8000_0000);
    // A clamped NaN is zero.
    let clamped = (flush_if(mode, x) + 0.0).max(0.0).min(1.0);
    [
        mul(x, y),
        mul(x, 2.0),
        mul(x, -1.0),
        mul(x, 0.0),
        mul(x, -0.0),
        mul(x, 0.5),
        mul(magnitude(x), y),
        mul(negated(x), y),
        mul(x, x),
        mul(x, x),
        mul(x, 2.0),
        mul(x, -1.0),
        mul(x, 0.0),
        mul(x, -0.0),
        flush_if(legacy, 1.0 / mul(x, y)),
        mul(x, magnitude(y).max(1.0)),
        if flush_if(mode, x) == 0.0 {
            7.0
        } else {
            mul(x, y)
        },
        mul(clamped, y),
        fma(x, y, 1.0),
        fma(x, 2.0, y),
        fma(x, x, y),
        fma(x, 0.0, y),
    ]
    .map(f32::to_bits)
}

fn agrees(index: usize, want: u32, got: u32) -> bool {
    let value = f32::from_bits(want);
    if value.is_nan() {
        f32::from_bits(got).is_nan()
    } else if index >= FIRST_FMA && value == 0.0 {
        f32::from_bits(got) == 0.0
    } else if index == RECIPROCAL && value.is_finite() && value != 0.0 {
        want.abs_diff(got) <= 4
    } else {
        want == got
    }
}

fn is_denormal(bits: u32) -> bool {
    bits & 0x7F80_0000 == 0 && bits & 0x007F_FFFF != 0
}

/// `words` without `OpExecutionMode DenormFlushToZero` and its capability.
fn without_flush_mode(words: &[u32]) -> Vec<u32> {
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CAPABILITY: u32 = 17;
    const MODE_DENORM_FLUSH_TO_ZERO: u32 = 4460;
    const CAPABILITY_DENORM_FLUSH_TO_ZERO: u32 = 4465;
    let mut out = words[..5].to_vec();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let inst = &words[at..at + count];
        let dropped = match inst[0] & 0xFFFF {
            OP_EXECUTION_MODE => inst[2] == MODE_DENORM_FLUSH_TO_ZERO,
            OP_CAPABILITY => inst[1] == CAPABILITY_DENORM_FLUSH_TO_ZERO,
            _ => false,
        };
        if !dropped {
            out.extend_from_slice(inst);
        }
        at += count;
    }
    out
}

/// Dispatch `words` once per operand pair and return each pair's results.
fn dispatch_rows(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
    words: &[u32],
    rows: &[(u32, u32)],
) -> Result<Vec<u32>> {
    let device = &context.device;
    let row_bytes = (4 * RESULTS) as u64;
    let bytes = row_bytes * rows.len() as u64;
    let target = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let pipeline = ComputePipeline::new(
        context,
        None,
        words,
        16,
        context.limits.max_push_constants_size,
        None,
        0,
        false,
    )?;

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    for (row, &(x, y)) in rows.iter().enumerate() {
        let address = target.address + row as u64 * row_bytes;
        let mut push = [0u8; 16];
        for (slot, value) in
            push.chunks_exact_mut(4)
                .zip([address as u32, (address >> 32) as u32, x, y])
        {
            slot.copy_from_slice(&value.to_ne_bytes());
        }
        pipeline.bind_only(device, cmd, &push)?;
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
            target.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(bytes)],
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

    let out = unsafe { readback.allocation.read(bytes as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got = out
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    Ok(got)
}

/// Run the guest in both denormal modes and fail on any wrong result.
pub fn run(
    context: &Context,
    allocator: &Allocator,
    frames: &mut Frames,
    hw_ftz_supported: bool,
) -> Result<()> {
    let code: Vec<u8> = guest_words().iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 64)?;
    for (label, mode) in [
        ("Software", F32DenormMode::Software),
        ("HardwareFtz32", F32DenormMode::HardwareFtz32),
    ] {
        let options = EmitOptions::default().with_f32_denorm_mode(mode);
        let module =
            emit_compute_with_options(&program, &Default::default(), 4, [1, 1, 1], 0, options)?;
        let hardware = mode == F32DenormMode::HardwareFtz32;
        let stripped = hardware && !hw_ftz_supported;
        let words = if stripped {
            without_flush_mode(&module.words)
        } else {
            module.words.clone()
        };
        let rows: Vec<(u32, u32)> = VALUES
            .into_iter()
            .flat_map(|x| VALUES.into_iter().map(move |y| (x, y)))
            .filter(|&(x, y)| !stripped || !(is_denormal(x) || is_denormal(y)))
            .collect();
        let got = dispatch_rows(context, allocator, frames, &words, &rows)?;

        // Which instructions flush a denormal (legacy multiply, the others).
        let allowed: &[(bool, bool)] = match (hardware, stripped) {
            (true, false) => &[(true, true)],
            (false, _) => &[(true, true), (true, false)],
            (true, true) => &[(true, true), (true, false), (false, true), (false, false)],
        };
        let mut wrong = [0usize; RESULTS];
        let mut first = None;
        let mut unfused = 0usize;
        for (&(x, y), results) in rows.iter().zip(got.chunks_exact(RESULTS)) {
            // The fused results of every flush choice come first.
            let wants: Vec<_> = ROUNDINGS
                .iter()
                .flat_map(|&rounding| {
                    allowed
                        .iter()
                        .map(move |&(legacy, other)| expected(x, y, legacy, other, rounding))
                })
                .collect();
            for (index, &value) in results.iter().enumerate() {
                match wants
                    .iter()
                    .position(|want| agrees(index, want[index], value))
                {
                    Some(at) if at >= allowed.len() => unfused += 1,
                    Some(_) => {}
                    None => {
                        wrong[index] += 1;
                        first.get_or_insert((x, y, NAMES[index], value, wants[0][index]));
                    }
                }
            }
        }
        if let Some((x, y, name, value, want)) = first {
            let by_context: Vec<String> = NAMES
                .iter()
                .zip(wrong)
                .filter(|&(_, n)| n != 0)
                .map(|(name, n)| format!("{name}: {n}"))
                .collect();
            return Err(anyhow!(
                "legacy multiply ({label}): wrong results ({}), first {name} for x={x:#010x} \
                 y={y:#010x}: {value:#010x}, expected {want:#010x}",
                by_context.join(", ")
            ));
        }
        println!(
            "legacy multiply ({label}{}): {} operand pairs, {RESULTS} contexts, 0 wrong",
            if stripped {
                ", without the flush mode"
            } else {
                ""
            },
            rows.len()
        );
        println!(
            "fused multiply-adds ({label}): {unfused} results rounded the product first, \
             the others fused"
        );
    }
    Ok(())
}
