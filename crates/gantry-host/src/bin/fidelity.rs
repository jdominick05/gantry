//! Fidelity: denormal flush, unfused mad and revolution reduction.
//!
//! The console program stores one dword per case and every dword is compared
//! by its exact bits:
//! - `v_mul_legacy_f32` flushes a denormal operand and a denormal result to
//!   signed zero, so `0x00000001 * 2.0`, `min_normal * 0.5` and
//!   `-min_normal * 0.5` give `0`, `0` and `0x80000000`;
//! - `v_mac_f32`, `v_mad_f32` and `v_mad_legacy_f32` flush too (a denormal
//!   product with a zero accumulator is `0`, a denormal accumulator is `0`
//!   before the add), all are unfused (`(1 + 2^-23) * (1 - 2^-23) - 1` is `0`
//!   because the product rounds to `1.0` first, where a fused Fma would keep
//!   `-2^-46`), and `v_mad_legacy_f32` applies legacy `0 * anything = +0.0`
//!   with VOP3 `abs`/`neg`/`omod`/`clamp`;
//! - `v_sin_f32`/`v_cos_f32` reduce the revolution count to a quadrant before
//!   scaling, so a huge finite value is zero revolutions, an exact quarter or
//!   half turn evaluates the transcendental at zero, and `sin(-MaxFloat)`,
//!   `cos(-MaxFloat)`, `sin(0.5)`, `cos(0.5)`, ... come out exact. A tiny
//!   negative operand (`-2^-26`), whose `fract` rounds to the last ulp of
//!   `[0, 1)`, is masked modulo 4 so it cannot select a wrong quadrant: the
//!   result is 0 or 1 within the 2^-11 bound, not -1 or 0.
//!
//! `cargo run --release --bin fidelity -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

/// The dwords in store order (byte offset = 4 * index).
const EXPECTED: [(&str, u32); 36] = [
    ("mul_legacy denormal input", 0x0000_0000),
    ("mul_legacy denormal result", 0x0000_0000),
    ("mul_legacy -denormal result", 0x8000_0000),
    ("mac denormal product", 0x0000_0000),
    ("mac denormal accumulator", 0x3F80_0000),
    ("mac unfused", 0x0000_0000),
    ("mad denormal product", 0x0000_0000),
    ("mad -denormal product", 0x8000_0000),
    ("mad unfused", 0x0000_0000),
    ("mul_legacy normal", 0x4100_0000),
    ("mad normal", 0x4120_0000),
    ("sin(+MaxFloat)", 0x0000_0000),
    ("cos(+MaxFloat)", 0x3F80_0000),
    ("sin(-MaxFloat)", 0x0000_0000),
    ("cos(-MaxFloat)", 0x3F80_0000),
    ("sin(0.5)", 0x0000_0000),
    ("cos(0.5)", 0xBF80_0000),
    ("sin(-0.5)", 0x0000_0000),
    ("cos(-0.5)", 0xBF80_0000),
    ("sin(0.25)", 0x3F80_0000),
    ("cos(0.25)", 0x0000_0000),
    ("sin(-0.25)", 0xBF80_0000),
    ("cos(-0.25)", 0x0000_0000),
    ("sin(1.5)", 0x0000_0000),
    ("cos(1.5)", 0xBF80_0000),
    ("sin(-1.5)", 0x0000_0000),
    ("cos(-1.5)", 0xBF80_0000),
    ("sin(-2^-26)", 0x0000_0000),
    ("cos(-2^-26)", 0x3F80_0000),
    ("mad_legacy -0*inf + -0", 0x0000_0000),
    ("mad_legacy -0*NaN + -0", 0x0000_0000),
    ("mad_legacy -0*2 + -0", 0x0000_0000),
    ("mad_legacy -min_normal*0.5 + -0", 0x8000_0000),
    ("mad_legacy unfused", 0x0000_0000),
    ("mad_legacy abs/neg/div2/clamp", 0x3F40_0000),
    ("mad_legacy NaN clamp", 0x0000_0000),
];

const BYTES: u64 = 4 * EXPECTED.len() as u64;

/// Vulkan's absolute bound for GLSL `Sin`/`Cos`. Every case is exact except
/// the tiny-negative operand, whose `fract` lands in the last ulp below 1
/// and whose reduced angle can only be as accurate as the device's
/// transcendental; 2^-11 is the bound that applies there.
const SIN_COS_ERROR: f32 = 1.0 / 2048.0;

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

    let zeros = allocator.create_buffer(
        BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let target = allocator.create_buffer(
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
    unsafe { zeros.allocation.write(&[0u8; BYTES as usize]) }
        .ok_or_else(|| anyhow!("zero buffer is not mapped"))?;

    let words = [
        // 0: v_mul_legacy_f32 flushes a denormal input: 2^-149 * 2.0 = 0.
        0x7E02_02FFu32, // v_mov_b32 v1, lit(0x00000001)
        0x0000_0001,
        0x7E04_02F4, // v_mov_b32 v2, 2.0
        0x0E00_0501, // v_mul_legacy_f32 v0, v1, v2
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 1: a denormal result: min_normal * 0.5 flushes to +0.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x00800000)
        0x0080_0000,
        0x7E04_02FF, // v_mov_b32 v2, lit(0x3f000000) (0.5)
        0x3F00_0000,
        0x0E00_0501, // v_mul_legacy_f32 v0, v1, v2
        0x7E0A_0284, // v_mov_b32 v5, 4
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 2: the flush keeps the sign: -min_normal * 0.5 is -0.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x80800000)
        0x8080_0000,
        0x7E04_02FF, // v_mov_b32 v2, lit(0x3f000000)
        0x3F00_0000,
        0x0E00_0501, // v_mul_legacy_f32 v0, v1, v2
        0x7E0A_0288, // v_mov_b32 v5, 8
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 3: v_mac_f32 flushes a denormal product (min_normal * 0.5) and a
        // zero accumulator: 0 + 0 is +0.
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_02FF, // v_mov_b32 v1, lit(0x00800000)
        0x0080_0000,
        0x7E04_02FF, // v_mov_b32 v2, lit(0x3f000000)
        0x3F00_0000,
        0x3E00_0501, // v_mac_f32 v0, v1, v2
        0x7E0A_028C, // v_mov_b32 v5, 12
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 4: a denormal accumulator is flushed before the add: 1 * 1 + 0.
        0x7E00_02FF, // v_mov_b32 v0, lit(0x00000001)
        0x0000_0001,
        0x7E02_02FF, // v_mov_b32 v1, lit(0x3f800000) (1.0)
        0x3F80_0000,
        0x3E00_0301, // v_mac_f32 v0, v1, v1
        0x7E0A_0290, // v_mov_b32 v5, 16
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 5: unfused: (1 + 2^-23) * (1 - 2^-23) - 1. The exact product is
        // 1 - 2^-46, rounds to 1.0, and the sum is 0; a fused Fma keeps
        // -2^-46.
        0x7E00_02FF, // v_mov_b32 v0, lit(0xbf800000)
        0xBF80_0000,
        0x7E02_02FF, // v_mov_b32 v1, lit(0x3f800001)
        0x3F80_0001,
        0x7E04_02FF, // v_mov_b32 v2, lit(0x3f7fffff)
        0x3F7F_FFFF,
        0x3E00_0501, // v_mac_f32 v0, v1, v2
        0x7E0A_0294, // v_mov_b32 v5, 20
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 6: v_mad_f32 flushes a denormal product: min_normal * 0.5 + 0.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x00800000)
        0x0080_0000,
        0x7E04_02FF, // v_mov_b32 v2, lit(0x3f000000) (0.5)
        0x3F00_0000,
        0x7E06_02FF, // v_mov_b32 v3, lit(0x00000000)
        0x0000_0000,
        0xD541_0000, // v_mad_f32 v0, v1, v2, v3
        0x040E_0501,
        0x7E0A_0298, // v_mov_b32 v5, 24
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 7: the signed denormal product plus -0 is -0.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x80800000)
        0x8080_0000,
        0x7E04_02FF, // v_mov_b32 v2, lit(0x3f000000)
        0x3F00_0000,
        0x7E06_02FF, // v_mov_b32 v3, lit(0x80000000) (-0.0)
        0x8000_0000,
        0xD541_0000, // v_mad_f32 v0, v1, v2, v3
        0x040E_0501,
        0x7E0A_029C, // v_mov_b32 v5, 28
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 8: v_mad_f32 is unfused: the same product rounds to 1.0 first.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x3f800001)
        0x3F80_0001,
        0x7E04_02FF, // v_mov_b32 v2, lit(0x3f7fffff)
        0x3F7F_FFFF,
        0x7E06_02FF, // v_mov_b32 v3, lit(0xbf800000)
        0xBF80_0000,
        0xD541_0000, // v_mad_f32 v0, v1, v2, v3
        0x040E_0501,
        0x7E0A_02A0, // v_mov_b32 v5, 32
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 9: a normal product is untouched: 2.0 * 4.0 = 8.0.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x40800000) (4.0)
        0x4080_0000,
        0x0E00_02F4, // v_mul_legacy_f32 v0, 2.0, v1
        0x7E0A_02A4, // v_mov_b32 v5, 36
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 10: and a normal mad: 2.0 * 3.0 + 4.0 = 10.0.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x40000000)
        0x4000_0000,
        0x7E04_02FF, // v_mov_b32 v2, lit(0x40400000)
        0x4040_0000,
        0x7E06_02FF, // v_mov_b32 v3, lit(0x40800000)
        0x4080_0000,
        0xD541_0000, // v_mad_f32 v0, v1, v2, v3
        0x040E_0501,
        0x7E0A_02A8, // v_mov_b32 v5, 40
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 11/12: @ +MaxFloat: the reduction is exactly zero revolutions.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x7f7fffff)
        0x7F7F_FFFF,
        0x7E00_6B01, // v_sin_f32 v0, v1
        0x7E0A_02AC, // v_mov_b32 v5, 44
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        0x7E00_6D01, // v_cos_f32 v0, v1
        0x7E0A_02B0, // v_mov_b32 v5, 48
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 13/14: -MaxFloat reduces to zero as well.
        0x7E02_02FF, // v_mov_b32 v1, lit(0xff7fffff)
        0xFF7F_FFFF,
        0x7E00_6B01, // v_sin_f32 v0, v1
        0x7E0A_02B4, // v_mov_b32 v5, 52
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        0x7E00_6D01, // v_cos_f32 v0, v1
        0x7E0A_02B8, // v_mov_b32 v5, 56
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 15/16: +0.5 (inline constant 240) is the half turn.
        0x7E00_6AF0, // v_sin_f32 v0, 0.5
        0x7E0A_02BC, // v_mov_b32 v5, 60
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        0x7E00_6CF0, // v_cos_f32 v0, 0.5
        0x7E0A_02C0, // v_mov_b32 v5, 64
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 17/18: -0.5 (inline constant 241).
        0x7E00_6AF1, // v_sin_f32 v0, -0.5
        0x7E0A_02FF, // v_mov_b32 v5, lit(68)
        0x0000_0044,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        0x7E00_6CF1, // v_cos_f32 v0, -0.5
        0x7E0A_02FF, // v_mov_b32 v5, lit(72)
        0x0000_0048,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 19/20: +0.25 is the exact quarter turn.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x3e800000)
        0x3E80_0000,
        0x7E00_6B01, // v_sin_f32 v0, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(76)
        0x0000_004C,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        0x7E00_6D01, // v_cos_f32 v0, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(80)
        0x0000_0050,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 21/22: -0.25.
        0x7E02_02FF, // v_mov_b32 v1, lit(0xbe800000)
        0xBE80_0000,
        0x7E00_6B01, // v_sin_f32 v0, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(84)
        0x0000_0054,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        0x7E00_6D01, // v_cos_f32 v0, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(88)
        0x0000_0058,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 23/24: 1.5 is one and a half turns, the same half turn.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x3fc00000)
        0x3FC0_0000,
        0x7E00_6B01, // v_sin_f32 v0, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(92)
        0x0000_005C,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        0x7E00_6D01, // v_cos_f32 v0, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(96)
        0x0000_0060,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 25/26: -1.5.
        0x7E02_02FF, // v_mov_b32 v1, lit(0xbfc00000)
        0xBFC0_0000,
        0x7E00_6B01, // v_sin_f32 v0, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(100)
        0x0000_0064,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        0x7E00_6D01, // v_cos_f32 v0, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(104)
        0x0000_0068,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 27/28: -2^-26 rounds `fract` to 1.0; modulo 4 makes it zero
        // revolutions, so sin is 0 and cos is 1 instead of -1 and 0.
        0x7E02_02FF, // v_mov_b32 v1, lit(0xb2800000)
        0xB280_0000,
        0x7E00_6B01, // v_sin_f32 v0, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(108)
        0x0000_006C,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        0x7E00_6D01, // v_cos_f32 v0, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(112)
        0x0000_0070,
        0xDC70_8000, // global_store_dword v5, v0, s[0:1]
        0x0000_0005,
        // 29: v_mad_legacy_f32 (-0.0) * (+inf) + (-0.0) = +0.0.
        0x7E02_02FF, // v_mov_b32 v1, lit(-0.0)
        0x8000_0000,
        0x7E04_02FF, // v_mov_b32 v2, lit(+inf)
        0x7F80_0000,
        0x7E06_02FF, // v_mov_b32 v3, lit(-0.0)
        0x8000_0000,
        0xD540_0000, // v_mad_legacy_f32 v0, v1, v2, v3
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(116)
        0x0000_0074,
        0xDC70_8000,
        0x0000_0005,
        // 30: v_mad_legacy_f32 (-0.0) * qNaN + (-0.0) = +0.0.
        0x7E04_02FF, // v_mov_b32 v2, lit(qNaN)
        0x7FC0_0000,
        0xD540_0000, // v_mad_legacy_f32 v0, v1, v2, v3
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(120)
        0x0000_0078,
        0xDC70_8000,
        0x0000_0005,
        // 31: v_mad_legacy_f32 (-0.0) * 2.0 + (-0.0) = +0.0.
        0x7E04_02F4, // v_mov_b32 v2, 2.0
        0xD540_0000, // v_mad_legacy_f32 v0, v1, v2, v3
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(124)
        0x0000_007C,
        0xDC70_8000,
        0x0000_0005,
        // 32: v_mad_legacy_f32 (-min_normal) * 0.5 + (-0.0) = -0.0.
        0x7E02_02FF, // v_mov_b32 v1, lit(-min_normal)
        0x8080_0000,
        0x7E04_02F0, // v_mov_b32 v2, 0.5
        0xD540_0000, // v_mad_legacy_f32 v0, v1, v2, v3
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(128)
        0x0000_0080,
        0xDC70_8000,
        0x0000_0005,
        // 33: v_mad_legacy_f32 unfused: (1 + 2^-23) * (1 - 2^-23) - 1 = +0.0.
        0x7E02_02FF,
        0x3F80_0001,
        0x7E04_02FF,
        0x3F7F_FFFF,
        0x7E06_02FF,
        0xBF80_0000,
        0xD540_0000, // v_mad_legacy_f32 v0, v1, v2, v3
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(132)
        0x0000_0084,
        0xDC70_8000,
        0x0000_0005,
        // 34: v_mad_legacy_f32 v0, |v1|, -v2, v3 div:2 clamp:
        // |-1.5| * (-(-1.0)) + 0.0 = 1.5 -> * 0.5 = 0.75 (clamped [0, 1]).
        0x7E02_02FF,
        0xBFC0_0000, // -1.5
        0x7E04_02F3, // -1.0
        0x7E06_0280, // 0.0
        0xD540_8100, // abs=0b001, clamp=1
        0x5C0E_0501, // neg=0b010, omod=3 (div:2)
        0x7E0A_02FF, // v_mov_b32 v5, lit(136)
        0x0000_0088,
        0xDC70_8000,
        0x0000_0005,
        // 35: v_mad_legacy_f32 v0, 1.0, qNaN, 0.0 clamp = +0.0.
        0x7E02_02F2, // 1.0
        0x7E04_02FF,
        0x7FC0_0000, // qNaN
        0xD540_8000, // clamp=1
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(140)
        0x0000_008C,
        0xDC70_8000,
        0x0000_0005,
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 8)?;
    let io = gfx10_spv::io::Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 2, [1, 1, 1])?;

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
            &[vk::BufferCopy::default().size(BYTES)],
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
    if got.len() != EXPECTED.len() {
        return Err(anyhow!(
            "fidelity read back {} dwords, expected {}",
            got.len(),
            EXPECTED.len()
        ));
    }
    let mut wrong = Vec::new();
    for (index, (&got, (name, want))) in got.iter().zip(EXPECTED).enumerate() {
        let ok = if matches!(index, 27 | 28) {
            (f32::from_bits(got) - f32::from_bits(want)).abs() <= SIN_COS_ERROR
        } else {
            got == want
        };
        if !ok {
            wrong.push(format!(
                "{name}: got {got:#010x} ({}), expected {want:#010x}",
                f32::from_bits(got)
            ));
        }
    }
    if !wrong.is_empty() {
        return Err(anyhow!("fidelity mismatch: {}", wrong.join("; ")));
    }

    let arithmetic: Vec<String> = got[..11]
        .iter()
        .map(|bits| format!("{bits:#010x}"))
        .collect();
    let revolutions: Vec<f32> = got[11..29]
        .iter()
        .map(|&bits| f32::from_bits(bits))
        .collect();
    let mad_legacy: Vec<String> = got[29..]
        .iter()
        .map(|bits| format!("{bits:#010x}"))
        .collect();
    println!(
        "device: {} | denorm/mad [{}] | sin/cos {revolutions:?} | mad_legacy [{}] | timeline value {value}",
        context.name,
        arithmetic.join(", "),
        mad_legacy.join(", ")
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    frames.destroy(device);
    Ok(())
}
