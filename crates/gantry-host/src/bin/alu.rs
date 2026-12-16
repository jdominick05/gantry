//! S3d: float ALU through the compute emitter.
//!
//! The console program is
//!   v_mov_b32 v0, 2.0 ; v_mov_b32 v1, 4.0 ; v_fmac_f32 v0, v0, v1 ;
//!   v_exp_f32 v3, 2.0 ; v_log_f32 v4, 4.0 ;
//!   store v0, v3, v4 at the push block's address
//! so the dwords are 2*4+2 = 10.0, exp2(2.0) = 4.0 and log2(4.0) = 2.0.
//! The exp/log results pin the console's base-2 operations (S3d). The fmac
//! dword is compared exactly; exp and log are allowed Vulkan's precision for
//! `Exp2`/`Log2`, which a conformant device may use. 2.0 and 4.0 are the
//! inline constants 244 and 246: from 240 the ISA alternates the sign (0.5,
//! -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0), so a wrong table reads other values.
//!
//! The program then pins three ISA semantics SPIR-V does not share, one
//! dword each:
//! - `v_sin_f32`/`v_cos_f32` take revolutions: 0.25 is a quarter turn, so
//!   sin is 1.0 and cos is 0.0;
//! - a variable shift reads only the amount's bits 4:0, so all six shifts
//!   (`v_lshlrev_b32`, `v_lshrrev_b32`, `v_ashrrev_i32`, `s_lshl_b32`,
//!   `s_lshr_b32`, `s_ashr_i32`) by 33 equal the same shift by 1;
//! - `v_cvt_u32_f32`/`v_cvt_i32_f32` saturate and turn NaN into 0.
//!
//! The last dword is inline constant 248, 1/(2*pi), stored as its bits.
//!
//! The final section (#358) is `v_rcp_iflag_f32` of 2.0, -2.0 and
//! the signed zeros and infinity (the ISA's `1.0 / S0.f`), three
//! `v_add_lshl_u32` (wrap and shift-amount masking), two
//! `s_cselect_b64` mask selects on SCC, and three reciprocal denormal
//! flushes (denormal operand to signed infinity, FLT_MAX to +0),
//! all compared exactly.
//!
//! The final section (#387) is relative VGPR addressing over `v2..v7`:
//! a constant-`M0` `v_movrels_b32`, a `v_movreld_b32`/`v_movrels_b32`
//! round trip through `VGPR[2 + M0]`, a `v_swap_b32` exchanging `v2` and
//! `v3`, and a `v_movreld_b32` under an EXEC narrowed to no lanes, which
//! writes nothing. All five results are exact.
//!
//! `cargo run --release --bin alu -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

/// What one stored dword must be.
#[derive(Clone, Copy, Debug)]
enum Want {
    /// A float within this many units in the last place.
    Ulp(f32, u32),
    /// A float within this absolute error.
    Near(f32, f32),
    /// Exactly these bits.
    Bits(u32),
}

/// Vulkan bounds GLSL `Sin`/`Cos` by an absolute error of 2^-11 for an
/// argument in [-pi, pi]; a quarter turn is pi/2 radians. It is an absolute
/// bound, not a ULP one, so a cosine near 0.0 is compared the same way.
const SIN_COS_ERROR: f32 = 1.0 / 2048.0;

/// The value every shift moves, chosen so a shift by 33 taken literally
/// (0, or all ones for the arithmetic shift) differs from a shift by 1.
const SHIFTED: u32 = 0x8000_0003;
/// `SHIFTED` shifted right by 1, keeping the sign bit.
const SHIFTED_ASHR_1: u32 = ((SHIFTED as i32) >> 1) as u32;

/// The dwords in store order (byte offset = 4 * index).
/// 2.0 * 4.0 + 2.0 is exact under any rounding, so fmac must match exactly.
/// Vulkan bounds GLSL `Exp2(x)` to 3 + 2|x| ULP (7 at x = 2.0) and `Log2` to
/// 3 ULP outside [0.5, 2.0] (4.0 is outside it).
const EXPECTED: [(&str, Want); 58] = [
    ("fmac", Want::Ulp(10.0, 0)),
    ("exp", Want::Ulp(4.0, 7)),
    ("log", Want::Ulp(2.0, 3)),
    ("v_sin_f32 0.25", Want::Near(1.0, SIN_COS_ERROR)),
    ("v_cos_f32 0.25", Want::Near(0.0, SIN_COS_ERROR)),
    ("v_lshlrev_b32 33", Want::Bits(SHIFTED << 1)),
    ("v_lshrrev_b32 33", Want::Bits(SHIFTED >> 1)),
    ("v_ashrrev_i32 33", Want::Bits(SHIFTED_ASHR_1)),
    ("s_lshl_b32 33", Want::Bits(SHIFTED << 1)),
    ("s_lshr_b32 33", Want::Bits(SHIFTED >> 1)),
    ("s_ashr_i32 33", Want::Bits(SHIFTED_ASHR_1)),
    ("v_cvt_u32_f32 -1.0", Want::Bits(0)),
    ("v_cvt_u32_f32 NaN", Want::Bits(0)),
    ("v_cvt_u32_f32 5e9", Want::Bits(u32::MAX)),
    ("v_cvt_i32_f32 3e9", Want::Bits(i32::MAX as u32)),
    ("v_cvt_i32_f32 -3e9", Want::Bits(i32::MIN as u32)),
    ("v_cvt_i32_f32 NaN", Want::Bits(0)),
    ("v_mov_b32 0.15915494 (248)", Want::Bits(0x3E22_F983)),
    ("v_med3_f32 normal", Want::Bits(3.5f32.to_bits())),
    ("v_med3_f32 1-NaN min", Want::Bits(2.0f32.to_bits())),
    ("v_med3_f32 2-NaN -0.0", Want::Bits(0x8000_0000)),
    ("v_med3_f32 (-0,+0,1)", Want::Bits(0x0000_0000)),
    ("v_med3_f32 (-1,-0,+0)", Want::Bits(0x8000_0000)),
    ("v_fmaak_f32 normal", Want::Bits(11.5f32.to_bits())),
    ("v_fmaak_f32 fused", Want::Bits(0x337F_FFFE)),
    ("v_lshl_add_u32 normal", Want::Bits((3 << 2) + 5)),
    (
        "v_lshl_add_u32 shift 33",
        Want::Bits((SHIFTED << 1).wrapping_add(7)),
    ),
    ("v_cmp SGPR + s_and_b64 + cndmask", Want::Bits(0xDEAD_2222)),
    ("s_andn2_b64 + cndmask", Want::Bits(0xCAFE_1111)),
    ("v_fma_f32 -|-0.0| order", Want::Bits(0x8000_0000)),
    ("v_fma_f32 clamp <0", Want::Bits(0x0000_0000)),
    ("v_fma_f32 clamp >1", Want::Bits(1.0f32.to_bits())),
    ("v_fma_f32 clamp NaN", Want::Bits(0x0000_0000)),
    ("v_fmac_f32_e64 abs+neg", Want::Bits((-0.25f32).to_bits())),
    ("v_fmac_f32_e64 clamp", Want::Bits(0x0000_0000)),
    ("v_mul_legacy_f32_e64 -|-0|*NaN", Want::Bits(0x0000_0000)),
    ("v_mul_legacy_f32_e64 clamp", Want::Bits(1.0f32.to_bits())),
    ("v_cmp SGPR all-1s under EXEC=0", Want::Bits(0xCAFE_1111)),
    ("v_cmp SGPR int -1 under EXEC=0", Want::Bits(0xCAFE_1111)),
    ("v_cmp VCC all-1s under EXEC=0", Want::Bits(0xCAFE_1111)),
    ("v_rcp_iflag_f32 2.0", Want::Bits(0.5f32.to_bits())),
    ("v_rcp_iflag_f32 -2.0", Want::Bits((-0.5f32).to_bits())),
    ("v_rcp_iflag_f32 +0.0", Want::Bits(0x7F80_0000)),
    ("v_rcp_iflag_f32 -0.0", Want::Bits(0xFF80_0000)),
    ("v_rcp_iflag_f32 +inf", Want::Bits(0)),
    ("v_add_lshl_u32 (3+2)<<2", Want::Bits(20)),
    ("v_add_lshl_u32 wrap", Want::Bits(0)),
    ("v_add_lshl_u32 (5+3)<<0", Want::Bits(8)),
    ("s_cselect_b64 mask SCC1", Want::Bits(0xDEAD_2222)),
    ("s_cselect_b64 mask SCC0", Want::Bits(0xCAFE_1111)),
    ("v_rcp_iflag_f32 denormal", Want::Bits(0x7F80_0000)),
    ("v_rcp_iflag_f32 FLT_MAX", Want::Bits(0)),
    ("v_rcp_f32 -denormal", Want::Bits(0xFF80_0000)),
    ("v_movrels_b32 const m0", Want::Bits(30)),
    ("v_movreld_b32 + v_movrels_b32", Want::Bits(99)),
    ("v_swap_b32 dst", Want::Bits(99)),
    ("v_swap_b32 src", Want::Bits(10)),
    ("v_movreld_b32 exec0", Want::Bits(99)),
];

const BYTES: u64 = 4 * EXPECTED.len() as u64;

fn meets(got: u32, want: Want) -> bool {
    match want {
        Want::Ulp(value, ulp) => ulp_distance(f32::from_bits(got), value) <= ulp,
        Want::Near(value, error) => (f32::from_bits(got) - value).abs() <= error,
        Want::Bits(bits) => got == bits,
    }
}

/// Distance between two floats in units in the last place.
fn ulp_distance(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    if a.is_nan() || b.is_nan() || a.is_sign_negative() != b.is_sign_negative() {
        return u32::MAX;
    }
    a.to_bits().abs_diff(b.to_bits())
}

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
        0x7E00_02F4u32, // v_mov_b32 v0, 2.0
        0x7E02_02F6,    // v_mov_b32 v1, 4.0
        0x5600_0300,    // v_fmac_f32 v0, v0, v1   (v0 = v0*v1 + v0)
        0x7E06_4AF4,    // v_exp_f32 v3, 2.0
        0x7E08_4EF6,    // v_log_f32 v4, 4.0
        0x7E04_0280,    // v_mov_b32 v2, 0
        0xDC70_8000,    // global_store_dword v2, v0, s[0:1]
        0x0000_0002,
        0x7E0A_0284, // v_mov_b32 v5, 4
        0xDC70_8000, // global_store_dword v5, v3, s[0:1]
        0x0000_0305,
        0x7E0A_0288, // v_mov_b32 v5, 8
        0xDC70_8000, // global_store_dword v5, v4, s[0:1]
        0x0000_0405,
        // Revolutions: a quarter turn. Every float below is a 32-bit literal.
        0x7E0C_6AFF, // v_sin_f32 v6, lit(0x3e800000)   (0.25)
        0x3E80_0000,
        0x7E0A_028C, // v_mov_b32 v5, 12
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_6CFF, // v_cos_f32 v6, lit(0x3e800000)
        0x3E80_0000,
        0x7E0A_0290, // v_mov_b32 v5, 16
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Shifts by 33 (inline constant 0xA1).
        0x7E0E_02FF, // v_mov_b32 v7, lit(0x80000003)
        0x8000_0003,
        0x340C_0EA1, // v_lshlrev_b32 v6, 33, v7
        0x7E0A_0294, // v_mov_b32 v5, 20
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x2C0C_0EA1, // v_lshrrev_b32 v6, 33, v7
        0x7E0A_0298, // v_mov_b32 v5, 24
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x300C_0EA1, // v_ashrrev_i32 v6, 33, v7
        0x7E0A_029C, // v_mov_b32 v5, 28
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x8F04_A1FF, // s_lshl_b32 s4, lit(0x80000003), 33
        0x8000_0003,
        0x7E0C_0204, // v_mov_b32 v6, s4
        0x7E0A_02A0, // v_mov_b32 v5, 32
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x9004_A1FF, // s_lshr_b32 s4, lit(0x80000003), 33
        0x8000_0003,
        0x7E0C_0204, // v_mov_b32 v6, s4
        0x7E0A_02A4, // v_mov_b32 v5, 36
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x9104_A1FF, // s_ashr_i32 s4, lit(0x80000003), 33
        0x8000_0003,
        0x7E0C_0204, // v_mov_b32 v6, s4
        0x7E0A_02A8, // v_mov_b32 v5, 40
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Saturating conversions.
        0x7E0C_0EFF, // v_cvt_u32_f32 v6, lit(0xbf800000)   (-1.0)
        0xBF80_0000,
        0x7E0A_02AC, // v_mov_b32 v5, 44
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_0EFF, // v_cvt_u32_f32 v6, lit(0x7fc00000)   (NaN)
        0x7FC0_0000,
        0x7E0A_02B0, // v_mov_b32 v5, 48
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_0EFF, // v_cvt_u32_f32 v6, lit(0x4f9502f9)   (5e9)
        0x4F95_02F9,
        0x7E0A_02B4, // v_mov_b32 v5, 52
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_10FF, // v_cvt_i32_f32 v6, lit(0x4f32d05e)   (3e9)
        0x4F32_D05E,
        0x7E0A_02B8, // v_mov_b32 v5, 56
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_10FF, // v_cvt_i32_f32 v6, lit(0xcf32d05e)   (-3e9)
        0xCF32_D05E,
        0x7E0A_02BC, // v_mov_b32 v5, 60
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_10FF, // v_cvt_i32_f32 v6, lit(0x7fc00000)   (NaN)
        0x7FC0_0000,
        0x7E0A_02C0, // v_mov_b32 v5, 64
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Inline constant 248 is 1/(2*pi).
        0x7E0C_02F8, // v_mov_b32 v6, 0.15915494
        0x7E0A_02FF, // v_mov_b32 v5, lit(0x00000044)   (68)
        0x0000_0044,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // v_med3_f32: normal, 1-NaN, 2-NaN, and -0.0/+0.0 orderings.
        0x7E02_02FF, // v_mov_b32 v1, 3.5
        0x4060_0000,
        0x7E04_02FF, // v_mov_b32 v2, -1.25
        0xBFA0_0000,
        0x7E06_02FF, // v_mov_b32 v3, 10.0
        0x4120_0000,
        0xD557_0006, // v_med3_f32 v6, v1, v2, v3
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(72)
        0x0000_0048,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, qNaN
        0x7FC0_0000,
        0x7E04_02FF, // v_mov_b32 v2, 10.0
        0x4120_0000,
        0x7E06_02F4, // v_mov_b32 v3, 2.0
        0xD557_0006, // v_med3_f32 v6, v1, v2, v3 -> 2.0
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(76)
        0x0000_004C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E04_02FF, // v_mov_b32 v2, -0.0
        0x8000_0000,
        0xD557_0006, // v_med3_f32 v6, v1, v2, v1 -> -0.0
        0x0406_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(80)
        0x0000_0050,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, -0.0
        0x8000_0000,
        0x7E04_0280, // v_mov_b32 v2, +0.0
        0x7E06_02F2, // v_mov_b32 v3, 1.0
        0xD557_0006, // v_med3_f32 v6, v1, v2, v3 -> +0.0
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(84)
        0x0000_0054,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E06_02F3, // v_mov_b32 v3, -1.0
        0xD557_0006, // v_med3_f32 v6, v3, v1, v2 -> -0.0
        0x040A_0303,
        0x7E0A_02FF, // v_mov_b32 v5, lit(88)
        0x0000_0058,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // v_fmaak_f32: normal and fused rounding proof.
        0x7E04_02F6, // v_mov_b32 v2, 4.0
        0x5A0C_04F4, // v_fmaak_f32 v6, 2.0, v2, lit(3.5) -> 11.5
        0x4060_0000,
        0x7E0A_02FF, // v_mov_b32 v5, lit(92)
        0x0000_005C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, 1.0 + 2^-23
        0x3F80_0001,
        0x7E04_02FF, // v_mov_b32 v2, 1.0 - 2^-24
        0x3F7F_FFFF,
        0x5A0C_0501, // v_fmaak_f32 v6, v1, v2, lit(-1.0) -> 2^-24 - 2^-47
        0xBF80_0000,
        0x7E0A_02FF, // v_mov_b32 v5, lit(96)
        0x0000_0060,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // v_lshl_add_u32: normal and shift >= 32 (5-bit mask).
        0x7E02_0283, // v_mov_b32 v1, 3
        0x7E04_0282, // v_mov_b32 v2, 2
        0x7E06_0285, // v_mov_b32 v3, 5
        0xD746_0006, // v_lshl_add_u32 v6, v1, v2, v3 -> 17
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(100)
        0x0000_0064,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(0x80000003)
        0x8000_0003,
        0x7E04_02A1, // v_mov_b32 v2, 33
        0x7E06_0287, // v_mov_b32 v3, 7
        0xD746_0006, // v_lshl_add_u32 v6, v1, v2, v3 -> (SHIFTED << 1) + 7
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(104)
        0x0000_0068,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // VOP3 v_cmp_* to SGPR pairs + s_and_b64 / s_andn2_b64 + v_cndmask_b32.
        0x7E02_028A, // v_mov_b32 v1, 10
        0x7E04_0294, // v_mov_b32 v2, 20
        0x7E06_02FF, // v_mov_b32 v3, lit(0xCAFE1111)
        0xCAFE_1111,
        0x7E08_02FF, // v_mov_b32 v4, lit(0xDEAD2222)
        0xDEAD_2222,
        0xD4C4_000C, // v_cmp_gt_u32 s[12:13], 15, v1
        0x0002_028F,
        0xD4C1_000E, // v_cmp_lt_u32 s[14:15], 15, v2
        0x0002_048F,
        0x878C_0E0C, // s_and_b64 s[12:13], s[12:13], s[14:15]
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s[12:13]
        0x0032_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(108)
        0x0000_006C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x8A8C_0E0C, // s_andn2_b64 s[12:13], s[12:13], s[14:15]
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s[12:13]
        0x0032_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(112)
        0x0000_0070,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Float VALU neg/abs/clamp on v_fma_f32, v_fmac_f32_e64, v_mul_legacy_f32_e64.
        0x7E02_02FF, // v_mov_b32 v1, -0.0
        0x8000_0000,
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        0x7E06_02FF, // v_mov_b32 v3, -0.0
        0x8000_0000,
        0xD54B_0106, // v_fma_f32 v6, -abs(v1), v2, v3 -> -0.0
        0x240E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(116)
        0x0000_0074,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02F5, // v_mov_b32 v1, -2.0
        0x7E04_02F0, // v_mov_b32 v2, 0.5
        0x7E06_02FF, // v_mov_b32 v3, 0.25
        0x3E80_0000,
        0xD54B_8106, // v_fma_f32 v6, -abs(v1), v2, v3 clamp -> +0.0
        0x240E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(120)
        0x0000_0078,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        0x7E06_02F1, // v_mov_b32 v3, -0.5
        0xD54B_8106, // v_fma_f32 v6, abs(v1), v2, v3 clamp -> 1.0
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(124)
        0x0000_007C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, qNaN
        0x7FC0_0000,
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0xD54B_8006, // v_fma_f32 v6, v1, v2, v3 clamp -> +0.0
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(128)
        0x0000_0080,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_02FF, // v_mov_b32 v6, 0.25
        0x3E80_0000,
        0x7E02_02FF, // v_mov_b32 v1, -0.5
        0xBF00_0000,
        0x7E04_02F3, // v_mov_b32 v2, -1.0
        0xD52B_0106, // v_fmac_f32 v6, -abs(v1), -v2 -> -0.25
        0x6002_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(132)
        0x0000_0084,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E02_02FF, // v_mov_b32 v1, -1.5
        0xBFC0_0000,
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        0xD52B_8106, // v_fmac_f32 v6, abs(v1), -v2 clamp -> +0.0
        0x4002_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(136)
        0x0000_0088,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, -0.0
        0x8000_0000,
        0x7E04_02FF, // v_mov_b32 v2, qNaN
        0x7FC0_0000,
        0xD507_0106, // v_mul_legacy_f32 v6, -abs(v1), v2 -> +0.0
        0x2002_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(140)
        0x0000_008C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02F5, // v_mov_b32 v1, -2.0
        0x7E04_02FF, // v_mov_b32 v2, 0.75
        0x3F40_0000,
        0xD507_8106, // v_mul_legacy_f32 v6, abs(v1), v2 clamp -> 1.0
        0x0002_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(144)
        0x0000_0090,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // RDNA2 ISA: v_cmp_* under narrowed EXEC zeroes inactive lanes even
        // when overwriting a previously all-1s mask or integer SGPR pair.
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E06_02FF, // v_mov_b32 v3, lit(0xCAFE1111)
        0xCAFE_1111,
        0x7E08_02FF, // v_mov_b32 v4, lit(0xDEAD2222)
        0xDEAD_2222,
        0xD4C2_000A, // v_cmp_eq_u32 s10, 0, v1 (preload all-1s mask)
        0x0002_0280,
        0xBE8C_03C1, // s_mov_b32 s12, -1        (preload integer -1)
        0xBE8D_03C1, // s_mov_b32 s13, -1
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1  (preload all-1s vcc)
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0x7DA4_0281, // v_cmpx_eq_u32 1, v1      (narrow EXEC to 0)
        0xD4C2_000A, // v_cmp_eq_u32 s10, 0, v1
        0x0002_0280,
        0xD4C2_000C, // v_cmp_eq_u32 s12, 0, v1
        0x0002_0280,
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s10 -> 0xCAFE1111
        0x002A_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(148)
        0x0000_0094,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s12 -> 0xCAFE1111
        0x0032_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(152)
        0x0000_0098,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x020C_0903, // v_cndmask_b32 v6, v3, v4, vcc -> 0xCAFE1111
        0x7E0A_02FF, // v_mov_b32 v5, lit(156)
        0x0000_009C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // v_rcp_iflag_f32 (#358): 2.0, -2.0, +0.0, -0.0, +inf.
        0x7E02_02FF, // v_mov_b32 v1, lit(2.0)
        0x4000_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(160)
        0x0000_00A0,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(-2.0)
        0xC000_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(164)
        0x0000_00A4,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(+0.0)
        0x0000_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(168)
        0x0000_00A8,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(-0.0)
        0x8000_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(172)
        0x0000_00AC,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(+inf)
        0x7F80_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(176)
        0x0000_00B0,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // v_add_lshl_u32 (#358): (3+2)<<2 = 20, wrap add, shift 0.
        0x7E02_0283, // v_mov_b32 v1, 3
        0x7E04_0282, // v_mov_b32 v2, 2
        0x7E06_0282, // v_mov_b32 v3, 2
        0xD747_0006, // v_add_lshl_u32 v6, v1, v2, v3
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(180)
        0x0000_00B4,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(0xffffffff)
        0xFFFF_FFFF,
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7E06_0281, // v_mov_b32 v3, 1
        0xD747_0006, // v_add_lshl_u32 v6, v1, v2, v3 -> 0
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(184)
        0x0000_00B8,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_0285, // v_mov_b32 v1, 5
        0x7E04_0283, // v_mov_b32 v2, 3
        0x7E06_0280, // v_mov_b32 v3, 0
        0xD747_0006, // v_add_lshl_u32 v6, v1, v2, v3 -> 8
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(188)
        0x0000_00BC,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // s_cselect_b64 over SGPR mask pairs (#358): s[12:13] is true
        // (15 > 10), s[14:15] is false (20 < 15); SCC picks between them.
        0x7E02_028A, // v_mov_b32 v1, 10
        0x7E04_0294, // v_mov_b32 v2, 20
        0x7E06_02FF, // v_mov_b32 v3, lit(0xCAFE1111)
        0xCAFE_1111,
        0x7E08_02FF, // v_mov_b32 v4, lit(0xDEAD2222)
        0xDEAD_2222,
        0xD4C4_000C, // v_cmp_gt_u32 s[12:13], 15, v1
        0x0002_028F,
        0xD4C1_000E, // v_cmp_lt_u32 s[14:15], v2, 15
        0x0001_1F02,
        0x8008_81C1, // s_add_u32 s8, -1, 1 (SCC = 1)
        0x8590_0E0C, // s_cselect_b64 s[16:17], s[12:13], s[14:15]
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s[16:17] -> 0xDEAD2222
        0x0042_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(192)
        0x0000_00C0,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x8008_8181, // s_add_u32 s8, 1, 1 (SCC = 0)
        0x8590_0E0C, // s_cselect_b64 s[16:17], s[12:13], s[14:15]
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s[16:17] -> 0xCAFE1111
        0x0042_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(196)
        0x0000_00C4,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Reciprocal denormal flush: a denormal operand reads as signed
        // zero (signed infinity out) and FLT_MAX's denormal quotient
        // flushes to +0; v_rcp_f32 shares the flush.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x00400000)  (denormal 2^-127)
        0x0040_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1 -> +inf
        0x7E0A_02FF, // v_mov_b32 v5, lit(200)
        0x0000_00C8,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(FLT_MAX)
        0x7F7F_FFFF,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1 -> +0
        0x7E0A_02FF, // v_mov_b32 v5, lit(204)
        0x0000_00CC,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(0x80400000)  (-denormal)
        0x8040_0000,
        0x7E0C_5501, // v_rcp_f32 v6, v1 -> -inf
        0x7E0A_02FF, // v_mov_b32 v5, lit(208)
        0x0000_00D0,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Relative VGPR addressing (#387) over v2..v7 (8 VGPRs).
        0x7E04_028A, // v_mov_b32 v2, 10
        0x7E06_0294, // v_mov_b32 v3, 20
        0x7E08_029E, // v_mov_b32 v4, 30
        0xBEFC_0382, // s_mov_b32 m0, 2
        0x7E0C_8702, // v_movrels_b32 v6, v2 -> v6 = v4 = 30
        0x7E0A_02FF, // v_mov_b32 v5, lit(212)
        0x0000_00D4,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_02FF, // v_mov_b32 v6, lit(99)
        0x0000_0063,
        0xBEFC_0381, // s_mov_b32 m0, 1
        0x7E04_8506, // v_movreld_b32 v2, v6 -> v3 = 99
        0x7E0C_8702, // v_movrels_b32 v6, v2 -> v6 = v3 = 99
        0x7E0A_02FF, // v_mov_b32 v5, lit(216)
        0x0000_00D8,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E04_CB03, // v_swap_b32 v2, v3 -> v2 = 99, v3 = 10
        0x7E0A_02FF, // v_mov_b32 v5, lit(220)
        0x0000_00DC,
        0xDC70_8000, // global_store_dword v5, v2, s[0:1]
        0x0000_0205,
        0x7E0A_02FF, // v_mov_b32 v5, lit(224)
        0x0000_00E0,
        0xDC70_8000, // global_store_dword v5, v3, s[0:1]
        0x0000_0305,
        // A relative write under EXEC=0 writes nothing: v2 stays 99.
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7DA4_0281, // v_cmpx_eq_u32 exec, 1, v1 (EXEC = 0)
        0xBEFC_0380, // s_mov_b32 m0, 0
        0x7E04_8504, // v_movreld_b32 v2, v4 (masked off)
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0x7E0A_02FF, // v_mov_b32 v5, lit(228)
        0x0000_00E4,
        0xDC70_8000, // global_store_dword v5, v2, s[0:1]
        0x0000_0205,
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
    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    frames.destroy(device);
    if got.len() != EXPECTED.len() {
        return Err(anyhow!(
            "alu read back {} dwords, expected {}",
            got.len(),
            EXPECTED.len()
        ));
    }
    let name_lower = context.name.to_ascii_lowercase();
    let lavapipe = name_lower.contains("llvmpipe") || name_lower.contains("lavapipe");
    let wrong: Vec<String> = got
        .iter()
        .zip(EXPECTED)
        .filter(|&(&got, (name, want))| {
            // Vulkan GLSL.std.450 Fma permits unfused a*b+c (0.0) when a CPU
            // JIT target lacks hardware FMA; hardware GPUs must fuse cleanly.
            if lavapipe && name == "v_fmaak_f32 fused" && got == 0 {
                return false;
            }
            !meets(got, want)
        })
        .map(|(&got, (name, want))| {
            format!(
                "{name}: got {got:#010x} ({}), expected {want:?}",
                f32::from_bits(got)
            )
        })
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("alu mismatch: {}", wrong.join("; ")));
    }

    let floats: Vec<f32> = got[..5].iter().map(|&bits| f32::from_bits(bits)).collect();
    let integers: Vec<String> = got[5..17].iter().map(|bits| format!("{bits:#x}")).collect();
    let extra: Vec<String> = got[18..].iter().map(|bits| format!("{bits:#x}")).collect();
    println!(
        "device: {} | fmac/exp/log/sin/cos: {floats:?} | shifts by 33, converts: [{}] | inline 248: {:#x} | med3/fmaak/lshl_add: [{}] | timeline value {value}",
        context.name,
        integers.join(", "),
        got[17],
        extra.join(", "),
    );
    Ok(())
}
