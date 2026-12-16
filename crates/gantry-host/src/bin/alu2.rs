//! S5d: the ALU tail — byte converts, bitfield extract, 24-bit multiply-add
//! and the mixed-precision f32/f16 fused multiply-add.
//!
//! The console program computes one dword per instruction form and stores it
//! at 4-byte offsets of the push block's address:
//! - `v_cvt_f32_ubyte0..3` of 0xDEADBEEF, one byte each (239, 190, 173, 222
//!   as unsigned f32 values);
//! - `v_bfe_u32` of 0x80000003 with offset 1/width 31, width 0, offset
//!   0/width 31, and of 0x80000000 with offset 31/width 2: a 5-bit width of
//!   32 wraps to an empty field, and a field that starts at bit 31 keeps the
//!   hardware's shift-then-mask result (0x40000001, 0, 3, 1);
//! - `v_mad_u32_u24` with 0xFFFFFF * 0xFFFFFF, which wraps to 0xFE000001,
//!   and with 0x10FFFFFF * 1 + 5, whose high bits must be masked (0x1000004);
//! - `v_fma_mix_f32` with an f32 x f16-high x f32 mix (2.0 * 1.5 + 1.0 =
//!   4.0), negated f32 and absolute f16-high operands (-2.0 * 3.0 + 0.0 =
//!   -6.0), an f16-low operand (0.5 * 4.0 = 2.0) and a subnormal f16
//!   (2^-24 * 2^24 = 1.0);
//! - `v_subrev_nc_u32` (VOP2 and VOP3) computing `src1 - src0` with wrap-around
//!   (100 - 30 = 70, 10 - 25 = 0xFFFFFFF1, 0 - 1 = 0xFFFFFFFF);
//! - `s_movk_i32` (32767, -32768) and `s_mulk_i32` (7 * -3 = -21, 1000 * 300 =
//!   300000) with 16-bit sign-extended immediates.
//!
//! Every result is exact under any rounding, so each dword is compared by
//! bits. The f16 halves are the interesting part: 0x3E00 is 1.5, 0xC200 is
//! -3.0 and 0x0001 is the smallest subnormal, so a conversion that ignores
//! the selected half or flushes subnormals reads another value. A second pass
//! runs the #260 RDNA2 ALU/compare sweep and a third pass runs the #266
//! portable pure-32-bit 16-bit/packed-16-bit sweep (mirrored in
//! `gfx10-spv`'s `spirv/tests/alu.rs` and `spirv/tests/half.rs`).
//!
//! `cargo run --release --bin alu2 -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

/// The dwords in store order (byte offset = 4 * index).
const SDWA_FMAC_ACC: u32 = 0x3F80_1234;

const fn sdwa_fmac_expected() -> u32 {
    let acc = f32::from_bits(SDWA_FMAC_ACC);
    let res = (0.5f32 * (-1.5f32) + acc) * 0.5f32;
    (SDWA_FMAC_ACC & 0xFFFF_0000) | (res.to_bits() & 0xFFFF)
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    (0b0111_111 << 25) | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    (0b0111_110 << 25) | (op << 17) | (vsrc1 << 9) | src0
}

const fn vop3(
    op: u32,
    vdst: u32,
    src0: u32,
    src1: u32,
    src2: u32,
    abs: u8,
    neg: u8,
    clamp: bool,
    omod: u8,
) -> [u32; 2] {
    let w0 = 0xD400_0000 | (op << 16) | ((clamp as u32) << 15) | ((abs as u32) << 8) | vdst;
    let w1 = ((neg as u32) << 29) | ((omod as u32) << 27) | (src2 << 18) | (src1 << 9) | src0;
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
const fn sdwa_ext(
    src0: u32,
    s0: bool,
    src0_sel: u32,
    src0_sext: bool,
    src0_neg: bool,
    src0_abs: bool,
    src1_sel: u32,
    src1_sext: bool,
    src1_neg: bool,
    src1_abs: bool,
    dst_sel: u32,
    dst_unused: u32,
    clamp: bool,
    omod: u32,
) -> u32 {
    src0 | (dst_sel << 8)
        | (dst_unused << 11)
        | ((clamp as u32) << 13)
        | (omod << 14)
        | (src0_sel << 16)
        | ((src0_sext as u32) << 19)
        | ((src0_neg as u32) << 20)
        | ((src0_abs as u32) << 21)
        | ((s0 as u32) << 23)
        | (src1_sel << 24)
        | ((src1_sext as u32) << 27)
        | ((src1_neg as u32) << 28)
        | ((src1_abs as u32) << 29)
}

const EXPECTED: [(&str, u32); 32] = [
    ("v_cvt_f32_ubyte0 0xDEADBEEF", 239.0f32.to_bits()),
    ("v_cvt_f32_ubyte1 0xDEADBEEF", 190.0f32.to_bits()),
    ("v_cvt_f32_ubyte2 0xDEADBEEF", 173.0f32.to_bits()),
    ("v_cvt_f32_ubyte3 0xDEADBEEF", 222.0f32.to_bits()),
    ("v_bfe_u32 1/31", 0x4000_0001),
    ("v_bfe_u32 0/0", 0),
    ("v_bfe_u32 0/31", 0x0000_0003),
    ("v_bfe_u32 31/2", 0x0000_0001),
    ("v_mad_u32_u24 0xFFFFFF*0xFFFFFF", 0xFE00_0001),
    ("v_mad_u32_u24 0x10FFFFFF*1+5", 0x0100_0004),
    ("v_fma_mix_f32 2.0*1.5h+1.0", 4.0f32.to_bits()),
    ("v_fma_mix_f32 -2.0*|-3.0h|+0.0", (-6.0f32).to_bits()),
    ("v_fma_mix_f32 0.5h*4.0", 2.0f32.to_bits()),
    ("v_fma_mix_f32 2^-24h*2^24", 1.0f32.to_bits()),
    ("v_subrev_nc_u32 100-30", 70),
    ("v_subrev_nc_u32 10-25", 10u32.wrapping_sub(25)),
    ("v_subrev_nc_u32 vop3 0-1", u32::MAX),
    ("s_movk_i32 32767", 32767),
    ("s_movk_i32 -32768", (-32768i32) as u32),
    ("s_mulk_i32 7*-3", (-21i32) as u32),
    ("s_mulk_i32 1000*300", 300_000),
    ("v_add_f32 div:2 clamp", 0.75f32.to_bits()),
    ("v_add_f32 mul:4 clamp", 1.0f32.to_bits()),
    ("v_fma_mix_f32 clamp", 1.0f32.to_bits()),
    ("v_mov_b32 -|1.25| mul:2", (-2.5f32).to_bits()),
    ("v_cndmask_b32 true |-3.5|", 3.5f32.to_bits()),
    ("v_cndmask_b32 false -|2.0|", (-2.0f32).to_bits()),
    ("sdwa mov sext BYTE_1->BYTE_1 SEXT", 0xFFFF_8300),
    ("sdwa add sext(BYTE_3)+WORD_1->WORD_0 PRESERVE", 0x1122_FF83),
    ("sdwa add_f32 |a|-b mul:2 clamp", 0.5f32.to_bits()),
    (
        "sdwa fmac_f32 -a*b div:2 WORD_0 PRESERVE",
        sdwa_fmac_expected(),
    ),
    ("sdwa cmp_lt_f32 + cndmask_b32", 0.5f32.to_bits()),
];

const BYTES: u64 = 4 * EXPECTED.len() as u64;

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
        // The four unsigned byte extracts of one dword.
        0x7E02_22FFu32, // v_cvt_f32_ubyte0 v1, lit(0xdeadbeef)
        0xDEAD_BEEF,
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xDC70_8000, // global_store_dword v5, v1, s[0:1]
        0x0000_0105,
        0x7E04_24FF, // v_cvt_f32_ubyte1 v2, lit(0xdeadbeef)
        0xDEAD_BEEF,
        0x7E0A_0284, // v_mov_b32 v5, 4
        0xDC70_8000, // global_store_dword v5, v2, s[0:1]
        0x0000_0205,
        0x7E06_26FF, // v_cvt_f32_ubyte2 v3, lit(0xdeadbeef)
        0xDEAD_BEEF,
        0x7E0A_0288, // v_mov_b32 v5, 8
        0xDC70_8000, // global_store_dword v5, v3, s[0:1]
        0x0000_0305,
        0x7E08_28FF, // v_cvt_f32_ubyte3 v4, lit(0xdeadbeef)
        0xDEAD_BEEF,
        0x7E0A_028C, // v_mov_b32 v5, 12
        0xDC70_8000, // global_store_dword v5, v4, s[0:1]
        0x0000_0405,
        // BFE edges: a 31-bit field at offset 1, width 0, the widest field at
        // offset 0, and a 2-bit field starting at bit 31 (which runs past the
        // dword but is still defined: logical shift, then mask).
        0xD548_000D, // v_bfe_u32 v13, lit(0x80000003), 1, 31
        0x027D_02FF,
        0x8000_0003,
        0x7E0A_0290, // v_mov_b32 v5, 16
        0xDC70_8000, // global_store_dword v5, v13, s[0:1]
        0x0000_0D05,
        0xD548_000E, // v_bfe_u32 v14, lit(0x80000003), 0, 0
        0x0201_00FF,
        0x8000_0003,
        0x7E0A_0294, // v_mov_b32 v5, 20
        0xDC70_8000, // global_store_dword v5, v14, s[0:1]
        0x0000_0E05,
        0xD548_000F, // v_bfe_u32 v15, lit(0x80000003), 0, 31
        0x027D_00FF,
        0x8000_0003,
        0x7E0A_0298, // v_mov_b32 v5, 24
        0xDC70_8000, // global_store_dword v5, v15, s[0:1]
        0x0000_0F05,
        0xD548_0010, // v_bfe_u32 v16, lit(0x80000000), 31, 2
        0x0209_3EFF,
        0x8000_0000,
        0x7E0A_029C, // v_mov_b32 v5, 28
        0xDC70_8000, // global_store_dword v5, v16, s[0:1]
        0x0000_1005,
        // 24-bit operands: the product of two full 24-bit values wraps, and
        // bits above 23 of an operand are ignored.
        0x7E0C_02FF, // v_mov_b32 v6, lit(0x00ffffff)
        0x00FF_FFFF,
        0xD543_0007, // v_mad_u32_u24 v7, v6, v6, 0
        0x0202_0D06,
        0x7E0A_02A0, // v_mov_b32 v5, 32
        0xDC70_8000, // global_store_dword v5, v7, s[0:1]
        0x0000_0705,
        0x7E0C_02FF, // v_mov_b32 v6, lit(0x10ffffff)
        0x10FF_FFFF,
        0xD543_0008, // v_mad_u32_u24 v8, v6, 1, 5
        0x0215_0306,
        0x7E0A_02A4, // v_mov_b32 v5, 36
        0xDC70_8000, // global_store_dword v5, v8, s[0:1]
        0x0000_0805,
        // 2.0 (f32) * 1.5 (f16 high half of v2) + 1.0 (f32).
        0x7E04_02FF, // v_mov_b32 v2, lit(0x3e001234)
        0x3E00_1234,
        0xCC20_1009, // v_fma_mix_f32 v9, 2.0, sel_hi(v2), 1.0
        0x13CA_04F4,
        0x7E0A_02A8, // v_mov_b32 v5, 40
        0xDC70_8000, // global_store_dword v5, v9, s[0:1]
        0x0000_0905,
        // -2.0 (f32) * |-3.0| (f16 high half of v3) + 0.0 (f32).
        0x7E00_02F4, // v_mov_b32 v0, 2.0
        0x7E06_02FF, // v_mov_b32 v3, lit(0xc2000000)
        0xC200_0000,
        0xCC20_120A, // v_fma_mix_f32 v10, -v0, abs(sel_hi(v3)), 0
        0x3202_0700,
        0x7E0A_02AC, // v_mov_b32 v5, 44
        0xDC70_8000, // global_store_dword v5, v10, s[0:1]
        0x0000_0A05,
        // 0.5 (f16 low half of v4) * 4.0 (f32) + 0.0 (f32).
        0x7E08_02FF, // v_mov_b32 v4, lit(0x00003800)
        0x0000_3800,
        0xCC20_000B, // v_fma_mix_f32 v11, sel_lo(v4), 4.0, 0
        0x0A01_ED04,
        0x7E0A_02B0, // v_mov_b32 v5, 48
        0xDC70_8000, // global_store_dword v5, v11, s[0:1]
        0x0000_0B05,
        // The smallest f16 subnormal (2^-24) times 2^24 is exactly 1.0.
        0x7E0C_0281, // v_mov_b32 v6, 1
        0x7E0E_02FF, // v_mov_b32 v7, lit(0x4b800000)
        0x4B80_0000,
        0xCC20_000C, // v_fma_mix_f32 v12, sel_lo(v6), v7, 0
        0x0A02_0F06,
        0x7E0A_02B4, // v_mov_b32 v5, 52
        0xDC70_8000, // global_store_dword v5, v12, s[0:1]
        0x0000_0C05,
        // v_subrev_nc_u32: src1 - src0 in VOP2 (register and literal) and VOP3.
        0x7E02_029E, // v_mov_b32 v1, 30
        0x7E04_02FF, // v_mov_b32 v2, lit(100)
        100,
        0x4E1A_0501, // v_subrev_nc_u32 v13, v1, v2 (100 - 30 = 70)
        0x7E0A_02B8, // v_mov_b32 v5, 56
        0xDC70_8000, // global_store_dword v5, v13, s[0:1]
        0x0000_0D05,
        0x7E02_028A, // v_mov_b32 v1, 10
        0x4E1C_02FF, // v_subrev_nc_u32 v14, lit(25), v1 (10 - 25 = 0xfffffff1)
        25,
        0x7E0A_02BC, // v_mov_b32 v5, 60
        0xDC70_8000, // global_store_dword v5, v14, s[0:1]
        0x0000_0E05,
        0x7E04_0280, // v_mov_b32 v2, 0
        0xD527_000F, // v_subrev_nc_u32 v15, 1, v2 (0 - 1 = 0xffffffff)
        0x0002_0481,
        0x7E0A_02C0, // v_mov_b32 v5, 64
        0xDC70_8000, // global_store_dword v5, v15, s[0:1]
        0x0000_0F05,
        // s_movk_i32 and s_mulk_i32 with positive and negative 16-bit immediates.
        0xB004_7FFF, // s_movk_i32 s4, 32767
        0x7E20_0204, // v_mov_b32 v16, s4
        0x7E0A_02FF, // v_mov_b32 v5, lit(68)
        68,
        0xDC70_8000, // global_store_dword v5, v16, s[0:1]
        0x0000_1005,
        0xB005_8000, // s_movk_i32 s5, -32768
        0x7E20_0205, // v_mov_b32 v16, s5
        0x7E0A_02FF, // v_mov_b32 v5, lit(72)
        72,
        0xDC70_8000, // global_store_dword v5, v16, s[0:1]
        0x0000_1005,
        0xBE84_0387, // s_mov_b32 s4, 7
        0xB804_FFFD, // s_mulk_i32 s4, -3 (-21)
        0x7E20_0204, // v_mov_b32 v16, s4
        0x7E0A_02FF, // v_mov_b32 v5, lit(76)
        76,
        0xDC70_8000, // global_store_dword v5, v16, s[0:1]
        0x0000_1005,
        0xB005_03E8, // s_movk_i32 s5, 1000
        0xB805_012C, // s_mulk_i32 s5, 300 (300000)
        0x7E20_0205, // v_mov_b32 v16, s5
        0x7E0A_02FF, // v_mov_b32 v5, lit(80)
        80,
        0xDC70_8000, // global_store_dword v5, v16, s[0:1]
        0x0000_1005,
        // VOP3 omod before clamp, fma_mix clamp, v_mov_b32 / v_cndmask_b32 float modifiers.
        0x7E02_02FF, // v_mov_b32 v1, lit(1.5)
        1.5f32.to_bits(),
        0x7E04_0280,                                    // v_mov_b32 v2, 0
        vop3(0x103, 17, 257, 258, 0, 0, 0, true, 3)[0], // v_add_f32 v17, v1, v2 div:2 clamp
        vop3(0x103, 17, 257, 258, 0, 0, 0, true, 3)[1],
        0x7E0A_02FF,
        84,
        0xDC70_8000,
        0x0000_1105,
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0x7E04_02FF, // v_mov_b32 v2, lit(-0.125)
        (-0.125f32).to_bits(),
        vop3(0x103, 17, 257, 258, 0, 0, 0, true, 2)[0], // v_add_f32 v17, v1, v2 mul:4 clamp
        vop3(0x103, 17, 257, 258, 0, 0, 0, true, 2)[1],
        0x7E0A_02FF,
        88,
        0xDC70_8000,
        0x0000_1105,
        0x7E02_02F0, // v1 = 0.5
        0x7E04_02F6, // v2 = 4.0
        0x7E06_02F1, // v3 = -0.5
        0xCC20_8011, // v_fma_mix_f32 v17, v1, v2, v3 clamp
        0x040E_0501,
        0x7E0A_02FF,
        92,
        0xDC70_8000,
        0x0000_1105,
        0x7E02_02FF, // v1 = 1.25
        1.25f32.to_bits(),
        vop3(0x181, 17, 257, 0, 0, 1, 1, false, 1)[0], // v_mov_b32 v17, -|v1| mul:2
        vop3(0x181, 17, 257, 0, 0, 1, 1, false, 1)[1],
        0x7E0A_02FF,
        96,
        0xDC70_8000,
        0x0000_1105,
        0x7E04_02F4, // v2 = 2.0
        0x7E06_02FF, // v3 = -3.5
        (-3.5f32).to_bits(),
        0x7E02_0281, // v1 = 1
        0xD4C2_0006, // v_cmp_eq_u32 s[6:7], 1, v1
        0x0002_0281,
        vop3(0x101, 17, 258, 259, 6, 3, 1, false, 0)[0], // v_cndmask_b32 v17, -|v2|, |v3|, s[6:7]
        vop3(0x101, 17, 258, 259, 6, 3, 1, false, 0)[1],
        0x7E0A_02FF,
        100,
        0xDC70_8000,
        0x0000_1105,
        0x7E02_0280, // v1 = 0
        0xD4C2_0006, // v_cmp_eq_u32 s[6:7], 1, v1
        0x0002_0281,
        vop3(0x101, 17, 258, 259, 6, 3, 1, false, 0)[0], // v_cndmask_b32 v17, -|v2|, |v3|, s[6:7]
        vop3(0x101, 17, 258, 259, 6, 3, 1, false, 0)[1],
        0x7E0A_02FF,
        104,
        0xDC70_8000,
        0x0000_1105,
        // SDWA selectors, sext, dst_unused (SEXT/PRESERVE), abs/neg/omod/clamp, fmac, v_cmp + cndmask.
        0x7E02_02FF, // v1 = 0x8172_8304
        0x8172_8304,
        0x7E04_02FF, // v2 = 0x0002_0005
        0x0002_0005,
        0x7E22_02F9, // v_mov_b32_sdwa v17, sext(v1) src0_sel:BYTE_1 dst_sel:BYTE_1 dst_unused:SEXT
        sdwa_ext(
            1, false, 1, true, false, false, 6, false, false, false, 1, 1, false, 0,
        ),
        0x7E0A_02FF,
        108,
        0xDC70_8000,
        0x0000_1105,
        0x7E22_02FF, // v17 = 0x1122_3344
        0x1122_3344,
        0x4A22_04F9, // v_add_nc_u32_sdwa v17, sext(v1), v2 BYTE_3+WORD_1 -> WORD_0 PRESERVE
        sdwa_ext(
            1, false, 3, true, false, false, 5, false, false, false, 4, 2, false, 0,
        ),
        0x7E0A_02FF,
        112,
        0xDC70_8000,
        0x0000_1105,
        0x7E02_02FF, // v1 = -1.25
        (-1.25f32).to_bits(),
        0x7E04_02F2, // v2 = 1.0
        0x0622_04F9, // v_add_f32_sdwa v17, |v1|, -v2 mul:2 clamp
        sdwa_ext(
            1, false, 6, false, false, true, 6, false, true, false, 6, 0, true, 1,
        ),
        0x7E0A_02FF,
        116,
        0xDC70_8000,
        0x0000_1105,
        0x7E02_02F1, // v1 = -0.5
        0x7E04_02FF, // v2 = -1.5
        (-1.5f32).to_bits(),
        0x7E24_02FF, // v18 = SDWA_FMAC_ACC
        SDWA_FMAC_ACC,
        0x5624_04F9, // v_fmac_f32_sdwa v18, -v1, v2 div:2 WORD_0 PRESERVE
        sdwa_ext(
            1, false, 6, false, true, false, 6, false, false, false, 4, 2, false, 3,
        ),
        0x7E0A_02FF,
        120,
        0xDC70_8000,
        0x0000_1205,
        0x7C02_04F9, // v_cmp_lt_f32_sdwa vcc, |v1|, v2
        sdwa_ext(
            1, false, 6, false, false, true, 6, false, false, false, 0, 0, false, 0,
        ),
        0x0222_04F9, // v_cndmask_b32_sdwa v17, -v1, |v2|
        sdwa_ext(
            1, false, 6, false, true, false, 6, false, false, true, 6, 0, false, 0,
        ),
        0x7E0A_02FF,
        124,
        0xDC70_8000,
        0x0000_1105,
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
            "alu2 read back {} dwords, expected {}",
            got.len(),
            EXPECTED.len()
        ));
    }
    let wrong: Vec<String> = got
        .iter()
        .zip(EXPECTED)
        .filter(|&(&got, (_, want))| got != want)
        .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:#010x}"))
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("alu2 mismatch: {}", wrong.join("; ")));
    }

    let converted: Vec<f32> = got[..4].iter().map(|&bits| f32::from_bits(bits)).collect();
    let bfe: Vec<String> = got[4..8].iter().map(|bits| format!("{bits:#x}")).collect();
    let mad: Vec<String> = got[8..10].iter().map(|bits| format!("{bits:#x}")).collect();
    let mix: Vec<f32> = got[10..14]
        .iter()
        .map(|&bits| f32::from_bits(bits))
        .collect();
    let subrev: Vec<String> = got[14..17]
        .iter()
        .map(|bits| format!("{bits:#x}"))
        .collect();
    let sopk: Vec<String> = got[17..21]
        .iter()
        .map(|bits| format!("{bits:#x}"))
        .collect();
    let vop3_mods: Vec<f32> = got[21..27]
        .iter()
        .map(|&bits| f32::from_bits(bits))
        .collect();
    let sdwa: Vec<String> = got[27..32]
        .iter()
        .map(|bits| format!("{bits:#x}"))
        .collect();
    println!(
        "device: {} | ubyte {converted:?} | bfe [{}] | mad24 [{}] | mix {mix:?} | subrev [{}] | sopk [{}] | vop3_mods {vop3_mods:?} | sdwa [{}] | timeline value {value}",
        context.name,
        bfe.join(", "),
        mad.join(", "),
        subrev.join(", "),
        sopk.join(", "),
        sdwa.join(", "),
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    run_sweep(context, device, &allocator, &mut frames)?;
    run_half_sweep(context, device, &allocator, &mut frames)?;
    run_alu_sweep1(context, device, &allocator, &mut frames)?;
    run_sweep4a(context, device, &allocator, &mut frames)?;
    run_half_live(context, device, &allocator, &mut frames)?;
    run_valu_mod_sweep(context, device, &allocator, &mut frames)?;
    frames.destroy(device);
    Ok(())
}

fn build_sweep_words() -> Vec<u32> {
    let mut w = Vec::new();
    let store_v4 = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0x7E0A_02FF, 4 * idx, 0xDC70_8000, 0x0000_0405]);
    };
    let store_cmp = |w: &mut Vec<u32>, cmp: &[u32], idx: u32| {
        w.extend_from_slice(cmp);
        w.extend([
            0xD501_0004,
            (106 << 18) | (129 << 9) | 128, // v_cndmask_b32 v4, 0, 1, vcc
        ]);
        store_v4(w, idx);
    };
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };

    // 0..9: unordered/ordered/const f32 compares on (qNaN, 1.0) & (-0.0, +0.0) & const int compares.
    mov_lit(&mut w, 1, 0x7FC0_0000); // v1 = qNaN
    mov_lit(&mut w, 2, 1.0f32.to_bits()); // v2 = 1.0
    for (idx, pred) in [0x00u32, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0E, 0x0F]
        .into_iter()
        .enumerate()
    {
        store_cmp(&mut w, &[vopc(pred, 0x101, 2)], idx as u32);
    }
    // 9..11: v_cmp_f_i32, v_cmp_t_u32, v_cmp_class_f32(-Inf, bit 2 = 0x4)
    store_cmp(&mut w, &[vopc(0x80, 0x101, 2)], 9);
    store_cmp(&mut w, &[vopc(0xC7, 0x101, 2)], 10);
    mov_lit(&mut w, 1, 0xFF80_0000); // v1 = -Inf
    mov_lit(&mut w, 2, 0x0000_0004); // mask bit 2 = -Inf
    store_cmp(&mut w, &[vopc(0x88, 0x101, 2)], 11);
    // 12: VOP3 v_cmp_class_f32(|-Inf|, bit 9 = 0x200) -> 1
    mov_lit(&mut w, 2, 0x0000_0200);
    let abs_class = vop3(0x088, 106, 257, 258, 0, 1, 0, false, 0);
    store_cmp(&mut w, &abs_class, 12);
    // 13: v_cmpx_class_f32 exec, -Inf, bit 2 (save/restore exec around predicated mov)
    mov_lit(&mut w, 2, 0x0000_0004);
    w.extend([
        0xBE84_047E,          // s_mov_b64 s[4:5], exec
        0x7E08_0280,          // v_mov_b32 v4, 0
        vopc(0x98, 0x101, 2), // v_cmpx_class_f32 exec, v1, v2
        0x7E08_0281,          // v_mov_b32 v4, 1
        0xBEFE_0404,          // s_mov_b64 exec, s[4:5]
    ]);
    store_v4(&mut w, 13);

    // 14..16: v_fmamk_f32, v_madmk_f32, v_madak_f32 (and 3-op float min3/max3 with modifiers).
    mov_lit(&mut w, 1, 0.25f32.to_bits());
    mov_lit(&mut w, 2, (-1.5f32).to_bits());
    mov_lit(&mut w, 3, 0.375f32.to_bits());
    w.extend([vop2(0x2C, 4, 257, 3), 2.0f32.to_bits()]); // 14: v_fmamk_f32(0.25, 2.0, 0.375) = 0.875
    store_v4(&mut w, 14);
    w.extend([vop2(0x20, 4, 257, 3), 2.0f32.to_bits()]); // 15: v_madmk_f32(0.25, 2.0, 0.375) = 0.875
    store_v4(&mut w, 15);
    w.extend([vop2(0x21, 4, 257, 2), 0x0000_0001]); // 16: v_madak_f32(0.25, -1.5, subnormal->0) = -0.375
    store_v4(&mut w, 16);
    w.extend(vop3(0x151, 4, 257, 258, 259, 1, 1, false, 0)); // 17: v_min3_f32(-|0.25|, -1.5, 0.375) = -1.5
    store_v4(&mut w, 17);
    w.extend(vop3(0x154, 4, 257, 258, 259, 0, 0, true, 1)); // 18: v_max3_f32(0.25, -1.5, 0.375)*2 clamp = 0.75
    store_v4(&mut w, 18);

    // 19..30: 3-op integer/logic + 24-bit + high-mul.
    mov_lit(&mut w, 1, 0xFFFF_FFFC); // -4, i24=-4
    mov_lit(&mut w, 2, 0x8000_0021); // -2^31+33, shift&31=1, i24=0x21
    mov_lit(&mut w, 3, 0x7FFF_FFFF);
    for (idx, op) in [
        0x152u32, 0x155, 0x153, 0x156, 0x158, 0x159, 0x36D, 0x371, 0x372, 0x36F, 0x345,
    ]
    .into_iter()
    .enumerate()
    {
        w.extend(vop3(op, 4, 257, 258, 259, 0, 0, false, 0));
        store_v4(&mut w, 19 + idx as u32);
    }
    w.extend(vop3(0x16A, 4, 257, 258, 0, 0, 0, false, 0)); // 30: v_mul_hi_u32
    store_v4(&mut w, 30);
    w.extend(vop3(0x16C, 4, 257, 258, 0, 0, 0, false, 0)); // 31: v_mul_hi_i32
    store_v4(&mut w, 31);
    w.push(vop2(0x0B, 4, 257, 2)); // 32: v_mul_u32_u24
    store_v4(&mut w, 32);
    w.push(vop2(0x09, 4, 257, 2)); // 33: v_mul_i32_i24
    store_v4(&mut w, 33);
    w.extend(vop3(0x142, 4, 257, 258, 259, 0, 0, false, 0)); // 34: v_mad_i32_i24
    store_v4(&mut w, 34);

    // 35..45: bit-manipulation & byte permute/align.
    mov_lit(&mut w, 1, 0x80F0_1234);
    mov_lit(&mut w, 2, 24);
    mov_lit(&mut w, 3, 16);
    w.extend(vop3(0x149, 4, 257, 258, 259, 0, 0, false, 0)); // 35: v_bfe_i32(off=24,w=16)
    store_v4(&mut w, 35);
    mov_lit(&mut w, 3, 32);
    w.extend(vop3(0x149, 4, 257, 258, 259, 0, 0, false, 0)); // 36: v_bfe_i32(width=0) -> 0
    store_v4(&mut w, 36);
    mov_lit(&mut w, 3, 16);
    w.extend(vop3(0x14A, 4, 257, 258, 259, 0, 0, false, 0)); // 37: v_bfi_b32
    store_v4(&mut w, 37);
    w.push(vop1(0x38, 4, 257)); // 38: v_bfrev_b32
    store_v4(&mut w, 38);
    w.extend(vop3(0x364, 4, 257, 258, 0, 0, 0, false, 0)); // 39: v_bcnt_u32_b32
    store_v4(&mut w, 39);
    w.push(vop1(0x39, 4, 257)); // 40: v_ffbh_u32
    store_v4(&mut w, 40);
    w.push(vop1(0x3A, 4, 257)); // 41: v_ffbl_b32
    store_v4(&mut w, 41);
    w.push(vop1(0x3B, 4, 257)); // 42: v_ffbh_i32
    store_v4(&mut w, 42);
    mov_lit(&mut w, 1, 0x817F_4010);
    mov_lit(&mut w, 2, 0x7033_85AA);
    mov_lit(&mut w, 3, 0x0C08_0700);
    w.extend(vop3(0x344, 4, 257, 258, 259, 0, 0, false, 0)); // 43: v_perm_b32
    store_v4(&mut w, 43);
    mov_lit(&mut w, 1, 0x1234_5678);
    mov_lit(&mut w, 2, 0x9ABC_DEF0);
    mov_lit(&mut w, 3, 5);
    w.extend(vop3(0x14E, 4, 257, 258, 259, 0, 0, false, 0)); // 44: v_alignbit_b32(shift=5)
    store_v4(&mut w, 44);
    w.extend(vop3(0x14F, 4, 257, 258, 259, 0, 0, false, 0)); // 45: v_alignbyte_b32(shift=5 -> 1)
    store_v4(&mut w, 45);

    // 46..56: half-float & exponent/round converts.
    mov_lit(&mut w, 1, 0x3C00_BC01);
    mov_lit(&mut w, 2, 0x0001_8000);
    w.push(vop1(0x0B, 4, 257)); // 46: v_cvt_f32_f16
    store_v4(&mut w, 46);
    w.extend([vop1(0x0B, 4, 0xF9), 0x0605_0601]); // 47: SDWA v_cvt_f32_f16 WORD_1
    store_v4(&mut w, 47);
    w.extend(vop3(0x311, 4, 257, 258, 0, 1, 2, false, 0)); // 48: v_pack_b32_f16(|v1|, -v2)
    store_v4(&mut w, 48);
    mov_lit(&mut w, 1, 0x3F80_3000); // 1 + 2^-10 + 2^-11 (odd tie)
    mov_lit(&mut w, 2, 65520.0f32.to_bits());
    w.push(vop1(0x0A, 4, 257)); // 49: v_cvt_f16_f32 (RNE -> 0x3C02)
    store_v4(&mut w, 49);
    w.push(vop2(0x2F, 4, 257, 2)); // 50: v_cvt_pkrtz_f16_f32 (RTZ -> 0x7BFF_3C01)
    store_v4(&mut w, 50);
    mov_lit(&mut w, 1, (-3.5f32).to_bits());
    mov_lit(&mut w, 2, 3);
    w.extend(vop3(0x362, 4, 257, 258, 0, 0, 0, false, 0)); // 51: v_ldexp_f32(-3.5, 3) = -28.0
    store_v4(&mut w, 51);
    w.push(vop1(0x40, 4, 257)); // 52: v_frexp_mant_f32(-3.5) = -0.875
    store_v4(&mut w, 52);
    w.push(vop1(0x3F, 4, 257)); // 53: v_frexp_exp_i32_f32(-3.5) = 2
    store_v4(&mut w, 53);
    w.push(vop1(0x0D, 4, 257)); // 54: v_cvt_flr_i32_f32(-3.5) = -4
    store_v4(&mut w, 54);
    w.push(vop1(0x0C, 4, 257)); // 55: v_cvt_rpi_i32_f32(-3.5) = -3
    store_v4(&mut w, 55);
    mov_lit(&mut w, 1, 0x3EFF_FFFF); // 0.5 - ulp: RPI = floor(0.49999997 + 0.5)
    w.push(vop1(0x0C, 4, 257)); // 56: v_cvt_rpi_i32_f32(0.5 - ulp)
    store_v4(&mut w, 56);
    w.push(0xBF81_0000);
    w
}

const SWEEP_EXPECTED: [(&str, u32); 57] = [
    ("v_cmp_f_f32(qNaN,1)", 0),
    ("v_cmp_o_f32(qNaN,1)", 0),
    ("v_cmp_u_f32(qNaN,1)", 1),
    ("v_cmp_nge_f32(qNaN,1)", 1),
    ("v_cmp_nlg_f32(qNaN,1)", 1),
    ("v_cmp_ngt_f32(qNaN,1)", 1),
    ("v_cmp_nle_f32(qNaN,1)", 1),
    ("v_cmp_nlt_f32(qNaN,1)", 1),
    ("v_cmp_tru_f32(qNaN,1)", 1),
    ("v_cmp_f_i32", 0),
    ("v_cmp_t_u32", 1),
    ("v_cmp_class_f32(-Inf, bit 2)", 1),
    ("v_cmp_class_f32(|-Inf|, bit 9)", 1),
    ("v_cmpx_class_f32(-Inf, bit 2)", 1),
    ("v_fmamk_f32", 0.875f32.to_bits()),
    ("v_madmk_f32", 0.875f32.to_bits()),
    ("v_madak_f32 FTZ", (-0.375f32).to_bits()),
    ("v_min3_f32 -|0.25|", (-1.5f32).to_bits()),
    ("v_max3_f32 *2 clamp", 0.75f32.to_bits()),
    ("v_min3_i32", 0x8000_0021),
    ("v_max3_i32", 0x7FFF_FFFF),
    ("v_min3_u32", 0x7FFF_FFFF),
    ("v_max3_u32", 0xFFFF_FFFC),
    ("v_med3_i32", 0xFFFF_FFFC),
    ("v_med3_u32", 0x8000_0021),
    (
        "v_add3_u32",
        0xFFFF_FFFCu32
            .wrapping_add(0x8000_0021)
            .wrapping_add(0x7FFF_FFFF),
    ),
    ("v_and_or_b32", (0xFFFF_FFFC & 0x8000_0021) | 0x7FFF_FFFF),
    ("v_or3_b32", 0xFFFF_FFFC | 0x8000_0021 | 0x7FFF_FFFF),
    ("v_lshl_or_b32", (0xFFFF_FFFCu32 << 1) | 0x7FFF_FFFF),
    (
        "v_xad_u32",
        (0xFFFF_FFFCu32 ^ 0x8000_0021).wrapping_add(0x7FFF_FFFF),
    ),
    (
        "v_mul_hi_u32",
        ((0xFFFF_FFFCu64 * 0x8000_0021) >> 32) as u32,
    ),
    (
        "v_mul_hi_i32",
        ((-4i64 * (0x8000_0021u32 as i32 as i64)) >> 32) as u32,
    ),
    ("v_mul_u32_u24", (0x00FF_FFFCu32).wrapping_mul(0x21)),
    ("v_mul_i32_i24", (-4i32).wrapping_mul(0x21) as u32),
    (
        "v_mad_i32_i24",
        ((-4i32).wrapping_mul(0x21) as u32).wrapping_add(0x7FFF_FFFF),
    ),
    (
        "v_bfe_i32(off=24,w=16)",
        ((0x80F0_1234u32 as i32) >> 24) as u32,
    ),
    ("v_bfe_i32(width=0)", 0),
    ("v_bfi_b32", (0x80F0_1234 & 24) | (!0x80F0_1234 & 16)),
    ("v_bfrev_b32", 0x80F0_1234u32.reverse_bits()),
    ("v_bcnt_u32_b32", 0x80F0_1234u32.count_ones() + 24),
    ("v_ffbh_u32", 0),
    ("v_ffbl_b32", 2),
    ("v_ffbh_i32", 1),
    ("v_perm_b32", 0x00FF_81AA),
    (
        "v_alignbit_b32(5)",
        ((0x1234_5678u64 << 32 | 0x9ABC_DEF0) >> 5) as u32,
    ),
    ("v_alignbyte_b32(5)", 0x789A_BCDE),
    ("v_cvt_f32_f16", (-1.0f32 - (1.0f32 / 1024.0f32)).to_bits()),
    ("v_cvt_f32_f16 SDWA WORD_1", 1.0f32.to_bits()),
    ("v_pack_b32_f16 |s0|,-s1", 0x0000_3C01),
    ("v_cvt_f16_f32 RNE", 0x3C02),
    ("v_cvt_pkrtz_f16_f32 RTZ", 0x7BFF_3C01),
    ("v_ldexp_f32(-3.5, 3)", (-28.0f32).to_bits()),
    ("v_frexp_mant_f32(-3.5)", (-0.875f32).to_bits()),
    ("v_frexp_exp_i32_f32(-3.5)", 2),
    ("v_cvt_flr_i32_f32(-3.5)", (-4i32) as u32),
    ("v_cvt_rpi_i32_f32(-3.5)", (-3i32) as u32),
    ("v_cvt_rpi_i32_f32(0.5-ulp)", 0),
];

fn run_sweep(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let bytes = 4 * SWEEP_EXPECTED.len() as u64;
    let zeros = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let target = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let zero_bytes = vec![0u8; bytes as usize];
    unsafe { zeros.allocation.write(&zero_bytes) }
        .ok_or_else(|| anyhow!("sweep zero buffer is not mapped"))?;

    let words = build_sweep_words();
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
            &[vk::BufferCopy::default().size(bytes)],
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
        .ok_or_else(|| anyhow!("sweep readback buffer is not mapped"))?;
    let got: Vec<u32> = out
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let wrong: Vec<String> = got
        .iter()
        .zip(SWEEP_EXPECTED)
        .filter(|&(&got, (_, want))| got != want)
        .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:#010x}"))
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("alu2 sweep mismatch: {}", wrong.join("; ")));
    }
    println!(
        "device: {} | rdna2_sweep: {} dwords verified | timeline value {value}",
        context.name,
        got.len()
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    Ok(())
}

const fn vop3_opsel(
    op: u32,
    vdst: u32,
    src0: u32,
    src1: u32,
    src2: u32,
    abs: u8,
    neg: u8,
    clamp: bool,
    omod: u8,
    opsel: u8,
) -> [u32; 2] {
    let w0 = 0xD400_0000
        | (op << 16)
        | ((clamp as u32) << 15)
        | (((opsel as u32) & 0xF) << 11)
        | (((abs as u32) & 7) << 8)
        | vdst;
    let w1 =
        ((neg as u32 & 7) << 29) | ((omod as u32 & 3) << 27) | (src2 << 18) | (src1 << 9) | src0;
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
const fn vop3p(
    op: u32,
    vdst: u32,
    src0: u32,
    src1: u32,
    src2: u32,
    neg: u8,
    neg_hi: u8,
    opsel: u8,
    opsel_hi: u8,
    clamp: bool,
) -> [u32; 2] {
    let w0 = 0xCC00_0000
        | (op << 16)
        | ((clamp as u32) << 15)
        | ((((opsel_hi as u32) >> 2) & 1) << 14)
        | (((opsel as u32) & 7) << 11)
        | (((neg_hi as u32) & 7) << 8)
        | vdst;
    let w1 = ((neg as u32 & 7) << 29)
        | (((opsel_hi as u32) & 3) << 27)
        | (src2 << 18)
        | (src1 << 9)
        | src0;
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
const fn sdwa_half_ext(
    src0: u32,
    src0_sel: u32,
    src0_sext: bool,
    src0_neg: bool,
    src0_abs: bool,
    src1_sel: u32,
    src1_sext: bool,
    src1_neg: bool,
    src1_abs: bool,
    dst_sel: u32,
    dst_unused: u32,
    clamp: bool,
    omod: u32,
) -> u32 {
    src0 | (dst_sel << 8)
        | (dst_unused << 11)
        | ((clamp as u32) << 13)
        | (omod << 14)
        | (src0_sel << 16)
        | ((src0_sext as u32) << 19)
        | ((src0_neg as u32) << 20)
        | ((src0_abs as u32) << 21)
        | (src1_sel << 24)
        | ((src1_sext as u32) << 27)
        | ((src1_neg as u32) << 28)
        | ((src1_abs as u32) << 29)
}

fn build_half_words() -> Vec<u32> {
    let mut w = Vec::new();
    let store_v4 = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0x7E0A_02FF, 4 * idx, 0xDC70_8000, 0x0000_0405]);
    };
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };

    // 0: v_pk_add_f16 (default opsel=0, opsel_hi=0b111)
    mov_lit(&mut w, 1, 0x4000_3C00); // lo=1.0, hi=2.0
    mov_lit(&mut w, 2, 0xC200_3800); // lo=0.5, hi=-3.0
    w.extend(vop3p(0x00F, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v4(&mut w, 0);

    // 1: v_pk_add_f16 opsel/opsel_hi/neg_hi/clamp
    mov_lit(&mut w, 2, 0x3E00_BC00); // lo=-1.0, hi=1.5
    w.extend(vop3p(0x00F, 4, 257, 258, 0, 0, 0b10, 0b01, 0b110, true));
    store_v4(&mut w, 1);

    // 2: v_pk_mul_f16 with subnormal * normal
    mov_lit(&mut w, 1, 0x0001_3C00); // lo=1.0, hi=2^-24
    mov_lit(&mut w, 2, 0x7800_4000); // lo=2.0, hi=32768.0
    w.extend(vop3p(0x010, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v4(&mut w, 2);

    // 3: v_pk_fma_f16 single-rounding proof in lo lane (16+2^-6) + (2^-7 - 2^-27) -> 0x4C01
    mov_lit(&mut w, 1, 0x3C00_3001); // lo=2^-3*(1+2^-10), hi=1.0
    mov_lit(&mut w, 2, 0x3800_2BFE); // lo=2^-4*(1-2^-10), hi=0.5
    mov_lit(&mut w, 3, 0xB400_4C01); // lo=16+2^-6, hi=-0.25
    w.extend(vop3p(0x00E, 4, 257, 258, 259, 0, 0, 0, 0b111, false));
    store_v4(&mut w, 3);

    // 4..5: v_pk_min_f16 and v_pk_max_f16 (NaN skip and -0 < +0)
    mov_lit(&mut w, 1, 0x8000_7E00); // lo=qNaN, hi=-0.0
    mov_lit(&mut w, 2, 0x0000_3C00); // lo=1.0, hi=+0.0
    w.extend(vop3p(0x011, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v4(&mut w, 4);
    mov_lit(&mut w, 2, 0x0000_7D00); // lo=sNaN, hi=+0.0
    w.extend(vop3p(0x012, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v4(&mut w, 5);

    // 6: v_pk_fmac_f16 (VOP2 0x3c)
    mov_lit(&mut w, 4, 0x4000_3800); // lo=0.5, hi=2.0
    mov_lit(&mut w, 1, 0xBC00_3C00); // lo=1.0, hi=-1.0
    mov_lit(&mut w, 2, 0x3800_4000); // lo=2.0, hi=0.5
    w.push(vop2(0x3C, 4, 257, 2));
    store_v4(&mut w, 6);

    // 7..8: v_fma_mixlo_f16 and v_fma_mixhi_f16 preserving opposite half of v4
    mov_lit(&mut w, 4, 0xBEEF_DEAD);
    mov_lit(&mut w, 1, 2.0f32.to_bits());
    mov_lit(&mut w, 2, 0xC200_1234); // hi = -3.0f16
    mov_lit(&mut w, 3, 0.5f32.to_bits());
    w.extend(vop3p(
        0x021, 4, 257, 258, 259, 0, 0b010, 0b010, 0b010, false,
    ));
    store_v4(&mut w, 7);
    mov_lit(&mut w, 1, (-1.5f32).to_bits());
    mov_lit(&mut w, 2, 0x0000_4000); // lo = 2.0f16
    mov_lit(&mut w, 3, 0x3C00_0000); // hi = 1.0f16
    w.extend(vop3p(0x022, 4, 257, 258, 259, 0, 0, 0b100, 0b110, false));
    store_v4(&mut w, 8);

    // 9..11: scalar f16 (v_add_f16 VOP3 opsel/omod/clamp, v_subrev_f16 VOP2, v_med3_f16 NaN)
    mov_lit(&mut w, 4, 0x1234_5678);
    mov_lit(&mut w, 1, 0x3800_0000); // hi=0.5
    mov_lit(&mut w, 2, 0x0000_B400); // lo=-0.25
    w.extend(vop3_opsel(0x132, 4, 257, 258, 0, 0, 0, true, 1, 0b1001));
    store_v4(&mut w, 9);
    mov_lit(&mut w, 1, 0x0000_3C00); // lo=1.0
    mov_lit(&mut w, 2, 0x0000_4200); // lo=3.0
    w.push(vop2(0x34, 4, 257, 2)); // v_subrev_f16: 3.0 - 1.0 = 2.0 into lo, keep hi=0x3800
    store_v4(&mut w, 10);
    mov_lit(&mut w, 1, 0x7E00_3E00); // hi=qNaN, lo=1.5
    mov_lit(&mut w, 2, 0xC000_0000); // hi=-2.0
    mov_lit(&mut w, 3, 0x3E00_0000); // hi=1.5
    w.extend(vop3_opsel(0x357, 4, 257, 258, 259, 0, 0, false, 0, 0b0111));
    store_v4(&mut w, 11);

    // 12..15: packed 16-bit int (saturating add/sub, mul_lo with opsel, ashrrev with &15)
    mov_lit(&mut w, 1, 0x8AD0_7530); // (30000, -30000)
    mov_lit(&mut w, 2, 0xD8F0_2710); // (10000, -10000)
    w.extend(vop3p(0x002, 4, 257, 258, 0, 0, 0, 0, 0b111, true));
    store_v4(&mut w, 12);
    mov_lit(&mut w, 1, 0x01F4_000A); // (10, 500)
    mov_lit(&mut w, 2, 0x0064_0014); // (20, 100)
    w.extend(vop3p(0x00B, 4, 257, 258, 0, 0, 0, 0, 0b111, true));
    store_v4(&mut w, 13);
    mov_lit(&mut w, 1, 0x0010_1234);
    mov_lit(&mut w, 2, 0x0100_0002);
    w.extend(vop3p(0x001, 4, 257, 258, 0, 0, 0, 0b10, 0b01, false));
    store_v4(&mut w, 14);
    mov_lit(&mut w, 1, 0x0004_0011); // amounts: lo=17&15=1, hi=4
    mov_lit(&mut w, 2, 0xFFF0_8004);
    w.extend(vop3p(0x006, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v4(&mut w, 15);

    // 16..20: scalar 16-bit int + 32-bit mad
    mov_lit(&mut w, 4, 0x1111_2222);
    mov_lit(&mut w, 1, 0xC350_0000); // hi = 50000
    mov_lit(&mut w, 2, 0x0000_7530); // lo = 30000
    w.extend(vop3_opsel(0x303, 4, 257, 258, 0, 0, 0, true, 0, 0b1001));
    store_v4(&mut w, 16);
    mov_lit(&mut w, 1, 0x0000_FF9C); // -100
    mov_lit(&mut w, 2, 0x0000_0032); // 50
    mov_lit(&mut w, 3, 0x0000_FFFB); // -5
    w.extend(vop3_opsel(0x358, 4, 257, 258, 259, 0, 0, false, 0, 0));
    store_v4(&mut w, 17);
    mov_lit(&mut w, 1, 0x0000_FFFD); // -3
    mov_lit(&mut w, 2, 0x0000_000A); // 10
    mov_lit(&mut w, 3, 0x0000_0005); // 5
    w.extend(vop3_opsel(0x35E, 4, 257, 258, 259, 0, 0, false, 0, 0));
    store_v4(&mut w, 18);
    mov_lit(&mut w, 2, 0x03E8_0000); // hi = 1000
    mov_lit(&mut w, 3, 50_000);
    w.extend(vop3_opsel(0x375, 4, 257, 258, 259, 0, 0, false, 0, 0b0010)); // v_mad_i32_i16
    store_v4(&mut w, 19);
    mov_lit(&mut w, 1, 0x9C40_0000); // hi = 40000
    mov_lit(&mut w, 2, 0x0000_0002); // lo = 2
    mov_lit(&mut w, 3, 100_000);
    w.extend(vop3_opsel(0x373, 4, 257, 258, 259, 0, 0, false, 0, 0b0001)); // v_mad_u32_u16
    store_v4(&mut w, 20);

    // 21..26: pack & 16-bit converts
    mov_lit(&mut w, 1, (-40_000i32) as u32);
    mov_lit(&mut w, 2, 40_000);
    w.extend(vop3_opsel(0x36B, 4, 257, 258, 0, 0, 0, false, 0, 0)); // v_cvt_pk_i16_i32
    store_v4(&mut w, 21);
    mov_lit(&mut w, 1, 0x0001_0000);
    mov_lit(&mut w, 2, 42);
    w.extend(vop3_opsel(0x36A, 4, 257, 258, 0, 0, 0, false, 0, 0)); // v_cvt_pk_u16_u32
    store_v4(&mut w, 22);
    mov_lit(&mut w, 1, (-1.5f32).to_bits());
    mov_lit(&mut w, 2, 0.5f32.to_bits());
    w.extend(vop3_opsel(0x368, 4, 257, 258, 0, 0, 0, false, 0, 0)); // v_cvt_pknorm_i16_f32
    store_v4(&mut w, 23);
    mov_lit(&mut w, 1, 0x0000_7E00); // lo=qNaN
    mov_lit(&mut w, 2, 0x3800_0000); // hi=0.5
    w.extend(vop3_opsel(0x313, 4, 257, 258, 0, 0, 0, false, 0, 0b0010)); // v_cvt_pknorm_u16_f16
    store_v4(&mut w, 24);
    mov_lit(&mut w, 4, 0xDEAD_BEEF);
    mov_lit(&mut w, 1, 0xFFE7_0000); // hi=-25
    w.extend(vop3_opsel(0x1D1, 4, 257, 0, 0, 0, 0, false, 0, 0b1001)); // v_cvt_f16_i16 -> hi
    store_v4(&mut w, 25);
    mov_lit(&mut w, 1, 0x0000_C380); // lo=-3.75
    w.push(vop1(0x53, 4, 257)); // v_cvt_i16_f16 -> lo, keep hi=0xCE40
    store_v4(&mut w, 26);

    // 27..28: v_fmac_f16 (VOP2 single-rounding exact, and VOP3 abs/neg/clamp preserving hi)
    mov_lit(&mut w, 4, 0xDEAD_4C01); // lo=16+2^-6, hi=0xDEAD
    mov_lit(&mut w, 1, 0x3C00_3001); // lo=2^-3*(1+2^-10), hi=1.0
    mov_lit(&mut w, 2, 0x3800_2BFE); // lo=2^-4*(1-2^-10), hi=0.5
    w.push(vop2(0x36, 4, 257, 2)); // v_fmac_f16 v4, v1, v2 -> 0xDEAD_4C01
    store_v4(&mut w, 27);
    mov_lit(&mut w, 4, 0x1234_3800); // hi=0x1234, lo=0.5
    mov_lit(&mut w, 1, 0x0000_C000); // lo=-2.0
    mov_lit(&mut w, 2, 0x0000_B800); // lo=-0.5
    w.extend(vop3_opsel(0x136, 4, 257, 258, 0, 1, 2, true, 0, 0)); // |-2.0| * -(-0.5) + 0.5 = 1.5 -> clamp 1.0 (0x3C00)
    store_v4(&mut w, 28);

    // 29..30: v_rcp_f16 (VOP1 preserving hi, VOP3 exact 0x07FF -> 0x7001)
    mov_lit(&mut w, 4, 0xBEEF_0000);
    mov_lit(&mut w, 1, 0x0000_3800); // lo=0.5
    w.push(vop1(0x54, 4, 257)); // rcp(0.5)=2.0 -> 0xBEEF_4000
    store_v4(&mut w, 29);
    mov_lit(&mut w, 2, 0x0000_07FF);
    w.extend(vop3_opsel(0x1D4, 4, 258, 0, 0, 0, 0, false, 0, 0)); // rcp(0x07FF) = 0x7001 -> 0xBEEF_7001
    store_v4(&mut w, 30);

    // 31..32: v_rsq_f16 (VOP1 preserving hi, VOP3 negative -> 0xFE00)
    mov_lit(&mut w, 4, 0xCAFE_0000);
    mov_lit(&mut w, 1, 0x0000_4400); // lo=4.0
    w.push(vop1(0x56, 4, 257)); // rsq(4.0)=0.5 -> 0xCAFE_3800
    store_v4(&mut w, 31);
    mov_lit(&mut w, 2, 0x0000_BC00); // lo=-1.0
    w.extend(vop3_opsel(0x1D6, 4, 258, 0, 0, 0, 0, false, 0, 0)); // rsq(-1.0) = 0xFE00 -> 0xCAFE_FE00
    store_v4(&mut w, 32);

    // 33..34: f16 compares & class (v_cmp_eq_f16(-0,+0), v_cmp_class_f16 |-subnormal|)
    mov_lit(&mut w, 1, 0x0000_8000); // lo=-0.0
    mov_lit(&mut w, 2, 0x0000_0000); // lo=+0.0
    w.push(vopc(0xCA, 257, 2)); // v_cmp_eq_f16 vcc, v1, v2 (-0.0 == +0.0 -> 1)
    w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]); // v4 = vcc ? 1 : 0
    store_v4(&mut w, 33);
    mov_lit(&mut w, 1, 0x0000_8001); // lo=-subnormal
    mov_lit(&mut w, 2, 0x0080); // bit 7 = positive subnormal
    w.extend(vop3_opsel(0x08F, 106, 257, 258, 0, 1, 0, false, 0, 0)); // v_cmp_class_f16 vcc, |v1|, v2
    w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
    store_v4(&mut w, 34);

    // 35: mix f16 constant (v_fma_mixlo_f16 with inline 2.0 * literal hi 1.5 + inline -0.5)
    mov_lit(&mut w, 4, 0xABCD_0000);
    w.extend(vop3p(0x021, 4, 244, 255, 241, 0, 0, 0b010, 0b111, false));
    w.push(0x3E00_BC00);
    store_v4(&mut w, 35);

    // 36..38: SDWA on scalar half ops
    mov_lit(&mut w, 4, 0x1111_2222);
    mov_lit(&mut w, 1, 0xC000_0000); // hi=-2.0
    mov_lit(&mut w, 2, 0x0000_3800); // lo=0.5
    w.extend([
        vop2(0x32, 4, 0xF9, 2), // v_add_f16_sdwa v4, |v1.hi|, -v2.lo -> WORD_1 PRESERVE
        sdwa_half_ext(
            1, 5, false, false, true, 4, false, true, false, 5, 2, false, 0,
        ),
    ]);
    store_v4(&mut w, 36);
    mov_lit(&mut w, 1, 0x0000_FB00); // BYTE_1 = 0xFB (-5)
    w.extend([
        vop1(0x51, 4, 0xF9), // v_cvt_f16_i16_sdwa v4, sext(v1.byte1) -> WORD_0 PAD
        sdwa_half_ext(
            1, 1, true, false, false, 6, false, false, false, 4, 0, false, 0,
        ),
    ]);
    store_v4(&mut w, 37);
    mov_lit(&mut w, 1, 0xC500_0000); // hi=-5.0
    w.extend([
        vop1(0x53, 4, 0xF9), // v_cvt_i16_f16_sdwa v4, v1.hi -> BYTE_0 SEXT
        sdwa_half_ext(
            1, 5, false, false, false, 6, false, false, false, 0, 1, false, 0,
        ),
    ]);
    store_v4(&mut w, 38);

    // 39..42: opsel on v_pack_b32_f16, v_cvt_f16_f32 clamp preserving hi, integer saturating clamp
    mov_lit(&mut w, 1, 0x4000_3800); // lo=0.5, hi=2.0
    mov_lit(&mut w, 2, 0xC200_3C00); // lo=1.0, hi=-3.0
    w.extend(vop3_opsel(0x311, 4, 257, 258, 0, 0, 0, false, 0, 0b0011)); // pack(v1.hi=2.0, v2.hi=-3.0)
    store_v4(&mut w, 39);
    mov_lit(&mut w, 1, 2.5f32.to_bits());
    w.extend(vop3_opsel(0x18A, 4, 257, 0, 0, 0, 0, true, 0, 0)); // cvt_f16_f32(2.5) clamp -> 1.0 (0x3C00), keep hi=0xC200
    store_v4(&mut w, 40);
    mov_lit(&mut w, 1, 0xFFFF_FFF0);
    mov_lit(&mut w, 2, 0x0000_0100);
    w.extend(vop3_opsel(0x125, 4, 257, 258, 0, 0, 0, true, 0, 0)); // v_add_nc_u32 clamp -> u32::MAX
    store_v4(&mut w, 41);
    mov_lit(&mut w, 4, 0xAAAA_BBBB);
    w.extend([
        vop2(0x25, 4, 0xF9, 2), // v_add_nc_u32_sdwa v4, v1, v2 clamp WORD_1 PRESERVE -> 0xFFFF_BBBB
        sdwa_half_ext(
            1, 6, false, false, false, 6, false, false, false, 5, 2, true, 0,
        ),
    ]);
    store_v4(&mut w, 42);

    w.push(0xBF81_0000);
    w
}

const HALF_EXPECTED: [(&str, u32); 43] = [
    ("v_pk_add_f16 plain", 0xBC00_3E00),
    ("v_pk_add_f16 opsel/neg_hi/clamp", 0x0000_3C00),
    ("v_pk_mul_f16 subnormal", 0x1800_4000),
    ("v_pk_fma_f16 single-round", 0x3400_4C01),
    ("v_pk_min_f16 NaN/-0", 0x8000_3C00),
    ("v_pk_max_f16 NaN/+0", 0x0000_7E00),
    ("v_pk_fmac_f16", 0x3E00_4100),
    ("v_fma_mixlo_f16", 0xBEEF_4680),
    ("v_fma_mixhi_f16", 0xC000_4680),
    ("v_add_f16 opsel[3] omod*2 clamp", 0x3800_5678),
    ("v_subrev_f16 preserve hi", 0x3800_4000),
    ("v_med3_f16 NaN fallback", 0x3800_C000),
    ("v_pk_add_i16 clamp", 0x8000_7FFF),
    ("v_pk_sub_u16 clamp", 0x0190_0000),
    ("v_pk_mul_lo_u16 opsel", 0x0020_3400),
    ("v_pk_ashrrev_i16 &15", 0xFFFF_C002),
    ("v_add_nc_u16 opsel[3] clamp", 0xFFFF_2222),
    ("v_med3_i16 preserve hi", 0xFFFF_FFFB),
    ("v_mad_i16 preserve hi", 0xFFFF_FFE7),
    ("v_mad_i32_i16 opsel", 47_000),
    ("v_mad_u32_u16 opsel", 180_000),
    ("v_cvt_pk_i16_i32", 0x7FFF_8000),
    ("v_cvt_pk_u16_u32", 0x002A_FFFF),
    ("v_cvt_pknorm_i16_f32", 0x4000_8001),
    ("v_cvt_pknorm_u16_f16", 0x8000_0000),
    ("v_cvt_f16_i16 opsel[3]", 0xCE40_BEEF),
    ("v_cvt_i16_f16 preserve hi", 0xCE40_FFFD),
    ("v_fmac_f16 single-round", 0xDEAD_4C01),
    ("v_fmac_f16 VOP3 abs/neg/clamp", 0x1234_3C00),
    ("v_rcp_f16 preserve hi", 0xBEEF_4000),
    ("v_rcp_f16 VOP3 0x07FF->0x7001", 0xBEEF_7001),
    ("v_rsq_f16 preserve hi", 0xCAFE_3800),
    ("v_rsq_f16 VOP3 neg->0xFE00", 0xCAFE_FE00),
    ("v_cmp_eq_f16(-0,+0)", 1),
    ("v_cmp_class_f16(|-subnormal|)", 1),
    ("v_fma_mixlo_f16 f16 consts", 0xABCD_4100),
    ("v_add_f16_sdwa WORD_1 PRESERVE", 0x3E00_2222),
    ("v_cvt_f16_i16_sdwa sext BYTE_1", 0x0000_C500),
    ("v_cvt_i16_f16_sdwa BYTE_0 SEXT", 0xFFFF_FFFB),
    ("v_pack_b32_f16 opsel=0b11", 0xC200_4000),
    ("v_cvt_f16_f32 clamp preserve hi", 0xC200_3C00),
    ("v_add_nc_u32 clamp", u32::MAX),
    ("v_add_nc_u32_sdwa clamp PRESERVE", 0xFFFF_BBBB),
];

fn run_half_sweep(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let bytes = 4 * HALF_EXPECTED.len() as u64;
    let zeros = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let target = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let zero_bytes = vec![0u8; bytes as usize];
    unsafe { zeros.allocation.write(&zero_bytes) }
        .ok_or_else(|| anyhow!("half zero buffer is not mapped"))?;

    let words = build_half_words();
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
            &[vk::BufferCopy::default().size(bytes)],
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
        .ok_or_else(|| anyhow!("half readback buffer is not mapped"))?;
    let got: Vec<u32> = out
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let wrong: Vec<String> = got
        .iter()
        .zip(HALF_EXPECTED)
        .filter(|&(&got, (_, want))| got != want)
        .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:#010x}"))
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("alu2 half mismatch: {}", wrong.join("; ")));
    }
    println!(
        "device: {} | half_sweep: {} dwords verified | timeline value {value}",
        context.name,
        got.len()
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    Ok(())
}

const SWEEP1_EXPECTED: [(&str, u32); 18] = [
    ("v_bfm_b32 8/12", 0x000F_F000),
    ("v_bfm_b32 31/1", 0xFFFF_FFFE),
    ("v_bfm_b32 32/4 (wraps to 0)", 0),
    ("v_cvt_pk_u8_f32 lane0 0.5->0", 0xDEAD_BE00),
    ("v_cvt_pk_u8_f32 lane1 1.5->2", 0xDEAD_0200),
    ("v_cvt_pk_u8_f32 lane2 2.5->2", 0xDE02_0200),
    ("v_cvt_pk_u8_f32 lane3 254.5->254", 0xFE02_0200),
    ("v_cvt_pk_u8_f32 NaN->0", 0xDEAD_BE00),
    ("v_cvt_pk_u8_f32 -|260.0|->0", 0x1234_5600),
    ("v_cvt_pk_u8_f32 -(-254.6)->255", 0x1234_FF78),
    ("v_cvt_f16_f32 mul:2", 0xBEEF_3E00),
    ("v_cvt_f16_f32 mul:4 clamp", 0xCAFE_3C00),
    ("v_cvt_f16_f32 div:2 opsel[3]", 0x3600_1234),
    ("v_cvt_f16_f32 sdwa mul:2", 0x0000_3E00),
    ("v_cvt_f32_f16 opsel[0]", 2.0f32.to_bits()),
    ("v_cvt_f32_f16 -|opsel[0]| mul:2", (-4.0f32).to_bits()),
    ("v_cvt_pkrtz_f16_f32 clamp", 0x3C00_0000),
    ("v_cmp_lt_f16 opsel[1]", 1),
];

fn run_alu_sweep1(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let bytes = 4 * SWEEP1_EXPECTED.len() as u64;
    let zeros = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let target = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let zero_bytes = vec![0u8; bytes as usize];
    unsafe { zeros.allocation.write(&zero_bytes) }
        .ok_or_else(|| anyhow!("sweep1 zero buffer is not mapped"))?;

    let mut w = Vec::new();
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([0x7E00_02FF | (vreg << 17), lit]);
    };
    let store_v4 = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0x7E0A_02FF, 4 * idx, 0xDC70_8000, 0x0000_0405]);
    };
    let vop3_opsel =
        |op: u32, vdst: u32, src: [u32; 3], abs: u8, neg: u8, clamp: bool, omod: u8, opsel: u8| {
            let w0 = 0xD400_0000
                | (op << 16)
                | ((clamp as u32) << 15)
                | (((opsel as u32) & 0xF) << 11)
                | ((abs as u32) << 8)
                | vdst;
            let w1 = ((neg as u32) << 29)
                | ((omod as u32) << 27)
                | (src[2] << 18)
                | (src[1] << 9)
                | src[0];
            [w0, w1]
        };

    // 0..2: v_bfm_b32
    w.extend(vop3_opsel(0x363, 4, [0x88, 0x8C, 0], 0, 0, false, 0, 0));
    store_v4(&mut w, 0);
    w.extend(vop3_opsel(0x363, 4, [0x9F, 0x81, 0], 0, 0, false, 0, 0));
    store_v4(&mut w, 1);
    w.extend(vop3_opsel(0x363, 4, [0xA0, 0x84, 0], 0, 0, false, 0, 0));
    store_v4(&mut w, 2);

    // 3..9: v_cvt_pk_u8_f32 (RNE ties, NaN, abs/neg on src0)
    mov_lit(&mut w, 4, 0xDEAD_BEEF);
    mov_lit(&mut w, 1, 0.5f32.to_bits());
    w.extend(vop3_opsel(0x15E, 4, [257, 0x80, 260], 0, 0, false, 0, 0));
    store_v4(&mut w, 3);
    mov_lit(&mut w, 1, 1.5f32.to_bits());
    w.extend(vop3_opsel(0x15E, 4, [257, 0x81, 260], 0, 0, false, 0, 0));
    store_v4(&mut w, 4);
    mov_lit(&mut w, 1, 2.5f32.to_bits());
    w.extend(vop3_opsel(0x15E, 4, [257, 0x82, 260], 0, 0, false, 0, 0));
    store_v4(&mut w, 5);
    mov_lit(&mut w, 1, 254.5f32.to_bits());
    w.extend(vop3_opsel(0x15E, 4, [257, 0x83, 260], 0, 0, false, 0, 0));
    store_v4(&mut w, 6);
    mov_lit(&mut w, 1, 0x7FC0_0001);
    mov_lit(&mut w, 2, 0xDEAD_BEEF);
    w.extend(vop3_opsel(0x15E, 4, [257, 0x80, 258], 0, 0, false, 0, 0));
    store_v4(&mut w, 7);
    mov_lit(&mut w, 1, 260.0f32.to_bits());
    mov_lit(&mut w, 2, 0x1234_5678);
    w.extend(vop3_opsel(0x15E, 4, [257, 0x80, 258], 1, 1, false, 0, 0)); // -|260| -> 0
    store_v4(&mut w, 8);
    mov_lit(&mut w, 1, (-254.6f32).to_bits());
    w.extend(vop3_opsel(0x15E, 4, [257, 0x81, 258], 0, 1, false, 0, 0)); // -(-254.6) -> 255
    store_v4(&mut w, 9);

    // 10..13: v_cvt_f16_f32 omod & opsel[3]
    mov_lit(&mut w, 1, 0.75f32.to_bits());
    mov_lit(&mut w, 4, 0xBEEF_0000);
    w.extend(vop3_opsel(0x18A, 4, [257, 0, 0], 0, 0, false, 1, 0)); // mul:2
    store_v4(&mut w, 10);
    mov_lit(&mut w, 4, 0xCAFE_0000);
    w.extend(vop3_opsel(0x18A, 4, [257, 0, 0], 0, 0, true, 2, 0)); // mul:4 clamp
    store_v4(&mut w, 11);
    mov_lit(&mut w, 4, 0xDEAD_1234);
    w.extend(vop3_opsel(0x18A, 4, [257, 0, 0], 0, 0, false, 3, 8)); // div:2 opsel[3]
    store_v4(&mut w, 12);
    w.extend([0x7E08_14F9, 0x0606_4601]); // SDWA v_cvt_f16_f32 v4, v1 mul:2 DWORD
    store_v4(&mut w, 13);

    // 14..15: v_cvt_f32_f16 opsel[0]
    mov_lit(&mut w, 1, 0x4000_3C00); // hi=2.0, lo=1.0
    w.extend(vop3_opsel(0x18B, 4, [257, 0, 0], 0, 0, false, 0, 1));
    store_v4(&mut w, 14);
    mov_lit(&mut w, 1, 0xC000_3C00); // hi=-2.0
    w.extend(vop3_opsel(0x18B, 4, [257, 0, 0], 1, 1, false, 1, 1)); // -|-2.0| * 2 = -4.0
    store_v4(&mut w, 15);

    // 16: v_cvt_pkrtz_f16_f32 clamp
    mov_lit(&mut w, 1, (-0.5f32).to_bits());
    mov_lit(&mut w, 2, 2.0f32.to_bits());
    w.extend(vop3_opsel(0x12F, 4, [257, 258, 0], 0, 0, true, 0, 0));
    store_v4(&mut w, 16);

    // 17: v_cmp_lt_f16 opsel[1]
    mov_lit(&mut w, 1, 0x3E00_3800); // lo=0.5
    mov_lit(&mut w, 2, 0x3E00_C400); // hi=1.5, lo=-4.0
    w.extend([
        0xD4C9_106A, // v_cmp_lt_f16 vcc, v1, v2 opsel[1]=1
        0x0002_0501,
        0xD501_0004, // v_cndmask_b32 v4, 0, 1, vcc
        0x01A9_0280,
    ]);
    store_v4(&mut w, 17);
    w.push(0xBF81_0000);

    let code: Vec<u8> = w.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 6)?;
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
            &[vk::BufferCopy::default().size(bytes)],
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
        .ok_or_else(|| anyhow!("sweep1 readback buffer is not mapped"))?;
    let got: Vec<u32> = out
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let wrong: Vec<String> = got
        .iter()
        .zip(SWEEP1_EXPECTED)
        .filter(|&(&got, (_, want))| got != want)
        .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:#010x}"))
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("alu2 sweep1 mismatch: {}", wrong.join("; ")));
    }
    println!(
        "device: {} | sweep1: {} dwords verified | bfm {:#x} | cvt_pk_u8 {:#x} | cvt_f16 {:#x}/{:#x} | pkrtz_clamp {:#x} | timeline value {value}",
        context.name,
        got.len(),
        got[0],
        got[6],
        got[10],
        got[12],
        got[16],
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    Ok(())
}

fn build_sweep4a_words() -> Vec<u32> {
    let mut w = Vec::new();
    let store_v4 = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0x7E0A_02FF, 4 * idx, 0xDC70_8000, 0x0000_0405]);
    };
    let store_cmp = |w: &mut Vec<u32>, cmp: &[u32], idx: u32| {
        w.extend_from_slice(cmp);
        w.extend([
            0xD501_0004,
            (106 << 18) | (129 << 9) | 128, // v_cndmask_b32 v4, 0, 1, vcc
        ]);
        store_v4(w, idx);
    };
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };

    // 0..2: v_xnor_b32 (VOP2, VOP3 with literal, SDWA BYTE_0 sext + WORD_1 -> WORD_0 PRESERVE)
    mov_lit(&mut w, 1, 0xF0F0_0F0F);
    mov_lit(&mut w, 2, 0xFF00_00FF);
    w.push(vop2(0x1E, 4, 257, 2)); // 0: v_xnor_b32 v4, v1, v2
    store_v4(&mut w, 0);
    w.extend(vop3(0x11E, 4, 255, 257, 0, 0, 0, false, 0)); // 1: VOP3 v_xnor_b32 v4, lit(0x55AA55AA), v1
    w.push(0x55AA_55AA);
    store_v4(&mut w, 1);
    mov_lit(&mut w, 4, 0x1234_5678);
    mov_lit(&mut w, 1, 0x0000_0080); // BYTE_0 = 0x80 (-128 when sext)
    mov_lit(&mut w, 2, 0x00FF_0000); // WORD_1 = 0x00FF
    w.extend([
        vop2(0x1E, 4, 0xF9, 2), // 2: v_xnor_b32_sdwa
        sdwa_half_ext(
            1, 0, true, false, false, 5, false, false, false, 4, 2, false, 0,
        ),
    ]);
    store_v4(&mut w, 2);

    // 3..7: 16-bit integer compares (i16/u16, VOP3 opsel, SDWA sext, v_cmpx_ne_u16)
    mov_lit(&mut w, 1, 0x0000_8000); // -32768 (i16) / 32768 (u16)
    mov_lit(&mut w, 2, 0x0000_0001); // 1
    store_cmp(&mut w, &[vopc(0x89, 257, 2)], 3); // v_cmp_lt_i16 vcc, v1, v2 -> 1
    store_cmp(&mut w, &[vopc(0xA9, 257, 2)], 4); // v_cmp_lt_u16 vcc, v1, v2 -> 0
    mov_lit(&mut w, 1, 0x0000_FFFF); // lo = -1
    mov_lit(&mut w, 2, 0xFFFE_0000); // hi = -2
    w.extend(vop3_opsel(0x08E, 6, 257, 258, 0, 0, 0, false, 0, 0b0010)); // 5: v_cmp_ge_i16 s[6:7], v1.lo, v2.hi -> 1
    w.extend([0xD501_0004, (6 << 18) | (129 << 9) | 128]); // v4 = s[6:7] ? 1 : 0
    store_v4(&mut w, 5);
    mov_lit(&mut w, 1, 0x0000_0080); // BYTE_0 = -128 (sext)
    mov_lit(&mut w, 2, 0x0000_0001); // BYTE_0 = 1
    store_cmp(
        &mut w,
        &[
            vopc(0x89, 0xF9, 2), // 6: v_cmp_lt_i16_sdwa vcc, sext(v1.BYTE_0), v2.BYTE_0
            sdwa_half_ext(
                1, 0, true, false, false, 0, false, false, false, 6, 0, false, 0,
            ),
        ],
        6,
    );
    mov_lit(&mut w, 1, 0x0000_8000);
    mov_lit(&mut w, 2, 0x0000_8001);
    w.extend([
        0xBE8C_047E,        // s_mov_b64 s[12:13], exec
        0x7E08_0280,        // v_mov_b32 v4, 0
        vopc(0xBD, 257, 2), // 7: v_cmpx_ne_u16 exec, v1, v2
        0x7E08_0287,        // v_mov_b32 v4, 7
        0xBEFE_040C,        // s_mov_b64 exec, s[12:13]
    ]);
    store_v4(&mut w, 7);

    // 8..25: 10 unary VOP1 f16 ops + VOP3 abs/neg/clamp + SDWA + dst.hi preserve
    mov_lit(&mut w, 4, 0xDEAD_0000);
    mov_lit(&mut w, 1, 0x0000_4400); // 4.0
    w.push(vop1(0x55, 4, 257)); // 8: v_sqrt_f16(4.0) -> 2.0 (0x4000)
    store_v4(&mut w, 8);
    mov_lit(&mut w, 1, 0x0000_8000); // -0.0
    w.push(vop1(0x55, 4, 257)); // 9: v_sqrt_f16(-0.0) -> -0.0 (0x8000)
    store_v4(&mut w, 9);
    mov_lit(&mut w, 1, 0x0000_BC00); // -1.0
    w.push(vop1(0x55, 4, 257)); // 10: v_sqrt_f16(-1.0) -> qNaN (0x7E00)
    store_v4(&mut w, 10);
    mov_lit(&mut w, 1, 0x0000_C400); // -4.0
    w.extend(vop3(0x1D5, 4, 257, 0, 0, 1, 0, true, 0)); // 11: VOP3 v_sqrt_f16(|-4.0|) clamp -> 1.0 (0x3C00)
    store_v4(&mut w, 11);

    mov_lit(&mut w, 4, 0xBEEF_0000);
    mov_lit(&mut w, 1, 0x0000_4800); // 8.0
    w.push(vop1(0x57, 4, 257)); // 12: v_log_f16(8.0) -> 3.0 (0x4200)
    store_v4(&mut w, 12);
    mov_lit(&mut w, 1, 0x0000_8000); // -0.0
    w.push(vop1(0x57, 4, 257)); // 13: v_log_f16(-0.0) -> -Inf (0xFC00)
    store_v4(&mut w, 13);

    mov_lit(&mut w, 4, 0xCAFE_0000);
    mov_lit(&mut w, 1, 0x0000_4200); // 3.0
    w.push(vop1(0x58, 4, 257)); // 14: v_exp_f16(3.0) -> 8.0 (0x4800)
    store_v4(&mut w, 14);
    mov_lit(&mut w, 1, 0x0000_FC00); // -Inf
    w.push(vop1(0x58, 4, 257)); // 15: v_exp_f16(-Inf) -> +0.0 (0x0000)
    store_v4(&mut w, 15);

    mov_lit(&mut w, 4, 0x1234_0000);
    mov_lit(&mut w, 1, 0x0000_BD00); // -1.25
    w.push(vop1(0x5B, 4, 257)); // 16: v_floor_f16(-1.25) -> -2.0 (0xC000)
    store_v4(&mut w, 16);
    mov_lit(&mut w, 1, 0x0000_B400); // -0.25
    w.push(vop1(0x5C, 4, 257)); // 17: v_ceil_f16(-0.25) -> -0.0 (0x8000)
    store_v4(&mut w, 17);
    mov_lit(&mut w, 1, 0x0000_BF00); // -1.75
    w.push(vop1(0x5D, 4, 257)); // 18: v_trunc_f16(-1.75) -> -1.0 (0xBC00)
    store_v4(&mut w, 18);
    mov_lit(&mut w, 1, 0x0000_4100); // 2.5
    w.push(vop1(0x5E, 4, 257)); // 19: v_rndne_f16(2.5) -> 2.0 (0x4000)
    store_v4(&mut w, 19);
    mov_lit(&mut w, 1, 0x0000_B800); // -0.5
    w.push(vop1(0x5E, 4, 257)); // 20: v_rndne_f16(-0.5) -> -0.0 (0x8000)
    store_v4(&mut w, 20);

    mov_lit(&mut w, 4, 0x5678_0000);
    mov_lit(&mut w, 1, 0x0000_8001); // -2^-24
    w.push(vop1(0x5F, 4, 257)); // 21: v_fract_f16(-2^-24) -> 1.0 (0x3C00)
    store_v4(&mut w, 21);
    mov_lit(&mut w, 1, 0x0000_7C00); // +Inf
    w.push(vop1(0x5F, 4, 257)); // 22: v_fract_f16(+Inf) -> qNaN (0x7E00)
    store_v4(&mut w, 22);

    mov_lit(&mut w, 4, 0x9ABC_0000);
    mov_lit(&mut w, 1, 0x0000_3400); // 0.25 rev
    w.push(vop1(0x60, 4, 257)); // 23: v_sin_f16(0.25) -> 1.0 (0x3C00)
    store_v4(&mut w, 23);
    mov_lit(&mut w, 1, 0x0000_3800); // 0.5 rev
    w.push(vop1(0x61, 4, 257)); // 24: v_cos_f16(0.5) -> -1.0 (0xBC00)
    store_v4(&mut w, 24);

    mov_lit(&mut w, 4, 0xAAAA_BBBB);
    mov_lit(&mut w, 1, 0xB400_0000); // WORD_1 = -0.25 rev
    w.extend([
        vop1(0x60, 4, 0xF9), // 25: v_sin_f16_sdwa -v1.WORD_1 -> WORD_1 PRESERVE
        sdwa_half_ext(
            1, 5, false, true, false, 6, false, false, false, 5, 2, false, 0,
        ),
    ]);
    store_v4(&mut w, 25);

    w.push(0xBF81_0000);
    w
}

const SWEEP4A_EXPECTED: [(&str, u32); 26] = [
    ("v_xnor_b32 vop2", 0xF00F_F00F),
    ("v_xnor_b32 vop3 lit", 0x5AA5_A55A),
    ("v_xnor_b32_sdwa WORD_0 PRESERVE", 0x1234_0080),
    ("v_cmp_lt_i16(-32768, 1)", 1),
    ("v_cmp_lt_u16(32768, 1)", 0),
    ("v_cmp_ge_i16 opsel[1] (-1 >= -2)", 1),
    ("v_cmp_lt_i16_sdwa sext BYTE_0", 1),
    ("v_cmpx_ne_u16(0x8000, 0x8001)", 7),
    ("v_sqrt_f16(4.0)", 0xDEAD_4000),
    ("v_sqrt_f16(-0.0)", 0xDEAD_8000),
    ("v_sqrt_f16(-1.0)", 0xDEAD_7E00),
    ("v_sqrt_f16(|-4.0|) clamp", 0xDEAD_3C00),
    ("v_log_f16(8.0)", 0xBEEF_4200),
    ("v_log_f16(-0.0)", 0xBEEF_FC00),
    ("v_exp_f16(3.0)", 0xCAFE_4800),
    ("v_exp_f16(-Inf)", 0xCAFE_0000),
    ("v_floor_f16(-1.25)", 0x1234_C000),
    ("v_ceil_f16(-0.25)", 0x1234_8000),
    ("v_trunc_f16(-1.75)", 0x1234_BC00),
    ("v_rndne_f16(2.5)", 0x1234_4000),
    ("v_rndne_f16(-0.5)", 0x1234_8000),
    ("v_fract_f16(-2^-24)", 0x5678_3C00),
    ("v_fract_f16(+Inf)", 0x5678_7E00),
    ("v_sin_f16(0.25)", 0x9ABC_3C00),
    ("v_cos_f16(0.5)", 0x9ABC_BC00),
    ("v_sin_f16_sdwa -WORD_1->WORD_1 PRESERVE", 0x3C00_BBBB),
];

fn run_sweep4a(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let bytes = 4 * SWEEP4A_EXPECTED.len() as u64;
    let zeros = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let target = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let zero_bytes = vec![0u8; bytes as usize];
    unsafe { zeros.allocation.write(&zero_bytes) }
        .ok_or_else(|| anyhow!("sweep4a zero buffer is not mapped"))?;

    let w = build_sweep4a_words();
    let code: Vec<u8> = w.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 14)?;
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
            &[vk::BufferCopy::default().size(bytes)],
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
        .ok_or_else(|| anyhow!("sweep4a readback buffer is not mapped"))?;
    let got: Vec<u32> = out
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let wrong: Vec<String> = got
        .iter()
        .zip(SWEEP4A_EXPECTED)
        .filter(|&(&got, (_, want))| got != want)
        .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:#010x}"))
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("alu2 sweep4a mismatch: {}", wrong.join("; ")));
    }
    println!(
        "device: {} | sweep4a: {} dwords verified | xnor {:#x} | cmp16 [{}, {}] | sqrt {:#x} | ceil {:#x} | fract {:#x} | sin {:#x} | timeline value {value}",
        context.name,
        got.len(),
        got[0],
        got[3],
        got[5],
        got[8],
        got[17],
        got[21],
        got[23],
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    Ok(())
}

fn build_half_live_words() -> Vec<u32> {
    let mut w = Vec::new();
    let store_v = |w: &mut Vec<u32>, vreg: u32, idx: u32| {
        w.extend([0x7E0A_02FF, 4 * idx, 0xDC70_8000, (vreg << 8) | 5]);
    };
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };

    // 0: Fresh v6 packed by v_add_f16 (.lo = 1.0 + 1.5 = 2.5) + v_mul_f16 (.hi = 2.0 * -3.0 = -6.0).
    mov_lit(&mut w, 1, 0x0000_3C00);
    mov_lit(&mut w, 2, 0x0000_3E00);
    w.push(vop2(0x32, 6, 257, 2));
    mov_lit(&mut w, 1, 0x4000_0000);
    mov_lit(&mut w, 2, 0xC200_0000);
    w.extend(vop3_opsel(0x135, 6, 257, 258, 0, 0, 0, false, 0, 0b1011));
    store_v(&mut w, 6, 0);

    // 1: Fresh v7 packed by v_fma_mixlo_f16 (.lo = -5.5) + v_fma_mixhi_f16 (.hi = -2.0).
    mov_lit(&mut w, 1, 2.0f32.to_bits());
    mov_lit(&mut w, 2, 0xC200_1234);
    mov_lit(&mut w, 3, 0.5f32.to_bits());
    w.extend(vop3p(0x021, 7, 257, 258, 259, 0, 0, 0b010, 0b010, false));
    mov_lit(&mut w, 1, (-1.5f32).to_bits());
    mov_lit(&mut w, 2, 0x0000_4000);
    mov_lit(&mut w, 3, 0x3C00_0000);
    w.extend(vop3p(0x022, 7, 257, 258, 259, 0, 0, 0b100, 0b110, false));
    store_v(&mut w, 7, 1);

    // 2: Fresh v8 packed by v_add_nc_u16 (.lo = 0x25 + 0x07, .hi = 0x10 + 0x22).
    mov_lit(&mut w, 1, 0x0010_0025);
    mov_lit(&mut w, 2, 0x0022_0007);
    w.extend(vop3_opsel(0x303, 8, 257, 258, 0, 0, 0, false, 0, 0b0000));
    w.extend(vop3_opsel(0x303, 8, 257, 258, 0, 0, 0, false, 0, 0b1011));
    store_v(&mut w, 8, 2);

    // 3: Fresh v9 packed by v_rcp_f16 (.lo = 1/2.0) + v_cvt_f16_u16 (.hi = f16(7)).
    mov_lit(&mut w, 1, 0x0007_4000);
    w.push(vop1(0x54, 9, 257));
    w.extend(vop3_opsel(0x1D0, 9, 257, 0, 0, 0, 0, false, 0, 0b1001));
    store_v(&mut w, 9, 3);

    // 4: Single-half .lo write (v10.hi never written) read by v_cvt_f32_f16.
    mov_lit(&mut w, 1, 0x0000_3C00);
    mov_lit(&mut w, 2, 0x0000_4000);
    w.push(vop2(0x32, 10, 257, 2));
    w.push(vop1(0x0B, 4, 256 + 10));
    store_v(&mut w, 4, 4);

    // 5: Single-half .hi write (v11.lo never written) read by v_cvt_f32_f16 opsel:[1,0,0,0].
    mov_lit(&mut w, 1, 0x0000_0005);
    w.extend(vop3_opsel(0x1D0, 11, 257, 0, 0, 0, 0, false, 0, 0b1000));
    w.extend(vop3_opsel(0x18B, 4, 256 + 11, 0, 0, 0, 0, false, 0, 0b0001));
    store_v(&mut w, 4, 5);

    // 6..7: Conditional Phi with one unwritten arm (s2 != 0 skips init), then join overwrites .lo + .hi.
    w.extend([
        0xBF06_8002, // s_cmp_eq_u32 s2, 0
        0xBF84_0002, // s_cbranch_scc0 +2
    ]);
    mov_lit(&mut w, 12, 0x4000_3C00);
    mov_lit(&mut w, 1, 0x0000_3C00);
    mov_lit(&mut w, 2, 0x0000_3E00);
    w.push(vop2(0x32, 12, 257, 2));
    w.push(vop1(0x0B, 4, 256 + 12));
    store_v(&mut w, 4, 6);
    mov_lit(&mut w, 1, 0x4000_0000);
    mov_lit(&mut w, 2, 0x4200_0000);
    w.extend(vop3_opsel(0x135, 12, 257, 258, 0, 0, 0, false, 0, 0b1011));
    store_v(&mut w, 12, 7);

    w.push(0xBF81_0000);
    w
}

const HALF_LIVE_EXPECTED: [(&str, u32); 8] = [
    ("fresh v_add_f16 + v_mul_f16", 0xC600_4100),
    ("fresh v_fma_mixlo_f16 + v_fma_mixhi_f16", 0xC000_C580),
    ("fresh v_add_nc_u16 lo + hi", 0x0032_002C),
    ("fresh v_rcp_f16 + v_cvt_f16_u16", 0x4700_3800),
    ("single-half .lo v_cvt_f32_f16", 3.0f32.to_bits()),
    ("single-half .hi v_cvt_f32_f16", 5.0f32.to_bits()),
    ("unwritten-arm phi v_add_f16 -> cvt", 2.5f32.to_bits()),
    ("unwritten-arm phi v_add_f16 + v_mul_f16", 0x4600_4100),
];

fn run_half_live(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let bytes = 4 * HALF_LIVE_EXPECTED.len() as u64;
    let zeros = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let target = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    unsafe { zeros.allocation.write(&vec![0u8; bytes as usize]) }
        .ok_or_else(|| anyhow!("zero buffer is not mapped"))?;

    let words = build_half_live_words();
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 256)?;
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

    for branch_sel in [0u32, 1u32] {
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(target.address as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&((target.address >> 32) as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&branch_sel.to_ne_bytes());

        let frame = frames.begin(device)?;
        let cmd = frame.cmd;
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[barrier(
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                )]),
            );
            device.cmd_copy_buffer(
                cmd,
                zeros.buffer,
                target.buffer,
                &[vk::BufferCopy::default().size(bytes)],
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
        let dwords: Vec<u32> = out
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for (i, ((name, expected), &got)) in HALF_LIVE_EXPECTED.iter().zip(&dwords).enumerate() {
            if got != *expected {
                return Err(anyhow!(
                    "half_live (s2={branch_sel}) dword {i} ({name}) = 0x{got:08x}, expected 0x{expected:08x}"
                ));
            }
        }
        println!(
            "half_live (s2={branch_sel}): all {} checks matched",
            HALF_LIVE_EXPECTED.len()
        );
    }

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    Ok(())
}

fn build_valu_mod_words() -> Vec<u32> {
    let mut w = Vec::new();
    let store_v4 = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0x7E0A_02FF, 4 * idx, 0xDC70_8000, 0x0000_0405]);
    };
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let store_vcc = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
        store_v4(w, idx);
    };

    // 0..1: v_mad_u16 clamp & v_mad_i16 clamp
    mov_lit(&mut w, 1, 0xDEAD_FFFF);
    mov_lit(&mut w, 2, 0xBEEF_FFFF);
    mov_lit(&mut w, 3, 0x1234_FFFF);
    mov_lit(&mut w, 4, 0xCAFE_0000);
    w.extend(vop3_opsel(0x340, 4, 257, 258, 259, 0, 0, true, 0, 0)); // 0: 0xCAFE_FFFF
    store_v4(&mut w, 0);
    mov_lit(&mut w, 1, 0x8000_0001);
    mov_lit(&mut w, 2, 0x0000_7FFF);
    mov_lit(&mut w, 3, 0x0000_8000);
    mov_lit(&mut w, 4, 0x0000_BEEF);
    w.extend(vop3_opsel(0x35E, 4, 257, 258, 259, 0, 0, true, 0, 0b1001)); // 1: 0x8000_BEEF
    store_v4(&mut w, 1);

    // 2..3: v_mad_u32_u16 clamp & v_mad_i32_i16 clamp
    mov_lit(&mut w, 1, 0xDEAD_FFFF);
    mov_lit(&mut w, 2, 0xFFFF_0000);
    mov_lit(&mut w, 3, 0xFFFF_0000);
    w.extend(vop3_opsel(0x373, 4, 257, 258, 259, 0, 0, true, 0, 0b0010)); // 2: 0xFFFF_FFFF
    store_v4(&mut w, 2);
    mov_lit(&mut w, 1, 0x0000_8000);
    mov_lit(&mut w, 2, 0x0000_7FFF);
    mov_lit(&mut w, 3, (-0x7FFF_0000i32) as u32);
    w.extend(vop3_opsel(0x375, 4, 257, 258, 259, 0, 0, true, 0, 0)); // 3: i32::MIN
    store_v4(&mut w, 3);

    // 4..7: v_pk_mad_i16 (wrap + clamp) & v_pk_mad_u16 (wrap + clamp)
    mov_lit(&mut w, 1, 0xFF38_7530);
    mov_lit(&mut w, 2, 0x012C_0002);
    mov_lit(&mut w, 3, 0xFE0C_2710);
    w.extend(vop3p(0x000, 4, 257, 258, 259, 0, 0, 0b000, 0b111, false)); // 4: 0x13AC_1170
    store_v4(&mut w, 4);
    mov_lit(&mut w, 1, 0x7FFF_8000);
    mov_lit(&mut w, 2, 0x8000_7FFF);
    mov_lit(&mut w, 3, 0x0001_8000);
    w.extend(vop3p(0x000, 4, 257, 258, 259, 0, 0, 0b000, 0b101, true)); // 5: 0x7FFF_8000
    store_v4(&mut w, 5);
    mov_lit(&mut w, 1, 0xFFFF_0100);
    mov_lit(&mut w, 2, 0x0002_0200);
    mov_lit(&mut w, 3, 0x0010_0005);
    w.extend(vop3p(0x009, 4, 257, 258, 259, 0, 0, 0b000, 0b111, false)); // 6: 0x000E_0005
    store_v4(&mut w, 6);
    w.extend(vop3p(0x009, 4, 257, 258, 259, 0, 0, 0b000, 0b111, true)); // 7: 0xFFFF_FFFF
    store_v4(&mut w, 7);

    // 8..11: v_min3_{f16,i16,u16} & v_max3_{f16,i16,u16}
    mov_lit(&mut w, 1, 0x0000_7E00); // NaN
    mov_lit(&mut w, 2, 0x0000_8000); // -0.0
    mov_lit(&mut w, 3, 0x0000_0000); // +0.0
    mov_lit(&mut w, 4, 0xCAFE_0000);
    w.extend(vop3_opsel(0x351, 4, 257, 258, 259, 0, 0, false, 0, 0)); // 8: 0xCAFE_8000
    store_v4(&mut w, 8);
    mov_lit(&mut w, 1, 0x0000_B400); // -0.25h
    mov_lit(&mut w, 2, 0x0000_3800); // 0.5h (neg -> -0.5h)
    mov_lit(&mut w, 3, 0x3A00_0000); // hi=0.75h
    mov_lit(&mut w, 4, 0x2222_0000);
    w.extend(vop3_opsel(
        0x354, 4, 257, 258, 259, 0b001, 0b010, true, 1, 0b0100,
    )); // 9: 0x2222_3C00
    store_v4(&mut w, 9);
    mov_lit(&mut w, 1, 0xFFF0_0005);
    mov_lit(&mut w, 2, 0x000A_FFF6);
    mov_lit(&mut w, 3, 0x0014_0001);
    mov_lit(&mut w, 4, 0xAAAA_0000);
    w.extend(vop3_opsel(0x352, 4, 257, 258, 259, 0, 0, false, 0, 0)); // 10: min3_i16 -> 0xAAAA_FFF6
    store_v4(&mut w, 10);
    w.extend(vop3_opsel(0x356, 4, 257, 258, 259, 0, 0, false, 0, 0b1001)); // 11: max3_u16 -> 0xFFF6_FFF6
    store_v4(&mut w, 11);

    // 12..17: v_{add,sub,subrev}_co_ci_u32_sdwa + clamp + VCC readback
    mov_lit(&mut w, 1, 0xFFFF_FFFF);
    mov_lit(&mut w, 2, 0x0001_0002);
    mov_lit(&mut w, 3, 0);
    w.push(vopc(0xC5, 0x81, 3)); // v_cmp_ne_u32 vcc, 1, v3 -> cin = 1
    mov_lit(&mut w, 4, 0xAABB_CCDD);
    w.extend([
        vop2(0x28, 4, 0xF9, 2), // v_add_co_ci_u32_sdwa clamp=1 BYTE_1 PRESERVE
        sdwa_ext(
            1, false, 6, false, false, false, 6, false, false, false, 1, 2, true, 0,
        ),
    ]);
    store_v4(&mut w, 12); // 12: 0xAABB_FFDD
    store_vcc(&mut w, 13); // 13: carry = 1

    mov_lit(&mut w, 1, 0x0000_0080); // sext(BYTE_0) = -128
    mov_lit(&mut w, 2, 0x0000_0001);
    w.extend([
        vop2(0x29, 4, 0xF9, 2), // v_sub_co_ci_u32_sdwa sext(BYTE_0) - WORD_0 - 1 (no borrow!)
        sdwa_ext(
            1, false, 0, true, false, false, 4, false, false, false, 4, 0, true, 0,
        ),
    ]);
    store_v4(&mut w, 14); // 14: (-128 - 1 - 1) & 0xFFFF = 0xFF7E
    store_vcc(&mut w, 15); // 15: borrow = 0

    mov_lit(&mut w, 1, 0x0000_0005);
    mov_lit(&mut w, 2, 0x0003_0000);
    mov_lit(&mut w, 4, 0xDEAD_BEEF);
    w.extend([
        vop2(0x2A, 4, 0xF9, 2), // v_subrev_co_ci_u32_sdwa WORD_1(v2)=3 - BYTE_0(v1)=5 - 0 -> borrow!
        sdwa_ext(
            1, false, 0, false, false, false, 5, false, false, false, 5, 2, true, 0,
        ),
    ]);
    store_v4(&mut w, 16); // 16: clamp=1 -> 0 into WORD_1 PRESERVE = 0x0000_BEEF
    store_vcc(&mut w, 17); // 17: borrow = 1

    // 18..20: VOP3 float compares with clamp=1 (finite + NaN)
    mov_lit(&mut w, 1, 1.0f32.to_bits());
    mov_lit(&mut w, 2, 2.0f32.to_bits());
    w.extend(vop3_opsel(0x001, 106, 257, 258, 0, 0, 0, true, 0, 0)); // v_cmp_lt_f32(1.0, 2.0) clamp=1 -> 1
    store_vcc(&mut w, 18);
    mov_lit(&mut w, 1, 0x7FC0_0000); // qNaN
    w.extend(vop3_opsel(0x001, 106, 257, 258, 0, 0, 0, true, 0, 0)); // v_cmp_lt_f32(qNaN, 2.0) clamp=1 -> 0
    store_vcc(&mut w, 19);
    mov_lit(&mut w, 1, 0x4000_3E00); // lo=1.5h
    mov_lit(&mut w, 2, 0x3C00_3C00); // 1.0h
    w.extend(vop3_opsel(0x0CE, 106, 257, 258, 0, 0, 0, true, 0, 0)); // v_cmp_ge_f16(1.5h, 1.0h) clamp=1 -> 1
    store_vcc(&mut w, 20);

    w.push(0xBF81_0000);
    w
}

const VALU_MOD_EXPECTED: [(&str, u32); 21] = [
    ("v_mad_u16 clamp", 0xCAFE_FFFF),
    ("v_mad_i16 clamp opsel", 0x8000_BEEF),
    ("v_mad_u32_u16 clamp", 0xFFFF_FFFF),
    ("v_mad_i32_i16 clamp min", i32::MIN as u32),
    ("v_pk_mad_i16 wrap", 0x13AC_1170),
    ("v_pk_mad_i16 clamp", 0x7FFF_8000),
    ("v_pk_mad_u16 wrap", 0x000E_0005),
    ("v_pk_mad_u16 clamp", 0xFFFF_FFFF),
    ("v_min3_f16 nan+-0", 0xCAFE_8000),
    ("v_max3_f16 mod+clamp", 0x2222_3C00),
    ("v_min3_i16", 0xAAAA_FFF6),
    ("v_max3_u16 opsel", 0xFFF6_FFF6),
    ("v_add_co_ci_u32_sdwa clamp", 0xAABB_FFDD),
    ("v_add_co_ci_u32_sdwa vcc", 1),
    ("v_sub_co_ci_u32_sdwa sext", 0x0000_FF7E),
    ("v_sub_co_ci_u32_sdwa vcc", 0),
    ("v_subrev_co_ci_u32_sdwa clamp", 0x0000_BEEF),
    ("v_subrev_co_ci_u32_sdwa vcc", 1),
    ("v_cmp_lt_f32 clamp finite", 1),
    ("v_cmp_lt_f32 clamp qnan", 0),
    ("v_cmp_ge_f16 clamp finite", 1),
];

fn run_valu_mod_sweep(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let bytes = 4 * VALU_MOD_EXPECTED.len() as u64;
    let zeros = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let target = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    unsafe { zeros.allocation.write(&vec![0u8; bytes as usize]) }
        .ok_or_else(|| anyhow!("valu_mod zero buffer is not mapped"))?;

    let words = build_valu_mod_words();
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
            &[vk::BufferCopy::default().size(bytes)],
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
        .ok_or_else(|| anyhow!("valu_mod readback buffer is not mapped"))?;
    let got: Vec<u32> = out
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let wrong: Vec<String> = got
        .iter()
        .zip(VALU_MOD_EXPECTED)
        .filter(|&(&got, (_, want))| got != want)
        .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:#010x}"))
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("alu2 valu_mod mismatch: {}", wrong.join("; ")));
    }
    println!(
        "device: {} | valu_mod: {} dwords verified | mad_u16 {:#x} | pk_mad {:#x} | min3_f16 {:#x} | co_ci_sdwa {:#x}/{:#x} | cmp_clamp {}/{} | timeline value {value}",
        context.name,
        got.len(),
        got[0],
        got[5],
        got[8],
        got[12],
        got[13],
        got[18],
        got[19],
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(zeros);
    Ok(())
}
