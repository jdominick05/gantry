//! SCC after scalar arithmetic through the compute emitter.
//!
//! The console program runs the eleven scalar opcodes whose SCC the emitter
//! computes on known operands, one GFX10 rule each:
//! - `s_add_u32`: the unsigned carry (`-1 + 1` carries, `0x7fffffff + 1`
//!   does not);
//! - `s_add_i32`/`s_addk_i32`/`s_sub_i32`: signed overflow, on the operands
//!   where it disagrees with the unsigned carry or borrow (`s_movk_i32` and
//!   `s_mulk_i32` leave SCC untouched);
//! - `s_sub_u32`: the unsigned borrow (`0 - 1` and `1 - 2` borrow);
//! - `s_addc_u32`/`s_subb_u32`: the incoming SCC as carry or borrow, with
//!   SCC 0 and through two 96-bit chains that stop and two that carry or
//!   borrow out of the top;
//! - `s_and/or/xor/not_b32`: the nonzero test, each zero case after SCC 1.
//!
//! After every flag, `s_cselect_b32 s22, SET(n), s21` stores a distinct
//! sentinel: `0x5cc1_00nn` when SCC is 1 and `0x5cc0_00nn` when it is 0
//! (`s_mov_b32` loads the clear one and does not touch SCC). Two branches,
//! `s_cbranch_scc0` and `s_cbranch_scc1`, store the arm they took. A
//! final #358 section stores `s_xor_b64` over integer pairs (SCC =
//! `D != 0`, both ways) and `s_cselect_b64` over integer pairs and an
//! inline `-1` source, with sentinels proving SCC survives the select.
//! The
//! target is filled with `0xdeadbeef` first, so a missing store fails, and
//! every dword is compared exactly. The same words run in
//! `gfx10-spv`'s `spirv/tests/scc.rs` (and the #266 64-bit carry/compare/scalar
//! section in `spirv/tests/wide.rs`); change both.
//!
//! `cargo run --release --bin scc -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

/// The program. `s[0:1]` is the target address; every result and sentinel is
/// stored through `global_store_dword v1, v0, s[0:1] offset:N`.
const WORDS: &[u32] = &[
    0x7E02_0280, // v_mov_b32 v1, 0
    // Unsigned carry, signed overflow, borrow.
    0x8008_81C1, // s_add_u32 s8, -1, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8000, // global_store_dword v1, v0, s[0:1] offset:0
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00000)
    0x5CC0_0000,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10000), s21
    0x5CC1_0000,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8004, // global_store_dword v1, v0, s[0:1] offset:4
    0x0000_0001,
    0xBE82_03FF, // s_mov_b32 s2, lit(0x7fffffff)
    0x7FFF_FFFF,
    0x8008_8102, // s_add_u32 s8, s2, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8008, // global_store_dword v1, v0, s[0:1] offset:8
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00001)
    0x5CC0_0001,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10001), s21
    0x5CC1_0001,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_800C, // global_store_dword v1, v0, s[0:1] offset:12
    0x0000_0001,
    0x8108_8102, // s_add_i32 s8, s2, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8010, // global_store_dword v1, v0, s[0:1] offset:16
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00002)
    0x5CC0_0002,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10002), s21
    0x5CC1_0002,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8014, // global_store_dword v1, v0, s[0:1] offset:20
    0x0000_0001,
    0x8108_81C1, // s_add_i32 s8, -1, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8018, // global_store_dword v1, v0, s[0:1] offset:24
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00003)
    0x5CC0_0003,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10003), s21
    0x5CC1_0003,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_801C, // global_store_dword v1, v0, s[0:1] offset:28
    0x0000_0001,
    0xBE83_03FF, // s_mov_b32 s3, lit(0x80000000)
    0x8000_0000,
    0x8188_8103, // s_sub_i32 s8, s3, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8020, // global_store_dword v1, v0, s[0:1] offset:32
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00004)
    0x5CC0_0004,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10004), s21
    0x5CC1_0004,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8024, // global_store_dword v1, v0, s[0:1] offset:36
    0x0000_0001,
    0x8088_8103, // s_sub_u32 s8, s3, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8028, // global_store_dword v1, v0, s[0:1] offset:40
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00005)
    0x5CC0_0005,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10005), s21
    0x5CC1_0005,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_802C, // global_store_dword v1, v0, s[0:1] offset:44
    0x0000_0001,
    0x8088_8180, // s_sub_u32 s8, 0, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8030, // global_store_dword v1, v0, s[0:1] offset:48
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00006)
    0x5CC0_0006,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10006), s21
    0x5CC1_0006,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8034, // global_store_dword v1, v0, s[0:1] offset:52
    0x0000_0001,
    0x8088_8281, // s_sub_u32 s8, 1, 2
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8038, // global_store_dword v1, v0, s[0:1] offset:56
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00007)
    0x5CC0_0007,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10007), s21
    0x5CC1_0007,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_803C, // global_store_dword v1, v0, s[0:1] offset:60
    0x0000_0001,
    0x8088_8182, // s_sub_u32 s8, 2, 1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8040, // global_store_dword v1, v0, s[0:1] offset:64
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00008)
    0x5CC0_0008,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10008), s21
    0x5CC1_0008,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8044, // global_store_dword v1, v0, s[0:1] offset:68
    0x0000_0001,
    // s_addc/s_subb with SCC 0 (left by 2 - 1).
    0x8208_80C1, // s_addc_u32 s8, -1, 0
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8048, // global_store_dword v1, v0, s[0:1] offset:72
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00009)
    0x5CC0_0009,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10009), s21
    0x5CC1_0009,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_804C, // global_store_dword v1, v0, s[0:1] offset:76
    0x0000_0001,
    0x8288_8080, // s_subb_u32 s8, 0, 0
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8050, // global_store_dword v1, v0, s[0:1] offset:80
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000a)
    0x5CC0_000A,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000a), s21
    0x5CC1_000A,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8054, // global_store_dword v1, v0, s[0:1] offset:84
    0x0000_0001,
    // 96-bit carry and borrow chains.
    0x8009_81C1, // s_add_u32 s9, -1, 1
    0x820A_80C1, // s_addc_u32 s10, -1, 0
    0x820B_8085, // s_addc_u32 s11, 5, 0
    0x7E00_0209, // v_mov_b32 v0, s9
    0xDC70_8058, // global_store_dword v1, v0, s[0:1] offset:88
    0x0000_0001,
    0x7E00_020A, // v_mov_b32 v0, s10
    0xDC70_805C, // global_store_dword v1, v0, s[0:1] offset:92
    0x0000_0001,
    0x7E00_020B, // v_mov_b32 v0, s11
    0xDC70_8060, // global_store_dword v1, v0, s[0:1] offset:96
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000b)
    0x5CC0_000B,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000b), s21
    0x5CC1_000B,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8064, // global_store_dword v1, v0, s[0:1] offset:100
    0x0000_0001,
    0x8009_81C1, // s_add_u32 s9, -1, 1
    0x820A_80C1, // s_addc_u32 s10, -1, 0
    0x820B_80C1, // s_addc_u32 s11, -1, 0
    0x7E00_0209, // v_mov_b32 v0, s9
    0xDC70_8068, // global_store_dword v1, v0, s[0:1] offset:104
    0x0000_0001,
    0x7E00_020A, // v_mov_b32 v0, s10
    0xDC70_806C, // global_store_dword v1, v0, s[0:1] offset:108
    0x0000_0001,
    0x7E00_020B, // v_mov_b32 v0, s11
    0xDC70_8070, // global_store_dword v1, v0, s[0:1] offset:112
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000c)
    0x5CC0_000C,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000c), s21
    0x5CC1_000C,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8074, // global_store_dword v1, v0, s[0:1] offset:116
    0x0000_0001,
    0x8089_8180, // s_sub_u32 s9, 0, 1
    0x828A_8080, // s_subb_u32 s10, 0, 0
    0x828B_8081, // s_subb_u32 s11, 1, 0
    0x7E00_0209, // v_mov_b32 v0, s9
    0xDC70_8078, // global_store_dword v1, v0, s[0:1] offset:120
    0x0000_0001,
    0x7E00_020A, // v_mov_b32 v0, s10
    0xDC70_807C, // global_store_dword v1, v0, s[0:1] offset:124
    0x0000_0001,
    0x7E00_020B, // v_mov_b32 v0, s11
    0xDC70_8080, // global_store_dword v1, v0, s[0:1] offset:128
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000d)
    0x5CC0_000D,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000d), s21
    0x5CC1_000D,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8084, // global_store_dword v1, v0, s[0:1] offset:132
    0x0000_0001,
    0x8089_8180, // s_sub_u32 s9, 0, 1
    0x828A_8080, // s_subb_u32 s10, 0, 0
    0x828B_8080, // s_subb_u32 s11, 0, 0
    0x7E00_0209, // v_mov_b32 v0, s9
    0xDC70_8088, // global_store_dword v1, v0, s[0:1] offset:136
    0x0000_0001,
    0x7E00_020A, // v_mov_b32 v0, s10
    0xDC70_808C, // global_store_dword v1, v0, s[0:1] offset:140
    0x0000_0001,
    0x7E00_020B, // v_mov_b32 v0, s11
    0xDC70_8090, // global_store_dword v1, v0, s[0:1] offset:144
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000e)
    0x5CC0_000E,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000e), s21
    0x5CC1_000E,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8094, // global_store_dword v1, v0, s[0:1] offset:148
    0x0000_0001,
    // Logical zero/nonzero; each zero case follows SCC 1.
    0xBE84_03FF, // s_mov_b32 s4, lit(0xf0f0f0f0)
    0xF0F0_F0F0,
    0xBE85_03FF, // s_mov_b32 s5, lit(0x0f0f0f0f)
    0x0F0F_0F0F,
    0x8808_0504, // s_or_b32 s8, s4, s5
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_8098, // global_store_dword v1, v0, s[0:1] offset:152
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0000f)
    0x5CC0_000F,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1000f), s21
    0x5CC1_000F,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_809C, // global_store_dword v1, v0, s[0:1] offset:156
    0x0000_0001,
    0x8908_0404, // s_xor_b32 s8, s4, s4
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80A0, // global_store_dword v1, v0, s[0:1] offset:160
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00010)
    0x5CC0_0010,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10010), s21
    0x5CC1_0010,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80A4, // global_store_dword v1, v0, s[0:1] offset:164
    0x0000_0001,
    0x8908_0504, // s_xor_b32 s8, s4, s5
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80A8, // global_store_dword v1, v0, s[0:1] offset:168
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00011)
    0x5CC0_0011,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10011), s21
    0x5CC1_0011,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80AC, // global_store_dword v1, v0, s[0:1] offset:172
    0x0000_0001,
    0xBE88_07C1, // s_not_b32 s8, -1
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80B0, // global_store_dword v1, v0, s[0:1] offset:176
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00012)
    0x5CC0_0012,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10012), s21
    0x5CC1_0012,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80B4, // global_store_dword v1, v0, s[0:1] offset:180
    0x0000_0001,
    0xBE88_0705, // s_not_b32 s8, s5
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80B8, // global_store_dword v1, v0, s[0:1] offset:184
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00013)
    0x5CC0_0013,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10013), s21
    0x5CC1_0013,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80BC, // global_store_dword v1, v0, s[0:1] offset:188
    0x0000_0001,
    0x8708_0504, // s_and_b32 s8, s4, s5
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80C0, // global_store_dword v1, v0, s[0:1] offset:192
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00014)
    0x5CC0_0014,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10014), s21
    0x5CC1_0014,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80C4, // global_store_dword v1, v0, s[0:1] offset:196
    0x0000_0001,
    // SCC branches: each takes its arm on the computed flag.
    0x8088_8182, // s_sub_u32 s8, 2, 1
    0xBF84_0003, // s_cbranch_scc0 -> taken arm
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0010)   (fall-through arm)
    0x5CCB_0010,
    0xBF82_0002, // s_branch -> join
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0011)   (taken arm)
    0x5CCB_0011,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80C8, // global_store_dword v1, v0, s[0:1] offset:200
    0x0000_0001,
    0x8108_8102, // s_add_i32 s8, s2, 1
    0xBF85_0003, // s_cbranch_scc1 -> taken arm
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0020)   (fall-through arm)
    0x5CCB_0020,
    0xBF82_0002, // s_branch -> join
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0021)   (taken arm)
    0x5CCB_0021,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80CC, // global_store_dword v1, v0, s[0:1] offset:204
    0x0000_0001,
    // s_addk_i32 signed overflow SCC (positive, negative, non-overflow) +
    // s_movk_i32 / s_mulk_i32 leaving SCC untouched into s_cbranch_scc1.
    0xBE88_0302, // s_mov_b32 s8, s2 (0x7fffffff)
    0xB788_0001, // s_addk_i32 s8, 1 (signed overflow -> 0x80000000, SCC = 1)
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80D0, // global_store_dword v1, v0, s[0:1] offset:208
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00015)
    0x5CC0_0015,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10015), s21
    0x5CC1_0015,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80D4, // global_store_dword v1, v0, s[0:1] offset:212
    0x0000_0001,
    0xBE88_0303, // s_mov_b32 s8, s3 (0x80000000)
    0xB788_FFFF, // s_addk_i32 s8, -1 (signed overflow -> 0x7fffffff, SCC = 1)
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80D8, // global_store_dword v1, v0, s[0:1] offset:216
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00016)
    0x5CC0_0016,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10016), s21
    0x5CC1_0016,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80DC, // global_store_dword v1, v0, s[0:1] offset:220
    0x0000_0001,
    0xB008_FFFF, // s_movk_i32 s8, -1 (0xffffffff)
    0xB788_0001, // s_addk_i32 s8, 1 (unsigned carry only -> 0, SCC = 0)
    0x7E00_0208, // v_mov_b32 v0, s8
    0xDC70_80E0, // global_store_dword v1, v0, s[0:1] offset:224
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00017)
    0x5CC0_0017,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10017), s21
    0x5CC1_0017,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80E4, // global_store_dword v1, v0, s[0:1] offset:228
    0x0000_0001,
    0xBE88_0302, // s_mov_b32 s8, s2 (0x7fffffff)
    0xB788_0001, // s_addk_i32 s8, 1 (sets SCC = 1)
    0xB009_FFFB, // s_movk_i32 s9, -5 (must not touch SCC)
    0xB809_FFFD, // s_mulk_i32 s9, -3 (15, must not touch SCC)
    0x7E00_0209, // v_mov_b32 v0, s9
    0xDC70_80E8, // global_store_dword v1, v0, s[0:1] offset:232
    0x0000_0001,
    0xBF85_0003, // s_cbranch_scc1 -> taken arm
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0030)   (fall-through arm)
    0x5CCB_0030,
    0xBF82_0002, // s_branch -> join
    0xBE96_03FF, // s_mov_b32 s22, lit(0x5ccb0031)   (taken arm)
    0x5CCB_0031,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80EC, // global_store_dword v1, v0, s[0:1] offset:236
    0x0000_0001,
    // #358: s_xor_b64 over integer pairs and its SCC (D != 0), then
    // s_cselect_b64 on integer pairs (SCC preserved) and on -1.
    0xBE8A_03FF, // s_mov_b32 s10, lit(0x12345678)
    0x1234_5678,
    0xBE8B_03FF, // s_mov_b32 s11, lit(0x9abcdef0)
    0x9ABC_DEF0,
    0xBE8C_03FF, // s_mov_b32 s12, lit(0xffff0000)
    0xFFFF_0000,
    0xBE8D_03FF, // s_mov_b32 s13, lit(0x0f0f0f0f)
    0x0F0F_0F0F,
    0x898E_0C0A, // s_xor_b64 s[14:15], s[10:11], s[12:13]
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_80F0, // global_store_dword v1, v0, s[0:1] offset:240
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_80F4, // global_store_dword v1, v0, s[0:1] offset:244
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00018)
    0x5CC0_0018,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10018), s21
    0x5CC1_0018,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_80F8, // global_store_dword v1, v0, s[0:1] offset:248
    0x0000_0001,
    0x898E_0A0A, // s_xor_b64 s[14:15], s[10:11], s[10:11] -> 0, SCC = 0
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_80FC, // global_store_dword v1, v0, s[0:1] offset:252
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_8100, // global_store_dword v1, v0, s[0:1] offset:256
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc00019)
    0x5CC0_0019,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc10019), s21
    0x5CC1_0019,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8104, // global_store_dword v1, v0, s[0:1] offset:260
    0x0000_0001,
    0xBE8A_03FF, // s_mov_b32 s10, lit(0x11111111)
    0x1111_1111,
    0xBE8B_03FF, // s_mov_b32 s11, lit(0x22222222)
    0x2222_2222,
    0xBE8C_03FF, // s_mov_b32 s12, lit(0x33333333)
    0x3333_3333,
    0xBE8D_03FF, // s_mov_b32 s13, lit(0x44444444)
    0x4444_4444,
    0x8008_81C1, // s_add_u32 s8, -1, 1 (SCC = 1)
    0x858E_0C0A, // s_cselect_b64 s[14:15], s[10:11], s[12:13]
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_8108, // global_store_dword v1, v0, s[0:1] offset:264
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_810C, // global_store_dword v1, v0, s[0:1] offset:268
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0001a)
    0x5CC0_001A,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1001a), s21 (SCC preserved)
    0x5CC1_001A,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_8110, // global_store_dword v1, v0, s[0:1] offset:272
    0x0000_0001,
    0x8008_8181, // s_add_u32 s8, 1, 1 (SCC = 0)
    0x858E_0C0A, // s_cselect_b64 s[14:15], s[10:11], s[12:13]
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_8114, // global_store_dword v1, v0, s[0:1] offset:276
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_8118, // global_store_dword v1, v0, s[0:1] offset:280
    0x0000_0001,
    0xBE95_03FF, // s_mov_b32 s21, lit(0x5cc0001b)
    0x5CC0_001B,
    0x8516_15FF, // s_cselect_b32 s22, lit(0x5cc1001b), s21 (SCC preserved)
    0x5CC1_001B,
    0x7E00_0216, // v_mov_b32 v0, s22
    0xDC70_811C, // global_store_dword v1, v0, s[0:1] offset:284
    0x0000_0001,
    0x8008_81C1, // s_add_u32 s8, -1, 1 (SCC = 1)
    0x858E_0CC1, // s_cselect_b64 s[14:15], -1, s[12:13]
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_8120, // global_store_dword v1, v0, s[0:1] offset:288
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_8124, // global_store_dword v1, v0, s[0:1] offset:292
    0x0000_0001,
    0x8008_8181, // s_add_u32 s8, 1, 1 (SCC = 0)
    0x858E_0CC1, // s_cselect_b64 s[14:15], -1, s[12:13]
    0x7E00_020E, // v_mov_b32 v0, s14
    0xDC70_8128, // global_store_dword v1, v0, s[0:1] offset:296
    0x0000_0001,
    0x7E00_020F, // v_mov_b32 v0, s15
    0xDC70_812C, // global_store_dword v1, v0, s[0:1] offset:300
    0x0000_0001,
    0xBF81_0000, // s_endpgm
];

/// The dwords in store order (byte offset = 4 * index).
const EXPECTED: [(&str, u32); 76] = [
    ("s_add_u32 -1 + 1", 0x0000_0000),
    ("s_add_u32 -1 + 1 scc", 0x5CC1_0000),
    ("s_add_u32 0x7fffffff + 1", 0x8000_0000),
    ("s_add_u32 0x7fffffff + 1 scc", 0x5CC0_0001),
    ("s_add_i32 0x7fffffff + 1", 0x8000_0000),
    ("s_add_i32 0x7fffffff + 1 scc", 0x5CC1_0002),
    ("s_add_i32 -1 + 1", 0x0000_0000),
    ("s_add_i32 -1 + 1 scc", 0x5CC0_0003),
    ("s_sub_i32 0x80000000 - 1", 0x7FFF_FFFF),
    ("s_sub_i32 0x80000000 - 1 scc", 0x5CC1_0004),
    ("s_sub_u32 0x80000000 - 1", 0x7FFF_FFFF),
    ("s_sub_u32 0x80000000 - 1 scc", 0x5CC0_0005),
    ("s_sub_u32 0 - 1", 0xFFFF_FFFF),
    ("s_sub_u32 0 - 1 scc", 0x5CC1_0006),
    ("s_sub_u32 1 - 2", 0xFFFF_FFFF),
    ("s_sub_u32 1 - 2 scc", 0x5CC1_0007),
    ("s_sub_u32 2 - 1", 0x0000_0001),
    ("s_sub_u32 2 - 1 scc", 0x5CC0_0008),
    ("s_addc_u32 -1 + 0 + 0", 0xFFFF_FFFF),
    ("s_addc_u32 -1 + 0 + 0 scc", 0x5CC0_0009),
    ("s_subb_u32 0 - 0 - 0", 0x0000_0000),
    ("s_subb_u32 0 - 0 - 0 scc", 0x5CC0_000A),
    ("add (-1, -1, 5) + 1 dword 0", 0x0000_0000),
    ("add (-1, -1, 5) + 1 dword 1", 0x0000_0000),
    ("add (-1, -1, 5) + 1 dword 2", 0x0000_0006),
    ("add (-1, -1, 5) + 1 scc", 0x5CC0_000B),
    ("add (-1, -1, -1) + 1 dword 0", 0x0000_0000),
    ("add (-1, -1, -1) + 1 dword 1", 0x0000_0000),
    ("add (-1, -1, -1) + 1 dword 2", 0x0000_0000),
    ("add (-1, -1, -1) + 1 scc", 0x5CC1_000C),
    ("sub (0, 0, 1) - 1 dword 0", 0xFFFF_FFFF),
    ("sub (0, 0, 1) - 1 dword 1", 0xFFFF_FFFF),
    ("sub (0, 0, 1) - 1 dword 2", 0x0000_0000),
    ("sub (0, 0, 1) - 1 scc", 0x5CC0_000D),
    ("sub (0, 0, 0) - 1 dword 0", 0xFFFF_FFFF),
    ("sub (0, 0, 0) - 1 dword 1", 0xFFFF_FFFF),
    ("sub (0, 0, 0) - 1 dword 2", 0xFFFF_FFFF),
    ("sub (0, 0, 0) - 1 scc", 0x5CC1_000E),
    ("s_or_b32", 0xFFFF_FFFF),
    ("s_or_b32 scc", 0x5CC1_000F),
    ("s_xor_b32 s4, s4", 0x0000_0000),
    ("s_xor_b32 s4, s4 scc", 0x5CC0_0010),
    ("s_xor_b32 s4, s5", 0xFFFF_FFFF),
    ("s_xor_b32 s4, s5 scc", 0x5CC1_0011),
    ("s_not_b32 -1", 0x0000_0000),
    ("s_not_b32 -1 scc", 0x5CC0_0012),
    ("s_not_b32 s5", 0xF0F0_F0F0),
    ("s_not_b32 s5 scc", 0x5CC1_0013),
    ("s_and_b32", 0x0000_0000),
    ("s_and_b32 scc", 0x5CC0_0014),
    ("s_cbranch_scc0 after s_sub_u32 2 - 1", 0x5CCB_0011),
    ("s_cbranch_scc1 after s_add_i32 0x7fffffff + 1", 0x5CCB_0021),
    ("s_addk_i32 0x7fffffff + 1", 0x8000_0000),
    ("s_addk_i32 0x7fffffff + 1 scc", 0x5CC1_0015),
    ("s_addk_i32 0x80000000 + (-1)", 0x7FFF_FFFF),
    ("s_addk_i32 0x80000000 + (-1) scc", 0x5CC1_0016),
    ("s_addk_i32 -1 + 1", 0x0000_0000),
    ("s_addk_i32 -1 + 1 scc", 0x5CC0_0017),
    ("s_mulk_i32 -5 * -3", 15),
    ("s_cbranch_scc1 after s_addk_i32 + movk/mulk", 0x5CCB_0031),
    ("s_xor_b64 int lo", 0xEDCB_5678),
    ("s_xor_b64 int hi", 0x95B3_D1FF),
    ("s_xor_b64 int scc", 0x5CC1_0018),
    ("s_xor_b64 equal lo", 0x0000_0000),
    ("s_xor_b64 equal hi", 0x0000_0000),
    ("s_xor_b64 equal scc", 0x5CC0_0019),
    ("s_cselect_b64 SCC1 lo", 0x1111_1111),
    ("s_cselect_b64 SCC1 hi", 0x2222_2222),
    ("s_cselect_b64 SCC1 preserved", 0x5CC1_001A),
    ("s_cselect_b64 SCC0 lo", 0x3333_3333),
    ("s_cselect_b64 SCC0 hi", 0x4444_4444),
    ("s_cselect_b64 SCC0 preserved", 0x5CC0_001B),
    ("s_cselect_b64 -1 lo", 0xFFFF_FFFF),
    ("s_cselect_b64 -1 hi", 0xFFFF_FFFF),
    ("s_cselect_b64 -1 SCC0 lo", 0x3333_3333),
    ("s_cselect_b64 -1 SCC0 hi", 0x4444_4444),
];

const BYTES: u64 = 4 * EXPECTED.len() as u64;
const POISON: u32 = 0xDEAD_BEEF;

/// SCC from a `s_cselect_b32` sentinel: `0x5cc1_00nn` is 1, `0x5cc0_00nn`
/// is 0.
fn scc(sentinel: u32) -> char {
    if sentinel >> 16 == 0x5CC1 {
        '1'
    } else {
        '0'
    }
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

    let poison = allocator.create_buffer(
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
    let fill: Vec<u8> = std::iter::repeat(POISON.to_ne_bytes())
        .take(EXPECTED.len())
        .flatten()
        .collect();
    unsafe { poison.allocation.write(&fill) }
        .ok_or_else(|| anyhow!("poison buffer is not mapped"))?;

    let code: Vec<u8> = WORDS.iter().flat_map(|word| word.to_le_bytes()).collect();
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
            poison.buffer,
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
            "scc read back {} dwords, expected {}",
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
        return Err(anyhow!("scc mismatch: {}", wrong.join("; ")));
    }

    // Flags in program order: nine single ops, s_addc/s_subb with SCC 0, the
    // four chains and the six logical ops.
    let flags = |range: std::ops::Range<usize>, step: usize| -> String {
        got[range]
            .iter()
            .step_by(step)
            .map(|&bits| scc(bits))
            .collect()
    };
    println!(
        "device: {} | add/sub scc (u-carry, u, i-ovf, i, i-ovf, u, borrow x2, none): {} | addc/subb scc0: {} | chains add/add/sub/sub: [{:#x}, {:#x}, {:#x}, {:#x}] scc {} | and/or/xor/not scc: {} | addk scc: {} | mulk: {} | branches: [{:#x}, {:#x}, {:#x}] | xor_b64/cselect_b64: [{:#x}, {:#x}] scc {} [{:#x}, {:#x}] preserved {} | timeline value {value}",
        context.name,
        flags(1..18, 2),
        flags(19..22, 2),
        u128::from(got[22]) | u128::from(got[23]) << 32 | u128::from(got[24]) << 64,
        u128::from(got[26]) | u128::from(got[27]) << 32 | u128::from(got[28]) << 64,
        u128::from(got[30]) | u128::from(got[31]) << 32 | u128::from(got[32]) << 64,
        u128::from(got[34]) | u128::from(got[35]) << 32 | u128::from(got[36]) << 64,
        flags(25..38, 4),
        flags(39..50, 2),
        flags(53..58, 2),
        got[58],
        got[50],
        got[51],
        got[59],
        got[60],
        got[61],
        scc(got[62]),
        got[66],
        got[67],
        scc(got[68]),
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(poison);
    run_sweep(context, device, &allocator, &mut frames)?;
    run_wide(context, device, &allocator, &mut frames)?;
    run_setreg(context, device, &allocator, &mut frames)?;
    run_cmp_u64(context, device, &allocator, &mut frames)?;
    run_wide_sweep1(context, device, &allocator, &mut frames)?;
    run_wqm_scalar(context, device, &allocator, &mut frames)?;
    run_exec_int(context, device, &allocator, &mut frames)?;
    frames.destroy(device);
    Ok(())
}

fn build_sweep_words() -> Vec<u32> {
    let sop2 = |op: u32, sdst: u32, src0: u32, src1: u32| -> u32 {
        (0b10 << 30) | (op << 23) | (sdst << 16) | (src1 << 8) | src0
    };
    let sop1 = |op: u32, sdst: u32, src0: u32| -> u32 {
        (0b1011_1110_1 << 23) | (sdst << 16) | (op << 8) | src0
    };
    let sopk = |op: u32, src0: u32, imm: i16| -> u32 {
        (0b1011 << 28) | (op << 23) | (src0 << 16) | (u16::from_le_bytes(imm.to_le_bytes()) as u32)
    };
    let sopc = |op: u32, src0: u32, src1: u32| -> u32 {
        (0b1011_1111_0 << 23) | (op << 16) | (src1 << 8) | src0
    };
    let mov_lit = |w: &mut Vec<u32>, sreg: u32, lit: u32| {
        w.extend([(0b1011_1110_1 << 23) | (sreg << 16) | (3 << 8) | 0xFF, lit]);
    };
    let store_s = |w: &mut Vec<u32>, sreg: u32, idx: u32| {
        w.extend([
            0x7E00_0200 | sreg, // v_mov_b32 v0, sreg
            0x7E02_02FF,
            4 * idx, // v_mov_b32 v1, 4*idx
            0xDC70_8000,
            0x0000_0001, // global_store_dword v1, v0, s[0:1]
        ]);
    };
    let store_scc = |w: &mut Vec<u32>, idx: u32| {
        w.push(0x8516_8081); // s_cselect_b32 s22, 1, 0
        store_s(w, 22, idx);
    };

    let mut w = Vec::new();
    let a = 0x8000_000Fu32;
    let b = 0x0004_001Fu32;
    mov_lit(&mut w, 2, a);
    mov_lit(&mut w, 3, b);

    // 0..13: s_cmpk_{eq,lg,gt,ge,lt,le}_{i32,u32} with imm16=-1/65535 on s4=-1, plus s_bitcmp0/1.
    mov_lit(&mut w, 4, u32::MAX);
    mov_lit(&mut w, 5, 31);
    for (idx, op) in (0x03..=0x0E).enumerate() {
        w.push(sopk(op, 4, -1));
        store_scc(&mut w, idx as u32);
    }
    w.push(sopc(0x0C, 4, 5)); // 12: s_bitcmp0_b32 s4, s5 (bit 31 == 1 -> 0)
    store_scc(&mut w, 12);
    w.push(sopc(0x0D, 4, 5)); // 13: s_bitcmp1_b32 s4, s5 (bit 31 == 1 -> 1)
    store_scc(&mut w, 13);

    // 14..49: 22 SALU ops (with SCC on the SCC writers + value on all).
    let mut next_idx = 14u32;
    for op in [0x14u32, 0x16, 0x18, 0x1A, 0x1C, 0x07, 0x09, 0x27, 0x28] {
        w.push(sop2(op, 8, 2, 3));
        store_s(&mut w, 8, next_idx);
        store_scc(&mut w, next_idx + 1);
        next_idx += 2;
    }
    w.push(sop1(0x0F, 8, 2)); // 32,33: s_bcnt1_i32_b32
    store_s(&mut w, 8, next_idx);
    store_scc(&mut w, next_idx + 1);
    next_idx += 2;
    for op in 0x2Eu32..=0x31 {
        // 34..41: s_lshl1..4_add_u32
        w.push(sop2(op, 8, 2, 3));
        store_s(&mut w, 8, next_idx);
        store_scc(&mut w, next_idx + 1);
        next_idx += 2;
    }
    w.push(sop2(0x24, 8, 2, 3)); // 42: s_bfm_b32
    store_s(&mut w, 8, next_idx);
    next_idx += 1;
    for op in [0x0Bu32, 0x15, 0x13] {
        // 43..45: s_brev_b32, s_flbit_i32_b32, s_ff1_i32_b32
        w.push(sop1(op, 8, 2));
        store_s(&mut w, 8, next_idx);
        next_idx += 1;
    }
    w.push(sop2(0x35, 8, 2, 3)); // 46: s_mul_hi_u32
    store_s(&mut w, 8, next_idx);
    next_idx += 1;
    w.push(sop2(0x36, 8, 2, 3)); // 47: s_mul_hi_i32
    store_s(&mut w, 8, next_idx);
    next_idx += 1;
    w.push(0xBE88_0302); // s_mov_b32 s8, s2
    w.push(sop1(0x1B, 8, 3)); // 48: s_bitset0_b32
    store_s(&mut w, 8, next_idx);
    next_idx += 1;
    w.push(0xBE88_0302); // s_mov_b32 s8, s2
    w.push(sop1(0x1D, 8, 3)); // 49: s_bitset1_b32
    store_s(&mut w, 8, next_idx);

    w.push(0xBF81_0000);
    w
}

const A: u32 = 0x8000_000F;
const B: u32 = 0x0004_001F;
const SWEEP_EXPECTED: [(&str, u32); 50] = [
    ("s_cmpk_eq_i32", 1),
    ("s_cmpk_lg_i32", 0),
    ("s_cmpk_gt_i32", 0),
    ("s_cmpk_ge_i32", 1),
    ("s_cmpk_lt_i32", 0),
    ("s_cmpk_le_i32", 1),
    ("s_cmpk_eq_u32", 0),
    ("s_cmpk_lg_u32", 1),
    ("s_cmpk_gt_u32", 1),
    ("s_cmpk_ge_u32", 1),
    ("s_cmpk_lt_u32", 0),
    ("s_cmpk_le_u32", 0),
    ("s_bitcmp0_b32", 0),
    ("s_bitcmp1_b32", 1),
    ("s_andn2_b32 val", A & !B),
    ("s_andn2_b32 scc", 1),
    ("s_orn2_b32 val", A | !B),
    ("s_orn2_b32 scc", 1),
    ("s_nand_b32 val", !(A & B)),
    ("s_nand_b32 scc", 1),
    ("s_nor_b32 val", !(A | B)),
    ("s_nor_b32 scc", 1),
    ("s_xnor_b32 val", !(A ^ B)),
    ("s_xnor_b32 scc", 1),
    ("s_min_u32 val", B),
    ("s_min_u32 scc", 0),
    ("s_max_u32 val", A),
    ("s_max_u32 scc", 1),
    ("s_bfe_u32 val", 1),
    ("s_bfe_u32 scc", 1),
    ("s_bfe_i32 val", u32::MAX),
    ("s_bfe_i32 scc", 1),
    ("s_bcnt1_i32_b32 val", A.count_ones()),
    ("s_bcnt1_i32_b32 scc", 1),
    (
        "s_lshl1_add_u32 val",
        (((A as u64) << 1) + (B as u64)) as u32,
    ),
    ("s_lshl1_add_u32 scc", 1),
    (
        "s_lshl2_add_u32 val",
        (((A as u64) << 2) + (B as u64)) as u32,
    ),
    ("s_lshl2_add_u32 scc", 1),
    (
        "s_lshl3_add_u32 val",
        (((A as u64) << 3) + (B as u64)) as u32,
    ),
    ("s_lshl3_add_u32 scc", 1),
    (
        "s_lshl4_add_u32 val",
        (((A as u64) << 4) + (B as u64)) as u32,
    ),
    ("s_lshl4_add_u32 scc", 1),
    ("s_bfm_b32", ((1u32 << (A & 31)) - 1) << (B & 31)),
    ("s_brev_b32", A.reverse_bits()),
    ("s_flbit_i32_b32", 0),
    ("s_ff1_i32_b32", 0),
    ("s_mul_hi_u32", (((A as u64) * (B as u64)) >> 32) as u32),
    (
        "s_mul_hi_i32",
        ((((A as i32) as i64) * ((B as i32) as i64)) >> 32) as u32,
    ),
    ("s_bitset0_b32", A & !(1u32 << (B & 31))),
    ("s_bitset1_b32", A | (1u32 << (B & 31))),
];

fn run_sweep(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let bytes = 4 * SWEEP_EXPECTED.len() as u64;
    let poison = allocator.create_buffer(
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
    let mut poison_bytes = Vec::with_capacity(bytes as usize);
    for _ in 0..SWEEP_EXPECTED.len() {
        poison_bytes.extend_from_slice(&0xDEAD_BEEFu32.to_ne_bytes());
    }
    unsafe { poison.allocation.write(&poison_bytes) }
        .ok_or_else(|| anyhow!("sweep poison buffer is not mapped"))?;

    let words = build_sweep_words();
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 2)?;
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
            poison.buffer,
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
        return Err(anyhow!("scc sweep mismatch: {}", wrong.join("; ")));
    }
    println!(
        "device: {} | scc_sweep: {} dwords verified | timeline value {value}",
        context.name,
        got.len()
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(poison);
    Ok(())
}

/// Run one console program of the carry / 64-bit section and read back
/// `dwords` dwords from a target filled with `POISON`. `threads > 1` binds
/// `v0` to the workgroup thread id.
fn dispatch_wide(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
    words: &[u32],
    threads: u32,
    dwords: usize,
) -> Result<(Vec<u32>, Option<u32>)> {
    let bytes = 4 * dwords as u64;
    let poison = allocator.create_buffer(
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
    let fill: Vec<u8> = std::iter::repeat_n(POISON.to_ne_bytes(), dwords)
        .flatten()
        .collect();
    unsafe { poison.allocation.write(&fill) }
        .ok_or_else(|| anyhow!("wide poison buffer is not mapped"))?;

    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 16)?;
    let mut inputs = Vec::new();
    if threads > 1 {
        let thread = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
            .map(|(_, value)| *value)
            .ok_or_else(|| anyhow!("scc wide: v0 is not an input"))?;
        inputs.push((thread, gfx10_spv::io::Input::ThreadIdInGroup(0)));
    }
    let io = gfx10_spv::io::Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 2, [threads, 1, 1])?;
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
            poison.buffer,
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
        .ok_or_else(|| anyhow!("wide readback buffer is not mapped"))?;
    let got: Vec<u32> = out
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(poison);
    Ok((got, spirv.required_subgroup_size))
}

/// The carry / 64-bit section: the lane-local program on every device, and
/// the wave-mask program where the device provides an exact 32-lane
/// subgroup with BALLOT (it prints `SKIPPED:` otherwise, as lavapipe may).
fn run_wide(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let expected = wide_programs::lane_expected();
    let (got, subgroup) = dispatch_wide(
        context,
        device,
        allocator,
        frames,
        &wide_programs::lane_words(),
        1,
        expected.len(),
    )?;
    if subgroup.is_some() {
        return Err(anyhow!(
            "scc wide: the lane-local program requested a {subgroup:?}-lane subgroup"
        ));
    }
    let wrong: Vec<String> = got
        .iter()
        .zip(&expected)
        .filter(|&(&got, (_, want))| got != *want)
        .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:#010x}"))
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("scc wide mismatch: {}", wrong.join("; ")));
    }
    let find = |name: &str| {
        expected
            .iter()
            .position(|(n, _)| n == name)
            .map(|i| got[i])
            .unwrap_or(POISON)
    };
    let add64 = u64::from(find("add64 lo")) | u64::from(find("add64 hi")) << 32;
    let sub64 = u64::from(find("sub64 lo")) | u64::from(find("sub64 hi")) << 32;
    let masks = match context.require_compute_subgroup_size(wide_programs::LANES) {
        Ok(()) => {
            let expected = wide_programs::mask_expected();
            let (got, subgroup) = dispatch_wide(
                context,
                device,
                allocator,
                frames,
                &wide_programs::mask_words(),
                wide_programs::LANES,
                wide_programs::MASK_DWORDS,
            )?;
            if subgroup != Some(wide_programs::LANES) {
                return Err(anyhow!(
                    "scc wide masks: expected a {}-lane subgroup, got {subgroup:?}",
                    wide_programs::LANES
                ));
            }
            let wrong: Vec<String> = got
                .iter()
                .zip(&expected)
                .filter(|&(&got, (_, want))| got != want.unwrap_or(POISON))
                .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:?}"))
                .collect();
            if !wrong.is_empty() {
                return Err(anyhow!("scc wide masks mismatch: {}", wrong.join("; ")));
            }
            let base = 2 * wide_programs::LANES as usize;
            format!(
                "carry lane5 kept {:#x} bit {} | bcnt exec/vcc {}/{} ff1 {} flbit {} saved ff1 {} | cmpx_lt_u64 lanes {}",
                got[5],
                got[wide_programs::LANES as usize + 5],
                got[base],
                got[base + 1],
                got[base + 2],
                got[base + 3],
                got[base + 4],
                got[base + 5..].iter().filter(|&&v| v == 7).count(),
            )
        }
        Err(error) => {
            println!("SKIPPED: scc wide masks: {error}");
            "skipped".to_string()
        }
    };
    println!(
        "device: {} | scc_wide: {} dwords verified | add64 {add64:#018x} carry {} | sub64 {sub64:#018x} borrow {} | lshl/lshr/ashr_b64 by 36 hi [{:#x}, {:#x}, {:#x}] | bfm_b64 {:#x}_{:08x} | flbit_i64 {} | masks: {masks}",
        context.name,
        got.len(),
        find("add64 carry"),
        find("sub64 borrow"),
        find("s_lshl_b64 hi"),
        find("s_lshr_b64 hi"),
        find("s_ashr_i64 hi"),
        find("s_bfm_b64 hi"),
        find("s_bfm_b64 lo"),
        find("s_flbit_i32_i64 A"),
    );
    Ok(())
}

/// #371: the setreg section. Flat-scratch setup writes, an RTZ bracket
/// around an f32 add, an RNE reset, then a half conversion and a packed
/// half add under RNE; three dwords read back. `spirv/tests/setreg.rs`
/// (`the_demo_program_matches_a_model`) runs the same words; change both.
fn run_setreg(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    const fn hwreg(id: u32, offset: u32, size: u32) -> u32 {
        id | offset << 6 | (size - 1) << 11
    }
    const fn setreg_imm(id: u32, offset: u32, size: u32, value: u32) -> [u32; 2] {
        [0xBA80_0000 | hwreg(id, offset, size), value]
    }
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        (0b0111_111 << 25) | (vdst << 17) | (op << 9) | src0
    }
    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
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

    fn mov_lit(w: &mut Vec<u32>, vreg: u32, lit: u32) {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    }
    fn store_v(w: &mut Vec<u32>, vreg: u32, idx: u32) {
        mov_lit(w, 15, 4 * idx);
        w.extend([0xDC70_8000, (vreg << 8) | 15]);
    }

    let mut w: Vec<u32> = Vec::new();
    // Flat-scratch setup (hwreg 20/21, full width), then the tie value
    // 1 + 2^-10 + 2^-11 in v1.
    w.extend(setreg_imm(20, 0, 32, 0x0000_1234));
    w.extend(setreg_imm(21, 0, 32, 0x0000_5678));
    mov_lit(&mut w, 1, 0x3F80_3000);
    // RTZ bracket (MODE FP_ROUND[3:2] = 3) around an f32 add only.
    w.extend(setreg_imm(1, 2, 2, 3));
    w.push(vop2(0x03, 2, 257, 1)); // v_add_f32 v2, v1, v1
    store_v(&mut w, 2, 0);
    // RNE reset, then the half conversion and packed add under RNE.
    w.extend(setreg_imm(1, 2, 2, 0));
    w.push(vop1(0x0A, 4, 257)); // v_cvt_f16_f32 v4, v1
    store_v(&mut w, 4, 1);
    mov_lit(&mut w, 5, 0x3C00_3800);
    mov_lit(&mut w, 6, 0x4000_3C00);
    w.extend(vop3p(0x00F, 7, 261, 262, 0, 0, 0, 0, 0b111, false)); // v_pk_add_f16 v7, v5, v6
    store_v(&mut w, 7, 2);
    w.push(0xBF81_0000);

    let expected: [(&str, u32); 3] = [
        (
            "rtz bracket v_add_f32",
            (f32::from_bits(0x3F80_3000) * 2.0).to_bits(),
        ),
        ("rne v_cvt_f16_f32", 0x3C02),
        ("rne v_pk_add_f16", 0x4200_3E00),
    ];
    let (got, subgroup) = dispatch_wide(context, device, allocator, frames, &w, 1, expected.len())?;
    if subgroup.is_some() {
        return Err(anyhow!(
            "scc setreg: the setreg program requested a {subgroup:?}-lane subgroup"
        ));
    }
    let wrong: Vec<String> = got
        .iter()
        .zip(expected)
        .filter(|&(&got, (_, want))| got != want)
        .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:#010x}"))
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("scc setreg mismatch: {}", wrong.join("; ")));
    }
    println!(
        "device: {} | scc_setreg: {} dwords verified | rtz bracket add {:#010x} | rne cvt {:#x} | rne pk_add {:#010x}",
        context.name,
        got.len(),
        got[0],
        got[1],
        got[2],
    );
    Ok(())
}

/// #390: 64-bit unsigned scalar compare (`s_cmp_eq_u64`/`s_cmp_lg_u64`),
/// including 32-bit literal zero-extension per RDNA2 §6.2.
fn run_cmp_u64(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    let sop1 = |op: u32, sdst: u32, src0: u32| -> u32 {
        (0b1011_1110_1 << 23) | (sdst << 16) | (op << 8) | src0
    };
    let sopc = |op: u32, src0: u32, src1: u32| -> u32 {
        (0b1011_1111_0 << 23) | (op << 16) | (src1 << 8) | src0
    };
    let mov_lit = |w: &mut Vec<u32>, sreg: u32, lit: u32| {
        w.extend([sop1(3, sreg, 0xFF), lit]);
    };
    let store_scc = |w: &mut Vec<u32>, idx: u32| {
        w.push(0x8516_8081); // s_cselect_b32 s22, 1, 0
        w.extend([
            0x7E00_0216, // v_mov_b32 v0, s22
            0x7E02_02FF,
            4 * idx, // v_mov_b32 v1, 4*idx
            0xDC70_8000,
            0x0000_0001, // global_store_dword v1, v0, s[0:1]
        ]);
    };

    let mut w: Vec<u32> = Vec::new();
    mov_lit(&mut w, 2, 0x8000_0001);
    w.push(sop1(3, 3, 128)); // s3 = 0
    mov_lit(&mut w, 4, 0x8000_0001);
    w.push(sop1(3, 5, 193)); // s5 = -1
    mov_lit(&mut w, 6, 0x8000_0001);
    w.push(sop1(3, 7, 128)); // s7 = 0
    w.push(sop1(3, 8, 193)); // s8 = -1
    w.push(sop1(3, 9, 193)); // s9 = -1
    w.push(sop1(3, 10, 128)); // s10 = 0
    w.push(sop1(3, 11, 128)); // s11 = 0

    w.push(sopc(0x12, 2, 6)); // 0: eq s[2:3], s[6:7] -> 1
    store_scc(&mut w, 0);
    w.push(sopc(0x13, 2, 6)); // 1: lg s[2:3], s[6:7] -> 0
    store_scc(&mut w, 1);
    w.push(sopc(0x12, 2, 4)); // 2: eq s[2:3], s[4:5] -> 0
    store_scc(&mut w, 2);
    w.push(sopc(0x13, 2, 4)); // 3: lg s[2:3], s[4:5] -> 1
    store_scc(&mut w, 3);
    w.extend([sopc(0x12, 2, 0xFF), 0x8000_0001]); // 4: eq s[2:3], lit(0x8000_0001) -> 1
    store_scc(&mut w, 4);
    w.extend([sopc(0x12, 4, 0xFF), 0x8000_0001]); // 5: eq s[4:5], lit(0x8000_0001) -> 0
    store_scc(&mut w, 5);
    w.push(sopc(0x12, 8, 193)); // 6: eq s[8:9], -1 -> 1
    store_scc(&mut w, 6);
    w.push(sopc(0x12, 10, 128)); // 7: eq s[10:11], 0 -> 1
    store_scc(&mut w, 7);
    w.push(0xBF81_0000);

    let expected: [(&str, u32); 8] = [
        ("s_cmp_eq_u64 eq", 1),
        ("s_cmp_lg_u64 eq", 0),
        ("s_cmp_eq_u64 hi-diff", 0),
        ("s_cmp_lg_u64 hi-diff", 1),
        ("s_cmp_eq_u64 lit zero-ext", 1),
        ("s_cmp_eq_u64 lit not sign-ext", 0),
        ("s_cmp_eq_u64 inline -1", 1),
        ("s_cmp_eq_u64 inline 0", 1),
    ];
    let (got, subgroup) = dispatch_wide(context, device, allocator, frames, &w, 1, expected.len())?;
    if subgroup.is_some() {
        return Err(anyhow!(
            "scc cmp_u64: requested a {subgroup:?}-lane subgroup"
        ));
    }
    let wrong: Vec<String> = got
        .iter()
        .zip(expected)
        .filter(|&(&got, (_, want))| got != want)
        .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:#010x}"))
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("scc cmp_u64 mismatch: {}", wrong.join("; ")));
    }
    println!(
        "device: {} | scc_cmp_u64: {} dwords verified | flags {}{}{}{}{}{}{}{}",
        context.name,
        got.len(),
        got[0],
        got[1],
        got[2],
        got[3],
        got[4],
        got[5],
        got[6],
        got[7],
    );
    Ok(())
}

/// The carry / 64-bit section's console programs and their expected
/// readbacks. `crates/gfx10-spv/src/spirv/tests/wide.rs` runs the same words
/// (`demo_words_match_the_scc_wide_section`); change both.
mod wide_programs {
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        op << 25 | vdst << 17 | vsrc1 << 9 | src0
    }
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
    }
    const fn vop3(op: u32, vdst: u32, sdst: u32, src: [u32; 3]) -> [u32; 2] {
        [
            0xD400_0000 | op << 16 | sdst << 8 | vdst,
            src[2] << 18 | src[1] << 9 | src[0],
        ]
    }
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
    }
    const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
    }
    const VCC: u32 = 106;
    const V: u32 = 256;

    /// The lane-local section's 64-bit operands: `A` is negative as `i64`
    /// and above `B` as `u64`, and both low dwords carry out of bit 31.
    pub const A: u64 = 0xFFFF_FFFF_8000_0001;
    pub const B: u64 = 0x0000_0001_8000_0001;

    struct Asm {
        words: Vec<u32>,
        slot: u32,
    }

    impl Asm {
        /// `global_store_dword v1, v[vgpr], s[0:1] offset:4*slot` (v1 = 0).
        fn store_v(&mut self, vgpr: u32) {
            self.words
                .extend([0xDC70_8000 | (4 * self.slot), vgpr << 8 | 1]);
            self.slot += 1;
        }
        fn store_s(&mut self, sgpr: u32) {
            self.words.push(vop1(1, 0, sgpr));
            self.store_v(0);
        }
        /// `v[vdst] = mask ? 1 : 0` (`v_cndmask_b32`, VOP3).
        fn mask(&mut self, vdst: u32, mask: u32) {
            self.words.extend(vop3(0x101, vdst, 0, [0x80, 0x81, mask]));
        }
    }

    /// One invocation: the 64-bit scalar shifts, `s_bfm_b64` and bit scans,
    /// the three 64-bit carry/borrow chains and the twelve ordered 64-bit
    /// compares, every result stored in order.
    pub fn lane_words() -> Vec<u32> {
        let mut a = Asm {
            words: Vec::new(),
            slot: 0,
        };
        for (sgpr, value) in [
            (2, A as u32),
            (3, (A >> 32) as u32),
            (4, B as u32),
            (5, (B >> 32) as u32),
        ] {
            a.words.extend([sop1(0x03, sgpr, 0xFF), value]);
        }
        a.words.push(sop1(0x03, 24, 0x80)); // s24 = 0
        a.words.push(sop1(0x03, 25, 0x80)); // s25 = 0
        a.words.push(vop1(1, 1, 0x80)); // v1 = 0 (the store address)
                                        // s_lshl_b64 / s_lshr_b64 / s_ashr_i64 s[6:7], s[2:3], 36; SCC.
        for op in [0x1F, 0x21, 0x23] {
            a.words.push(sop2(op, 6, 2, 0xA4));
            a.words.push(sop2(0x0A, 8, 0x81, 0x80)); // s_cselect_b32 s8, 1, 0
            a.store_s(6);
            a.store_s(7);
            a.store_s(8);
        }
        // s_bfm_b64 s[6:7], 40, 12.
        a.words.push(sop2(0x25, 6, 0xA8, 0x8C));
        a.store_s(6);
        a.store_s(7);
        // Bit scans of A, then of the zero pair s[24:25].
        for (source, signed) in [(2, true), (24, false)] {
            a.words.push(sop1(0x10, 6, source)); // s_bcnt1_i32_b64
            a.words.push(sop2(0x0A, 8, 0x81, 0x80));
            a.words.push(sop1(0x14, 9, source)); // s_ff1_i32_b64
            a.words.push(sop1(0x16, 10, source)); // s_flbit_i32_b64
            for sgpr in [6, 8, 9, 10] {
                a.store_s(sgpr);
            }
            if signed {
                a.words.push(sop1(0x18, 11, source)); // s_flbit_i32_i64
                a.store_s(11);
            }
        }
        a.words.push(vop1(1, 2, 2)); // v2 = s2
        a.words.push(vop1(1, 3, 3)); // v3 = s3
                                     // A + B: v_add_co_u32 v4, vcc, v2, s4 ; v_add_co_ci_u32 v5, vcc, s5, v3.
        a.words.extend(vop3(0x30F, 4, VCC, [V + 2, 4, 0]));
        a.words.push(vop2(0x28, 5, 5, 3));
        a.mask(6, VCC);
        for vgpr in [4, 5, 6] {
            a.store_v(vgpr);
        }
        // A - B: v_sub_co_u32 v4, s10, v2, s4 ; v_sub_co_ci_u32 v5, s12, v3, s5, s10.
        a.words.extend(vop3(0x310, 4, 10, [V + 2, 4, 0]));
        a.words.extend(vop3(0x129, 5, 12, [V + 3, 5, 10]));
        a.mask(6, 12);
        for vgpr in [4, 5, 6] {
            a.store_v(vgpr);
        }
        // v_subrev_co_u32 v4, vcc, v2, s4 (B.lo - A.lo) ;
        // v_subrev_co_ci_u32 v5, vcc, s5, v3 (A.hi - B.hi - borrow).
        a.words.extend(vop3(0x319, 4, VCC, [V + 2, 4, 0]));
        a.words.push(vop2(0x2A, 5, 5, 3));
        a.mask(6, VCC);
        for vgpr in [4, 5, 6] {
            a.store_v(vgpr);
        }
        // v_cmp_{lt,eq,le,gt,ne,ge}_{u64,i64} s10, v[2:3], s[4:5].
        for base in [0xE0, 0xA0] {
            for pred in 1..=6 {
                a.words.extend(vop3(base + pred, 10, 0, [V + 2, 4, 0]));
                a.mask(7, 10);
                a.store_v(7);
            }
        }
        a.words.push(0xBF81_0000);
        a.words
    }

    /// The lane-local section's readback, by name.
    pub fn lane_expected() -> Vec<(String, u32)> {
        let mut out: Vec<(String, u32)> = Vec::new();
        let mut put = |name: &str, value: u32| out.push((name.to_string(), value));
        for (name, value) in [
            ("s_lshl_b64", A << 36),
            ("s_lshr_b64", A >> 36),
            ("s_ashr_i64", ((A as i64) >> 36) as u64),
        ] {
            put(&format!("{name} lo"), value as u32);
            put(&format!("{name} hi"), (value >> 32) as u32);
            put(&format!("{name} scc"), u32::from(value != 0));
        }
        let field = ((1u64 << 40) - 1) << 12;
        put("s_bfm_b64 lo", field as u32);
        put("s_bfm_b64 hi", (field >> 32) as u32);
        for (label, value) in [("A", A), ("0", 0u64)] {
            put(&format!("s_bcnt1_i32_b64 {label}"), value.count_ones());
            put(
                &format!("s_bcnt1_i32_b64 {label} scc"),
                u32::from(value != 0),
            );
            let scan = |f: fn(u64) -> u32| if value == 0 { u32::MAX } else { f(value) };
            put(&format!("s_ff1_i32_b64 {label}"), scan(u64::trailing_zeros));
            put(
                &format!("s_flbit_i32_b64 {label}"),
                scan(u64::leading_zeros),
            );
            if value != 0 {
                let flipped = value ^ (((value as i64) >> 63) as u64);
                put(
                    &format!("s_flbit_i32_i64 {label}"),
                    if flipped == 0 {
                        u32::MAX
                    } else {
                        flipped.leading_zeros()
                    },
                );
            }
        }
        let (sum, carry) = A.overflowing_add(B);
        put("add64 lo", sum as u32);
        put("add64 hi", (sum >> 32) as u32);
        put("add64 carry", u32::from(carry));
        let (difference, borrow) = A.overflowing_sub(B);
        put("sub64 lo", difference as u32);
        put("sub64 hi", (difference >> 32) as u32);
        put("sub64 borrow", u32::from(borrow));
        let (lo, borrow_lo) = (B as u32).overflowing_sub(A as u32);
        let hi = u64::from((A >> 32) as u32)
            .wrapping_sub(u64::from((B >> 32) as u32))
            .wrapping_sub(u64::from(borrow_lo));
        let borrow_hi = u64::from((B >> 32) as u32) + u64::from(borrow_lo) > (A >> 32);
        put("subrev lo", lo);
        put("subrev hi", hi as u32);
        put("subrev borrow", u32::from(borrow_hi));
        for signed in [false, true] {
            let ordering = if signed {
                (A as i64).cmp(&(B as i64))
            } else {
                A.cmp(&B)
            };
            let ty = if signed { "i64" } else { "u64" };
            use std::cmp::Ordering::*;
            for (pred, value) in [
                ("lt", ordering == Less),
                ("eq", ordering == Equal),
                ("le", ordering != Greater),
                ("gt", ordering == Greater),
                ("ne", ordering != Equal),
                ("ge", ordering != Less),
            ] {
                put(&format!("v_cmp_{pred}_{ty}"), u32::from(value));
            }
        }
        out
    }

    /// The wave-mask section's lane count (wave32, one full wave).
    pub const LANES: u32 = 32;
    /// Dwords the wave-mask section stores into.
    pub const MASK_DWORDS: usize = 3 * LANES as usize + 5;

    /// One wave32 of 32 lanes, `v0` = lane:
    /// - `v4 = 0x1234`; lane 5 is masked off (`s_and_saveexec_b64`), then
    ///   `v_add_co_u32 v4, s10, -1, 1`: active lanes write 0 and carry 1, lane
    ///   5 keeps 0x1234 and its carry bit is 0. `s_bcnt1_i32_b64 s20, exec`
    ///   counts the narrowed mask (31).
    /// - after the restore, `vcc = lane < 20`: `s_bcnt1_i32_b64`,
    ///   `s_ff1_i32_b64`, `s_flbit_i32_b64` of VCC, and `s_ff1_i32_b64` of the
    ///   saved full mask.
    /// - `v_cmpx_lt_u64 v[6:7], v[8:9]` with `(lane, 0) < (16, 0)` keeps lanes
    ///   0..15 for the last store.
    pub fn mask_words() -> Vec<u32> {
        let mut w = vec![
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            vop1(1, 4, 0xFF),
            0x1234,
            vop1(1, 6, V),       // v6 = v0
            vop1(1, 7, 0x80),    // v7 = 0
            vop1(1, 8, 0x90),    // v8 = 16
            vop1(1, 9, 0x80),    // v9 = 0
            vop1(1, 12, 0x80),   // v12 = 0 (the scalar stores' address)
            vop1(1, 13, 0x87),   // v13 = 7
            vopc(0xC5, 0x85, 0), // v_cmp_ne_u32 vcc, 5, v0
            0xBE8C_246A,         // s_and_saveexec_b64 s[12:13], vcc
        ];
        w.extend(vop3(0x30F, 4, 10, [0xC1, 0x81, 0])); // v_add_co_u32 v4, s10, -1, 1
        w.push(sop1(0x10, 20, 126)); // s_bcnt1_i32_b64 s20, exec
        w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
        w.extend(vop3(0x101, 5, 0, [0x80, 0x81, 10])); // v5 = s10 ? 1 : 0
        w.push(vopc(0xC4, 0x94, 0)); // v_cmp_gt_u32 vcc, 20, v0
        w.push(sop1(0x10, 21, VCC)); // s_bcnt1_i32_b64 s21, vcc
        w.push(sop1(0x14, 22, VCC)); // s_ff1_i32_b64 s22, vcc
        w.push(sop1(0x16, 23, VCC)); // s_flbit_i32_b64 s23, vcc
        w.push(sop1(0x14, 24, 12)); // s_ff1_i32_b64 s24, s[12:13]
                                    // global_store_dword v1, v4 / v5 (per lane).
        w.extend([0xDC70_8000, 4 << 8 | 1]);
        w.extend([0xDC70_8000 | 4 * LANES, 5 << 8 | 1]);
        for (i, sgpr) in (20..=24).enumerate() {
            w.push(vop1(1, 14, sgpr));
            w.extend([0xDC70_8000 | (8 * LANES + 4 * i as u32), 14 << 8 | 12]);
        }
        w.push(vopc(0xF1, V + 6, 8)); // v_cmpx_lt_u64 v[6:7], v[8:9]
        w.extend([0xDC70_8000 | (8 * LANES + 20), 13 << 8 | 1]);
        w.push(0xBF81_0000);
        w
    }

    /// The wave-mask section's readback; `None` is a dword the program must
    /// not store (the fill stays).
    pub fn mask_expected() -> Vec<(String, Option<u32>)> {
        let mut out = Vec::new();
        for lane in 0..LANES {
            let value = if lane == 5 { 0x1234 } else { 0 };
            out.push((format!("v_add_co_u32 lane {lane}"), Some(value)));
        }
        for lane in 0..LANES {
            out.push((format!("carry lane {lane}"), Some(u32::from(lane != 5))));
        }
        for (name, value) in [
            ("s_bcnt1_i32_b64 exec", LANES - 1),
            ("s_bcnt1_i32_b64 vcc", 20),
            ("s_ff1_i32_b64 vcc", 0),
            ("s_flbit_i32_b64 vcc", 63 - 19),
            ("s_ff1_i32_b64 saved", 0),
        ] {
            out.push((name.to_string(), Some(value)));
        }
        for lane in 0..LANES {
            out.push((
                format!("v_cmpx_lt_u64 lane {lane}"),
                (lane < 16).then_some(7),
            ));
        }
        out
    }
}

/// #442: Sweep 1 64-bit bit-ops (`v_lshlrev_b64`, non-mask `s_mov_b64`, and
/// VOP3B carry/borrow `clamp`).
fn run_wide_sweep1(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    const fn vop3(op: u32, vdst: u32, sdst: u32, src: [u32; 3], clamp: bool) -> [u32; 2] {
        [
            0xD400_0000 | op << 16 | ((clamp as u32) << 15) | sdst << 8 | vdst,
            src[2] << 18 | src[1] << 9 | src[0],
        ]
    }
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
    }
    let mut w = vec![vop1(1, 0, 0x80)]; // v0 = 0 (store address)
    let mut slot = 0u32;
    let store_v = |w: &mut Vec<u32>, slot: &mut u32, vgpr: u32| {
        w.extend([0xDC70_8000 | (4 * *slot), (vgpr << 8) | 0]);
        *slot += 1;
    };
    let store_s = |w: &mut Vec<u32>, slot: &mut u32, sgpr: u32| {
        w.push(vop1(1, 1, sgpr));
        store_v(w, slot, 1);
    };

    // v_lshlrev_b64 across shifts 0, 32, 63, 65 (masked to 1) + overlap v[2:3], v1, v[2:3]
    w.extend([vop1(1, 2, 0xFF), 0x89AB_CDEF, vop1(1, 3, 0xFF), 0x0123_4567]);
    for shift in [0u32, 32, 63, 65] {
        w.extend([vop1(1, 1, 0xFF), shift]);
        w.extend(vop3(0x2FF, 4, 0, [257, 258, 0], false));
        store_v(&mut w, &mut slot, 4);
        store_v(&mut w, &mut slot, 5);
    }
    w.extend([vop1(1, 1, 0x84)]); // v1 = 4
    w.extend(vop3(0x2FF, 2, 0, [257, 258, 0], false));
    store_v(&mut w, &mut slot, 2);
    store_v(&mut w, &mut slot, 3);

    // Non-mask s_mov_b64: SGPR pair copy, inline -1, 32-bit literal, and NULL
    w.extend([
        sop1(3, 2, 0xFF),
        0xCAFE_BABE,
        sop1(3, 3, 0xFF),
        0x1234_5678,
        sop1(4, 4, 2), // s[4:5] = s[2:3]
    ]);
    store_s(&mut w, &mut slot, 4);
    store_s(&mut w, &mut slot, 5);
    w.push(sop1(4, 4, 0xC1)); // s[4:5] = -1
    store_s(&mut w, &mut slot, 4);
    store_s(&mut w, &mut slot, 5);
    w.extend([sop1(4, 4, 0xFF), 0x8000_0001]); // s[4:5] = lit32
    store_s(&mut w, &mut slot, 4);
    store_s(&mut w, &mut slot, 5);
    w.push(sop1(4, 4, 125)); // s[4:5] = null
    store_s(&mut w, &mut slot, 4);
    store_s(&mut w, &mut slot, 5);

    // VOP3B clamp on v_add_co_u32 / v_sub_co_u32 / v_subrev_co_u32 (preserving true carry/borrow)
    w.extend([vop1(1, 2, 0xFF), 0xFFFF_FFF0, vop1(1, 3, 0xFF), 0x20]);
    w.extend(vop3(0x30F, 4, 106, [258, 259, 0], true));
    w.extend(vop3(0x101, 5, 0, [0x80, 0x81, 106], false));
    store_v(&mut w, &mut slot, 4);
    store_v(&mut w, &mut slot, 5);

    w.extend([vop1(1, 2, 0x85), vop1(1, 3, 0x8A)]); // 5 - 10 -> clamp 0, borrow 1
    w.extend(vop3(0x310, 4, 106, [258, 259, 0], true));
    w.extend(vop3(0x101, 5, 0, [0x80, 0x81, 106], false));
    store_v(&mut w, &mut slot, 4);
    store_v(&mut w, &mut slot, 5);

    w.extend(vop3(0x319, 4, 106, [258, 259, 0], true)); // 10 - 5 -> 5, borrow 0
    w.extend(vop3(0x101, 5, 0, [0x80, 0x81, 106], false));
    store_v(&mut w, &mut slot, 4);
    store_v(&mut w, &mut slot, 5);
    w.push(0xBF81_0000);

    let val: u64 = 0x0123_4567_89AB_CDEF;
    let mut expected: Vec<(&str, u32)> = Vec::new();
    for (label, s) in [("s0", 0), ("s32", 32), ("s63", 63), ("s65", 1), ("ov4", 4)] {
        let r = val << s;
        expected.push((label, r as u32));
        expected.push((label, (r >> 32) as u32));
    }
    expected.extend([
        ("s_mov pair lo", 0xCAFE_BABE),
        ("s_mov pair hi", 0x1234_5678),
        ("s_mov -1 lo", u32::MAX),
        ("s_mov -1 hi", u32::MAX),
        ("s_mov lit32 lo", 0x8000_0001),
        ("s_mov lit32 hi", 0),
        ("s_mov null lo", 0),
        ("s_mov null hi", 0),
        ("add_co clamp", u32::MAX),
        ("add_co carry", 1),
        ("sub_co clamp", 0),
        ("sub_co borrow", 1),
        ("subrev_co clamp", 5),
        ("subrev_co borrow", 0),
    ]);

    let (got, subgroup) = dispatch_wide(context, device, allocator, frames, &w, 1, expected.len())?;
    if subgroup.is_some() {
        return Err(anyhow!(
            "scc sweep1: requested unexpected subgroup size {subgroup:?}"
        ));
    }
    let wrong: Vec<String> = got
        .iter()
        .zip(&expected)
        .filter(|&(&got, (_, want))| got != *want)
        .map(|(&got, (name, want))| format!("{name}: got {got:#010x}, expected {want:#010x}"))
        .collect();
    if !wrong.is_empty() {
        return Err(anyhow!("scc sweep1 mismatch: {}", wrong.join("; ")));
    }
    println!(
        "device: {} | scc_sweep1: {} dwords verified | lshlrev_63 {:#010x}_{:08x} | s_mov_lit32 {:#x}_{:08x} | add_co_clamp {:#x} (carry {})",
        context.name,
        got.len(),
        got[5],
        got[4],
        got[15],
        got[14],
        got[18],
        got[19],
    );
    Ok(())
}

/// #449: Scalar integer `s_wqm_b32` and `s_wqm_b64` nibble-OR and live SCC.
fn run_wqm_scalar(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
    }
    const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
    }
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    const fn store(addr: u32, data: u32, offset: u32) -> [u32; 2] {
        [0xDC70_8000 | offset, (data << 8) | addr]
    }
    const LIT: u32 = 255;

    let w = vec![
        vop1(1, 1, 128),    // v1 = 0
        sop1(0x03, 4, LIT), // s_mov_b32 s4, lit(0x0010_0001)
        0x0010_0001,
        sop1(0x09, 6, 4),          // s_wqm_b32 s6, s4 -> 0x00F0_000F, SCC = 1
        sop2(0x0A, 7, 0x81, 0x80), // s_cselect_b32 s7, 1, 0
        sop1(0x09, 8, 128),        // s_wqm_b32 s8, 0 -> 0, SCC = 0
        sop2(0x0A, 9, 0x81, 0x80), // s_cselect_b32 s9, 1, 0
        sop1(0x03, 10, LIT),       // s_mov_b32 s10, lit(0x0000_0000)
        0x0000_0000,
        sop1(0x03, 11, LIT), // s_mov_b32 s11, lit(0x0000_0020)
        0x0000_0020,
        sop1(0x0A, 12, 10), // s_wqm_b64 s[12:13], s[10:11] -> (0, 0xF0), SCC = 1
        sop2(0x0A, 14, 0x81, 0x80), // s_cselect_b32 s14, 1, 0
        vop1(1, 0, 6),
        store(1, 0, 0)[0],
        store(1, 0, 0)[1],
        vop1(1, 0, 7),
        store(1, 0, 4)[0],
        store(1, 0, 4)[1],
        vop1(1, 0, 8),
        store(1, 0, 8)[0],
        store(1, 0, 8)[1],
        vop1(1, 0, 9),
        store(1, 0, 12)[0],
        store(1, 0, 12)[1],
        vop1(1, 0, 12),
        store(1, 0, 16)[0],
        store(1, 0, 16)[1],
        vop1(1, 0, 13),
        store(1, 0, 20)[0],
        store(1, 0, 20)[1],
        vop1(1, 0, 14),
        store(1, 0, 24)[0],
        store(1, 0, 24)[1],
        0xBF81_0000, // s_endpgm
    ];
    let expected: [u32; 7] = [0x00F0_000F, 1, 0, 0, 0, 0x0000_00F0, 1];
    let (got, subgroup) = dispatch_wide(context, device, allocator, frames, &w, 1, expected.len())?;
    if subgroup.is_some() {
        return Err(anyhow!(
            "scc wqm scalar: requested unexpected subgroup size {subgroup:?}"
        ));
    }
    if got != expected {
        return Err(anyhow!(
            "scc wqm scalar mismatch: got {got:#x?}, expected {expected:#x?}"
        ));
    }
    println!(
        "device: {} | scc_wqm_scalar: {} dwords verified | b32 {:#010x} (scc {}) | b32_0 {:#x} (scc {}) | b64 {:#010x}_{:08x} (scc {})",
        context.name,
        got.len(),
        got[0],
        got[1],
        got[2],
        got[3],
        got[5],
        got[4],
        got[6],
    );
    Ok(())
}

/// #491: Whole-wave32 SCC from `exec_lo` integer logic, shifts, and `wrexec`.
fn run_exec_int(
    context: &Context,
    device: &ash::Device,
    allocator: &Allocator,
    frames: &mut Frames,
) -> Result<()> {
    if let Err(reason) = context.require_compute_subgroup_size(32) {
        println!(
            "device: {} | scc_exec_int: SKIPPED ({reason})",
            context.name
        );
        return Ok(());
    }
    const EXEC_LO: u32 = 126;
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
    }
    const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
    }
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    const fn store(addr: u32, data: u32, offset: u32) -> [u32; 2] {
        [0xDC70_8000 | offset, (data << 8) | addr]
    }
    let mut w = vec![
        vop1(1, 2, 256),         // bind v0 as input
        vop1(1, 1, 128),         // v1 = 0
        sop1(0x03, 15, EXEC_LO), // s15 = full wave exec_lo
        sop1(0x03, 4, 255),      // s4 = 0x7FFF_FFFF
        0x7FFF_FFFF,
        sop1(0x03, 5, 255), // s5 = 0x8000_0000
        0x8000_0000,
    ];
    let ops = [
        sop2(0x18, EXEC_LO, 193, 193),      // s_nand_b32(-1, -1) -> 0
        sop2(0x18, EXEC_LO, 194, 193),      // s_nand_b32(-2, -1) -> 1
        sop2(0x1A, EXEC_LO, 128, 129),      // s_nor_b32(0, 1) -> !=0
        sop2(0x1A, EXEC_LO, 193, 128),      // s_nor_b32(-1, 0) -> 0
        sop2(0x1C, EXEC_LO, 133, 198),      // s_xnor_b32(5, -6) -> 0
        sop2(0x1C, EXEC_LO, 133, 133),      // s_xnor_b32(5, 5) -> -1
        sop2(0x1E, EXEC_LO, 130, 128 + 31), // s_lshl_b32(2, 31) -> 0
        sop2(0x1E, EXEC_LO, 129, 128 + 31), // s_lshl_b32(1, 31) -> !=0
        sop2(0x20, EXEC_LO, 129, 129),      // s_lshr_b32(1, 1) -> 0
        sop2(0x20, EXEC_LO, 130, 129),      // s_lshr_b32(2, 1) -> 1
        sop2(0x22, EXEC_LO, 4, 128 + 31),   // s_ashr_i32(0x7FFF_FFFF, 31) -> 0
        sop2(0x22, EXEC_LO, 5, 128 + 31),   // s_ashr_i32(0x8000_0000, 31) -> -1
    ];
    let mut next_idx = 0u32;
    let push_scc = |w: &mut Vec<u32>, idx: u32| {
        w.push(sop2(0x0A, 7, 129, 128));
        w.push(sop1(0x03, EXEC_LO, 15));
        w.push(vop1(1, 0, 7));
        w.extend(store(1, 0, 4 * idx));
    };
    for op in ops {
        w.push(op);
        push_scc(&mut w, next_idx);
        next_idx += 1;
    }
    for (op, arg) in [(0x46u32, 129u32), (0x46, 130), (0x47, 131)] {
        w.push(sop1(0x03, EXEC_LO, 129));
        w.push(sop1(op, 6, arg));
        push_scc(&mut w, next_idx);
        next_idx += 1;
    }
    w.push(0xBF81_0000);

    let expected: [u32; 15] = [0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1];
    let (got, subgroup) =
        dispatch_wide(context, device, allocator, frames, &w, 32, expected.len())?;
    if subgroup != Some(32) {
        return Err(anyhow!(
            "scc exec_int: expected subgroup size 32, got {subgroup:?}"
        ));
    }
    if got != expected {
        return Err(anyhow!(
            "scc exec_int mismatch: got {got:?}, expected {expected:?}"
        ));
    }
    println!(
        "device: {} | scc_exec_int: {} wave32 live SCC checks verified",
        context.name,
        got.len(),
    );
    Ok(())
}
