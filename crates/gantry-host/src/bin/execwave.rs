//! S6a: wave-wide EXEC restores and a reconverging EXEC phi.
//!
//! A full wave of threads (32, or 64 with `--wave64`) runs `v0 = lane * 4`.
//! Each case is one hand-encoded console program and one dispatch into a
//! buffer filled with 0xCCCCCCCC, so a store a case must not perform leaves
//! the fill visible. (A partial-wave dispatch would refuse W6's
//! `s_mov_b64 exec, -1` as `unlaunched lane side effect`, #379 review.)
//!
//! - W1 guarded restore: `saved = exec ; exec &= (v0 < 8) ; if (!exec) skip ;
//!   exec = saved ; v1 = 9 ; store` -> `[9, 9, 9, 9]`;
//! - W2 terminal arm: `if (!exec) { exec = saved ; v1 = 9 ; store ; return } ;
//!   v1 = 7 ; store` -> `[7, 7, 0xCCCCCCCC, 0xCCCCCCCC]`;
//! - W3 continuing arm: `if (!exec) return ; exec = saved ; v1 = 9 ; store`
//!   -> `[9, 9, 9, 9]`;
//! - W4 nested restore: outer save, inner save/restore to the body's mask,
//!   `v1 = 9`, outer restore, store -> `[9, 9, 0, 0]`;
//! - W5 narrowing diamond: `s_cbranch_execz` to B; A and B narrow EXEC; the
//!   store under the merge's EXEC phi writes only A's lanes
//!   -> `[9, 0xCCCCCCCC, 0xCCCCCCCC, 0xCCCCCCCC]`;
//! - W6 restore-full idiom (#379): `s_mov_b64 exec, -1` after a saveexec
//!   bracket -> `[9, 9, 9, 9]`;
//! - W7 integer-pair cndmask mask (#379): pair `0b0101` as the mask of
//!   `v_cndmask_b32 v3, 0, 1, s[12:13]` -> `[1, 0, 1, 0]`;
//! - W8 integer saveexec source (#379): `s_and_saveexec_b64` over the
//!   integer pair `0b1010` -> `[0, 9, 0, 9]`;
//! - W9 mixed `s_or_b64` into EXEC (#379): lane-0 EXEC or integer pair
//!   `0b0010` -> `[9, 9, 0, 0]`;
//! - W14 mixed `s_xor_b64` (#416): lane-0 EXEC ^ `0b0101` -> lane 2 sets
//!   `v1 = 9`, then `s_xor_b64 s[16:17], exec, 10` flips bits 1 and 3 and adds
//!   `v_cndmask_b32` -> `[1, 0, 10, 0, 1, ...]`.
//! - W20 EXEC-masked multi-continue loop (#500): `s_cbranch_execz` early
//!   continue + bottom continue -> `[28, 28, 7, 7, 0, ...]`.
//!
//! Every module has an EXEC branch, so it emits `OpGroupNonUniformBallot` and
//! requests the exact wave width: 64 with `--wave64`, else 32. The host
//! refuses the pipeline if the device cannot provide that width (RFC 0006
//! section 4.6). The per-lane readbacks are the same in both widths.
//!
//! `cargo run --release --bin execwave -- [--device N] [--validation] [--wave64]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const FILL: u32 = 0xCCCC_CCCC;
const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;
const VCC_LO: u32 = 106;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

/// The expected dword at `lane`, as the ISA model of each case gives it.
type Expected = fn(u32) -> u32;

const fn all(value: u32) -> Expected {
    match value {
        9 => |_| 9,
        _ => |_| 0,
    }
}

struct Case {
    name: &'static str,
    words: &'static [u32],
    expected: Expected,
    wave_state: bool,
    needs_quad: bool,
}

const CASES: [Case; 18] = [
    Case {
        name: "W1 guarded restore",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0002, // s_cbranch_execz -> 28 (store)
            0xBEFE_040C, // 20: s_mov_b64 exec, s[12:13]
            0x7E02_0289, // 24: v_mov_b32 v1, 9
            0xDC70_8000, // 28: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 36: s_endpgm
        ],
        expected: all(9),
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W2 terminal arm",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0004, // s_cbranch_execz -> 36 (terminal arm)
            0x7E02_0287, // 20: v_mov_b32 v1, 7
            0xDC70_8000, // 24: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF82_0005, // 32: s_branch -> 56
            0xBEFE_040C, // 36: s_mov_b64 exec, s[12:13]
            0x7E02_0289, // 40: v_mov_b32 v1, 9
            0xDC70_8000, // 44: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 52: s_endpgm
            0xBF81_0000, // 56: s_endpgm
        ],
        expected: |lane| if lane < 2 { 7 } else { FILL },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W3 continuing arm",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0005, // s_cbranch_execz -> 40 (early out)
            0xBEFE_040C, // 20: s_mov_b64 exec, s[12:13]
            0x7E02_0289, // 24: v_mov_b32 v1, 9
            0xDC70_8000, // 28: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 36: s_endpgm
            0xBF81_0000, // 40: s_endpgm
        ],
        expected: all(9),
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W4 nested restore",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0008, // s_cbranch_execz -> 52
            0x7D88_0084, // 20: v_cmp_gt_u32 vcc, 4, v0 (lane 0)
            0xBE8E_246A, // 24: s_and_saveexec_b64 s[14:15], vcc
            0x7E02_0287, // 28: v_mov_b32 v1, 7
            0xBEFE_040E, // 32: s_mov_b64 exec, s[14:15]
            0x7E02_0289, // 36: v_mov_b32 v1, 9
            0xBEFE_040C, // 40: s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 44: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 52: s_endpgm
        ],
        expected: |lane| if lane < 2 { 9 } else { 0 },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W5 narrowing diamond",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0003, // s_cbranch_execz -> 32 (arm B)
            0x7DA4_0080, // 20: A: v_cmpx_eq_u32 0, v0 (lane 0)
            0x7E02_0289, // 24: v_mov_b32 v1, 9
            0xBF82_0002, // 28: s_branch -> 40 (merge)
            0x7DA4_0084, // 32: B: v_cmpx_eq_u32 4, v0 (lane 1)
            0x7E02_028B, // 36: v_mov_b32 v1, 11
            0xDC70_8000, // 40: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 48: s_endpgm
        ],
        expected: |lane| if lane == 0 { 9 } else { FILL },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W6 restore-full constant (#379)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0002, // s_cbranch_execz -> 28 (store)
            0xBEFE_04C1, // 20: s_mov_b64 exec, -1
            0x7E02_0289, // 24: v_mov_b32 v1, 9
            0xDC70_8000, // 28: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 36: s_endpgm
        ],
        expected: all(9),
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W7 integer-pair cndmask mask (#379)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xBE8C_0385, // s_mov_b32 s12, 5
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xD501_0003, // v_cndmask_b32 v3, 0, 1, s[12:13]
            0x0031_0280,
            0xDC70_8000, // global_store_dword v0, v3, s[0:1]
            0x0000_0300,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| u32::from((0b0101u64 >> lane) & 1 == 1),
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W8 integer saveexec source (#379)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE8C_038A, // s_mov_b32 s12, 10
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xBE8E_240C, // s_and_saveexec_b64 s[14:15], s[12:13]
            0x7E02_0289, // v_mov_b32 v1, 9
            0xBEFE_040E, // s_mov_b64 exec, s[14:15]
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| if (0b1010u64 >> lane) & 1 == 1 { 9 } else { 0 },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W9 mixed s_or_b64 into exec (#379)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0 (lane 0)
            0xBE8E_0382, // s_mov_b32 s14, 2
            0xBE8F_0380, // s_mov_b32 s15, 0
            0x88FE_0E7E, // s_or_b64 exec, exec, s[14:15]
            0x7E02_0289, // v_mov_b32 v1, 9
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| if lane < 2 { 9 } else { 0 },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W10 s_or_saveexec_b64 (#390)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0 (lane 0)
            0xBE8E_0382, // s_mov_b32 s14, 2
            0xBE8F_0380, // s_mov_b32 s15, 0
            0xBE90_250E, // s_or_saveexec_b64 s[16:17], s[14:15]
            0x7E02_0289, // v_mov_b32 v1, 9
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| if lane < 2 { 9 } else { 0 },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W14 mixed s_xor_b64 into exec and ordinary pair (#416)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0 (lane 0)
            0xBE8E_0385, // s_mov_b32 s14, 5 (0b0101)
            0xBE8F_0380, // s_mov_b32 s15, 0
            0x89FE_0E7E, // s_xor_b64 exec, exec, s[14:15] (0b0001 ^ 0b0101 = 0b0100)
            0x7E02_0289, // v_mov_b32 v1, 9 (lane 2 only)
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x8990_8A7E, // s_xor_b64 s[16:17], exec, 10 (all lanes ^ 0b1010)
            0xD501_0002, // v_cndmask_b32 v2, 0, 1, s[16:17]
            0x0041_0280,
            0x4A02_0501, // v_add_nc_u32 v1, v1, v2
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| {
            let v1 = u32::from(lane == 2) * 9;
            let v2 = u32::from((10u64 >> lane) & 1 == 0);
            v1 + v2
        },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W15 s_wqm_b64 quad widening into exec and store (#449)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D84_0084, // v_cmp_eq_u32 vcc, 4, v0 (lane 1)
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7DA4_00A4, // v_cmpx_eq_u32 36, v0 (lane 9)
            0x88FE_6A7E, // s_or_b64 exec, exec, vcc
            0xBEFE_0A7E, // s_wqm_b64 exec, exec
            0x7E02_0289, // v_mov_b32 v1, 9
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| {
            if lane < 4 || (8..12).contains(&lane) {
                9
            } else {
                FILL
            }
        },
        wave_state: false,
        needs_quad: true,
    },
    Case {
        name: "W16 s_wqm_b64 quad-any predicate and live SCC branch (#449)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D84_0084, // v_cmp_eq_u32 vcc, 4, v0 (lane 1)
            0x878E_7E6A, // s_and_b64 s[14:15], vcc, exec
            0xBE8C_0A0E, // s_wqm_b64 s[12:13], s[14:15]
            0xBF84_0002, // s_cbranch_scc0 -> store
            0xD501_0001, // v_cndmask_b32 v1, 0, 7, s[12:13]
            (12 << 18) | (135 << 9) | 128,
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| if lane < 4 { 7 } else { 0 },
        wave_state: true,
        needs_quad: true,
    },
    Case {
        name: "W17 s_wqm_b32 scalar integer nibble-OR and live SCC (#449)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xBE8C_03FF, // s_mov_b32 s12, lit(0x1001)
            0x0000_1001,
            0xBE8E_090C, // s_wqm_b32 s14, s12
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBF84_0001, // s_cbranch_scc0 -> store
            0x7E02_020E, // v_mov_b32 v1, s14
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |_| 0xF00F,
        wave_state: false,
        needs_quad: false,
    },
    Case {
        name: "W18 int-pair bfm/bitset/wrexec/cselect/not/lshl into EXEC (#491)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x92FE_8183, // s_bfm_b64 exec, 3, 1 -> {1,2,3}
            0xBEFE_1E85, // s_bitset1_b64 exec, 5 -> {1,2,3,5}
            0xBEFE_1C82, // s_bitset0_b64 exec, 2 -> {1,3,5}
            0xBE8E_3ABF, // s_andn2_wrexec_b64 s[14:15], 0x3F -> {0,2,4}, SCC=1
            0x7E02_0282, // v_mov_b32 v1, 2
            0xBE90_04D0, // s_mov_b64 s[16:17], -16
            0x85FE_107E, // s_cselect_b64 exec, exec, s[16:17] (SCC=1 keeps exec)
            0xBEFE_0810, // s_not_b64 exec, s[16:17] -> 0xF {0,1,2,3}
            0x8FFE_817E, // s_lshl_b64 exec, exec, 1 -> {1,2,3,4}
            0x7E02_0289, // v_mov_b32 v1, 9
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| match lane {
            1..=4 => 9,
            0 => 2,
            _ => 0,
        },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W19 int-pair nand/xor/cselect/bitset1(hi) into EXEC (#491)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0xBE8E_04C8, // s_mov_b64 s[14:15], -8
            0xBE90_04C2, // s_mov_b64 s[16:17], -2
            0x8CFE_100E, // s_nand_b64 exec, s[14:15], s[16:17] -> {0,1,2}
            0x7E02_0283, // v_mov_b32 v1, 3
            0xBE92_048C, // s_mov_b64 s[18:19], 12 -> {2,3}
            0x89FE_8612, // s_xor_b64 exec, s[18:19], 6 -> {1,3}
            0xBF00_8181, // s_cmp_eq_u32 1, 1 (SCC=1)
            0x85FE_0E12, // s_cselect_b64 exec, s[18:19], s[14:15] -> {2,3}
            0xBEFE_1EA3, // s_bitset1_b64 exec, 35 -> {2,3,35}
            0x7E02_0287, // v_mov_b32 v1, 7
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| match lane {
            2 | 3 | 35 => 7,
            0 | 1 => 3,
            _ => 0,
        },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W20 EXEC-masked multi-continue loop (#500)",
        words: &[
            0x3400_0082, //  0: v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, //  1: v_mov_b32 v1, 0
            0xBE8C_047E, //  2: s_mov_b64 s[12:13], exec
            0x7D88_0090, //  3: v_cmp_gt_u32 vcc, 16, v0 (lanes 0..4)
            0xBE8E_246A, //  4: s_and_saveexec_b64 s[14:15], vcc
            0xBE84_0380, //  5: s_mov_b32 s4, 0
            0x8004_8104, //  6: H: s_add_u32 s4, s4, 1
            0xBF06_8404, //  7: s_cmp_eq_u32 s4, 4
            0xBF85_000C, //  8: s_cbranch_scc1 -> 21 (Exit)
            0x4A02_0281, //  9: v_add_nc_u32 v1, 1, v1
            0xBE8E_047E, // 10: s_mov_b64 s[14:15], exec
            0xBF06_8104, // 11: s_cmp_eq_u32 s4, 1
            0xBF84_0001, // 12: s_cbranch_scc0 -> 14
            0x7DA8_0080, // 13: v_cmpx_gt_u32 0, v0 (exec = 0)
            0xBF88_0003, // 14: s_cbranch_execz -> 18 (EarlyContinue)
            0x7DA8_0088, // 15: v_cmpx_gt_u32 8, v0 (lanes 0, 1)
            0x4A02_028A, // 16: v_add_nc_u32 v1, 10, v1
            0xBF82_FFF4, // 17: s_branch -> 6 (H)
            0xBEFE_040E, // 18: EarlyContinue: s_mov_b64 exec, s[14:15]
            0x4A02_0285, // 19: v_add_nc_u32 v1, 5, v1
            0xBF82_FFF1, // 20: s_branch -> 6 (H)
            0xBEFE_040C, // 21: Exit: s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 22: global_store_dword v0, v1, s[0:1]
            0x0000_0100, // 23
            0xBF81_0000, // 24: s_endpgm
        ],
        expected: |lane| match lane {
            0 | 1 => 28,
            2 | 3 => 7,
            _ => 0,
        },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W23 sibling *_saveexec_b64 family (#528)",
        words: &[
            0x3400_0082,             // v0 = lane * 4
            vop1(1, 1, 128),         // v1 = 0
            sop1(0x04, 12, EXEC_LO), // s[12:13] = full exec
            sop1(0x03, 14, 128 + 5), // s14 = 5 ({0, 2})
            sop1(0x03, 15, 128 + 2), // s15 = 2 ({33})
            sop1(0x03, 16, 128 + 6), // s16 = 6 ({1, 2})
            sop1(0x03, 17, 128 + 4), // s17 = 4 ({34})
            sop1(0x04, EXEC_LO, 14), // exec = old
            sop1(0x26, 18, 16),      // s_xor_saveexec_b64 s[18:19], s[16:17]
            vop2(0x25, 1, 129, 1),   // v1 += 1
            sop1(0x04, EXEC_LO, 18), // exec = saved (old) -> verifies Sdst == old!
            vop2(0x25, 1, 255, 1),   // v1 += 256
            256,
            sop1(0x27, 18, 16),    // s_andn2_saveexec_b64
            vop2(0x25, 1, 130, 1), // v1 += 2
            sop1(0x04, EXEC_LO, 14),
            sop1(0x28, 18, 16),    // s_orn2_saveexec_b64
            vop2(0x25, 1, 132, 1), // v1 += 4
            sop1(0x04, EXEC_LO, 14),
            sop1(0x29, 18, 16),    // s_nand_saveexec_b64
            vop2(0x25, 1, 136, 1), // v1 += 8
            sop1(0x04, EXEC_LO, 14),
            sop1(0x2A, 18, 16),    // s_nor_saveexec_b64
            vop2(0x25, 1, 144, 1), // v1 += 16
            sop1(0x04, EXEC_LO, 14),
            sop1(0x2B, 18, 16),    // s_xnor_saveexec_b64
            vop2(0x25, 1, 160, 1), // v1 += 32
            sop1(0x04, EXEC_LO, 14),
            sop1(0x37, 18, 16),    // s_andn1_saveexec_b64
            vop2(0x25, 1, 192, 1), // v1 += 64
            sop1(0x04, EXEC_LO, 14),
            sop1(0x38, 18, 16),    // s_orn1_saveexec_b64
            vop2(0x25, 1, 255, 1), // v1 += 128
            128,
            sop1(0x04, EXEC_LO, 12), // restore full exec
            0xDC70_8000,             // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000,
        ],
        expected: |lane| {
            let old = matches!(lane, 0 | 2 | 33);
            let s0 = matches!(lane, 1 | 2 | 34);
            let mut acc = 0u32;
            if s0 ^ old {
                acc += 1;
            }
            if old {
                acc += 256;
            }
            if s0 && !old {
                acc += 2;
            }
            if s0 || !old {
                acc += 4;
            }
            if !(s0 && old) {
                acc += 8;
            }
            if !(s0 || old) {
                acc += 16;
            }
            if !(s0 ^ old) {
                acc += 32;
            }
            if !s0 && old {
                acc += 64;
            }
            if !s0 || old {
                acc += 128;
            }
            acc
        },
        wave_state: true,
        needs_quad: false,
    },
];

const WAVE32_CASES: [Case; 5] = [
    Case {
        name: "W11 wave32 Cluster-A dword chain (#390)",
        words: &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE84_037E, // s_mov_b32 s4, exec_lo
            0xD4C1_0005, // v_cmp_lt_u32 s5, v0, 3
            0x0001_0700,
            0x8706_7E05, // s_and_b32 s6, s5, exec_lo
            0xBEFE_0306, // s_mov_b32 exec_lo, s6
            0x7E02_0289, // v_mov_b32 v1, 9
            0xBEFE_0304, // s_mov_b32 exec_lo, s4
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| if lane < 3 { 9 } else { 0 },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W12 wave32 s_or_saveexec_b32 and cselect_b32 exec_lo (#390)",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE84_037E, // s_mov_b32 s4, exec_lo
            0xBEFE_0381, // s_mov_b32 exec_lo, 1
            0xBE85_3D82, // s_or_saveexec_b32 s5, 2
            0x876A_837E, // s_and_b32 vcc_lo, exec_lo, 3
            0x857E_806A, // s_cselect_b32 exec_lo, vcc_lo, 0
            0x887E_847E, // s_or_b32 exec_lo, exec_lo, 4
            0x7E02_0289, // v_mov_b32 v1, 9
            0xBEFE_0304, // s_mov_b32 exec_lo, s4
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| if lane < 3 { 9 } else { 0 },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W13 wave32 carry mask odd SGPR and int (#390)",
        words: &[
            0xD70F_0902, // v_add_co_u32 v2, s9, v0, lit(0xfffffffc)
            0x0001_FF00,
            0xFFFF_FFFC,
            0xD528_6A01, // v_add_co_ci_u32 v1, vcc_lo, 0, 0, s9
            0x0025_0080,
            0xBE8A_0385, // s_mov_b32 s10, 5
            0xD528_6A02, // v_add_co_ci_u32 v2, vcc_lo, v1, 0, s10
            0x0029_0101,
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xDC70_8000, // global_store_dword v0, v2, s[0:1]
            0x0000_0200,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| u32::from(lane >= 4) + u32::from((5u32 >> lane) & 1 == 1),
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W14 wave32 bfm/bitset/lshr/nand/wrexec into exec_lo (#491)",
        words: &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE84_037E, // s_mov_b32 s4, exec_lo
            0x927E_8184, // s_bfm_b32 exec_lo, 4, 1 -> {1,2,3,4}
            0xBEFE_1D86, // s_bitset1_b32 exec_lo, 6 -> {1,2,3,4,6}
            0xBEFE_1B82, // s_bitset0_b32 exec_lo, 2 -> {1,3,4,6}
            0x907E_817E, // s_lshr_b32 exec_lo, exec_lo, 1 -> {0,2,3,5}
            0x7E02_0281, // v_mov_b32 v1, 1
            0xBE85_03FF, // s_mov_b32 s5, lit(0xFFFF_FFDA)
            0xFFFF_FFDA,
            0x8C7E_C105, // s_nand_b32 exec_lo, s5, -1 -> {0,2,5}
            0xBE86_47FF, // s_andn2_wrexec_b32 s6, lit(0x37) -> {1,4}
            0x0000_0037,
            0x7E02_0289, // v_mov_b32 v1, 9
            0xBEFE_0304, // s_mov_b32 exec_lo, s4
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: |lane| match lane {
            1 | 4 => 9,
            0 | 2 | 3 | 5 => 1,
            _ => 0,
        },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W15 wave32 sibling *_saveexec_b32 family and live SCC (#528)",
        words: &[
            0x3400_0082,             // v0 = lane * 4
            vop1(1, 1, 128),         // v1 = 0
            sop1(0x03, 12, EXEC_LO), // s12 = full exec_lo
            sop1(0x03, 14, 128 + 5), // s14 = 5 ({0, 2})
            sop1(0x03, 16, 128 + 6), // s16 = 6 ({1, 2})
            sop1(0x03, EXEC_LO, 14), // exec_lo = old
            sop1(0x3E, 18, 16),      // s_xor_saveexec_b32 s18, s16
            vop2(0x25, 1, 129, 1),   // v1 += 1
            sop1(0x03, EXEC_LO, 18), // restore saved old
            vop2(0x25, 1, 255, 1),   // v1 += 256
            256,
            sop1(0x3F, 18, 16),    // s_andn2_saveexec_b32
            vop2(0x25, 1, 130, 1), // v1 += 2
            sop1(0x03, EXEC_LO, 14),
            sop1(0x40, 18, 16),    // s_orn2_saveexec_b32
            vop2(0x25, 1, 132, 1), // v1 += 4
            sop1(0x03, EXEC_LO, 14),
            sop1(0x41, 18, 16),    // s_nand_saveexec_b32
            vop2(0x25, 1, 136, 1), // v1 += 8
            sop1(0x03, EXEC_LO, 14),
            sop1(0x42, 18, 16),    // s_nor_saveexec_b32
            vop2(0x25, 1, 144, 1), // v1 += 16
            sop1(0x03, EXEC_LO, 14),
            sop1(0x43, 18, 16),    // s_xnor_saveexec_b32
            vop2(0x25, 1, 160, 1), // v1 += 32
            sop1(0x03, EXEC_LO, 14),
            sop1(0x44, 18, 16),    // s_andn1_saveexec_b32
            vop2(0x25, 1, 192, 1), // v1 += 64
            sop1(0x03, EXEC_LO, 14),
            sop1(0x45, 18, 16),    // s_orn1_saveexec_b32
            vop2(0x25, 1, 255, 1), // v1 += 128
            128,
            // Also verify live SCC=0 on s_andn1_saveexec_b32(old=1, S0=1) and live SCC=1 on s_xor_saveexec_b32:
            sop1(0x03, EXEC_LO, 129),
            sop1(0x44, 18, 129),      // s_andn1_saveexec_b32 -> 0, SCC=0
            sop2(0x0A, 19, 255, 128), // s19 = scc ? 512 : 0
            512,
            sop1(0x03, EXEC_LO, 12), // restore full exec_lo
            vop2(0x25, 1, 19, 1),    // v1 += s19 (must add 0!)
            0xDC70_8000,
            0x0000_0100,
            0xBF81_0000,
        ],
        expected: |lane| {
            let old = matches!(lane, 0 | 2);
            let s0 = matches!(lane, 1 | 2);
            let mut acc = 0u32;
            if s0 ^ old {
                acc += 1;
            }
            if old {
                acc += 256;
            }
            if s0 && !old {
                acc += 2;
            }
            if s0 || !old {
                acc += 4;
            }
            if !(s0 && old) {
                acc += 8;
            }
            if !(s0 || old) {
                acc += 16;
            }
            if !(s0 ^ old) {
                acc += 32;
            }
            if !s0 && old {
                acc += 64;
            }
            if !s0 || old {
                acc += 128;
            }
            acc
        },
        wave_state: true,
        needs_quad: false,
    },
];

const WAVE64_CASES: [Case; 2] = [
    Case {
        name: "W21 wave64 split-half EXEC subgroup reduction (#528)",
        words: &[
            0x3400_0082,              // v0 = lane * 4
            vop1(1, 1, 128),          // v1 = 0
            sop1(0x04, 12, EXEC_LO),  // s[12:13] = exec
            sop1(0x03, EXEC_LO, 193), // exec_lo = -1
            sop1(0x03, EXEC_HI, 128), // exec_hi = 0
            vop1(1, 1, 129),          // v1 = 1 on lanes 0..31 (32..63 preserve 0)
            sop1(0x03, EXEC_LO, 128), // exec_lo = 0
            sop1(0x03, EXEC_HI, 193), // exec_hi = -1
            vop2(0x25, 1, 130, 1),    // v1 += 2 on lanes 32..63
            sop1(0x04, EXEC_LO, 12),  // restore exec
            0xDC70_8000,              // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000,
        ],
        expected: |lane| if lane < 32 { 1 } else { 2 },
        wave_state: true,
        needs_quad: false,
    },
    Case {
        name: "W22 wave64 split-half EXEC ops, bitset and half SCC (#528)",
        words: &[
            vop1(1, 2, 256),                    // v2 = lane
            vop1(1, 1, 128),                    // v1 = 0
            0x3400_0082,                        // v0 = lane * 4
            sop1(0x04, 12, EXEC_LO),            // s[12:13] = exec
            sop1(0x03, EXEC_HI, 133),           // exec_hi = 5 (!= 0)
            sop2(0x0E, EXEC_LO, EXEC_LO, 128),  // s_and_b32 exec_lo, exec_lo, 0 -> SCC=0
            sop2(0x0A, 14, 129, 128),           // s14 = scc (0)
            sop1(0x03, EXEC_LO, 131),           // exec_lo = 3 ({0,1})
            sop2(0x0E, EXEC_HI, EXEC_HI, 128),  // s_and_b32 exec_hi, exec_hi, 0 -> SCC=0
            sop2(0x0A, 15, 129, 128),           // s15 = scc (0)
            sop2(0x1E, EXEC_HI, 129, 128 + 31), // s_lshl_b32 exec_hi, 1, 31 -> SCC=1
            sop2(0x0A, 16, 129, 128),           // s16 = scc (1)
            sop2(0x1E, EXEC_HI, 130, 128 + 31), // s_lshl_b32 exec_hi, 2, 31 -> 0, SCC=0
            sop2(0x0A, 17, 129, 128),           // s17 = scc (0)
            sop1(0x1D, EXEC_HI, 131),           // s_bitset1_b32 exec_hi, 3 -> {35}
            sop1(0x1D, EXEC_HI, 132),           // s_bitset1_b32 exec_hi, 4 -> {35,36}
            sop1(0x1B, EXEC_HI, 131),           // s_bitset0_b32 exec_hi, 3 -> {0,1,36}
            vop1(1, 1, 128 + 7),                // v1 = 7 on {0,1,36}
            vopc(0xC4, 130, 2),                 // v_cmp_gt_u32 vcc, 2, v2 -> {0,1}
            sop1(0x03, EXEC_HI, VCC_LO),        // s_mov_b32 exec_hi, vcc_lo -> hi={32,33}
            sop1(0x03, EXEC_LO, EXEC_HI),       // s_mov_b32 exec_lo, exec_hi -> lo={0,1}
            vop2(0x25, 1, 128 + 20, 1),         // v1 += 20 on {0,1,32,33}
            sop1(0x04, EXEC_LO, 12),            // restore exec
            sop2(0x1E, 16, 16, 130),            // pack (s14|(s15<<1)|(s16<<2)|(s17<<3)) -> 4
            sop2(0x1E, 17, 17, 131),
            sop2(0x10, 18, 14, 15),
            sop2(0x10, 18, 18, 16),
            sop2(0x10, 18, 18, 17),
            vop2(0x25, 1, 18, 1), // v1 += 4
            0xDC70_8000,
            0x0000_0100,
            0xBF81_0000,
        ],
        expected: |lane| {
            let mut v = 4u32;
            if matches!(lane, 0 | 1 | 36) {
                v += 7;
            }
            if matches!(lane, 0 | 1 | 32 | 33) {
                v += 20;
            }
            v
        },
        wave_state: true,
        needs_quad: false,
    },
];

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let wave64 = args.iter().any(|arg| arg == "--wave64");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    run(&context, wave64)?;
    context.finish()
}

fn run(context: &Context, wave64: bool) -> Result<()> {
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

    let threads: u32 = if wave64 { 64 } else { 32 };
    let size = (threads * 4) as u64;
    let fill =
        allocator.create_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload)?;
    let target = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let fill_data: Vec<u8> = std::iter::repeat_n(FILL.to_ne_bytes(), threads as usize)
        .flatten()
        .collect();
    unsafe { fill.allocation.write(&fill_data) }
        .ok_or_else(|| anyhow!("fill upload is not mapped"))?;

    let compute_quads = context
        .features
        .subgroup_supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
        && context
            .features
            .subgroup_supported_operations
            .contains(vk::SubgroupFeatureFlags::QUAD);
    let cases: Vec<&Case> = CASES
        .iter()
        .chain(if wave64 {
            &WAVE64_CASES[..]
        } else {
            &WAVE32_CASES[..]
        })
        .collect();
    for case in cases {
        if case.needs_quad && !compute_quads {
            println!(
                "device: {} | {} SKIPPED: compute QUAD subgroup operations unavailable",
                context.name, case.name
            );
            continue;
        }
        let code: Vec<u8> = case
            .words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let program = gfx10_spv::ir::build(&code, wave64, 256)?;
        let thread = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
            .map(|(_, value)| *value)
            .ok_or_else(|| anyhow!("{}: v0 is not an input", case.name))?;
        let io = gfx10_spv::io::Io {
            inputs: vec![(thread, gfx10_spv::io::Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 2, [threads, 1, 1])?;
        let wanted = if wave64 { 64 } else { 32 };
        let expected_subgroup = case.wave_state.then_some(wanted);
        if spirv.required_subgroup_size != expected_subgroup {
            return Err(anyhow!(
                "{}: required_subgroup_size was {:?}, expected {expected_subgroup:?}",
                case.name,
                spirv.required_subgroup_size
            ));
        }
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
                fill.buffer,
                target.buffer,
                &[vk::BufferCopy::default().size(size)],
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
                &[vk::BufferCopy::default().size(size)],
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

        let bytes = unsafe { readback.allocation.read(size as usize) }
            .ok_or_else(|| anyhow!("{}: readback is not mapped", case.name))?;
        let got: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        let expected: Vec<u32> = (0..threads).map(case.expected).collect();
        if got != expected {
            return Err(anyhow!(
                "{} produced {got:?}, expected {expected:?}",
                case.name
            ));
        }
        println!(
            "device: {} | {} stored {got:?} | timeline value {value}",
            context.name, case.name
        );

        pipeline.destroy(device);
    }

    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(fill);
    frames.destroy(device);
    Ok(())
}
