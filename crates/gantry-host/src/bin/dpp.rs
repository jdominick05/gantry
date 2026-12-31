//! S7c: DPP cross-lane moves and masks (RFC 0007).
//!
//! Every case is one hand-encoded console program that starts from `v0 = lane`
//! (the workgroup thread id), fills `v2` with `-1` so a masked-off destination
//! is visible, runs one DPP instruction into `v2`, and stores every lane to the
//! output buffer. The readback is exact per lane:
//!
//! - P0 `quad_perm:[0,1,2,3]`: the identity in every four-lane quad (lane 4
//!   reads lane 4, not lane 0);
//! - P1 `row_shr:1 bound_ctrl:1`: lanes 0/16/32/48 read 0, every other lane
//!   reads `lane - 1`;
//! - P2 `row_ror:1`: the first lane of each row reads the row's last lane
//!   (0 -> 15, 16 -> 31, 32 -> 47, 48 -> 63), every other lane `lane - 1`;
//! - P3 `row_share:3`: lanes 0-15 -> 3, 16-31 -> 19, 32-47 -> 35, 48-63 -> 51;
//! - P4 `row_mask:0xD row_shr:1`: row 1 keeps `-1`; rows 0, 2 and 3 shift;
//! - P5 `bank_mask:0xD row_shr:1`: lanes 4-7 of every row keep `-1`;
//! - P6 `row_shr:1 bound_ctrl:0` and `:1` with `v_add_nc_u32`: lane 0 keeps
//!   `-1` or reads 0 and adds 1; every other lane is `lane`;
//! - P7 EXEC = lane 0, `quad_perm:[1,1,1,1]`, `fi:0` and `fi:1`: lane 0 keeps
//!   `-1` or reads lane 1's `v0` (1); every other lane is outside EXEC and
//!   keeps `-1`.
//!
//! - P8 `v_mov_b32_dpp -|v1| row_shr:1 bound_ctrl:1`: out-of-row lanes compute
//!   `-|0.0| = -0.0`, other lanes `-|(lane - 1) - 3.5|`;
//! - P9 `v_add_f32_dpp |v1|, -v3 row_shr:1 row_mask:0xD bank_mask:0xD`: disabled
//!   rows/banks and row starts keep `-1`, other lanes `(lane - 1) - 2.0`;
//! - P10 `v_fmac_f32_dpp -v1, v3` under `EXEC = lanes 0..3`, `bound_ctrl:0`:
//!   lane 0 and `EXEC = 0` lanes keep `3.0`, lanes 1..3 compute `-lane * 2 + 3`;
//! - P11 `v_cndmask_b32_dpp -|v1|, -v3 quad_perm:[3,2,1,0]`: lanes 0..3 take
//!   `-2.0`, lanes >= 4 take `-|(lane ^ 3)|`;
//! - P16 `v_permlane16_b32 bound_ctrl:1`: reverses lanes within each 16-lane
//!   row (`lane ^ 15`), proving row isolation in wave32 and wave64;
//! - P17 `v_permlanex16_b32 bound_ctrl:1`: butterfly swap (`0..15 <-> 16..31`
//!   and in `--wave64`, `32..47 <-> 48..63` independently);
//! - P18 `v_permlanex16_b32` under `EXEC = lanes 0..19`, `fi:0 bound_ctrl:1`:
//!   lanes `0..3` and `16..19` read active sources, lanes `4..15` read inactive
//!   sources as `0`, lanes `20..` keep `-1`;
//! - P19 `v_permlanex16_b32` under `EXEC = lanes 0..19`, `fi:0 bound_ctrl:0`:
//!   lanes `4..15` read inactive sources and preserve `old_dst` (`-1`), not `0`;
//! - P20 `v_permlanex16_b32` under `EXEC = lanes 0..19`, `fi:1`: lanes `4..15`
//!   fetch inactive lanes `20..31` directly while `20..` keep `-1`.
//!
//! The default run uses 32 threads (wave32), which also proves P1/P2 at the
//! 0/15/16/31 edges; `--wave64` uses 64 threads and keeps all four rows, so
//! P1/P2/P3 prove that lane 32's `row_ror:1` reads lane 47 and that a flat
//! 64-lane shift would be wrong. Each module requests the exact wave width and
//! reports the SHUFFLE subgroup operation (and BALLOT for `fi = 0`), which the
//! host refuses by name when the device cannot provide it.
//!
//! `cargo run --release --bin dpp -- [--device N] [--validation] [--wave64]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::{Context, SubgroupOps};
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const FILL: u32 = 0xFFFF_FFFF;

struct Case {
    name: &'static str,
    kind: Kind,
    words: &'static [u32],
}

#[derive(Clone, Copy)]
enum Kind {
    Quad,
    Shr,
    Ror,
    Share,
    RowMask,
    BankMask,
    BoundZero,
    BoundOne,
    FiZero,
    FiOne,
    MovNegAbs,
    AddF32Mod,
    FmacMod,
    CndmaskMod,
    DsSwizzleQuad,
    DsSwizzleXor1,
    DsBpermute,
    DsBpermuteHalfWrap,
    PermlaneRowRev,
    PermlanexSwap,
    PermlanexFi0Bc1,
    PermlanexFi0Bc0,
    PermlanexFi1,
    AddF16Mod,
    FmacF16,
    PkFmacF16,
    SubrevF32Mod,
    CvtF16F32,
    CvtF32F16,
    CvtPkrtz,
    LshlrevB32,
}

/// The DPP ext word: row/bank masks, bound_ctrl, fi, and f32 source modifiers.
#[allow(clippy::too_many_arguments)]
const fn ext_mod(
    ctrl: u16,
    row_mask: u8,
    bank_mask: u8,
    bound_ctrl: bool,
    fi: bool,
    s0_neg: bool,
    s0_abs: bool,
    s1_neg: bool,
    s1_abs: bool,
    src: u8,
) -> u32 {
    ext(ctrl, row_mask, bank_mask, bound_ctrl, fi)
        | ((s0_neg as u32) << 20)
        | ((s0_abs as u32) << 21)
        | ((s1_neg as u32) << 22)
        | ((s1_abs as u32) << 23)
        | (src as u32)
}

/// The DPP ext word: row/bank masks, bound_ctrl and fi, with v0 as source.
const fn ext(ctrl: u16, row_mask: u8, bank_mask: u8, bound_ctrl: bool, fi: bool) -> u32 {
    (row_mask as u32) << 28
        | (bank_mask as u32) << 24
        | (bound_ctrl as u32) << 19
        | (fi as u32) << 18
        | (ctrl as u32) << 8
}

const V_MOV_DPP_V2_V0: u32 = 0x7E04_02FA; // v_mov_b32_dpp v2, v0
const V_ADD_NC_DPP_V2_V0_V3: u32 = 0x4A04_06FA; // v_add_nc_u32_dpp v2, v0, v3
const V_MOV_V2_FILL: u32 = 0x7E04_02C1; // v_mov_b32 v2, -1
const V_MOV_V3_ONE: u32 = 0x7E06_0281; // v_mov_b32 v3, 1
const V_LSHLREV_V4_2_V0: u32 = 0x3408_0082; // v_lshlrev_b32 v4, 2, v0
const GLOBAL_STORE_V4_V2: [u32; 2] = [0xDC70_8000, 0x0000_0204];
const S_MOV_B64_S12_EXEC: u32 = 0xBE8C_047E; // s_mov_b64 s[12:13], exec
const V_CMPX_EQ_U32_V0_ZERO: u32 = 0x7DA4_0080; // v_cmpx_eq_u32 v0, 0
const S_MOV_B64_EXEC_S12: u32 = 0xBEFE_040C; // s_mov_b64 exec, s[12:13]
const V_MOV_DPP_V2_V1: u32 = 0x7E04_02FA; // v_mov_b32_dpp v2, v1
const V_ADD_F32_V1_V1_V3: u32 = 0x0602_0701; // v_add_f32 v1, v1, v3
const V_ADD_F32_DPP_V2_V1_V3: u32 = 0x0604_06FA; // v_add_f32_dpp v2, v1, v3
const V_FMAC_F32_DPP_V2_V1_V3: u32 = 0x5604_06FA; // v_fmac_f32_dpp v2, v1, v3
const V_CNDMASK_DPP_V2_V1_V3: u32 = 0x0204_06FA; // v_cndmask_b32_dpp v2, v1, v3
const V_CVT_F32_U32_V1_V0: u32 = 0x7E02_0D00; // v_cvt_f32_u32 v1, v0
const V_CVT_F32_U32_V1_V1: u32 = 0x7E02_0D01; // v_cvt_f32_u32 v1, v1
const V_ADD_NC_U32_V1_1_V0: u32 = 0x4A02_0081; // v_add_nc_u32 v1, 1, v0
const V_MOV_V3_2_0: u32 = 0x7E06_02F4; // v_mov_b32 v3, 2.0
const V_MOV_V2_3_0_LIT: [u32; 2] = [0x7E04_02FF, 3.0f32.to_bits()]; // v_mov_b32 v2, 3.0
const V_MOV_V3_NEG_3_5: [u32; 2] = [0x7E06_02FF, (-3.5f32).to_bits()]; // v_mov_b32 v3, -3.5
const V_CMP_GT_U32_VCC_4_V0: u32 = 0x7D88_0084; // v_cmp_gt_u32 vcc, 4, v0
const V_CMPX_GT_U32_4_V0: u32 = 0x7DA8_0084; // v_cmpx_gt_u32 exec, 4, v0
const V_CMP_GT_U32_VCC_6_V0: u32 = 0x7D88_0086; // v_cmp_gt_u32 vcc, 6, v0
const S_AND_SAVEEXEC_B64_S12_VCC: u32 = 0xBE8C_246A; // s_and_saveexec_b64 s[12:13], vcc
const S_AND_SAVEEXEC_B64_S14_VCC: u32 = 0xBE8E_246A; // s_and_saveexec_b64 s[14:15], vcc
const S_MOV_B64_EXEC_S14: u32 = 0xBEFE_040E; // s_mov_b64 exec, s[14:15]
const V_CMP_GT_U32_VCC_20_V0: u32 = 0x7D88_0094; // v_cmp_gt_u32 vcc, 20, v0
const S_MOV_S12_LIT: u32 = 0xBE8C_03FF; // s_mov_b32 s12, lit32
const S_MOV_S13_LIT: u32 = 0xBE8D_03FF; // s_mov_b32 s13, lit32
const V_PERMLANE16_V2_V0_S12_S13_BC1: [u32; 2] = [0xD777_1002, 0x0034_1900];
const V_PERMLANEX16_V2_V0_S12_S13_BC1: [u32; 2] = [0xD778_1002, 0x0034_1900];
const V_PERMLANEX16_V2_V0_S12_S13_BC0: [u32; 2] = [0xD778_0002, 0x0034_1900];
const V_PERMLANEX16_V2_V0_S12_S13_FI1: [u32; 2] = [0xD778_0802, 0x0034_1900];
const V_PERMLANEX16_V2_V0_S12_S13_FI1_OPSEL3: [u32; 2] = [0xD778_4802, 0x0034_1900];
const S_ENDPGM: u32 = 0xBF81_0000;

const CASES: [Case; 32] = [
    Case {
        name: "P0 quad_perm:[0,1,2,3]",
        kind: Kind::Quad,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            V_MOV_DPP_V2_V0,
            0xFF00_E400,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P1 row_shr:1 bound_ctrl:1",
        kind: Kind::Shr,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            V_MOV_DPP_V2_V0,
            0xFF09_1100,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P2 row_ror:1",
        kind: Kind::Ror,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            V_MOV_DPP_V2_V0,
            0xFF01_2100,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P3 row_share:3",
        kind: Kind::Share,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            V_MOV_DPP_V2_V0,
            0xFF01_5300,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P4 row_mask:0xD row_shr:1",
        kind: Kind::RowMask,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            V_MOV_DPP_V2_V0,
            0xDF09_1100,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P5 bank_mask:0xD row_shr:1",
        kind: Kind::BankMask,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            V_MOV_DPP_V2_V0,
            0xFD09_1100,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P6 row_shr:1 bound_ctrl:0 add",
        kind: Kind::BoundZero,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            V_MOV_V3_ONE,
            V_ADD_NC_DPP_V2_V0_V3,
            0xFF01_1100,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P6 row_shr:1 bound_ctrl:1 add",
        kind: Kind::BoundOne,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            V_MOV_V3_ONE,
            V_ADD_NC_DPP_V2_V0_V3,
            0xFF09_1100,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P7 quad_perm:[1,1,1,1] fi:0",
        kind: Kind::FiZero,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            S_MOV_B64_S12_EXEC,
            V_CMPX_EQ_U32_V0_ZERO,
            V_MOV_DPP_V2_V0,
            ext(0x055, 0xF, 0xF, false, false),
            S_MOV_B64_EXEC_S12,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P7 quad_perm:[1,1,1,1] fi:1",
        kind: Kind::FiOne,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            S_MOV_B64_S12_EXEC,
            V_CMPX_EQ_U32_V0_ZERO,
            V_MOV_DPP_V2_V0,
            ext(0x055, 0xF, 0xF, false, true),
            S_MOV_B64_EXEC_S12,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P8 v_mov_b32_dpp -|v1| bound_ctrl:1",
        kind: Kind::MovNegAbs,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_CVT_F32_U32_V1_V0,
            V_MOV_V3_NEG_3_5[0],
            V_MOV_V3_NEG_3_5[1],
            V_ADD_F32_V1_V1_V3,
            V_MOV_V2_FILL,
            V_MOV_DPP_V2_V1,
            ext_mod(0x111, 0xF, 0xF, true, false, true, true, false, false, 1),
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P9 v_add_f32_dpp |v1| -v3 masks",
        kind: Kind::AddF32Mod,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_CVT_F32_U32_V1_V0,
            V_MOV_V3_2_0,
            V_MOV_V2_FILL,
            V_ADD_F32_DPP_V2_V1_V3,
            ext_mod(0x111, 0xD, 0xD, false, false, false, true, true, false, 1),
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P10 v_fmac_f32_dpp -v1 EXEC+bound_ctrl:0",
        kind: Kind::FmacMod,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_ADD_NC_U32_V1_1_V0,
            V_CVT_F32_U32_V1_V1,
            V_MOV_V3_2_0,
            V_MOV_V2_3_0_LIT[0],
            V_MOV_V2_3_0_LIT[1],
            S_MOV_B64_S12_EXEC,
            V_CMPX_GT_U32_4_V0,
            V_FMAC_F32_DPP_V2_V1_V3,
            ext_mod(0x111, 0xF, 0xF, false, false, true, false, false, false, 1),
            S_MOV_B64_EXEC_S12,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P11 v_cndmask_b32_dpp -|v1| -v3 quad_perm",
        kind: Kind::CndmaskMod,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_CVT_F32_U32_V1_V0,
            V_MOV_V3_2_0,
            V_MOV_V2_FILL,
            V_CMP_GT_U32_VCC_4_V0,
            V_CNDMASK_DPP_V2_V1_V3,
            ext_mod(0x01B, 0xF, 0xF, true, false, true, true, true, false, 1),
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P12 ds_swizzle_b32 quad_perm:[3,2,1,0]",
        kind: Kind::DsSwizzleQuad,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            0xD8D4_801B, // ds_swizzle_b32 v2, v0 offset:0x801B
            0x0200_0000,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P13 ds_swizzle_b32 bitmode xor1",
        kind: Kind::DsSwizzleXor1,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            0xD8D4_041F, // ds_swizzle_b32 v2, v0 offset:0x041F
            0x0200_0000,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P14 ds_bpermute_b32 offset:4 narrowed EXEC",
        kind: Kind::DsBpermute,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            V_CMP_GT_U32_VCC_6_V0,
            S_AND_SAVEEXEC_B64_S12_VCC,
            0xDACC_0004, // ds_bpermute_b32 v2, v4, v0 offset:4
            0x0200_0004,
            S_MOV_B64_EXEC_S12,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P15 ds_bpermute_b32 offset:132 half-wave wrap",
        kind: Kind::DsBpermuteHalfWrap,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            0xDACC_0084, // ds_bpermute_b32 v2, v4, v0 offset:132
            0x0200_0004,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P16 v_permlane16_b32 row reverse",
        kind: Kind::PermlaneRowRev,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            S_MOV_S12_LIT,
            0x89AB_CDEF,
            S_MOV_S13_LIT,
            0x0123_4567,
            V_PERMLANE16_V2_V0_S12_S13_BC1[0],
            V_PERMLANE16_V2_V0_S12_S13_BC1[1],
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P17 v_permlanex16_b32 butterfly swap",
        kind: Kind::PermlanexSwap,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            S_MOV_S12_LIT,
            0x7654_3210,
            S_MOV_S13_LIT,
            0xFEDC_BA98,
            V_PERMLANEX16_V2_V0_S12_S13_BC1[0],
            V_PERMLANEX16_V2_V0_S12_S13_BC1[1],
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P18 v_permlanex16_b32 fi:0 bound_ctrl:1 narrowed EXEC",
        kind: Kind::PermlanexFi0Bc1,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            S_MOV_S12_LIT,
            0x7654_3210,
            S_MOV_S13_LIT,
            0xFEDC_BA98,
            V_CMP_GT_U32_VCC_20_V0,
            S_AND_SAVEEXEC_B64_S14_VCC,
            V_PERMLANEX16_V2_V0_S12_S13_BC1[0],
            V_PERMLANEX16_V2_V0_S12_S13_BC1[1],
            S_MOV_B64_EXEC_S14,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P19 v_permlanex16_b32 fi:0 bound_ctrl:0 narrowed EXEC",
        kind: Kind::PermlanexFi0Bc0,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            S_MOV_S12_LIT,
            0x7654_3210,
            S_MOV_S13_LIT,
            0xFEDC_BA98,
            V_CMP_GT_U32_VCC_20_V0,
            S_AND_SAVEEXEC_B64_S14_VCC,
            V_PERMLANEX16_V2_V0_S12_S13_BC0[0],
            V_PERMLANEX16_V2_V0_S12_S13_BC0[1],
            S_MOV_B64_EXEC_S14,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P20 v_permlanex16_b32 fi:1 narrowed EXEC",
        kind: Kind::PermlanexFi1,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            S_MOV_S12_LIT,
            0x7654_3210,
            S_MOV_S13_LIT,
            0xFEDC_BA98,
            V_CMP_GT_U32_VCC_20_V0,
            S_AND_SAVEEXEC_B64_S14_VCC,
            V_PERMLANEX16_V2_V0_S12_S13_FI1[0],
            V_PERMLANEX16_V2_V0_S12_S13_FI1[1],
            S_MOV_B64_EXEC_S14,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P21 v_add_f16_dpp -|v1|, v3 row_shr:1 bound_ctrl:1",
        kind: Kind::AddF16Mod,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_CVT_F32_U32_V1_V0,
            0x7E02_1501, // v_cvt_f16_f32 v1, v1
            0x7E06_02FF,
            0x0000_8000, // v3 = -0.0h
            0x7E04_02FF,
            0xCAFE_BEEF,
            0x6404_06FA, // v_add_f16_dpp v2, v1, v3
            ext_mod(0x111, 0xF, 0xF, true, false, true, true, false, false, 1),
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P22 v_fmac_f16_dpp narrowed EXEC bound_ctrl:0",
        kind: Kind::FmacF16,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_CVT_F32_U32_V1_V0,
            0x7E02_1501, // v_cvt_f16_f32 v1, v1
            0x7E06_02FF,
            0x0000_4000, // v3 = 2.0h
            0x7E04_02FF,
            0x5555_3C00, // v2 = {0x5555, 1.0h}
            S_MOV_B64_S12_EXEC,
            V_CMPX_GT_U32_4_V0,
            0x6C04_06FA, // v_fmac_f16_dpp v2, v1, v3
            ext(0x111, 0xF, 0xF, false, false) | 1,
            S_MOV_B64_EXEC_S12,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P23 v_pk_fmac_f16_dpp narrowed EXEC bound_ctrl:0",
        kind: Kind::PkFmacF16,
        words: &[
            V_LSHLREV_V4_2_V0,
            0x7E02_02FF,
            0x4000_3C00, // v1 = {2.0h, 1.0h}
            0x7E06_02FF,
            0x4200_4000, // v3 = {3.0h, 2.0h}
            0x7E04_02FF,
            0x3C00_3800, // v2 = {1.0h, 0.5h}
            S_MOV_B64_S12_EXEC,
            V_CMPX_GT_U32_4_V0,
            0x7804_06FA, // v_pk_fmac_f16_dpp v2, v1, v3
            ext(0x111, 0xF, 0xF, false, false) | 1,
            S_MOV_B64_EXEC_S12,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P24 v_subrev_f32_dpp |v1|, -v3 row_shr:1 row_mask:0xD bank_mask:0xD",
        kind: Kind::SubrevF32Mod,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_CVT_F32_U32_V1_V0,
            V_MOV_V3_2_0,
            V_MOV_V2_FILL,
            0x0A04_06FA, // v_subrev_f32_dpp v2, v1, v3
            ext_mod(0x111, 0xD, 0xD, false, false, false, true, true, false, 1),
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P25 v_cvt_f16_f32_dpp -|v1| row_shr:1 bound_ctrl:1",
        kind: Kind::CvtF16F32,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_CVT_F32_U32_V1_V0,
            0x7E04_02FF,
            0xABCD_0000,
            0x7E04_14FA, // v_cvt_f16_f32_dpp v2, v1
            ext_mod(0x111, 0xF, 0xF, true, false, true, true, false, false, 1),
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P26 v_cvt_f32_f16_dpp -|v1| quad_perm:[3,2,1,0]",
        kind: Kind::CvtF32F16,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_CVT_F32_U32_V1_V0,
            0x7E02_1501, // v_cvt_f16_f32 v1, v1
            V_MOV_V2_FILL,
            0x7E04_16FA, // v_cvt_f32_f16_dpp v2, v1
            ext_mod(0x01B, 0xF, 0xF, false, false, true, true, false, false, 1),
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P27 v_cvt_pkrtz_f16_f32_dpp -v1, |v3| quad_perm:[3,2,1,0]",
        kind: Kind::CvtPkrtz,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_CVT_F32_U32_V1_V0,
            0x7E06_02FF,
            (-2.0f32).to_bits(),
            V_MOV_V2_FILL,
            0x5E04_06FA, // v_cvt_pkrtz_f16_f32_dpp v2, v1, v3
            ext_mod(0x01B, 0xF, 0xF, false, false, true, false, false, true, 1),
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P28 v_lshlrev_b32_dpp quad_perm:[1,0,3,2]",
        kind: Kind::LshlrevB32,
        words: &[
            V_LSHLREV_V4_2_V0,
            0x3602_0083, // v_and_b32 v1, 3, v0
            0x4A02_0281, // v_add_nc_u32 v1, 1, v1
            0x7E06_0283, // v_mov_b32 v3, 3
            V_MOV_V2_FILL,
            0x3404_06FA, // v_lshlrev_b32_dpp v2, v1, v3
            ext(0x0B1, 0xF, 0xF, false, false) | 1,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
    Case {
        name: "P29 v_permlanex16_b32 fi:1 op_sel:0b1001 narrowed EXEC",
        kind: Kind::PermlanexFi1,
        words: &[
            V_LSHLREV_V4_2_V0,
            V_MOV_V2_FILL,
            S_MOV_S12_LIT,
            0x7654_3210,
            S_MOV_S13_LIT,
            0xFEDC_BA98,
            V_CMP_GT_U32_VCC_20_V0,
            S_AND_SAVEEXEC_B64_S14_VCC,
            V_PERMLANEX16_V2_V0_S12_S13_FI1_OPSEL3[0],
            V_PERMLANEX16_V2_V0_S12_S13_FI1_OPSEL3[1],
            S_MOV_B64_EXEC_S14,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
    },
];

/// The RFC 0007 section 9.2 readback for one lane.
fn expected(kind: Kind, lane: u32) -> u32 {
    let in_row = lane & 15;
    match kind {
        Kind::Quad => lane,
        Kind::Shr | Kind::RowMask | Kind::BankMask => {
            let disabled = match kind {
                Kind::RowMask => (16..32).contains(&lane),
                Kind::BankMask => (in_row >> 2) == 1,
                _ => false,
            };
            if disabled {
                FILL
            } else if in_row == 0 {
                0
            } else {
                lane - 1
            }
        }
        Kind::Ror => {
            if in_row == 0 {
                lane + 15
            } else {
                lane - 1
            }
        }
        Kind::Share => (lane & !15) | 3,
        Kind::BoundZero => {
            if in_row == 0 {
                FILL
            } else {
                lane
            }
        }
        Kind::BoundOne => {
            if in_row == 0 {
                1
            } else {
                lane
            }
        }
        Kind::FiZero => FILL,
        Kind::FiOne => {
            if lane == 0 {
                1
            } else {
                FILL
            }
        }
        Kind::MovNegAbs => {
            if in_row == 0 {
                0x8000_0000
            } else {
                (-(((lane - 1) as f32) - 3.5f32).abs()).to_bits()
            }
        }
        Kind::AddF32Mod => {
            let disabled = (16..32).contains(&lane) || (in_row >> 2) == 1 || in_row == 0;
            if disabled {
                FILL
            } else {
                (((lane - 1) as f32).abs() - 2.0f32).to_bits()
            }
        }
        Kind::FmacMod => match lane {
            1..=3 => (-(lane as f32) * 2.0f32 + 3.0f32).to_bits(),
            _ => 3.0f32.to_bits(),
        },
        Kind::CndmaskMod => {
            if lane < 4 {
                (-2.0f32).to_bits()
            } else {
                (-((lane ^ 3) as f32).abs()).to_bits()
            }
        }
        Kind::DsSwizzleQuad => lane ^ 3,
        Kind::DsSwizzleXor1 => lane ^ 1,
        Kind::DsBpermute => {
            if lane < 5 {
                lane + 1
            } else if lane == 5 {
                0
            } else {
                FILL
            }
        }
        Kind::DsBpermuteHalfWrap => (lane & !31) | ((lane + 1) & 31),
        Kind::PermlaneRowRev => lane ^ 15,
        Kind::PermlanexSwap => lane ^ 16,
        Kind::PermlanexFi0Bc1 => {
            if lane < 20 {
                if (lane ^ 16) < 20 {
                    lane ^ 16
                } else {
                    0
                }
            } else {
                FILL
            }
        }
        Kind::PermlanexFi0Bc0 => {
            if lane < 20 && (lane ^ 16) < 20 {
                lane ^ 16
            } else {
                FILL
            }
        }
        Kind::PermlanexFi1 => {
            if lane < 20 {
                lane ^ 16
            } else {
                FILL
            }
        }
        Kind::AddF16Mod => {
            let lo = if in_row == 0 {
                0x8000
            } else {
                int_f16(-((lane - 1) as f32))
            };
            0xCAFE_0000 | lo
        }
        Kind::FmacF16 => {
            let lo = match lane {
                1 => 0x3C00,
                2 => 0x4200,
                3 => 0x4500,
                _ => 0x3C00,
            };
            0x5555_0000 | lo
        }
        Kind::PkFmacF16 => {
            if (1..=3).contains(&lane) {
                0x4700_4100
            } else {
                0x3C00_3800
            }
        }
        Kind::SubrevF32Mod => {
            let disabled = (16..32).contains(&lane) || (in_row >> 2) == 1 || in_row == 0;
            if disabled {
                FILL
            } else {
                (-2.0f32 - ((lane - 1) as f32).abs()).to_bits()
            }
        }
        Kind::CvtF16F32 => {
            let lo = if in_row == 0 {
                0x8000
            } else {
                int_f16(-((lane - 1) as f32))
            };
            0xABCD_0000 | lo
        }
        Kind::CvtF32F16 => (-((lane ^ 3) as f32)).to_bits(),
        Kind::CvtPkrtz => (0x4000 << 16) | int_f16(-((lane ^ 3) as f32)),
        Kind::LshlrevB32 => 3u32 << (((lane ^ 1) & 3) + 1),
    }
}

fn int_f16(f: f32) -> u32 {
    if f == 0.0 {
        return if f.is_sign_negative() { 0x8000 } else { 0 };
    }
    let bits = f.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x3FF;
    sign | ((exp as u32) << 10) | mant
}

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
    let threads = if wave64 { 64 } else { 32 };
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

    for case in CASES {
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
        let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 2, [threads as u32, 1, 1])?;
        let wanted = if wave64 { 64 } else { 32 };
        if spirv.required_subgroup_size != Some(wanted) {
            return Err(anyhow!(
                "{}: a DPP module must request a {wanted}-lane subgroup, got {:?}",
                case.name,
                spirv.required_subgroup_size
            ));
        }
        if !spirv.uses_subgroup_shuffle {
            return Err(anyhow!(
                "{}: the module must report the SHUFFLE subgroup operation",
                case.name
            ));
        }
        let ops = SubgroupOps {
            ballot: spirv.uses_subgroup_ballot,
            shuffle: spirv.uses_subgroup_shuffle,
            arithmetic: spirv.uses_subgroup_arithmetic,
            vote: spirv.uses_subgroup_vote,
            broadcast_dynamic_id: false,
        };
        let pipeline = ComputePipeline::new_with_subgroup_ops(
            context,
            None,
            &spirv.words,
            8,
            context.limits.max_push_constants_size,
            spirv.required_subgroup_size,
            spirv.lds_array_bytes,
            false,
            ops,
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
        let want: Vec<u32> = (0..threads).map(|lane| expected(case.kind, lane)).collect();
        if got != want {
            return Err(anyhow!("{} produced {got:?}, expected {want:?}", case.name));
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
