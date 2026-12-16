//! Graphics-stage integer mask and fragment `!HelperInvocation` ballot tests (#446, #503).
//!
//! Covers:
//! - Mirror of every hand-encoded shader word array in
//!   `crates/gantry-host/src/bin/gfxstage/intmask.rs` (wave32 and wave64
//!   fragment integer masks with `HelperInvocation` masking, vertex stage
//!   integer mask with subgroup pinning, WQM break-mask phi, and the compile-time
//!   refusals).
//! - Wave32 and wave64 partial-wave (20 / 40 lanes) value tests in Fragment
//!   and Vertex (`v_cndmask_b32`, `s_mov_b32/b64`, `s_bcnt1/ff1/flbit`, `v_mbcnt`,
//!   `write_mask_scc` ordinary-SGPR `_b32`, `#405` `_b64` const-folds, mixed phis,
//!   `s_or_saveexec`, `v_add_co_ci_u32`).
//! - `#405` / `#427` pure-bool dead-SCC invariant: 0 ballots, 0
//!   `SubgroupLocalInvocationId`, 0 `HelperInvocation`, `required_subgroup_size == None`.
//! - `#503` mask-only ordinary-SGPR phi promotion (`0`/`-1` zero-ballot/zero-lane
//!   promotion, non-constant `Ty::U32` arms via `int_pair_bit`/`int_dword_mask_bool`,
//!   and kept refusals for integer-data consumers, unpaired wave64 halves,
//!   `root_ptrs`, and `pc_rel`).
//! - Fragment helper-lane ballot soundness (`"helper lane mask ballot"`,
//!   accepted WQM restore, accepted `s_wqm_b64` live SCC with `HelperOff`,
//!   `OpDemoteToHelperInvocation` exclusion, and `reads_mask_as_data` on
//!   ordinary `Ty::Bool` SGPRs).

use super::*;
use crate::io::{Attribute, Barycentric, Input, Interp, Io};
use std::collections::BTreeMap;

const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn vop3(op: u32, vdst: u32, sdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        0xD400_0000 | (op << 16) | (sdst << 8) | vdst,
        (src[2] << 18) | (src[1] << 9) | src[0],
    ]
}

const fn exp_inst(target: u32, en: u32, v: [u32; 4], done: bool, vm: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((vm as u32) << 12) | ((done as u32) << 11) | (target << 4) | en;
    let w1 = (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0];
    [w0, w1]
}

// ---------------------------------------------------------------------------
// Exact shader copies of `crates/gantry-host/src/bin/gfxstage/intmask.rs`
// ---------------------------------------------------------------------------

#[rustfmt::skip]
const VS_POS_WORDS: [u32; 5] = [
    vop1(1, 2, 128),               // v_mov_b32 v2, 0
    vop1(1, 3, 242),               // v_mov_b32 v3, 1.0
    0xF800_08CF, 0x0302_0100,      // exp pos0 v0, v1, v2, v3 done
    S_ENDPGM,
];

#[rustfmt::skip]
const VS_INTMASK_WORDS: [u32; 10] = [
    vop1(1, 2, 128),                       // v_mov_b32 v2, 0
    vop1(1, 3, 242),                       // v_mov_b32 v3, 1.0
    0xD765_0004, (128 << 9) | EXEC_LO,     // v_mbcnt_lo_u32_b32 v4, exec_lo, 0
    vop1(0x06, 4, 260),                    // v_cvt_f32_u32 v4, v4
    0xF800_08CF, 0x0302_0100,              // exp pos0 v0, v1, v2, v3 done
    0xF800_020F, 0x0202_0204,              // exp param0 v4, v2, v2, v2
    S_ENDPGM,
];

#[rustfmt::skip]
const FS_PASS_WORDS: [u32; 6] = [
    0xC808_0000,              // v_interp_p1_f32 v2, v0, attr0.x
    0xC809_0001,              // v_interp_p2_f32 v2, v1, attr0.x
    vop1(1, 3, 242),          // v_mov_b32 v3, 1.0
    0xF800_180F, 0x0303_0302, // exp mrt0 v2, v3, v3, v3 done vm
    S_ENDPGM,
];

/// Wave32 Fragment shader using:
/// - `s_mov_b32 s4, exec_lo` (`HelperOff` -> masked with `!HelperInvocation`)
/// - `s_bcnt1_i32_b32 s5, s4` (`v2` = non-helper active lane popcnt)
/// - `s_and_b32 s6, exec_lo, s0` with live SCC (`s_cselect_b32 s7, 1, 0` -> `v3`)
/// - `v_mbcnt_lo_u32_b32 v0, exec_lo, 0` (`v0` = lane_id 0..31)
/// - `v_cndmask_b32 v1, 0, 1, s6` (`v1` = per-lane mask bit of `exec_lo & push[0]`)
#[rustfmt::skip]
const FS_WAVE32_WORDS: [u32; 17] = [
    sop1(0x03, 4, EXEC_LO),                   // 0: s_mov_b32 s4, exec_lo
    sop1(0x0F, 5, 4),                         // 1: s_bcnt1_i32_b32 s5, s4
    sop2(0x0E, 6, EXEC_LO, 0),                // 2: s_and_b32 s6, exec_lo, s0 (live SCC)
    sop2(0x0A, 7, 129, 128),                  // 3: s_cselect_b32 s7, 1, 0
    0xD765_0000, (128 << 9) | EXEC_LO,        // 4..5: v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    0xD501_0001, (6 << 18) | (129 << 9) | 128,// 6..7: v_cndmask_b32 v1, 0, 1, s6
    vop1(1, 2, 5),                            // 8: v_mov_b32 v2, s5
    vop1(1, 3, 7),                            // 9: v_mov_b32 v3, s7
    vop1(0x06, 0, 256),                       // 10: v_cvt_f32_u32 v0, v0
    vop1(0x06, 1, 257),                       // 11: v_cvt_f32_u32 v1, v1
    vop1(0x06, 2, 258),                       // 12: v_cvt_f32_u32 v2, v2
    vop1(0x06, 3, 259),                       // 13: v_cvt_f32_u32 v3, v3
    0xF800_180F, 0x0302_0100,                 // 14..15: exp mrt0 v0, v1, v2, v3 done vm
    S_ENDPGM,                                 // 16
];

/// Wave64 Fragment shader using:
/// - `s_mov_b64 s[4:5], exec` (`HelperOff` -> masked with `!HelperInvocation`)
/// - `s_bcnt1_i32_b64 s6, s[4:5]` (`v2` = 64-bit popcnt)
/// - `s_ff1_i32_b64 s7, s[4:5]` (lowest active non-helper lane)
/// - `s_cmp_eq_u64 s[4:5], 0` + `s_cselect_b32 s12, 10, 20` + `s_add_u32 s12, s12, s7` (`v3` = 20 + ff1)
/// - `s_and_b64 s[8:9], s[4:5], s[0:1]` + `s_and_saveexec_b64 s[10:11], s[8:9]` (`v1` = masked lane)
/// - `v_mbcnt_lo/hi_u32_b32 v0` (`v0` = lane_id 0..63)
#[rustfmt::skip]
const FS_WAVE64_WORDS: [u32; 24] = [
    sop1(0x04, 4, EXEC_LO),                   // s_mov_b64 s[4:5], exec
    sop1(0x10, 6, 4),                         // s_bcnt1_i32_b64 s6, s[4:5]
    sop1(0x14, 7, 4),                         // s_ff1_i32_b64 s7, s[4:5]
    sopc(0x12, 4, 128),                       // s_cmp_eq_u64 s[4:5], 0
    sop2(0x0A, 12, 128 + 10, 128 + 20),       // s_cselect_b32 s12, 10, 20
    sop2(0x00, 12, 12, 7),                    // s_add_u32 s12, s12, s7
    sop2(0x0F, 8, 4, 0),                      // s_and_b64 s[8:9], s[4:5], s[0:1]
    0xD765_0000, (128 << 9) | EXEC_LO,        // v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    0xD766_0000, (256 << 9) | EXEC_HI,        // v_mbcnt_hi_u32_b32 v0, exec_hi, v0
    vop1(1, 1, 128),                          // v_mov_b32 v1, 0
    sop1(0x24, 10, 8),                        // s_and_saveexec_b64 s[10:11], s[8:9]
    vop1(1, 1, 129),                          // v_mov_b32 v1, 1
    sop1(0x04, EXEC_LO, 10),                  // s_mov_b64 exec, s[10:11]
    vop1(1, 2, 6),                            // v_mov_b32 v2, s6
    vop1(1, 3, 12),                           // v_mov_b32 v3, s12
    vop1(0x06, 0, 256),                       // v_cvt_f32_u32 v0, v0
    vop1(0x06, 1, 257),                       // v_cvt_f32_u32 v1, v1
    vop1(0x06, 2, 258),                       // v_cvt_f32_u32 v2, v2
    vop1(0x06, 3, 259),                       // v_cvt_f32_u32 v3, v3
    0xF800_180F, 0x0302_0100,                 // exp mrt0 v0, v1, v2, v3 done vm
    S_ENDPGM,
];

#[rustfmt::skip]
const REFUSE_HELPER_BALLOT_WQM: [u32; 7] = [
    sop1(0x09, EXEC_LO, EXEC_LO), // s_wqm_b32 exec_lo, exec_lo
    sop1(0x03, 4, EXEC_LO),       // s_mov_b32 s4, exec_lo (helper lanes live!)
    sop1(0x0F, 5, 4),             // s_bcnt1_i32_b32 s5, s4
    vop1(1, 0, 5),
    0xF800_180F, 0x0000_0000,
    S_ENDPGM,
];

#[rustfmt::skip]
const REFUSE_UNLAUNCHED_BALLOT: [u32; 6] = [
    sop2(0x11, 4, EXEC_LO, 0), // s_or_b64 s[4:5], exec, s[0:1] (unlaunched!)
    sop1(0x10, 6, 4),          // s_bcnt1_i32_b64 s6, s[4:5]
    vop1(1, 0, 6),
    0xF800_180F, 0x0000_0000,
    S_ENDPGM,
];

#[rustfmt::skip]
const REFUSE_SCC_AFTER_ARITH: [u32; 6] = [
    sop2(0x11, 4, EXEC_LO, 193), // s_or_b64 s[4:5], exec, -1
    0xBF84_0001,                 // s_cbranch_scc0 +1
    vop1(1, 0, 128),
    0xF800_180F, 0x0000_0000,
    S_ENDPGM,
];

#[rustfmt::skip]
const FS_EXEC_INT_WORDS: [u32; 20] = [
    sop1(0x04, 4, EXEC_LO),            // s_mov_b64 s[4:5], exec (save HelperOff+Exact)
    sop1(0x0F, 6, 4),                  // s_bcnt1_i32_b32 s6, s4 (non-helper count)
    0xD765_0000, (128 << 9) | EXEC_LO, // v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    vop1(1, 1, 128),                   // v1 = 0.0
    sop2(0x25, EXEC_LO, 132, 128),     // s_bfm_b64 exec, 4, 0 -> {0,1,2,3}
    sop1(0x1E, EXEC_LO, 132),          // s_bitset1_b64 exec, 4 -> {0,1,2,3,4}
    sop1(0x1C, EXEC_LO, 130),          // s_bitset0_b64 exec, 2 -> {0,1,3,4}
    vop1(1, 1, 242),                   // v1 = 1.0 on {0,1,3,4}
    sop1(0x04, EXEC_LO, 4),            // restore HelperOff+Exact exec
    vop1(1, 2, 128),                   // v2 = 0.0
    sop2(0x0F, EXEC_LO, EXEC_LO, 0),   // s_and_b64 exec, exec, s[0:1] (keeps HelperOff)
    vop1(1, 2, 242),                   // v2 = 1.0 on even lanes
    sop1(0x04, EXEC_LO, 4),            // restore HelperOff+Exact exec
    vop1(1, 3, 6),                     // v3 = s6
    vop1(0x06, 0, 256),                // v0 = f32(lane)
    vop1(0x06, 3, 259),                // v3 = f32(popcnt)
    0xF800_180F, 0x0302_0100,          // exp mrt0 v0, v1, v2, v3 done vm
    S_ENDPGM,
];

#[rustfmt::skip]
const REFUSE_EXEC_INT_UNLAUNCHED: [u32; 5] = [
    sop2(0x25, EXEC_LO, 132, 128), // s_bfm_b64 exec, 4, 0 -> Unknown unlaunched bits
    vop1(1, 0, 128),
    0xF800_180F, 0x0000_0000,      // exp mrt0 without restoring Exact/Zero EXEC
    S_ENDPGM,
];

#[rustfmt::skip]
const REFUSE_EXEC_INT_HELPER_BALLOT: [u32; 8] = [
    sop1(0x0A, 6, EXEC_LO),       // s_wqm_b64 s[6:7], exec (WqmWide, Zero unlaunched)
    sop2(0x0F, EXEC_LO, 6, 0),    // s_and_b64 exec, s[6:7], s[0:1] (Zero unlaunched, Unsafe helper)
    sop1(0x03, 4, EXEC_LO),       // s_mov_b32 s4, exec_lo
    sop1(0x0F, 5, 4),             // s_bcnt1_i32_b32 s5, s4 -> data ballot!
    vop1(1, 0, 5),
    0xF800_180F, 0x0000_0000,
    S_ENDPGM,
];

/// #503 WQM break-mask phi fragment shader (exact copy from `gfxstage/intmask.rs`).
#[rustfmt::skip]
const FS_WQM_BREAK_PHI_WORDS: [u32; 25] = [
    sop1(0x04, 10, EXEC_LO),               //  0: s_mov_b64 s[10:11], exec (save HelperOff+Exact)
    sop1(0x0A, EXEC_LO, EXEC_LO),          //  1: s_wqm_b64 exec, exec (WqmWide)
    sop1(0x04, 4, 128),                    //  2: s_mov_b64 s[4:5], 0 (break mask = 0)
    sop1(0x03, 8, 128),                    //  3: s_mov_b32 s8, 0 (iter = 0)
    vop1(1, 2, 128),                       //  4: v_mov_b32 v2, 0.0
    vop1(1, 3, 128),                       //  5: v_mov_b32 v3, 0
    0x0604_04F2,                           //  6: v_add_f32 v2, 1.0, v2 (loop header)
    0x4A06_0681,                           //  7: v_add_nc_u32 v3, 1, v3
    vop1(0x06, 4, 256 + 3),                //  8: v_cvt_f32_u32 v4, v3
    vopc(0x01, 256, 4),                    //  9: v_cmp_lt_f32 vcc, v0, v4 (x < float(iter))
    sop2(0x0F, 6, EXEC_LO, VCC_LO),        // 10: s_and_b64 s[6:7], exec, vcc (breaking lanes)
    sopc(0x06, 8, 128),                    // 11: s_cmp_eq_u32 s8, 0
    0xBF84_0002,                           // 12: s_cbranch_scc0 +2 -> 15 (or)
    sop1(0x04, 4, 6),                      // 13: s_mov_b64 s[4:5], s[6:7] (Ty::Bool arm)
    0xBF82_0001,                           // 14: s_branch +1 -> 16 (andn2)
    sop2(0x11, 4, 4, 6),                   // 15: s_or_b64 s[4:5], s[4:5], s[6:7]
    sop2(0x15, EXEC_LO, EXEC_LO, 4),       // 16: s_andn2_b64 exec, exec, s[4:5]
    sop2(0x00, 8, 8, 129),                 // 17: s_add_u32 s8, s8, 1
    sopc(0x0A, 8, 128 + 4),                // 18: s_cmp_lt_u32 s8, 4
    0xBF85_0000 | ((-14i16 as u16) as u32),// 19: s_cbranch_scc1 -14 -> 6 (hdr)
    sop1(0x04, EXEC_LO, 10),               // 20: s_mov_b64 exec, s[10:11] (restore Exact)
    vop1(1, 3, 242),                       // 21: v_mov_b32 v3, 1.0
    0xF800_180F, 0x0303_0002,              // 22..23: exp mrt0 v2, v0, v3, v3 done vm
    S_ENDPGM,                              // 24
];

fn build(words: &[u32], wave64: bool) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    crate::ir::build(&code, wave64, 16).expect("decode")
}

fn empty_io() -> Io {
    Io::default()
}

fn decode_insts(words: &[u32]) -> Vec<(u32, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        out.push((op, words[i + 1..i + len].to_vec()));
        i += len;
    }
    out
}

fn has_decoration(words: &[u32], dec: u32, extra: Option<u32>) -> bool {
    decode_insts(words).into_iter().any(|(op, args)| {
        op == 71 && args.get(1) == Some(&dec) && extra.is_none_or(|e| args.get(2) == Some(&e))
    })
}

fn count_op(words: &[u32], opcode: u32) -> usize {
    decode_insts(words)
        .into_iter()
        .filter(|(op, _)| *op == opcode)
        .count()
}

fn helper_lane_entry(is_helper: bool) -> Vec<(u32, u32, [u32; 4])> {
    vec![(11, 23, [u32::from(is_helper), 0, 0, 0])]
}

fn root2_layout() -> (RootBlock, [(u8, SgprBinding); 2]) {
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root2");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    (root, bindings)
}

#[test]
fn demo_programs_and_helper_exclusion_match_isa_on_interpreter() {
    let root0 = RootBlock::layout(&[], false).expect("root0");
    let (root2, bindings2) = root2_layout();

    // Vertex passthrough + Vertex integer mask (`Some(32)`).
    let input_v = |prog: &Program, r: u8| {
        prog.inputs
            .iter()
            .find(|&&(reg, _)| reg == crate::ir::Reg::V(r))
            .map(|&(_, v)| v)
            .expect("input vgpr")
    };
    let vs_pos_prog = build(&VS_POS_WORDS, false);
    let vs_pos_io = Io {
        inputs: vec![
            (
                input_v(&vs_pos_prog, 0),
                Input::Attribute { row: 0, channel: 0 },
            ),
            (
                input_v(&vs_pos_prog, 1),
                Input::Attribute { row: 0, channel: 1 },
            ),
        ],
        ..Default::default()
    };
    let m_vs_pos = emit_vertex_root(
        &vs_pos_prog,
        &vs_pos_io,
        &root0,
        &[],
        VertexOptions::default(),
    )
    .expect("VS_POS_WORDS");
    assert_eq!(m_vs_pos.required_subgroup_size, None);

    let vs_intmask_prog = build(&VS_INTMASK_WORDS, false);
    let vs_intmask_io = Io {
        inputs: vec![
            (
                input_v(&vs_intmask_prog, 0),
                Input::Attribute { row: 0, channel: 0 },
            ),
            (
                input_v(&vs_intmask_prog, 1),
                Input::Attribute { row: 0, channel: 1 },
            ),
        ],
        ..Default::default()
    };
    let m_vs_intmask = emit_vertex_root(
        &vs_intmask_prog,
        &vs_intmask_io,
        &root0,
        &[],
        VertexOptions::default(),
    )
    .expect("VS_INTMASK_WORDS");
    assert_eq!(m_vs_intmask.required_subgroup_size, Some(32));
    dump_module("gfx_int_masks_vs_intmask", &m_vs_intmask.words);

    let fs_pass_prog = build(&FS_PASS_WORDS, false);
    let fs_pass_io = Io {
        inputs: vec![
            (
                input_v(&fs_pass_prog, 0),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_v(&fs_pass_prog, 1),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
        ],
        interps: vec![(
            (0, 1),
            Interp::Interpolated {
                attribute: Attribute {
                    usage: crate::Usage::Generic,
                    row: 0,
                    channel: 0,
                    high: false,
                },
                barycentric: Barycentric::PerspectiveCenter,
                first: vec![(0, 0)],
            },
        )],
        ..Default::default()
    };
    let m_fs_pass =
        emit_fragment_root(&fs_pass_prog, &fs_pass_io, &root0, &[]).expect("FS_PASS_WORDS");
    assert_eq!(m_fs_pass.required_subgroup_size, None);

    // FS_WAVE32_WORDS: HelperInvocation declared + Volatile + masked in ballot!
    let m32 = emit_fragment_root(
        &build(&FS_WAVE32_WORDS, false),
        &empty_io(),
        &root2,
        &bindings2,
    )
    .expect("FS_WAVE32_WORDS");
    assert_eq!(m32.required_subgroup_size, Some(32));
    assert!(
        has_decoration(&m32.words, 11, Some(23)),
        "BuiltIn HelperInvocation"
    );
    assert!(has_decoration(&m32.words, 21, None), "Volatile decoration");
    assert!(
        has_decoration(&m32.words, 14, None),
        "Flat decoration preserved"
    );
    dump_module("gfx_int_masks_demo_fs_w32", &m32.words);

    // 4-lane edge quad: lanes [0, 1, 2] covered, lane 3 helper.
    // Run permutations rotating which lane is last (non-helper) so we observe
    // lane_id, even/odd mask bit, popcnt == 3 (NOT 4!), and live_scc == 1.
    let mut images = WaveImages::default();
    let quad_3_covered = vec![
        helper_lane_entry(false),
        helper_lane_entry(false),
        helper_lane_entry(false),
        helper_lane_entry(true),
    ];
    let out32 = eval_spirv_stage_wave_images(
        &m32.words,
        &[0x5555_5555, 0],
        &mut BTreeMap::new(),
        &quad_3_covered,
        &mut images,
    );
    // Lane 3 is helper (not written over lane 2 if we avoid helper write, wait:
    // exp mrt0 runs on non-demoted lanes; if lane 3 is demoted / helper, in HW
    // helper writes are ignored, whereas in VM initial helpers have not demoted
    // unless exp is masked; wait: every lane gets popcnt == 3 in ch2 (`s5` is uniform)!).
    assert_eq!(
        f32::from_bits(out32[&(30, 0)][2]),
        3.0,
        "wave32 non-helper popcnt"
    );
    assert_eq!(f32::from_bits(out32[&(30, 0)][3]), 1.0, "wave32 live scc");

    // 1-covered + 3-helper quad [covered, helper, helper, helper]: popcnt must be 1!
    let quad_1_covered = vec![
        helper_lane_entry(false),
        helper_lane_entry(true),
        helper_lane_entry(true),
        helper_lane_entry(true),
    ];
    let out32_one = eval_spirv_stage_wave_images(
        &m32.words,
        &[0x5555_5555, 0],
        &mut BTreeMap::new(),
        &quad_1_covered,
        &mut images,
    );
    assert_eq!(f32::from_bits(out32_one[&(30, 0)][2]), 1.0);
    assert_eq!(f32::from_bits(out32_one[&(30, 0)][3]), 1.0);

    // Full 20-lane partial wave32 without helpers: popcnt == 20, lane 19 odd -> ch1 = 0.
    let full_20: Vec<_> = (0..20).map(|_| helper_lane_entry(false)).collect();
    let out32_full = eval_spirv_stage_wave_images(
        &m32.words,
        &[0x5555_5555, 0],
        &mut BTreeMap::new(),
        &full_20,
        &mut images,
    );
    assert_eq!(f32::from_bits(out32_full[&(30, 0)][0]), 19.0);
    assert_eq!(f32::from_bits(out32_full[&(30, 0)][1]), 0.0);
    assert_eq!(f32::from_bits(out32_full[&(30, 0)][2]), 20.0);
    assert_eq!(f32::from_bits(out32_full[&(30, 0)][3]), 1.0);

    // FS_WAVE64_WORDS:
    let m64 = emit_fragment_root(
        &build(&FS_WAVE64_WORDS, true),
        &empty_io(),
        &root2,
        &bindings2,
    )
    .expect("FS_WAVE64_WORDS");
    assert_eq!(m64.required_subgroup_size, Some(64));
    assert!(has_decoration(&m64.words, 11, Some(23)));
    dump_module("gfx_int_masks_demo_fs_w64", &m64.words);

    // 4-lane edge quad [helper, covered, covered, covered]: lowest active = lane 1, popcnt = 3!
    let quad_skip0 = vec![
        helper_lane_entry(true),
        helper_lane_entry(false),
        helper_lane_entry(false),
        helper_lane_entry(false),
    ];
    let out64 = eval_spirv_stage_wave_images(
        &m64.words,
        &[0xFFFF_FFFF, 0x5555_5555],
        &mut BTreeMap::new(),
        &quad_skip0,
        &mut images,
    );
    assert_eq!(f32::from_bits(out64[&(30, 0)][0]), 2.0);
    assert_eq!(f32::from_bits(out64[&(30, 0)][1]), 1.0);
    assert_eq!(
        f32::from_bits(out64[&(30, 0)][2]),
        3.0,
        "wave64 non-helper popcnt"
    );
    assert_eq!(f32::from_bits(out64[&(30, 0)][3]), 21.0, "20 + ff1(1)");

    // 40-lane partial wave64 with 1 helper at lane 38 ([38 covered, helper, covered]):
    // lane 39 sees 38 covered lanes below it (mbcnt == 38), popcnt == 39,
    // push_hi odd bit 39 = 0 (`v1 == 0`), ff1 == 0 (`v3 == 20`).
    let mut wave_40: Vec<_> = (0..38).map(|_| helper_lane_entry(false)).collect();
    wave_40.push(helper_lane_entry(true));
    wave_40.push(helper_lane_entry(false));
    let out64_40 = eval_spirv_stage_wave_images(
        &m64.words,
        &[0xFFFF_FFFF, 0x5555_5555],
        &mut BTreeMap::new(),
        &wave_40,
        &mut images,
    );
    assert_eq!(f32::from_bits(out64_40[&(30, 0)][0]), 38.0);
    assert_eq!(
        f32::from_bits(out64_40[&(30, 0)][1]),
        0.0,
        "lane 39 odd high-dword masked out"
    );
    assert_eq!(f32::from_bits(out64_40[&(30, 0)][2]), 39.0);
    assert_eq!(f32::from_bits(out64_40[&(30, 0)][3]), 20.0);

    // 3 compile-time demo refusals:
    for (label, words, wave64, want) in [
        (
            "helper_wqm",
            REFUSE_HELPER_BALLOT_WQM.as_slice(),
            false,
            "helper lane mask ballot",
        ),
        (
            "unlaunched",
            REFUSE_UNLAUNCHED_BALLOT.as_slice(),
            true,
            "unlaunched mask bits",
        ),
        (
            "scc_arith",
            REFUSE_SCC_AFTER_ARITH.as_slice(),
            true,
            "scc after arithmetic",
        ),
    ] {
        let res = emit_fragment_root(&build(words, wave64), &empty_io(), &root2, &bindings2);
        match res {
            Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, want, "{label}"),
            other => panic!("{label}: expected Unsupported({want:?}), got {other:?}"),
        }
    }
}

#[test]
fn pure_bool_graphics_shaders_emit_zero_ballots_and_no_helper_invocation() {
    let root0 = RootBlock::layout(&[], false).expect("root0");
    // Dead SCC on pure-bool mask ops in Fragment & Vertex (`#405` / `#427` invariant):
    // must keep `required_subgroup_size == None`, 0 ballots, 0 SubgroupLocalInvocationId,
    // and 0 HelperInvocation.
    for wave64 in [false, true] {
        let mut words = vec![
            vop1(1, 0, 128),
            vopc(0x04, 240, 0),         // v_cmp_gt_f32_e32 vcc, 0.5, v0
            sop2(0x0F, 4, VCC_LO, 193), // s_and_b64 s[4:5], vcc, -1 (dead SCC!)
        ];
        words.extend(vop3(0x101, 1, 0, [128, 129, 4])); // v_cndmask_b32 v1, 0, 1, s[4:5]
        words.extend(exp_inst(0, 0xF, [1, 1, 1, 1], true, true));
        words.push(S_ENDPGM);
        let prog = build(&words, wave64);
        let m = emit_fragment_root(&prog, &empty_io(), &root0, &[]).expect("pure bool dead scc");
        assert_eq!(m.required_subgroup_size, None, "wave64={wave64}");
        assert_eq!(count_op(&m.words, 339), 0, "no OpGroupNonUniformBallot");
        assert!(
            !has_decoration(&m.words, 11, Some(41)),
            "no SubgroupLocalInvocationId"
        );
        assert!(
            !has_decoration(&m.words, 11, Some(23)),
            "no HelperInvocation"
        );
    }
}

#[test]
fn fragment_helper_soundness_and_partial_wave_value_coverage() {
    let (root2, bindings2) = root2_layout();
    let mut images = WaveImages::default();

    // 1. Direct Fragment `s_mov_b32 s4, exec_lo` -> `popcnt` = 1 and `ff1` = 1 on
    //    `[helper, covered, helper, helper]`, plus `OpDemoteToHelperInvocation` exclusion.
    let mov_mask_words = [
        sop1(0x03, 4, EXEC_LO), // s_mov_b32 s4, exec_lo -> ballot & !HelperInvocation
        sop1(0x0F, 5, 4),       // s_bcnt1_i32_b32 s5, s4 -> 1
        sop1(0x13, 6, 4),       // s_ff1_i32_b32 s6, s4 -> 1
        0xD765_0000,
        (128 << 9) | 4, // v_mbcnt_lo_u32_b32 v0, s4, 0
        vop1(1, 2, 5),  // v_mov_b32 v2, s5
        vop1(1, 3, 6),  // v_mov_b32 v3, s6
        exp_inst(0, 0xF, [2, 3, 0, 2], true, true)[0],
        exp_inst(0, 0xF, [2, 3, 0, 2], true, true)[1],
        S_ENDPGM,
    ];
    let m_mov = emit_fragment_root(
        &build(&mov_mask_words, false),
        &empty_io(),
        &root2,
        &bindings2,
    )
    .expect("mov_mask_words");
    assert_eq!(m_mov.required_subgroup_size, Some(32));
    // Test `[helper, covered, helper, helper]` -> popcnt = 1, ff1 = 1!
    let quad_lane1 = vec![
        helper_lane_entry(true),
        helper_lane_entry(false),
        helper_lane_entry(true),
        helper_lane_entry(true),
    ];
    let out_m = eval_spirv_stage_wave_images(
        &m_mov.words,
        &[0, 0],
        &mut BTreeMap::new(),
        &quad_lane1,
        &mut images,
    );
    assert_eq!(out_m[&(30, 0)][0], 1, "popcnt == 1");
    assert_eq!(
        out_m[&(30, 0)][1],
        1,
        "ff1 == 1 (helper lanes 0,2,3 excluded)"
    );

    // Also demote lane 0 via `v_cmpx_lt_u32` (keep lane > 0 out of [0, 1]):
    let demote_words = [
        0xD765_0000,
        (128 << 9) | EXEC_LO,   // v0 = lane_id
        vopc(0xD1, 128, 0),     // v_cmpx_lt_u32 0, v0 (keeps lane > 0)
        sop1(0x03, 4, EXEC_LO), // s4 = exec_lo (lane 0 is now Helper!)
        sop1(0x0F, 5, 4),       // s_bcnt1_i32_b32 s5, s4 -> 1
        sop1(0x13, 6, 4),       // s_ff1_i32_b32 s6, s4 -> 1
        vop1(1, 2, 5),
        vop1(1, 3, 6),
        exp_inst(0, 0xF, [2, 3, 2, 3], true, true)[0],
        exp_inst(0, 0xF, [2, 3, 2, 3], true, true)[1],
        S_ENDPGM,
    ];
    let m_demote = emit_fragment_root(
        &build(&demote_words, false),
        &empty_io(),
        &root2,
        &bindings2,
    )
    .expect("demote_words");
    let quad_no_helper = vec![helper_lane_entry(false), helper_lane_entry(false)];
    let out_demote = eval_spirv_stage_wave_images(
        &m_demote.words,
        &[0, 0],
        &mut BTreeMap::new(),
        &quad_no_helper,
        &mut images,
    );
    assert_eq!(out_demote[&(30, 0)][0], 1, "popcnt after demote == 1");
    assert_eq!(
        out_demote[&(30, 0)][1],
        1,
        "demoted lane 0 excluded by HelperInvocation"
    );

    // 2. Fragment `"helper lane mask ballot"` refusals:
    let frag_refusal = |words: &[u32], wave64: bool| -> &'static str {
        match emit_fragment_root(&build(words, wave64), &empty_io(), &root2, &bindings2) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected refusal, got {other:?}"),
        }
    };
    // a) WQM `exec` into ballot:
    assert_eq!(
        frag_refusal(
            &[
                sop1(0x09, EXEC_LO, EXEC_LO),
                sop1(0x03, 4, EXEC_LO),
                sop1(0x0F, 5, 4),
                vop1(1, 0, 5),
                S_ENDPGM,
            ],
            false
        ),
        "helper lane mask ballot"
    );
    // b) WQM `vcc` (`v_cmp` inside `s_wqm`) into ballot:
    assert_eq!(
        frag_refusal(
            &[
                vop1(1, 0, 128),
                sop1(0x0A, EXEC_LO, EXEC_LO),
                vopc(0xC2, 128, 0),    // v_cmp_eq_u32 vcc, 0, v0 (WqmWide)
                sop1(0x04, 4, VCC_LO), // s_mov_b64 s[4:5], vcc
                sop1(0x10, 6, 4),      // s_bcnt1_i32_b64 s6, s[4:5]
                vop1(1, 1, 6),
                S_ENDPGM,
            ],
            false
        ),
        "helper lane mask ballot"
    );
    // c) Live SCC under WQM (`s_wqm -> s_and s4, exec, -1 -> s_cbranch_scc0`)
    //    is sound and accepted via WqmWide ballot (#521).
    let wqm_scc_ok = [
        sop1(0x0A, EXEC_LO, EXEC_LO),
        sop2(0x0F, 4, EXEC_LO, 193),
        0xBF84_0001,
        vop1(1, 0, 128),
        S_ENDPGM,
    ];
    let wqm_scc_m = emit_fragment_root(&build(&wqm_scc_ok, false), &empty_io(), &root2, &bindings2)
        .expect("live SCC under WqmWide should emit cleanly");
    assert!(!wqm_scc_m.words.is_empty());

    // 3. Accepted WQM restore (`s_and exec, exec, saved -> ballot`), AND accepted
    //    `s_wqm_b64` live SCC with `HelperOff` source (`#446` exception):
    let wqm_restore = [
        sop1(0x04, 14, EXEC_LO),          // s[14:15] = HelperOff exec
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec
        sop2(0x0F, EXEC_LO, EXEC_LO, 14), // s_and_b64 exec, exec, s[14:15] (restores HelperOff!)
        sop1(0x04, 4, EXEC_LO),           // s_mov_b64 s[4:5], exec
        sop1(0x10, 6, 4),                 // s_bcnt1_i32_b64 s6, s[4:5]
        vop1(1, 0, 6),
        S_ENDPGM,
    ];
    let m_restore =
        emit_fragment_root(&build(&wqm_restore, false), &empty_io(), &root2, &bindings2)
            .expect("restored HelperOff ballot");
    assert_eq!(m_restore.required_subgroup_size, Some(32));

    let s_wqm_scc = [
        sop1(0x0A, 4, EXEC_LO), // s_wqm_b64 s[4:5], exec (HelperOff src -> live SCC allowed)
        0xBF84_0001,            // s_cbranch_scc0 +1
        vop1(1, 0, 128),
        S_ENDPGM,
    ];
    let m_wqm_scc = emit_fragment_root(&build(&s_wqm_scc, false), &empty_io(), &root2, &bindings2)
        .expect("s_wqm_b64 live SCC with HelperOff src");
    assert_eq!(m_wqm_scc.required_subgroup_size, Some(32));

    // Codex P2 (`id=4901473236`): Fragment `s_wqm_b32`/`s_wqm_b64` live SCC MUST
    // mask helper lanes BEFORE quad-swapping so a helper-only match in a quad
    // (`[covered, covered, covered, helper]`, narrowed by `push[0] = 8`) yields
    // SCC=0 rather than leaking lane 3's modeled true bit across the quad.
    let quad_3_covered = vec![
        helper_lane_entry(false),
        helper_lane_entry(false),
        helper_lane_entry(false),
        helper_lane_entry(true),
    ];
    for (label, wave64, words) in [
        (
            "w32",
            false,
            vec![
                sop1(0x03, 7, EXEC_LO),          // s7 = HelperOff exec
                sop2(0x0E, EXEC_LO, EXEC_LO, 0), // s_and_b32 exec_lo, exec_lo, s0
                sop1(0x09, 5, EXEC_LO),          // s_wqm_b32 s5, exec_lo (live SCC!)
                sop2(0x0A, 6, 129, 128),         // s_cselect_b32 s6, 1, 0
                sop1(0x03, EXEC_LO, 7),          // restore exec_lo
                vop1(1, 1, 6),
                exp_inst(0, 0xF, [1, 1, 1, 1], true, true)[0],
                exp_inst(0, 0xF, [1, 1, 1, 1], true, true)[1],
                S_ENDPGM,
            ],
        ),
        (
            "w64",
            true,
            vec![
                sop1(0x04, 8, EXEC_LO),          // s[8:9] = HelperOff exec
                sop2(0x0F, EXEC_LO, EXEC_LO, 0), // s_and_b64 exec, exec, s[0:1]
                sop1(0x0A, 4, EXEC_LO),          // s_wqm_b64 s[4:5], exec (live SCC!)
                sop2(0x0A, 6, 129, 128),         // s_cselect_b32 s6, 1, 0
                sop1(0x04, EXEC_LO, 8),          // restore exec
                vop1(1, 1, 6),
                exp_inst(0, 0xF, [1, 1, 1, 1], true, true)[0],
                exp_inst(0, 0xF, [1, 1, 1, 1], true, true)[1],
                S_ENDPGM,
            ],
        ),
    ] {
        let m_wqm_helper_scc =
            emit_fragment_root(&build(&words, wave64), &empty_io(), &root2, &bindings2)
                .unwrap_or_else(|e| panic!("wqm helper scc {label}: {e:?}"));
        let out_helper_only = eval_spirv_stage_wave_images(
            &m_wqm_helper_scc.words,
            &[8, 0],
            &mut BTreeMap::new(),
            &quad_3_covered,
            &mut images,
        );
        assert_eq!(
            out_helper_only[&(30, 0)][0],
            0,
            "{label}: helper lane 3 bit must NOT leak via quad-swap into WQM SCC"
        );
        let out_covered = eval_spirv_stage_wave_images(
            &m_wqm_helper_scc.words,
            &[4, 0],
            &mut BTreeMap::new(),
            &quad_3_covered,
            &mut images,
        );
        assert_eq!(
            out_covered[&(30, 0)][0],
            1,
            "{label}: covered lane 2 bit must still produce SCC=1"
        );
    }

    // 4. `reads_mask_as_data` defense-in-depth with ordinary `Ty::Bool` SGPR:
    //    `s_cselect_b64 s[12:13], exec, 0` makes `s[12:13]` `Ty::Bool`;
    //    reading `s[12:13]` via `s_bcnt1_i32_b64` breaks `HelperExact` on `v1` so a
    //    following `fi=1 quad_perm` DPP using `v1` refuses `"dpp helper lane"`.
    let mut defense_dpp = vec![
        sopc(0x07, 0, 128),           // s_cmp_lg_u32 s0, 0
        sop2(0x0B, 12, EXEC_LO, 128), // s[12:13]: Ty::Bool (HelperOff ballot)
        sop1(0x04, 16, EXEC_LO),      // save HelperOff exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // WqmWide
        sop1(0x10, 14, 12), // s_bcnt1_i32_b64 s14, s[12:13] -> reads Ty::Bool mask as data!
        vop1(1, 1, 14),     // v1 = s14 (NOT HelperExact!)
        0x7E04_02FAu32,     // v_mov_b32_dpp v2, v1
        dpp16_ext(0x055, 0xF, 0xF, false, true, 1),
        sop2(0x0F, EXEC_LO, EXEC_LO, 16), // restore HelperOff before exp
    ];
    defense_dpp.extend(exp_inst(0, 0xF, [2, 2, 2, 2], true, true));
    defense_dpp.push(S_ENDPGM);
    assert_eq!(frag_refusal(&defense_dpp, false), "dpp helper lane");

    // 5. Wave32 partial-wave `s_and/or/xor/andn2_b32` live SCC + Vertex int-mask checks:
    for (op, name) in [
        (0x0Eu32, "and"),
        (0x10, "or"),
        (0x12, "xor"),
        (0x14, "andn2"),
    ] {
        let words = [
            sop2(op, 4, EXEC_LO, 128), // s4 = exec_lo OP 0, live SCC
            0xBF84_0001,               // s_cbranch_scc0 +1
            vop1(1, 1, 129),           // scc==1: v1 = 1
            exp_inst(12, 0xF, [1, 1, 1, 1], true, false)[0],
            exp_inst(12, 0xF, [1, 1, 1, 1], true, false)[1],
            S_ENDPGM,
        ];
        let mv = emit_vertex_root(
            &build(&words, false),
            &empty_io(),
            &root2,
            &bindings2,
            VertexOptions::default(),
        )
        .unwrap_or_else(|e| panic!("vertex _b32 {name}: {e:?}"));
        assert_eq!(mv.required_subgroup_size, Some(32));
    }

    // 7. Carry mask `v_add_co_ci_u32` in partial wave32 Fragment (`lanes = 20`) & wave64 Vertex:
    let mut carry_words = vec![vop1(1, 0, 128)];
    carry_words.extend(vop3(0x128, 1, VCC_LO, [256, 128, 0])); // v_add_co_ci_u32 v1, vcc, v0, 0, s[0:1]
    carry_words.extend(exp_inst(0, 0xF, [1, 1, 1, 1], true, true));
    carry_words.push(S_ENDPGM);
    let m_carry = emit_fragment_root(&build(&carry_words, false), &empty_io(), &root2, &bindings2)
        .expect("fragment carry mask");
    assert_eq!(m_carry.required_subgroup_size, Some(32));
    // Lane 19 (`20` lanes -> last lane 19): `push[0] = 1 << 19` -> carry bit 19 == 1!
    let out_c = eval_spirv_stage_wave(&m_carry.words, &[1 << 19, 0], 20, &mut BTreeMap::new(), &[]);
    assert_eq!(out_c[&(30, 0)][0], 1, "carry bit 19 set");

    // 8. Mirror of `gfxstage --int-mask` #491 shader + refusals + Fragment integer-pair EXEC writes.
    let m_exec_int = emit_fragment_root(
        &build(&FS_EXEC_INT_WORDS, false),
        &empty_io(),
        &root2,
        &bindings2,
    )
    .expect("FS_EXEC_INT_WORDS");
    dump_module("gfx_int_masks_fs_exec_int", &m_exec_int.words);
    assert_eq!(m_exec_int.required_subgroup_size, Some(32));
    // Partial wave with 1 helper at lane 2 of quad [covered, covered, helper, covered]:
    // lane 3 gets px[1] = 1.0 (`3 in {0,1,3,4}`), px[2] = 0.0 (odd lane), px[3] = 3.0!
    let quad4 = vec![
        helper_lane_entry(false),
        helper_lane_entry(false),
        helper_lane_entry(true),
        helper_lane_entry(false),
    ];
    let out_exec = eval_spirv_stage_wave_images(
        &m_exec_int.words,
        &[0x5555_5555, 0],
        &mut BTreeMap::new(),
        &quad4,
        &mut images,
    );
    assert_eq!(
        f32::from_bits(out_exec[&(30, 0)][1]),
        1.0,
        "lane 3 in {{0,1,3,4}}"
    );
    assert_eq!(
        f32::from_bits(out_exec[&(30, 0)][2]),
        0.0,
        "lane 3 odd in s_and_b64"
    );
    assert_eq!(
        f32::from_bits(out_exec[&(30, 0)][3]),
        3.0,
        "popcnt == 3 non-helper lanes"
    );

    for (label, words, wave64, want) in [
        (
            "exec_int_unlaunched",
            REFUSE_EXEC_INT_UNLAUNCHED.as_slice(),
            false,
            "unlaunched lane side effect",
        ),
        (
            "exec_int_ballot",
            REFUSE_EXEC_INT_HELPER_BALLOT.as_slice(),
            false,
            "helper lane mask ballot",
        ),
        (
            "exec_int_unlaunched_64",
            REFUSE_EXEC_INT_UNLAUNCHED.as_slice(),
            true,
            "unlaunched lane side effect",
        ),
        (
            "exec_int_ballot_64",
            REFUSE_EXEC_INT_HELPER_BALLOT.as_slice(),
            true,
            "helper lane mask ballot",
        ),
    ] {
        assert_eq!(frag_refusal(words, wave64), want, "{label}");
    }

    // Fragment wave32 & wave64 `s_nand_b64 exec` and `s_cselect_b64 exec` preserving `HelperOff` via restore.
    let frag_pair_exec = [
        sop1(0x04, 4, EXEC_LO),      // save HelperOff+Exact exec
        sop1(0x0F, 6, 4),            // s6 = non-helper count
        vop1(1, 0, 128),             // v0 = 0.0
        sop2(0x19, EXEC_LO, 0, 194), // s_nand_b64 exec, s[0:1], -2 (dead SCC)
        vop1(1, 0, 242),             // v0 = 1.0 where active
        sopc(0x00, 0, 129),          // s_cmp_eq_u32 s0, 1 (sets SCC right before cselect)
        sop2(0x0B, EXEC_LO, 0, 4),   // s_cselect_b64 exec, s[0:1], s[4:5]
        vop1(1, 1, 128),             // v1 = 0.0
        vop1(1, 1, 242),             // v1 = 1.0 where active
        sop1(0x04, EXEC_LO, 4),      // restore HelperOff+Exact
        vop1(1, 2, 6),               // v2 = s6
        vop1(0x06, 2, 258),          // v2 = f32(s6)
        vop1(1, 3, 242),             // v3 = 1.0
        exp_inst(0, 0xF, [0, 1, 2, 3], true, true)[0],
        exp_inst(0, 0xF, [0, 1, 2, 3], true, true)[1],
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let m_fp = emit_fragment_root(
            &build(&frag_pair_exec, wave64),
            &empty_io(),
            &root2,
            &bindings2,
        )
        .unwrap_or_else(|e| panic!("frag_pair_exec w64={wave64}: {e:?}"));
        dump_module(
            &format!("gfx_int_masks_frag_pair_exec_w64_{wave64}"),
            &m_fp.words,
        );
        assert_eq!(
            m_fp.required_subgroup_size,
            Some(if wave64 { 64 } else { 32 })
        );
        // Single active lane 1 (`s0 = 1` -> SCC = 1 -> s_cselect picks s[0:1] = bit 0 only, so lane 1 gets v1=0.0):
        // For s_nand_b64(1, -2): !(1 & 0xFFFF_FFFE) = !0 = -1 (active at lane 1 -> v0=1.0).
        let q = vec![helper_lane_entry(true), helper_lane_entry(false)];
        let out = eval_spirv_stage_wave_images(
            &m_fp.words,
            &[1, 0],
            &mut BTreeMap::new(),
            &q,
            &mut images,
        );
        assert_eq!(f32::from_bits(out[&(30, 0)][0]), 1.0);
        assert_eq!(f32::from_bits(out[&(30, 0)][1]), 0.0);
        assert_eq!(f32::from_bits(out[&(30, 0)][2]), 1.0);
    }

    // Fragment Codex R1 regression: `s_bfm_b64 exec, exec_lo, 0` and `s_lshl_b64 exec, s[0:1], exec_lo`
    // as the ONLY ballot users in a Fragment shader MUST initialize `BuiltIn HelperInvocation` (23),
    // `uvec4` ballot, and exclude helper lanes!
    for (label, exec_op) in [
        ("bfm_exec_lo", sop2(0x25, EXEC_LO, EXEC_LO, 128)),
        ("lshl_exec_lo", sop2(0x1F, EXEC_LO, 0, EXEC_LO)),
    ] {
        let words = [
            sop1(0x04, 4, EXEC_LO), // save HelperOff+Exact exec
            vop1(1, 0, 128),        // v0 = 0.0
            exec_op,                // ONLY ballot in shader!
            vop1(1, 0, 242),        // v0 = 1.0 where active
            sop1(0x04, EXEC_LO, 4), // restore HelperOff+Exact exec
            vop1(1, 1, 242),
            exp_inst(0, 0xF, [0, 1, 1, 1], true, true)[0],
            exp_inst(0, 0xF, [0, 1, 1, 1], true, true)[1],
            S_ENDPGM,
        ];
        for wave64 in [false, true] {
            let m = emit_fragment_root(&build(&words, wave64), &empty_io(), &root2, &bindings2)
                .unwrap_or_else(|e| panic!("frag {label} w64={wave64}: {e:?}"));
            dump_module(
                &format!("gfx_int_masks_codex_{label}_w64_{wave64}"),
                &m.words,
            );
            assert!(
                has_decoration(&m.words, 11, Some(23)),
                "{label} w64={wave64} must declare HelperInvocation"
            );
            assert!(
                m.uses_subgroup_ballot,
                "{label} w64={wave64} must set uses_subgroup_ballot"
            );
            // With `[covered, helper, helper, helper]`, `exec_lo` ballot == 1 (`(1<<1)-1 = 1` for bfm,
            // and `(2 >> 1) == 0` vs `s[0:1]=1 -> 1<<1 = 2` for lshl): helper lane 1 MUST NOT set bit 1!
            let q = vec![
                helper_lane_entry(false),
                helper_lane_entry(true),
                helper_lane_entry(true),
                helper_lane_entry(true),
            ];
            let out = eval_spirv_stage_wave_images(
                &m.words,
                &[1, 0],
                &mut BTreeMap::new(),
                &q,
                &mut images,
            );
            let want = if label == "bfm_exec_lo" { 1.0 } else { 0.0 };
            assert_eq!(
                f32::from_bits(out[&(30, 0)][0]),
                want,
                "{label} w64={wave64} helper exclusion"
            );
        }
    }
}

fn pos_x_io(prog: &Program, r: u8) -> Io {
    let v = prog
        .inputs
        .iter()
        .find(|&&(reg, _)| reg == crate::ir::Reg::V(r))
        .map(|&(_, v)| v)
        .expect("input vgpr");
    Io {
        inputs: vec![(v, Input::Position(0))],
        ..Default::default()
    }
}

fn frag_x_entry(x: f32, is_helper: bool) -> Vec<(u32, u32, [u32; 4])> {
    vec![
        (11, 15, [x.to_bits(), 0, 0, 0]),
        (11, 23, [u32::from(is_helper), 0, 0, 0]),
    ]
}

fn assert_pure_bool_mask_module(
    words: &[u32],
    req_sg: Option<u32>,
    uses_ballot: bool,
    label: &str,
) {
    assert_eq!(req_sg, None, "{label}: expected zero subgroup-size pinning");
    assert!(
        !uses_ballot,
        "{label}: expected uses_subgroup_ballot == false"
    );
    assert_eq!(
        count_op(words, 339),
        0,
        "{label}: expected zero OpGroupNonUniformBallot"
    );
    assert!(
        !has_decoration(words, 11, Some(41)),
        "{label}: expected zero SubgroupLocalInvocationId"
    );
}

#[test]
fn mask_only_ordinary_sgpr_phis_promote_and_refuse_safely() {
    let root0 = RootBlock::layout(&[], false).expect("root0");
    let (root2, bindings2) = root2_layout();
    let mut images = WaveImages::default();

    // 1. Exact mirror of `gfxstage --int-mask` `FS_WQM_BREAK_PHI_WORDS` in both
    //    wave32 and wave64 under both helper-exclusion modes.
    for wave64 in [false, true] {
        let prog = build(&FS_WQM_BREAK_PHI_WORDS, wave64);
        let io = pos_x_io(&prog, 0);
        let m = emit_fragment_root(&prog, &io, &root0, &[]).expect("FS_WQM_BREAK_PHI_WORDS");
        dump_module(
            &format!(
                "gfx_int_masks_fs_wqm_break_phi_w{}",
                if wave64 { 64 } else { 32 }
            ),
            &m.words,
        );
        assert_pure_bool_mask_module(
            &m.words,
            m.required_subgroup_size,
            m.uses_subgroup_ballot,
            "FS_WQM_BREAK_PHI_WORDS",
        );

        // Probe divergent quad lanes breaking at iter 0 (x=0.5), 1 (x=1.5), 2 (x=2.5), 3 (x=3.5).
        for (active_idx, want_iters) in [(1usize, 2.0f32), (2, 3.0), (3, 4.0)] {
            let quad: Vec<_> = [0.5f32, 1.5, 2.5, 3.5]
                .into_iter()
                .enumerate()
                .map(|(i, x)| frag_x_entry(x, i != active_idx))
                .collect();
            for exclude in [false, true] {
                let out = eval_spirv_stage_wave_images_with(
                    &m.words,
                    &[],
                    &mut BTreeMap::new(),
                    &quad,
                    &mut images,
                    FragmentSimConfig {
                        helper_mask: 0xF ^ (1 << active_idx),
                        exclude_helpers_from_ballot_shuffle: exclude,
                    },
                );
                let got_iters = f32::from_bits(out[&(30, 0)][0]);
                let got_x = f32::from_bits(out[&(30, 0)][1]);
                assert_eq!(
                    (got_iters, got_x),
                    (want_iters, active_idx as f32 + 0.5),
                    "FS_WQM_BREAK_PHI_WORDS w64={wave64} active={active_idx} excl={exclude}"
                );
            }
        }
    }

    // 2. Wave64 two-phi loop (`header_phi <-> latch_phi`) with literal `0` (`255`),
    //    `s_mov_b64` pair copy propagation (`s[4:5] = s[12:13]`), and `s_cselect_b64`.
    #[rustfmt::skip]
    let two_phi_loop_w64: [u32; 26] = [
        sop1(0x04, 10, EXEC_LO),               //  0: s_mov_b64 s[10:11], exec
        sop1(0x0A, EXEC_LO, EXEC_LO),          //  1: s_wqm_b64 exec, exec
        sop1(0x04, 12, 255), 0x0000_0000,      //  2..3: s_mov_b64 s[12:13], literal(0)
        sop1(0x04, 4, 12),                     //  4: s_mov_b64 s[4:5], s[12:13] (copy prop)
        sop1(0x03, 8, 128),                    //  5: s_mov_b32 s8, 0
        vop1(1, 2, 128),                       //  6: v_mov_b32 v2, 0.0
        vop1(1, 3, 128),                       //  7: v_mov_b32 v3, 0
        0x0604_04F2,                           //  8: v_add_f32 v2, 1.0, v2 (hdr)
        0x4A06_0681,                           //  9: v_add_nc_u32 v3, 1, v3
        vop1(0x06, 4, 256 + 3),                // 10: v_cvt_f32_u32 v4, v3
        vopc(0x01, 256, 4),                    // 11: v_cmp_lt_f32 vcc, v0, v4
        sopc(0x06, 8, 128),                    // 12: s_cmp_eq_u32 s8, 0
        0xBF84_0001,                           // 13: s_cbranch_scc0 +1 -> 15
        sop1(0x04, 4, VCC_LO),                 // 14: s_mov_b64 s[4:5], vcc (latch phi arm)
        sopc(0x06, 8, 128),                    // 15: s_cmp_eq_u32 s8, 0
        sop2(0x0B, 14, 4, EXEC_LO),            // 16: s_cselect_b64 s[14:15], s[4:5], exec
        sop2(0x15, EXEC_LO, EXEC_LO, 14),      // 17: s_andn2_b64 exec, exec, s[14:15]
        sop2(0x00, 8, 8, 129),                 // 18: s_add_u32 s8, s8, 1
        sopc(0x0A, 8, 128 + 2),                // 19: s_cmp_lt_u32 s8, 2
        0xBF85_0000 | ((-13i16 as u16) as u32),// 20: s_cbranch_scc1 -13 -> 8 (hdr)
        sop1(0x04, EXEC_LO, 10),               // 21: s_mov_b64 exec, s[10:11]
        vop1(1, 3, 242),                       // 22: v_mov_b32 v3, 1.0
        0xF800_180F, 0x0303_0002,              // 23..24: exp mrt0 v2, v0, v3, v3 done vm
        S_ENDPGM,                              // 25
    ];
    let prog_two = build(&two_phi_loop_w64, true);
    let m_two = emit_fragment_root(&prog_two, &pos_x_io(&prog_two, 0), &root0, &[])
        .expect("two_phi_loop_w64");
    dump_module("gfx_int_masks_two_phi_loop_w64", &m_two.words);
    assert_pure_bool_mask_module(
        &m_two.words,
        m_two.required_subgroup_size,
        m_two.uses_subgroup_ballot,
        "two_phi_loop_w64",
    );
    let quad_two = vec![
        frag_x_entry(0.5, true),
        frag_x_entry(1.5, false),
        frag_x_entry(2.5, true),
        frag_x_entry(3.5, true),
    ];
    for exclude in [false, true] {
        let out = eval_spirv_stage_wave_images_with(
            &m_two.words,
            &[],
            &mut BTreeMap::new(),
            &quad_two,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1101,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        // s8==0: s_cselect_b64 selects s[4:5] -> breaks x<1.0; s8==1: selects exec -> terminates all
        // lanes remaining at s8==1 (so lane x=1.5 executes hdr twice -> v2 == 2.0).
        assert_eq!(
            f32::from_bits(out[&(30, 0)][0]),
            2.0,
            "two_phi_loop_w64 excl={exclude}"
        );
    }

    // 3. Wave64 `-1` inline constant (`193`) + SOP intermediate (`s_andn2_b64`) under WQM.
    #[rustfmt::skip]
    let neg_one_phi_w64: [u32; 22] = [
        sop1(0x04, 10, EXEC_LO),               //  0: s_mov_b64 s[10:11], exec
        sop1(0x0A, EXEC_LO, EXEC_LO),          //  1: s_wqm_b64 exec, exec
        sop1(0x04, 12, 193),                   //  2: s_mov_b64 s[12:13], -1
        sop1(0x04, 4, 12),                     //  3: s_mov_b64 s[4:5], s[12:13]
        sop1(0x03, 8, 128),                    //  4: s_mov_b32 s8, 0
        vop1(1, 2, 128),                       //  5: v_mov_b32 v2, 0.0
        0x0604_04F2,                           //  6: v_add_f32 v2, 1.0, v2 (hdr)
        vopc(0x01, 256, 2),                    //  7: v_cmp_lt_f32 vcc, v0, v2
        sopc(0x06, 8, 128),                    //  8: s_cmp_eq_u32 s8, 0
        0xBF84_0002,                           //  9: s_cbranch_scc0 +2 -> 12
        sop2(0x15, 4, EXEC_LO, VCC_LO),        // 10: s_andn2_b64 s[4:5], exec, vcc (Ty::Bool)
        0xBF82_0001,                           // 11: s_branch +1 -> 13
        sop2(0x15, 4, 4, VCC_LO),              // 12: s_andn2_b64 s[4:5], s[4:5], vcc
        sop2(0x0F, EXEC_LO, EXEC_LO, 4),       // 13: s_and_b64 exec, exec, s[4:5]
        sop2(0x00, 8, 8, 129),                 // 14: s_add_u32 s8, s8, 1
        sopc(0x0A, 8, 128 + 3),                // 15: s_cmp_lt_u32 s8, 3
        0xBF85_0000 | ((-11i16 as u16) as u32),// 16: s_cbranch_scc1 -11 -> 6
        sop1(0x04, EXEC_LO, 10),               // 17: s_mov_b64 exec, s[10:11]
        vop1(1, 3, 242),                       // 18: v_mov_b32 v3, 1.0
        0xF800_180F, 0x0303_0002,              // 19..20: exp mrt0 v2, v0, v3, v3 done vm
        S_ENDPGM,                              // 21
    ];
    let prog_neg = build(&neg_one_phi_w64, true);
    let m_neg = emit_fragment_root(&prog_neg, &pos_x_io(&prog_neg, 0), &root0, &[])
        .expect("neg_one_phi_w64");
    dump_module("gfx_int_masks_neg_one_phi_w64", &m_neg.words);
    assert_pure_bool_mask_module(
        &m_neg.words,
        m_neg.required_subgroup_size,
        m_neg.uses_subgroup_ballot,
        "neg_one_phi_w64",
    );
    let quad_neg = vec![
        frag_x_entry(0.5, true),
        frag_x_entry(1.5, false),
        frag_x_entry(2.5, true),
        frag_x_entry(3.5, true),
    ];
    for exclude in [false, true] {
        let out = eval_spirv_stage_wave_images_with(
            &m_neg.words,
            &[],
            &mut BTreeMap::new(),
            &quad_neg,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1101,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        // x=1.5 breaks when v2==2.0 (2 iters) -> v2 == 2.0.
        assert_eq!(
            f32::from_bits(out[&(30, 0)][0]),
            2.0,
            "neg_one_phi_w64 excl={exclude}"
        );
    }

    // 4. Wave32 ordinary `_b32` break-mask phi under WQM (`0` init + `exec_lo` arm).
    #[rustfmt::skip]
    let w32_b32_break_phi: [u32; 23] = [
        sop1(0x04, 10, EXEC_LO),               //  0: s_mov_b64 s[10:11], exec
        sop1(0x0A, EXEC_LO, EXEC_LO),          //  1: s_wqm_b64 exec, exec
        sop1(0x03, 4, 128),                    //  2: s_mov_b32 s4, 0
        sop1(0x03, 8, 128),                    //  3: s_mov_b32 s8, 0
        vop1(1, 2, 128),                       //  4: v_mov_b32 v2, 0.0
        0x0604_04F2,                           //  5: v_add_f32 v2, 1.0, v2 (hdr)
        vopc(0x01, 256, 2),                    //  6: v_cmp_lt_f32 vcc, v0, v2
        sop2(0x0E, 6, EXEC_LO, VCC_LO),        //  7: s_and_b32 s6, exec_lo, vcc_lo
        sopc(0x06, 8, 128),                    //  8: s_cmp_eq_u32 s8, 0
        0xBF84_0002,                           //  9: s_cbranch_scc0 +2 -> 12
        sop1(0x03, 4, 6),                      // 10: s_mov_b32 s4, s6 (Ty::Bool)
        0xBF82_0001,                           // 11: s_branch +1 -> 13
        sop2(0x10, 4, 4, 6),                   // 12: s_or_b32 s4, s4, s6
        sop2(0x14, EXEC_LO, EXEC_LO, 4),       // 13: s_andn2_b32 exec_lo, exec_lo, s4
        sop2(0x00, 8, 8, 129),                 // 14: s_add_u32 s8, s8, 1
        sopc(0x0A, 8, 128 + 3),                // 15: s_cmp_lt_u32 s8, 3
        0xBF85_0000 | ((-12i16 as u16) as u32),// 16: s_cbranch_scc1 -12 -> 5
        sop1(0x04, EXEC_LO, 10),               // 17: s_mov_b64 exec, s[10:11]
        vop1(1, 3, 242),                       // 18: v_mov_b32 v3, 1.0
        0xF800_180F, 0x0303_0002,              // 19..20: exp mrt0 v2, v0, v3, v3 done vm
        S_ENDPGM,                              // 21
        S_ENDPGM,                              // 22
    ];
    let prog_w32 = build(&w32_b32_break_phi[..22], false);
    let m_w32 = emit_fragment_root(&prog_w32, &pos_x_io(&prog_w32, 0), &root0, &[])
        .expect("w32_b32_break_phi");
    dump_module("gfx_int_masks_w32_b32_break_phi", &m_w32.words);
    assert_pure_bool_mask_module(
        &m_w32.words,
        m_w32.required_subgroup_size,
        m_w32.uses_subgroup_ballot,
        "w32_b32_break_phi",
    );
    for exclude in [false, true] {
        let out = eval_spirv_stage_wave_images_with(
            &m_w32.words,
            &[],
            &mut BTreeMap::new(),
            &quad_two,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1101,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out[&(30, 0)][0]),
            2.0,
            "w32_b32_break_phi excl={exclude}"
        );
    }

    // 5. Non-constant `Ty::U32` push arm lowered via `int_pair_bit` (wave64,
    //    testing both lo<32 and hi>=32 bits) and `int_dword_mask_bool` (wave32):
    //    zero `OpGroupNonUniformBallot`, zero `HelperInvocation`, `lane = true`.
    #[rustfmt::skip]
    let nonconst_arm_w64: [u32; 20] = [
        sop1(0x04, 10, EXEC_LO),               //  0: s_mov_b64 s[10:11], exec
        sop1(0x0A, EXEC_LO, EXEC_LO),          //  1: s_wqm_b64 exec, exec
        sop1(0x04, 4, 0),                      //  2: s_mov_b64 s[4:5], s[0:1] (non-const Ty::U32)
        sop1(0x03, 8, 128),                    //  3: s_mov_b32 s8, 0
        vop1(1, 2, 128),                       //  4: v_mov_b32 v2, 0.0
        sop1(0x24, 6, 4),                      //  5: s_and_saveexec_b64 s[6:7], s[4:5] (hdr)
        0x0604_04F2,                           //  6: v_add_f32 v2, 1.0, v2
        sop1(0x04, EXEC_LO, 6),                //  7: s_mov_b64 exec, s[6:7]
        sopc(0x06, 8, 128),                    //  8: s_cmp_eq_u32 s8, 0
        0xBF84_0002,                           //  9: s_cbranch_scc0 +2 -> 12
        vopc(0x01, 242, 0),                    // 10: v_cmp_lt_f32 vcc, 1.0, v0 (v0 > 1.0)
        sop1(0x04, 4, VCC_LO),                 // 11: s_mov_b64 s[4:5], vcc (Ty::Bool arm)
        sop2(0x00, 8, 8, 129),                 // 12: s_add_u32 s8, s8, 1
        sopc(0x0A, 8, 128 + 2),                // 13: s_cmp_lt_u32 s8, 2
        0xBF85_0000 | ((-10i16 as u16) as u32),// 14: s_cbranch_scc1 -10 -> 5
        sop1(0x04, EXEC_LO, 10),               // 15: s_mov_b64 exec, s[10:11]
        vop1(1, 3, 242),                       // 16: v_mov_b32 v3, 1.0
        0xF800_180F, 0x0303_0002,              // 17..18: exp mrt0 v2, v0, v3, v3 done vm
        S_ENDPGM,                              // 19
    ];
    let prog_nc64 = build(&nonconst_arm_w64, true);
    let m_nc64 = emit_fragment_root(&prog_nc64, &pos_x_io(&prog_nc64, 0), &root2, &bindings2)
        .expect("nonconst_arm_w64");
    dump_module("gfx_int_masks_nonconst_phi_arm_w64", &m_nc64.words);
    assert_eq!(m_nc64.required_subgroup_size, Some(64));
    assert!(!m_nc64.uses_subgroup_ballot);
    assert_eq!(count_op(&m_nc64.words, 339), 0);
    assert!(has_decoration(&m_nc64.words, 11, Some(41)));

    // Wave of 40 lanes: lanes 0..35 are helpers except one active lane in quad [32..36] (lane 35)
    // and test push=[1<<2, 0] (bit 35=0 -> v2=1.0) vs push=[0, 1<<3] (bit 35=1 -> v2=2.0), plus active lane 2!
    let mut wave40_a: Vec<_> = (0..40).map(|i| frag_x_entry(2.0, i != 35)).collect();
    wave40_a[2] = frag_x_entry(0.5, true);
    for exclude in [false, true] {
        // Test bit >= 32 (lane 35 active, v0=2.0 > 1.0 -> iter1 adds 1.0):
        // With push[1] = 1 << 3 (bit 35 = 1), v2 == 2.0; with push[1] = 0, v2 == 1.0.
        let out_hi_set = eval_spirv_stage_wave_images_with(
            &m_nc64.words,
            &[0, 1 << 3],
            &mut BTreeMap::new(),
            &wave40_a,
            &mut images,
            FragmentSimConfig {
                helper_mask: !(1u64 << 35),
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out_hi_set[&(30, 0)][0]),
            2.0,
            "nonconst_arm_w64 bit 35 set excl={exclude}"
        );
        let out_hi_clr = eval_spirv_stage_wave_images_with(
            &m_nc64.words,
            &[1 << 2, 0],
            &mut BTreeMap::new(),
            &wave40_a,
            &mut images,
            FragmentSimConfig {
                helper_mask: !(1u64 << 35),
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out_hi_clr[&(30, 0)][0]),
            1.0,
            "nonconst_arm_w64 bit 35 clr excl={exclude}"
        );
        // Active lane 2 with x=0.5 (not > 1.0): push[0] = 1 << 2 -> v2 == 1.0 vs push[0] = 0 -> v2 == 0.0.
        let mut wave40_lo = wave40_a.clone();
        wave40_lo[35] = frag_x_entry(2.0, true);
        wave40_lo[2] = frag_x_entry(0.5, false);
        let out_lo_set = eval_spirv_stage_wave_images_with(
            &m_nc64.words,
            &[1 << 2, 0],
            &mut BTreeMap::new(),
            &wave40_lo,
            &mut images,
            FragmentSimConfig {
                helper_mask: !(1u64 << 2),
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out_lo_set[&(30, 0)][0]),
            1.0,
            "nonconst_arm_w64 bit 2 set excl={exclude}"
        );
    }

    #[rustfmt::skip]
    let nonconst_arm_w32: [u32; 20] = [
        sop1(0x04, 10, EXEC_LO),               //  0: s_mov_b64 s[10:11], exec
        sop1(0x0A, EXEC_LO, EXEC_LO),          //  1: s_wqm_b64 exec, exec
        sop1(0x03, 4, 0),                      //  2: s_mov_b32 s4, s0 (non-const Ty::U32)
        sop1(0x03, 8, 128),                    //  3: s_mov_b32 s8, 0
        vop1(1, 2, 128),                       //  4: v_mov_b32 v2, 0.0
        sop1(0x3C, 6, 4),                      //  5: s_and_saveexec_b32 s6, s4
        0x0604_04F2,                           //  6: v_add_f32 v2, 1.0, v2
        sop1(0x03, EXEC_LO, 6),                //  7: s_mov_b32 exec_lo, s6
        sopc(0x06, 8, 128),                    //  8: s_cmp_eq_u32 s8, 0
        0xBF84_0002,                           //  9: s_cbranch_scc0 +2 -> 12
        vopc(0x01, 242, 0),                    // 10: v_cmp_lt_f32 vcc, 1.0, v0
        sop1(0x03, 4, VCC_LO),                 // 11: s_mov_b32 s4, vcc_lo
        sop2(0x00, 8, 8, 129),                 // 12: s_add_u32 s8, s8, 1
        sopc(0x0A, 8, 128 + 2),                // 13: s_cmp_lt_u32 s8, 2
        0xBF85_0000 | ((-10i16 as u16) as u32),// 14: s_cbranch_scc1 -10 -> 5
        sop1(0x04, EXEC_LO, 10),               // 15: s_mov_b64 exec, s[10:11]
        vop1(1, 3, 242),                       // 16: v_mov_b32 v3, 1.0
        0xF800_180F, 0x0303_0002,              // 17..18: exp mrt0 v2, v0, v3, v3 done vm
        S_ENDPGM,                              // 19
    ];
    let prog_nc32 = build(&nonconst_arm_w32, false);
    let m_nc32 = emit_fragment_root(&prog_nc32, &pos_x_io(&prog_nc32, 0), &root2, &bindings2)
        .expect("nonconst_arm_w32");
    dump_module("gfx_int_masks_nonconst_phi_arm_w32", &m_nc32.words);
    assert_eq!(m_nc32.required_subgroup_size, Some(32));
    assert!(!m_nc32.uses_subgroup_ballot);
    assert_eq!(count_op(&m_nc32.words, 339), 0);
    assert!(has_decoration(&m_nc32.words, 11, Some(41)));

    let wave20: Vec<_> = (0..20).map(|i| frag_x_entry(0.5, i != 17)).collect();
    for exclude in [false, true] {
        let out_set = eval_spirv_stage_wave_images_with(
            &m_nc32.words,
            &[1 << 17, 0],
            &mut BTreeMap::new(),
            &wave20,
            &mut images,
            FragmentSimConfig {
                helper_mask: !(1u64 << 17),
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out_set[&(30, 0)][0]),
            1.0,
            "nonconst_arm_w32 bit 17 set excl={exclude}"
        );
        let out_clr = eval_spirv_stage_wave_images_with(
            &m_nc32.words,
            &[0, 0],
            &mut BTreeMap::new(),
            &wave20,
            &mut images,
            FragmentSimConfig {
                helper_mask: !(1u64 << 17),
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out_clr[&(30, 0)][0]),
            0.0,
            "nonconst_arm_w32 bit 17 clr excl={exclude}"
        );
    }

    //    Non-WQM Fragment `0`/`-1` promoted phi (`vcc` arm, no `EXEC` read)
    //    also emits zero `HelperInvocation`.
    #[rustfmt::skip]
    let non_wqm_phi_w32: [u32; 15] = [
        sop1(0x03, 4, 128),           //  0: s_mov_b32 s4, 0
        sop1(0x03, 8, 128),           //  1: s_mov_b32 s8, 0
        sopc(0x06, 8, 128),           //  2: s_cmp_eq_u32 s8, 0 (hdr)
        0xBF84_0002,                  //  3: s_cbranch_scc0 +2 -> 6
        vopc(0x01, 128, 0),           //  4: v_cmp_lt_f32 vcc, 0, v0
        sop1(0x03, 4, VCC_LO),        //  5: s_mov_b32 s4, vcc_lo
        sop2(0x00, 8, 8, 129),        //  6: s_add_u32 s8, s8, 1
        sopc(0x0A, 8, 128 + 2),       //  7: s_cmp_lt_u32 s8, 2
        0xBF85_0000 | ((-7i16 as u16) as u32), // 8: s_cbranch_scc1 -7 -> 2
        vop3(0x101, 2, 0, [128, 129, 4])[0],
        vop3(0x101, 2, 0, [128, 129, 4])[1],   // 9..10: v_cndmask_b32 v2, 0, 1, s4
        vop1(1, 3, 242),                       // 11: v_mov_b32 v3, 1.0
        exp_inst(0, 0xF, [2, 3, 3, 3], true, true)[0],
        exp_inst(0, 0xF, [2, 3, 3, 3], true, true)[1],
        S_ENDPGM,                              // 14
    ];
    let prog_nwqm = build(&non_wqm_phi_w32, false);
    let m_nwqm = emit_fragment_root(&prog_nwqm, &pos_x_io(&prog_nwqm, 0), &root0, &[])
        .expect("non_wqm_phi_w32");
    assert_pure_bool_mask_module(
        &m_nwqm.words,
        m_nwqm.required_subgroup_size,
        m_nwqm.uses_subgroup_ballot,
        "non_wqm_phi_w32",
    );
    assert!(
        !has_decoration(&m_nwqm.words, 11, Some(23)),
        "non_wqm_phi_w32: expected zero HelperInvocation"
    );

    // 6. Mandatory kept refusals:
    let refuse_what = |res: Result<_, ShaderError>, label: &str| -> &'static str {
        match res {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("{label}: expected Unsupported, got {other:?}"),
            Ok(_) => panic!("{label}: expected refusal, got module"),
        }
    };
    //    (a) Integer-data consumers (`s_bcnt1_i32_b64`, `s_cmp_eq_u64`, `v_mbcnt_lo_u32_b32`,
    //        transitive `s_mov_b64`/`s_cselect_b64`) under Fragment WQM -> "helper lane mask ballot".
    let wqm_phi_prefix = [
        sop1(0x04, 10, EXEC_LO),               //  0: s_mov_b64 s[10:11], exec
        sop1(0x0A, EXEC_LO, EXEC_LO),          //  1: s_wqm_b64 exec, exec
        sop1(0x04, 4, 128),                    //  2: s_mov_b64 s[4:5], 0
        sop1(0x03, 8, 128),                    //  3: s_mov_b32 s8, 0
        sopc(0x06, 8, 128),                    //  4: s_cmp_eq_u32 s8, 0 (hdr)
        0xBF84_0001,                           //  5: s_cbranch_scc0 +1 -> 7
        sop1(0x04, 4, EXEC_LO),                //  6: s_mov_b64 s[4:5], exec
        sop2(0x00, 8, 8, 129),                 //  7: s_add_u32 s8, s8, 1
        sopc(0x0A, 8, 128 + 2),                //  8: s_cmp_lt_u32 s8, 2
        0xBF85_0000 | ((-6i16 as u16) as u32), // 9: s_cbranch_scc1 -6 -> 4
    ];
    let refuse_wqm_tail = |tail: &[u32], label: &str| {
        let mut w = wqm_phi_prefix.to_vec();
        w.extend_from_slice(tail);
        w.push(sop1(0x04, EXEC_LO, 10)); // restore Exact exec
        w.extend_from_slice(&exp_inst(0, 0xF, [2, 2, 2, 2], true, true));
        w.push(S_ENDPGM);
        let what = refuse_what(
            emit_fragment_root(&build(&w, true), &empty_io(), &root0, &[]),
            label,
        );
        assert_eq!(what, "helper lane mask ballot", "{label}");
    };
    refuse_wqm_tail(
        &[sop1(0x10, 12, 4), vop1(1, 2, 12)], // s_bcnt1_i32_b64 s12, s[4:5]
        "s_bcnt1_i32_b64 direct",
    );
    // `s_cmp_eq_u64` against `0` succeeds cleanly (#521), whereas non-0/-1
    // comparisons (`1`) remain refused when ballot fallback hits WQM helpers.
    let mut cmp0_w = wqm_phi_prefix.to_vec();
    cmp0_w.extend([
        sopc(0x12, 4, 128), // s_cmp_eq_u64 s[4:5], 0
        sop2(0x0A, 12, 129, 128),
        vop1(1, 2, 12),
        S_ENDPGM,
    ]);
    assert!(
        emit_fragment_root(&build(&cmp0_w, true), &empty_io(), &root0, &[]).is_ok(),
        "s_cmp_eq_u64 against 0 should promote mask phi"
    );
    refuse_wqm_tail(
        &[
            sopc(0x12, 4, 129), // s_cmp_eq_u64 s[4:5], 1
            sop2(0x0A, 12, 129, 128),
            vop1(1, 2, 12),
        ],
        "s_cmp_eq_u64 non-zero constant",
    );
    refuse_wqm_tail(
        &[
            0xD765_0002,
            (128 << 9) | 4, // v_mbcnt_lo_u32_b32 v2, s4, 0
        ],
        "v_mbcnt_lo_u32_b32 direct",
    );
    refuse_wqm_tail(
        &[
            sop1(0x04, 14, 4),  // s_mov_b64 s[14:15], s[4:5]
            sop1(0x10, 12, 14), // s_bcnt1_i32_b64 s12, s[14:15]
            vop1(1, 2, 12),
        ],
        "transitive s_mov_b64 -> s_bcnt1_i32_b64",
    );
    refuse_wqm_tail(
        &[
            sopc(0x06, 8, 129),
            sop2(0x0B, 14, 4, EXEC_LO), // s_cselect_b64 s[14:15], s[4:5], exec
            sop1(0x10, 12, 14),         // s_bcnt1_i32_b64 s12, s[14:15]
            vop1(1, 2, 12),
        ],
        "transitive s_cselect_b64 -> s_bcnt1_i32_b64",
    );

    //    (b) Wave32 _b32 phi consumed by `v_mbcnt_lo_u32_b32` / `s_bcnt1_i32_b32` under WQM.
    #[rustfmt::skip]
    let w32_mbcnt_refusal: [u32; 16] = [
        sop1(0x04, 10, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        sop1(0x03, 4, 128),           // s_mov_b32 s4, 0
        sop1(0x03, 8, 128),
        sopc(0x06, 8, 128),
        0xBF84_0001,
        sop1(0x03, 4, EXEC_LO),       // s_mov_b32 s4, exec_lo
        sop2(0x00, 8, 8, 129),
        sopc(0x0A, 8, 128 + 2),
        0xBF85_0000 | ((-6i16 as u16) as u32),
        0xD765_0002, (128 << 9) | 4,  // v_mbcnt_lo_u32_b32 v2, s4, 0
        sop1(0x04, EXEC_LO, 10),
        exp_inst(0, 0xF, [2, 2, 2, 2], true, true)[0],
        exp_inst(0, 0xF, [2, 2, 2, 2], true, true)[1],
        S_ENDPGM,
    ];
    assert_eq!(
        refuse_what(
            emit_fragment_root(&build(&w32_mbcnt_refusal, false), &empty_io(), &root0, &[]),
            "w32 _b32 v_mbcnt under WQM",
        ),
        "helper lane mask ballot"
    );

    //    (c) Unpaired wave64 halves (`s_mov_b32 s12, s5` and solitary odd `s5` phi) under WQM.
    refuse_wqm_tail(
        &[sop1(0x03, 12, 5), vop1(1, 2, 12)], // unpaired hi half read s5
        "unpaired wave64 hi half s_mov_b32",
    );
    #[rustfmt::skip]
    let solitary_odd_w64: [u32; 15] = [
        sop1(0x04, 10, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        sop1(0x03, 5, 128),           // s_mov_b32 s5, 0 (odd register phi only!)
        sop1(0x03, 8, 128),
        sopc(0x06, 8, 128),
        0xBF84_0001,
        sop1(0x03, 5, EXEC_HI),       // s_mov_b32 s5, exec_hi
        sop2(0x00, 8, 8, 129),
        sopc(0x0A, 8, 128 + 2),
        0xBF85_0000 | ((-6i16 as u16) as u32),
        vop1(1, 2, 5),
        sop1(0x04, EXEC_LO, 10),
        exp_inst(0, 0xF, [2, 2, 2, 2], true, true)[0],
        exp_inst(0, 0xF, [2, 2, 2, 2], true, true)[1],
        S_ENDPGM,
    ];
    assert_eq!(
        refuse_what(
            emit_fragment_root(&build(&solitary_odd_w64, true), &empty_io(), &root0, &[]),
            "solitary odd wave64 phi under WQM",
        ),
        "helper lane mask ballot"
    );

    //    (d) `root_ptrs` (`TablePtr32` and `HeapPtr`) arms on promoted `Ty::Bool` phis.
    let root_tbl = RootBlock::layout(&[RootShape::Table(1)], false).expect("root_tbl");
    let tbl_binds = [(0u8, SgprBinding::TablePtr32 { field: 0, range: 0 })];
    #[rustfmt::skip]
    let ptr_phi_w32: [u32; 17] = [
        sop1(0x04, 10, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        sop1(0x03, 4, 0),             // s_mov_b32 s4, s0 (TablePtr32 / HeapPtr arm)
        sop1(0x03, 8, 128),
        sopc(0x06, 8, 128),
        0xBF84_0001,
        sop1(0x03, 4, EXEC_LO),       // s_mov_b32 s4, exec_lo
        sop1(0x3C, 6, 4),             // s_and_saveexec_b32 s6, s4 (mask-only consumer!)
        sop1(0x03, EXEC_LO, 6),
        sop2(0x00, 8, 8, 129),
        sopc(0x0A, 8, 128 + 2),
        0xBF85_0000 | ((-8i16 as u16) as u32),
        sop1(0x04, EXEC_LO, 10),
        vop1(1, 2, 128),
        exp_inst(0, 0xF, [2, 2, 2, 2], true, true)[0],
        exp_inst(0, 0xF, [2, 2, 2, 2], true, true)[1],
        S_ENDPGM,
    ];
    assert_eq!(
        refuse_what(
            emit_fragment_root(
                &build(&ptr_phi_w32, false),
                &empty_io(),
                &root_tbl,
                &tbl_binds
            ),
            "TablePtr32 arm on promoted mask phi",
        ),
        "table pointer read as data"
    );

    let root_heap =
        RootBlock::layout(&[RootShape::Heap(HeapKind::Resource)], false).expect("root_heap");
    let heap_binds = [(0u8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 }))];
    assert_eq!(
        refuse_what(
            emit_fragment_root(
                &build(&ptr_phi_w32, false),
                &empty_io(),
                &root_heap,
                &heap_binds
            ),
            "HeapPtr arm on promoted mask phi",
        ),
        "heap pointer read as data"
    );

    //    (e) `pc_rel` (`s_getpc_b64`) arm on a promoted `Ty::Bool` phi.
    #[rustfmt::skip]
    let pc_phi_w64: [u32; 17] = [
        sop1(0x04, 10, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        sop1(0x1F, 4, 0),             // s_getpc_b64 s[4:5] (`pc_rel.is_pc == true`)
        sop1(0x03, 8, 128),
        sopc(0x06, 8, 128),
        0xBF84_0001,
        sop1(0x04, 4, EXEC_LO),       // s_mov_b64 s[4:5], exec
        sop1(0x24, 6, 4),             // s_and_saveexec_b64 s[6:7], s[4:5] (mask-only consumer!)
        sop1(0x04, EXEC_LO, 6),
        sop2(0x00, 8, 8, 129),
        sopc(0x0A, 8, 128 + 2),
        0xBF85_0000 | ((-8i16 as u16) as u32),
        sop1(0x04, EXEC_LO, 10),
        vop1(1, 2, 128),
        exp_inst(0, 0xF, [2, 2, 2, 2], true, true)[0],
        exp_inst(0, 0xF, [2, 2, 2, 2], true, true)[1],
        S_ENDPGM,
    ];
    assert_eq!(
        refuse_what(
            emit_fragment_root(&build(&pc_phi_w64, true), &empty_io(), &root0, &[]),
            "s_getpc_b64 arm on promoted mask phi",
        ),
        "pc pointer read as data"
    );

    // 7. Codex R1 regression: wave32 mixed `0`/Bool `s4` phi + `s_mov_b32 s5, 7` +
    //    `s_mov_b64 s[6:7], s[4:5]` (even chained through `s_or_b64`) with `s6`/`s8`
    //    used by `v_cndmask_b32` and `s7`/`s9` copied to an exported VGPR must NOT
    //    promote `s4` (preventing `Unsupported("raw mask read")` on the high dword).
    #[rustfmt::skip]
    let w32_b64_hi_data_repro: [u32; 13] = [
        vopc(0x01, 242, 0),                    //  0: v_cmp_lt_f32 vcc, 1.0, v0
        sop1(0x03, 4, 128),                    //  1: s_mov_b32 s4, 0
        sopc(0x07, 0, 128),                    //  2: s_cmp_lg_u32 s0, 0
        0xBF84_0001,                           //  3: s_cbranch_scc0 +1 -> 5
        sop1(0x03, 4, VCC_LO),                 //  4: s_mov_b32 s4, vcc_lo (Ty::Bool)
        sop1(0x03, 5, 128 + 7),                //  5: s_mov_b32 s5, 7 (independent high dword)
        sop1(0x04, 6, 4),                      //  6: s_mov_b64 s[6:7], s[4:5]
        vop3(0x101, 1, 0, [128, 129, 6])[0],
        vop3(0x101, 1, 0, [128, 129, 6])[1],   //  7..8: v_cndmask_b32 v1, 0, 1, s[6:7]
        vop1(1, 2, 7),                         //  9: v_mov_b32 v2, s7 (high dword data read)
        exp_inst(0, 0xF, [1, 2, 2, 2], true, true)[0],
        exp_inst(0, 0xF, [1, 2, 2, 2], true, true)[1],
        S_ENDPGM,
    ];
    let prog_hi_repro = build(&w32_b64_hi_data_repro, false);
    let m_hi_repro = emit_fragment_root(
        &prog_hi_repro,
        &pos_x_io(&prog_hi_repro, 0),
        &root2,
        &bindings2,
    )
    .expect("wave32 b64 high dword integer-data consumer must emit cleanly");
    dump_module("gfx_int_masks_w32_b64_hi_data_repro", &m_hi_repro.words);
    assert_eq!(m_hi_repro.required_subgroup_size, Some(32));
    let quad_repro = vec![frag_x_entry(2.0, false); 4];
    let out_hi_repro_0 = eval_spirv_stage_wave_images_with(
        &m_hi_repro.words,
        &[0, 0],
        &mut BTreeMap::new(),
        &quad_repro,
        &mut images,
        FragmentSimConfig {
            helper_mask: 0,
            exclude_helpers_from_ballot_shuffle: true,
        },
    );
    assert_eq!(out_hi_repro_0[&(30, 0)], vec![0, 7, 7, 7]);
    let out_hi_repro_1 = eval_spirv_stage_wave_images_with(
        &m_hi_repro.words,
        &[1, 0],
        &mut BTreeMap::new(),
        &quad_repro,
        &mut images,
        FragmentSimConfig {
            helper_mask: 0,
            exclude_helpers_from_ballot_shuffle: true,
        },
    );
    assert_eq!(out_hi_repro_1[&(30, 0)], vec![1, 7, 7, 7]);

    #[rustfmt::skip]
    let w32_b64_hi_chain_repro: [u32; 14] = [
        vopc(0x01, 242, 0),                    //  0: v_cmp_lt_f32 vcc, 1.0, v0
        sop1(0x03, 4, 128),                    //  1: s_mov_b32 s4, 0
        sopc(0x07, 0, 128),                    //  2: s_cmp_lg_u32 s0, 0
        0xBF84_0001,                           //  3: s_cbranch_scc0 +1 -> 5
        sop1(0x03, 4, VCC_LO),                 //  4: s_mov_b32 s4, vcc_lo
        sop1(0x03, 5, 128 + 7),                //  5: s_mov_b32 s5, 7
        sop1(0x04, 6, 4),                      //  6: s_mov_b64 s[6:7], s[4:5]
        sop2(0x11, 8, 6, 128),                 //  7: s_or_b64 s[8:9], s[6:7], 0
        vop3(0x101, 1, 0, [128, 129, 8])[0],
        vop3(0x101, 1, 0, [128, 129, 8])[1],   //  8..9: v_cndmask_b32 v1, 0, 1, s[8:9]
        vop1(1, 2, 9),                         // 10: v_mov_b32 v2, s9
        exp_inst(0, 0xF, [1, 2, 2, 2], true, true)[0],
        exp_inst(0, 0xF, [1, 2, 2, 2], true, true)[1],
        S_ENDPGM,
    ];
    let prog_hi_chain = build(&w32_b64_hi_chain_repro, false);
    let m_hi_chain = emit_fragment_root(
        &prog_hi_chain,
        &pos_x_io(&prog_hi_chain, 0),
        &root2,
        &bindings2,
    )
    .expect("chained wave32 b64 high dword integer-data consumer must emit cleanly");
    assert_eq!(m_hi_chain.required_subgroup_size, Some(32));
    let out_hi_chain = eval_spirv_stage_wave_images_with(
        &m_hi_chain.words,
        &[1, 0],
        &mut BTreeMap::new(),
        &quad_repro,
        &mut images,
        FragmentSimConfig {
            helper_mask: 0,
            exclude_helpers_from_ballot_shuffle: true,
        },
    );
    assert_eq!(out_hi_chain[&(30, 0)], vec![1, 7, 7, 7]);
}

#[test]
fn gfxstage_int_mask_w528_demo_shaders_match_interpreter() {
    // Word-for-word mirrors of `bin/gfxstage/intmask.rs` #528 additions:
    // `VS_W64_SPLIT_EXEC_WORDS`, `FS_SAVEEXEC_SIBLINGS_W32_WORDS`, `FS_SAVEEXEC_SIBLINGS_W64_WORDS`.
    const VS_W64_SPLIT_EXEC_WORDS: [u32; 13] = [
        vop1(1, 2, 128),
        vop1(1, 3, 242),
        vop1(1, 4, 128 + 5),
        sop1(0x04, 4, EXEC_LO),
        sop1(0x03, EXEC_HI, 128),
        vop1(1, 4, 128 + 7),
        sop1(0x04, EXEC_LO, 4),
        vop1(0x06, 4, 260),
        0xF800_08CF,
        0x0302_0100,
        0xF800_020F,
        0x0202_0204,
        S_ENDPGM,
    ];
    let vs_prog = build(&VS_W64_SPLIT_EXEC_WORDS, true);
    let vs_io = Io {
        inputs: vec![
            (
                vs_prog
                    .inputs
                    .iter()
                    .find(|&&(r, _)| r == Reg::V(0))
                    .unwrap()
                    .1,
                crate::io::Input::Attribute { row: 0, channel: 0 },
            ),
            (
                vs_prog
                    .inputs
                    .iter()
                    .find(|&&(r, _)| r == Reg::V(1))
                    .unwrap()
                    .1,
                crate::io::Input::Attribute { row: 0, channel: 1 },
            ),
        ],
        ..Default::default()
    };
    let root0 = RootBlock::layout(&[], false).expect("root0");
    let vs_mod = emit_vertex_root(&vs_prog, &vs_io, &root0, &[], VertexOptions::default())
        .expect("VS_W64_SPLIT_EXEC_WORDS");
    assert_eq!(vs_mod.required_subgroup_size, Some(64));

    const FS_SAVEEXEC_SIBLINGS_W32_WORDS: [u32; 20] = [
        sop1(0x04, 4, EXEC_LO),
        sop1(0x0F, 6, 4),
        0xD765_0000,
        (128 << 9) | EXEC_LO,
        vop1(1, 1, 128),
        vop1(1, 2, 128),
        sop1(0x44, 8, 0),
        vop1(1, 1, 129),
        sop1(0x3F, 10, 8),
        sop1(0x3E, 10, 128),
        vop1(1, 2, 129),
        sop1(0x04, EXEC_LO, 4),
        vop1(1, 3, 6),
        vop1(0x06, 0, 256),
        vop1(0x06, 1, 257),
        vop1(0x06, 2, 258),
        vop1(0x06, 3, 259),
        0xF800_180F,
        0x0302_0100,
        S_ENDPGM,
    ];
    const FS_SAVEEXEC_SIBLINGS_W64_WORDS: [u32; 22] = [
        sop1(0x04, 4, EXEC_LO),
        sop1(0x10, 6, 4),
        0xD765_0000,
        (128 << 9) | EXEC_LO,
        0xD766_0000,
        (256 << 9) | EXEC_HI,
        vop1(1, 1, 128),
        vop1(1, 2, 128),
        sop1(0x37, 8, 0),
        vop1(1, 1, 129),
        sop1(0x27, 10, 8),
        sop1(0x26, 10, 128),
        vop1(1, 2, 129),
        sop1(0x04, EXEC_LO, 4),
        vop1(1, 3, 6),
        vop1(0x06, 0, 256),
        vop1(0x06, 1, 257),
        vop1(0x06, 2, 258),
        vop1(0x06, 3, 259),
        0xF800_180F,
        0x0302_0100,
        S_ENDPGM,
    ];
    let root2 = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root2");
    let bindings2 = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let mut images = WaveImages::default();
    for (wave64, words, width, push) in [
        (
            false,
            FS_SAVEEXEC_SIBLINGS_W32_WORDS.as_slice(),
            32usize,
            [0x5555_5555u32, 0],
        ),
        (
            true,
            FS_SAVEEXEC_SIBLINGS_W64_WORDS.as_slice(),
            64usize,
            [0x5555_5555u32, 0xAAAA_AAAA],
        ),
    ] {
        let m = emit_fragment_root(&build(words, wave64), &empty_io(), &root2, &bindings2)
            .expect("fs sibling saveexec");
        assert_eq!(m.required_subgroup_size, Some(width as u32));
        // Quad of 3 non-helpers + 1 helper: lanes 0,1,2 active -> last writer is lane 2 (bit 2 == 1 -> v1=0.0, v2=1.0, popcnt=3).
        let q = vec![
            helper_lane_entry(false),
            helper_lane_entry(false),
            helper_lane_entry(false),
            helper_lane_entry(true),
        ];
        let out =
            eval_spirv_stage_wave_images(&m.words, &push, &mut BTreeMap::new(), &q, &mut images);
        assert_eq!(f32::from_bits(out[&(30, 0)][1]), 0.0, "w64={wave64} v1");
        assert_eq!(f32::from_bits(out[&(30, 0)][2]), 1.0, "w64={wave64} v2");
        assert_eq!(f32::from_bits(out[&(30, 0)][3]), 3.0, "w64={wave64} popcnt");
    }
}
