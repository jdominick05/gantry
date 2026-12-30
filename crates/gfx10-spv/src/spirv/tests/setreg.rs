//! `s_setreg` handling (#371): flat-scratch setup writes and tracked MODE
//! `FP_ROUND[3:2]` writes, against the RDNA2 ISA sections 5.8 and 3.5.
//!
//! Hand-encoded programs run through the module interpreter (`eval_spirv`):
//! an accepted program's stored dwords are asserted exactly, and a refused
//! program asserts its `ShaderError::Unsupported { what }` name. The same
//! program as the `scc` demo's setreg section is
//! `the_demo_program_matches_a_model`; change both together.

use super::*;

const OUT: u64 = 0x0000_0001_0000_2000;
const HWREG_MODE: u32 = 1;
const HWREG_FLAT_SCR_LO: u32 = 20;
const HWREG_FLAT_SCR_HI: u32 = 21;
/// 1.0 + 2^-10 + 2^-11: RNE rounds to 0x3C02, RTZ to 0x3C01.
const TIE_ODD: u32 = 0x3F80_3000;

const fn hwreg(id: u32, offset: u32, size: u32) -> u32 {
    id | offset << 6 | (size - 1) << 11
}

/// `s_setreg_imm32_b32 hwreg(id, offset, size), value` (SOPK 0x15, 64-bit).
const fn setreg_imm(id: u32, offset: u32, size: u32, value: u32) -> [u32; 2] {
    [0xBA80_0000 | hwreg(id, offset, size), value]
}

/// `s_setreg_b32 hwreg(id, offset, size), s<sgpr>` (SOPK 0x13).
const fn setreg_b32(sgpr: u32, id: u32, offset: u32, size: u32) -> u32 {
    0xB980_0000 | sgpr << 16 | hwreg(id, offset, size)
}

/// `s_getreg_b32 s<sgpr>, hwreg(id, offset, size)` (SOPK 0x12).
const fn getreg(sdst: u32, id: u32, offset: u32, size: u32) -> u32 {
    0xB900_0000 | sdst << 16 | hwreg(id, offset, size)
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    (0b0111_111 << 25) | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

#[allow(clippy::too_many_arguments)]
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

/// `s_mov_b32 s<sgpr>, lit(value)` (SOP1 0x03 with a literal source).
fn mov_s_lit(w: &mut Vec<u32>, sgpr: u32, value: u32) {
    w.extend([0xBE80_0000 | sgpr << 16 | (3 << 8) | 0xFF, value]);
}

fn mov_lit(w: &mut Vec<u32>, vreg: u32, lit: u32) {
    w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
}

/// `global_store_dword v<vreg>, v15, s[0:1] offset:4*idx` (v15 = 4*idx).
fn store_v(w: &mut Vec<u32>, vreg: u32, idx: u32) {
    mov_lit(w, 15, 4 * idx);
    w.extend([0xDC70_8000, (vreg << 8) | 15]);
}

/// `scratch_load_dword v<vdst>, v<vaddr>, off offset:0` (SCRATCH 0x0C).
const fn scratch_load(vdst: u32, vaddr: u32) -> [u32; 2] {
    [
        0xDC00_0000 | (0x0C << 18) | (1 << 14),
        vdst << 24 | (125 << 16) | vaddr,
    ]
}

/// `flat_load_dword v<vdst>, v<vaddr>, off` (FLAT 0x0C, segment 0).
const fn flat_load(vdst: u32, vaddr: u32) -> [u32; 2] {
    [0xDC00_0000 | (0x0C << 18), vdst << 24 | (125 << 16) | vaddr]
}

fn run_words(name: &str, words: &[u32], count: u64) -> Vec<u32> {
    let program = build(words, false);
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect(name);
    dump_module(name, &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
    (0..count).map(|i| mem[&(OUT + 4 * i)]).collect()
}

fn refusal(name: &str, words: &[u32]) -> &'static str {
    let program = build(words, false);
    let what = compute_refusal(&program, 2);
    assert_eq!(what, name, "{words:08x?}");
    what
}

#[test]
fn flat_scratch_entry_writes_are_noops() {
    // Full-width flat-scratch setup in the entry block, then an RNE reset
    // and a half conversion whose RNE result is checked.
    let mut w = Vec::new();
    w.extend(setreg_imm(HWREG_FLAT_SCR_LO, 0, 32, 0x0000_1234));
    w.extend(setreg_imm(HWREG_FLAT_SCR_HI, 0, 32, 0x0000_5678));
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 0)); // FP_ROUND[3:2] = RNE
    mov_lit(&mut w, 1, TIE_ODD);
    w.push(vop1(0x0A, 4, 257)); // v_cvt_f16_f32 v4, v1
    store_v(&mut w, 4, 0);
    w.push(0xBF81_0000);
    assert_eq!(run_words("setreg_flat_entry", &w, 1), [0x3C02]);
}

#[test]
fn flat_scratch_write_with_scratch_access_is_refused() {
    let mut w = Vec::new();
    w.extend(setreg_imm(HWREG_FLAT_SCR_LO, 0, 32, 0x1234));
    w.extend(setreg_imm(HWREG_FLAT_SCR_HI, 0, 32, 0x5678));
    w.extend(scratch_load(2, 5));
    w.push(0xBF81_0000);
    refusal("flat scratch register", &w);
}

#[test]
fn flat_scratch_write_with_flat_access_is_refused() {
    let mut w = Vec::new();
    w.extend(setreg_imm(HWREG_FLAT_SCR_LO, 0, 32, 0x1234));
    w.extend(flat_load(2, 5));
    w.push(0xBF81_0000);
    refusal("flat scratch register", &w);
}

#[test]
fn flat_scratch_write_with_readback_is_refused() {
    let mut w = Vec::new();
    w.extend(setreg_imm(HWREG_FLAT_SCR_LO, 0, 32, 0x1234));
    w.push(getreg(8, HWREG_FLAT_SCR_LO, 0, 32));
    w.push(0xBF81_0000);
    refusal("flat scratch register", &w);
}

#[test]
fn mode_rtz_bracket_around_f32_is_a_noop() {
    // RTZ affects only double/half rounding: the f32 add inside the bracket
    // and the RNE conversion after the reset both run exactly.
    let mut w = Vec::new();
    mov_lit(&mut w, 1, TIE_ODD);
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 3)); // RTZ
    w.push(vop2(0x03, 2, 257, 1)); // v_add_f32 v2, v1, v1
    store_v(&mut w, 2, 0);
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 0)); // RNE
    w.push(vop1(0x0A, 4, 257)); // v_cvt_f16_f32 v4, v1
    store_v(&mut w, 4, 1);
    w.push(0xBF81_0000);
    let got = run_words("setreg_rtz_bracket_f32", &w, 2);
    assert_eq!(got[0], (f32::from_bits(TIE_ODD) * 2.0).to_bits());
    assert_eq!(got[1], 0x3C02);
}

#[test]
fn mode_rtz_bracket_around_cvt_is_refused() {
    let mut w = Vec::new();
    mov_lit(&mut w, 1, TIE_ODD);
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 3));
    w.push(vop1(0x0A, 4, 257)); // v_cvt_f16_f32 under RTZ
    w.push(0xBF81_0000);
    refusal("fp round mode", &w);
}

#[test]
fn mode_rtz_bracket_around_pk_add_is_refused() {
    let mut w = Vec::new();
    mov_lit(&mut w, 1, 0x3C00_3800);
    mov_lit(&mut w, 2, 0x4000_3C00);
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 3));
    w.extend(vop3p(0x00F, 4, 257, 258, 0, 0, 0, 0, 0b111, false)); // v_pk_add_f16
    w.push(0xBF81_0000);
    refusal("fp round mode", &w);
}

#[test]
fn mode_rtz_bracket_around_a_scaled_double_min_or_max_is_refused() {
    // A bare `v_min_f64` / `v_max_f64` returns an operand; with `omod` the
    // product rounds under `FP_ROUND[3:2]`.
    for op in [0x166u32, 0x167] {
        let bracket = |omod: u8| {
            let mut w = Vec::new();
            mov_lit(&mut w, 1, 0);
            mov_lit(&mut w, 2, 0x3FF0_0000);
            w.extend(setreg_imm(HWREG_MODE, 2, 2, 3)); // RTZ
            w.extend(vop3(op, 4, 257, 257, 0, 0, 0, false, omod, 0));
            store_v(&mut w, 4, 0);
            store_v(&mut w, 5, 1);
            w.push(0xBF81_0000);
            w
        };
        assert_eq!(
            run_words(&format!("setreg_rtz_minmax_f64_{op:x}"), &bracket(0), 2),
            [0, 0x3FF0_0000],
            "op={op:#x}"
        );
        refusal("fp round mode", &bracket(1));
    }
}

#[test]
fn mode_rtz_bracket_around_min_with_omod_is_refused() {
    // A bare `v_min_f16` is an exact selection and runs under RTZ; the same
    // opcode with `omod` (scale by 2) rounds its result to half, so the
    // tracked mode governs it and the bracket refuses.
    let mut w = Vec::new();
    mov_lit(&mut w, 1, 0x0000_3C00); // lo = 1.0
    mov_lit(&mut w, 2, 0x0000_3800); // lo = 0.5
    mov_lit(&mut w, 4, 0); // seed the preserved half
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 3)); // RTZ
    w.extend(vop3(0x13A, 4, 257, 258, 0, 0, 0, false, 0, 0)); // v_min_f16 v4, v1, v2
    store_v(&mut w, 4, 0);
    w.push(0xBF81_0000);
    assert_eq!(run_words("setreg_rtz_min_bare", &w, 1), [0x3800]);

    let mut w = Vec::new();
    mov_lit(&mut w, 1, 0x0000_3C00);
    mov_lit(&mut w, 2, 0x0000_3800);
    mov_lit(&mut w, 4, 0);
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 3)); // RTZ
    w.extend(vop3(0x13A, 4, 257, 258, 0, 0, 0, false, 1, 0)); // v_min_f16 ... mul:2
    w.push(0xBF81_0000);
    refusal("fp round mode", &w);
}

#[test]
fn mode_rtz_bracket_around_pkrtz_and_widening_is_a_noop() {
    // `v_cvt_pkrtz_f16_f32` fixes round-to-zero in its own name, and
    // `v_cvt_f32_f16` widens exactly: neither takes the tracked mode.
    let mut w = Vec::new();
    mov_lit(&mut w, 1, TIE_ODD);
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 3));
    w.push(vop2(0x2F, 4, 257, 1)); // v_cvt_pkrtz_f16_f32 v4, v1, v1
    store_v(&mut w, 4, 0);
    mov_lit(&mut w, 5, 0x3C02);
    w.push(vop1(0x0B, 6, 256 + 5)); // v_cvt_f32_f16 v6, v5
    store_v(&mut w, 6, 1);
    w.push(0xBF81_0000);
    let got = run_words("setreg_rtz_pkrtz_widening", &w, 2);
    assert_eq!(got[0], 0x3C01_3C01); // packed RTZ halves of TIE_ODD
    assert_eq!(got[1], 0x3F80_4000); // 0x3C02 widened: 1 + 2^-9
}

/// A diamond: `s_sub_u32 s8, 2, 1` leaves SCC 0, so the taken arm runs. The
/// taken arm installs `taken_mode`; the join converts and stores.
fn diamond_words(taken_mode: u32) -> Vec<u32> {
    let mut w = vec![
        0x8008_8182, // s_sub_u32 s8, 2, 1 (SCC = 0: no borrow)
        0xBF84_0001, // s_cbranch_scc0 -> taken (word 3)
        0xBF82_0002, // s_branch -> join (word 5)
    ];
    w.extend(setreg_imm(HWREG_MODE, 2, 2, taken_mode)); // taken: words 3..5
    mov_lit(&mut w, 1, TIE_ODD); // join: word 5
    w.push(vop1(0x0A, 4, 257)); // v_cvt_f16_f32 v4, v1
    store_v(&mut w, 4, 0);
    w.push(0xBF81_0000);
    w
}

#[test]
fn branch_write_with_differing_modes_at_the_join_is_refused() {
    // The taken arm installs RTZ, the fall-through keeps the initial RNE:
    // the join state is unknown, so the conversion after it refuses.
    refusal("fp round mode", &diamond_words(3));
}

#[test]
fn branch_write_rne_at_the_join_runs() {
    let got = run_words("setreg_branch_rne", &diamond_words(0), 1);
    assert_eq!(got, [0x3C02]);
}

#[test]
fn loop_back_edge_join_makes_the_mode_unknown() {
    // Header: convert, install RTZ, branch back. The header's entry state
    // meets the initial RNE with the back-edge RTZ, so the conversion at
    // the top refuses.
    let mut w = vec![0xBF82_0000]; // s_branch -> header (word 1)
    mov_lit(&mut w, 1, TIE_ODD); // header: words 1..3
    w.push(vop1(0x0A, 4, 257)); // words 3: v_cvt_f16_f32 v4, v1
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 3)); // words 4..6: RTZ
    w.push(0xBF82_FFFA); // s_branch -> header (word 1): imm = 1 - 7
    w.push(0xBF81_0000);
    refusal("fp round mode", &w);
}

#[test]
fn other_registers_are_refused_by_name() {
    for id in [2u32, 25] {
        // STATUS (read-only) and the POPS packer.
        let mut w = Vec::new();
        w.extend(setreg_imm(id, 0, 32, 1));
        w.push(0xBF81_0000);
        refusal("setreg register", &w);
    }
}

#[test]
fn mode_fields_other_than_fp_round_half_are_refused_by_name() {
    for (offset, size, value) in [
        (0u32, 2u32, 3u32), // FP_ROUND[1:0], single precision
        (6, 2, 3),          // FP_DENORM[3:2], double/half denorm
        (0, 32, 0),         // a full-width MODE write
        (1, 4, 0xF),        // straddling FP_ROUND into FP_DENORM
        (2, 1, 1),          // half of FP_ROUND[3:2]
    ] {
        let mut w = Vec::new();
        w.extend(setreg_imm(HWREG_MODE, offset, size, value));
        w.push(0xBF81_0000);
        refusal("setreg mode field", &w);
    }
}

#[test]
fn mode_b32_with_a_provable_constant_is_tracked() {
    let mut w = Vec::new();
    mov_lit(&mut w, 1, TIE_ODD);
    mov_s_lit(&mut w, 9, 3);
    w.push(setreg_b32(9, HWREG_MODE, 2, 2)); // RTZ from s9
    w.push(vop2(0x03, 2, 257, 1)); // v_add_f32 inside the bracket
    store_v(&mut w, 2, 0);
    mov_s_lit(&mut w, 9, 0);
    w.push(setreg_b32(9, HWREG_MODE, 2, 2)); // RNE from s9
    w.push(vop1(0x0A, 4, 257));
    store_v(&mut w, 4, 1);
    w.push(0xBF81_0000);
    let got = run_words("setreg_b32_provable", &w, 2);
    assert_eq!(got[0], (f32::from_bits(TIE_ODD) * 2.0).to_bits());
    assert_eq!(got[1], 0x3C02);
}

/// `s_mov_b32 s<dst>, s<src>` (SOP1 0x03).
const fn mov_s_copy(dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | (3 << 8) | src
}

#[test]
fn mode_b32_with_a_runtime_source_is_refused_by_name() {
    // s0 is the push-constant address low dword: a program input whose
    // value no instruction here fixes. (A flat-scratch write from the same
    // source is a no-op instead; see the flat test below.)
    let w = vec![setreg_b32(0, HWREG_MODE, 2, 2), 0xBF81_0000];
    refusal("setreg source", &w);
}

#[test]
fn mode_b32_through_an_sgpr_copy_is_tracked() {
    // s_mov_b32 s5, 3; s_mov_b32 s9, s5; s_setreg_b32 MODE[3:2], s9: the
    // copy chain proves RTZ, so a following conversion refuses...
    let mut w = Vec::new();
    mov_lit(&mut w, 1, TIE_ODD);
    mov_s_lit(&mut w, 5, 3);
    w.push(mov_s_copy(9, 5));
    w.push(setreg_b32(9, HWREG_MODE, 2, 2));
    w.push(vop1(0x0A, 4, 257)); // v_cvt_f16_f32 under the copied RTZ
    w.push(0xBF81_0000);
    refusal("fp round mode", &w);

    // ...while the same copied RTZ around an f32 add, then a copied RNE
    // reset and the conversion, runs exactly.
    let mut w = Vec::new();
    mov_lit(&mut w, 1, TIE_ODD);
    mov_s_lit(&mut w, 5, 3);
    w.push(mov_s_copy(9, 5));
    w.push(setreg_b32(9, HWREG_MODE, 2, 2));
    w.push(vop2(0x03, 2, 257, 1)); // v_add_f32 inside the bracket
    store_v(&mut w, 2, 0);
    mov_s_lit(&mut w, 5, 0);
    w.push(mov_s_copy(9, 5));
    w.push(setreg_b32(9, HWREG_MODE, 2, 2));
    w.push(vop1(0x0A, 4, 257));
    store_v(&mut w, 4, 1);
    w.push(0xBF81_0000);
    let got = run_words("setreg_b32_copy_chain", &w, 2);
    assert_eq!(got[0], (f32::from_bits(TIE_ODD) * 2.0).to_bits());
    assert_eq!(got[1], 0x3C02);
}

/// A diamond copying s5 into s9 on both arms, then installing s9 as the
/// MODE half-round value at the join. `s5` is fixed to `mode` before the
/// branch, so the join phi is that one constant on every path.
fn phi_copy_words(mode: u32, reset_rne: bool) -> Vec<u32> {
    let mut w = Vec::new();
    mov_s_lit(&mut w, 5, mode); // words 0..2
    mov_lit(&mut w, 1, TIE_ODD); // words 2..4
    w.push(0x8008_8182); // word 4: s_sub_u32 s8, 2, 1 (SCC = 0, taken arm runs)
    w.push(0xBF84_0002); // word 5: s_cbranch_scc0 -> taken (word 8)
    w.push(mov_s_copy(9, 5)); // word 6: fall-through arm copies s5 into s9
    w.push(0xBF82_0002); // word 7: s_branch -> join (word 10)
    w.push(mov_s_copy(9, 5)); // word 8: taken arm copies s5 into s9
    w.push(0xBF82_0000); // word 9: s_branch -> join (word 10)
    w.push(setreg_b32(9, HWREG_MODE, 2, 2)); // word 10: join, s9 is a phi
    if reset_rne {
        w.extend(setreg_imm(HWREG_MODE, 2, 2, 0));
    }
    w.push(vop1(0x0A, 4, 257)); // v_cvt_f16_f32
    store_v(&mut w, 4, 0);
    w.push(0xBF81_0000);
    w
}

#[test]
fn mode_b32_through_a_uniform_phi_is_tracked() {
    // The phi carries the copied constant from both arms: RTZ at the join
    // refuses the conversion, and an imm32 RNE reset after it runs.
    refusal("fp round mode", &phi_copy_words(3, false));
    let got = run_words("setreg_b32_phi_rne_reset", &phi_copy_words(3, true), 1);
    assert_eq!(got, [0x3C02]);
}

#[test]
fn flat_scratch_b32_with_a_runtime_source_is_a_noop() {
    // No access and no read-back: the written value is unobservable, so a
    // push-constant (runtime) source needs no constant proof.
    let mut w = vec![setreg_b32(0, HWREG_FLAT_SCR_LO, 0, 32)];
    w.extend(setreg_imm(HWREG_FLAT_SCR_HI, 0, 32, 0x5678));
    mov_lit(&mut w, 1, TIE_ODD);
    w.push(vop1(0x0A, 4, 257));
    store_v(&mut w, 4, 0);
    w.push(0xBF81_0000);
    assert_eq!(run_words("setreg_flat_b32_runtime", &w, 1), [0x3C02]);
}

#[test]
fn mode_readback_beside_a_write_is_refused_by_name() {
    let mut w = Vec::new();
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 0));
    w.push(getreg(8, HWREG_MODE, 0, 32));
    w.push(0xBF81_0000);
    refusal("setreg readback", &w);
}

#[test]
fn initial_round_override_changes_the_entry_state() {
    // No setreg at all: the conversion runs under the initial mode alone.
    let mut w = Vec::new();
    mov_lit(&mut w, 1, TIE_ODD);
    w.push(vop1(0x0A, 4, 257));
    store_v(&mut w, 4, 0);
    w.push(0xBF81_0000);
    let program = build(&w, false);
    assert_eq!(run_words("setreg_initial_rne", &w, 1), [0x3C02]);
    for initial in [1u8, 3] {
        let refused = super::emit_compute::emit_compute_with_initial_round(
            &program,
            &no_io(),
            2,
            [1, 1, 1],
            0,
            initial,
        );
        match refused {
            Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "fp round mode"),
            other => panic!("initial {initial}: expected fp round mode refusal, got {other:?}"),
        }
    }
    let malformed = super::emit_compute::emit_compute_with_initial_round(
        &program,
        &no_io(),
        2,
        [1, 1, 1],
        0,
        4,
    );
    assert!(matches!(
        malformed,
        Err(ShaderError::Malformed("initial fp round mode"))
    ));
}

#[test]
fn partial_flat_scratch_write_is_a_noop_when_unused() {
    let mut w = Vec::new();
    w.extend(setreg_imm(HWREG_FLAT_SCR_LO, 0, 16, 0x1234));
    mov_lit(&mut w, 1, TIE_ODD);
    w.push(vop1(0x0A, 4, 257));
    store_v(&mut w, 4, 0);
    w.push(0xBF81_0000);
    assert_eq!(run_words("setreg_flat_partial", &w, 1), [0x3C02]);
}

/// The `scc` demo's setreg section, word for word (`bin/scc.rs` runs the
/// same program on a device): flat-scratch setup, an RTZ bracket around an
/// f32 add, an RNE reset, then a half conversion and a packed half add
/// under RNE, stored in order.
fn demo_words() -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(setreg_imm(HWREG_FLAT_SCR_LO, 0, 32, 0x0000_1234));
    w.extend(setreg_imm(HWREG_FLAT_SCR_HI, 0, 32, 0x0000_5678));
    mov_lit(&mut w, 1, TIE_ODD);
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 3)); // RTZ bracket
    w.push(vop2(0x03, 2, 257, 1)); // v_add_f32 v2, v1, v1
    store_v(&mut w, 2, 0);
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 0)); // RNE reset
    w.push(vop1(0x0A, 4, 257)); // v_cvt_f16_f32 v4, v1
    store_v(&mut w, 4, 1);
    mov_lit(&mut w, 5, 0x3C00_3800); // lo 0.5, hi 1.0
    mov_lit(&mut w, 6, 0x4000_3C00); // lo 1.0, hi 2.0
    w.extend(vop3p(0x00F, 7, 256 + 5, 256 + 6, 0, 0, 0, 0, 0b111, false)); // v_pk_add_f16
    store_v(&mut w, 7, 2);
    w.push(0xBF81_0000);
    w
}

#[test]
fn the_demo_program_matches_a_model() {
    let got = run_words("setreg_demo", &demo_words(), 3);
    assert_eq!(got[0], (f32::from_bits(TIE_ODD) * 2.0).to_bits());
    assert_eq!(got[1], 0x3C02); // RNE: tie to the even neighbour
    assert_eq!(got[2], 0x4200_3E00); // hi 1.0+2.0 = 3.0, lo 0.5+1.0 = 1.5
}

#[test]
fn mode_rtz_tracks_fmac_rcp_rsq_f16_and_allows_cmp_f16() {
    // v_fmac_f16, v_rcp_f16, and v_rsq_f16 round to f16, so RTZ refuses them.
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, 0x3C00);
        mov_lit(&mut w, 2, 0x3800);
        mov_lit(&mut w, 4, 0x3C00);
        w.extend(setreg_imm(HWREG_MODE, 2, 2, 3));
        w.push(vop2(0x36, 4, 257, 2)); // v_fmac_f16
        w.push(0xBF81_0000);
        refusal("fp round mode", &w);
    }
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, 0x4000);
        mov_lit(&mut w, 4, 0);
        w.extend(setreg_imm(HWREG_MODE, 2, 2, 3));
        w.push(vop1(0x54, 4, 257)); // v_rcp_f16
        w.push(0xBF81_0000);
        refusal("fp round mode", &w);
    }
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, 0x4400);
        mov_lit(&mut w, 4, 0);
        w.extend(setreg_imm(HWREG_MODE, 2, 2, 3));
        w.push(vop1(0x56, 4, 257)); // v_rsq_f16
        w.push(0xBF81_0000);
        refusal("fp round mode", &w);
    }
    // v_cmp_lt_f16 does not round, so it executes under RTZ.
    let mut w = Vec::new();
    mov_lit(&mut w, 1, 0x3800);
    mov_lit(&mut w, 2, 0x3C00);
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 3));
    w.push((0b0111_110 << 25) | (0xC9 << 17) | (2 << 9) | 257); // v_cmp_lt_f16 vcc, v1, v2
    w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]); // v_cndmask_b32 v4, 0, 1, vcc
    store_v(&mut w, 4, 0);
    w.push(0xBF81_0000);
    assert_eq!(run_words("setreg_rtz_cmp_f16", &w, 1), [1]);
}

#[test]
fn mode_rtz_allows_interp_p2_f16_while_refusing_other_modes_and_other_ops() {
    use crate::io::{Barycentric, Input, Io};
    let p1ll = |vdst: u32, vi: u32| [0xD742_0000 | vdst, (256 + vi) << 9];
    let p2 = |vdst: u32, vj: u32, vp1: u32, high: bool| {
        [
            0xD75A_0000 | (u32::from(high) << 14) | vdst,
            (256 + vj) << 9 | (256 + vp1) << 18,
        ]
    };
    let emit_fs = |words: &[u32]| {
        let mut full = words.to_vec();
        full.push(0xBF81_0000);
        let program = build(&full, false);
        let input = |r: u8| {
            program
                .inputs
                .iter()
                .find(|(reg, _)| *reg == Reg::V(r))
                .map(|(_, v)| *v)
                .expect("barycentric input")
        };
        let io = Io {
            inputs: vec![
                (
                    input(0),
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                ),
                (
                    input(1),
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 1,
                    },
                ),
            ],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let root = RootBlock::layout(&[], false).expect("empty root");
        emit_fragment_root_with(&program, &io, &root, &[], &ParamWidths::with_half_rows([0]))
    };

    let make_pair = |mode: u32| {
        let mut w = Vec::new();
        w.extend(setreg_imm(HWREG_MODE, 2, 2, mode));
        w.extend(p1ll(3, 0));
        w.extend(p2(3, 1, 3, false));
        w.extend([0xF800_080F, 0x0303_0303]); // exp mrt0 v3.. done
        w
    };

    // RTZ (3) emits and rounds TIE_ODD toward zero (0x3C01), whereas +inf (1)
    // and -inf (2) refuse as "fp round mode".
    let rtz_mod = emit_fs(&make_pair(3)).expect("RTZ v_interp_p2_f16");
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &rtz_mod.words,
        &[],
        &mut mem,
        &[(30, 0, [TIE_ODD, 0, 0, 0])],
    );
    assert_eq!(outs[&(30, 0)], vec![0x3C01; 4]);
    for mode in [1u32, 2] {
        match emit_fs(&make_pair(mode)) {
            Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "fp round mode"),
            other => panic!("mode {mode}: expected fp round mode refusal, got {other:?}"),
        }
    }

    // A non-interp half op (`v_cvt_f16_f32`) under RTZ beside `v_interp_p2_f16`
    // still refuses as "fp round mode".
    let mut mixed = make_pair(3);
    mixed.truncate(mixed.len() - 2);
    mixed.push(vop1(0x0A, 4, 256 + 3));
    mixed.extend([0xF800_080F, 0x0404_0404]);
    match emit_fs(&mixed) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "fp round mode"),
        other => panic!("expected fp round mode refusal, got {other:?}"),
    }

    // `s_round_mode 0` after `s_setreg MODE[3:2], 3` resets the tracked mode to
    // RNE (0), so the following `v_interp_p2_f16` rounds TIE_ODD to 0x3C02.
    let mut reset = Vec::new();
    reset.extend(setreg_imm(HWREG_MODE, 2, 2, 3));
    reset.push(0xBFA4_0000); // s_round_mode 0
    reset.extend(p1ll(3, 0));
    reset.extend(p2(3, 1, 3, false));
    reset.extend([0xF800_080F, 0x0303_0303]);
    let reset_mod = emit_fs(&reset).expect("s_round_mode 0 resets RTZ to RNE");
    let outs = eval_spirv_stage(
        &reset_mod.words,
        &[],
        &mut mem,
        &[(30, 0, [TIE_ODD, 0, 0, 0])],
    );
    assert_eq!(outs[&(30, 0)], vec![0x3C02; 4]);

    // Diamond join: arm A sets RTZ (3), arm B sets RTZ then resets via
    // `s_round_mode 0` -> join state is Unknown -> post-join `v_interp_p2_f16`
    // refuses as "fp round mode".
    let mut join = vec![
        0x8008_8182, // s_sub_u32 s8, 2, 1
        0xBF84_0003, // s_cbranch_scc0 +3 -> taken (word 5)
    ];
    join.extend(setreg_imm(HWREG_MODE, 2, 2, 3)); // fall-through: words 2..4
    join.push(0xBF82_0003); // s_branch +3 -> join (word 8)
    join.extend(setreg_imm(HWREG_MODE, 2, 2, 3)); // taken: words 5..7
    join.push(0xBFA4_0000); // word 7: s_round_mode 0
    join.extend(p1ll(3, 0)); // word 8: join
    join.extend(p2(3, 1, 3, false));
    join.extend([0xF800_080F, 0x0303_0303]);
    match emit_fs(&join) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "fp round mode"),
        other => {
            panic!("diamond join RTZ vs s_round_mode 0: expected fp round mode, got {other:?}")
        }
    }
}

#[test]
fn mode_rtz_tracks_unary_f16_math_and_allows_fixed_rounding() {
    // sqrt/log/exp/fract/sin/cos round to f16 under FP_ROUND[3:2], so RTZ refuses them.
    for (op, input) in [
        (0x55u32, 0x4400u32), // v_sqrt_f16
        (0x57, 0x4800),       // v_log_f16
        (0x58, 0x4000),       // v_exp_f16
        (0x5F, 0x3E00),       // v_fract_f16
        (0x60, 0x3400),       // v_sin_f16
        (0x61, 0x3800),       // v_cos_f16
    ] {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, input);
        mov_lit(&mut w, 4, 0);
        w.extend(setreg_imm(HWREG_MODE, 2, 2, 3));
        w.push(vop1(op, 4, 257));
        w.push(0xBF81_0000);
        refusal("fp round mode", &w);
    }

    // floor/ceil/trunc/rndne fix their rounding mode in the opcode, so they execute under RTZ.
    let mut w = Vec::new();
    w.extend(setreg_imm(HWREG_MODE, 2, 2, 3));
    for (idx, (op, input)) in [
        (0x5Bu32, 0xBD00u32), // v_floor_f16(-1.25) -> -2.0 (0xC000)
        (0x5C, 0xB400),       // v_ceil_f16(-0.25) -> -0.0 (0x8000)
        (0x5D, 0xBF00),       // v_trunc_f16(-1.75) -> -1.0 (0xBC00)
        (0x5E, 0x4100),       // v_rndne_f16(2.5) -> 2.0 (0x4000)
    ]
    .into_iter()
    .enumerate()
    {
        mov_lit(&mut w, 1, input);
        mov_lit(&mut w, 4, 0xDEAD_0000);
        w.push(vop1(op, 4, 257));
        store_v(&mut w, 4, idx as u32);
    }
    w.push(0xBF81_0000);
    assert_eq!(
        run_words("setreg_rtz_unary_f16_fixed_rounding", &w, 4),
        [0xDEAD_C000, 0xDEAD_8000, 0xDEAD_BC00, 0xDEAD_4000]
    );
}
