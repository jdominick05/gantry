//! RFC 0015 F2: f16 interpolation. A `v_interp_p1ll_f16` / `v_interp_p2_f16`
//! pair on a half row reads the row's `Location` (the rasterizer's f32
//! interpolant), rounds it once to f16 and writes the half `op_sel[3]` picks.
//! The rounding is checked against an oracle written from IEEE round to
//! nearest even over the table of every f16 value, not from the lowering, and
//! every refusal asserts its `what`.

use super::*;
use crate::io::{Barycentric, Input, Io};

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

fn exp_inst(target: u32, en: u32, v: [u32; 4], done: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((done as u32) << 11) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

/// `v_interp_p1ll_f16 v<vdst>, v<vi>, attr<attr>.<chan>[.high]` (VOP3, opcode
/// 0x342): SRC0 is `{attr_word, attr_chan, attr}`, SRC1 the I VGPR.
pub(super) fn p1ll(vdst: u32, attr: u32, chan: u32, word: u32, vi: u32) -> [u32; 2] {
    [
        0xD742_0000 | vdst,
        (attr | chan << 6 | word << 8) | (256 + vi) << 9,
    ]
}

/// `v_interp_p2_f16 v<vdst>, v<vj>, attr<attr>.<chan>[.high], v<vp1>
/// [op_sel:[0,0,0,1]]` (VOP3, opcode 0x35a).
pub(super) fn p2h(
    vdst: u32,
    attr: u32,
    chan: u32,
    word: u32,
    vj: u32,
    vp1: u32,
    high: bool,
) -> [u32; 2] {
    [
        0xD75A_0000 | (u32::from(high) << 14) | vdst,
        (attr | chan << 6 | word << 8) | (256 + vj) << 9 | (256 + vp1) << 18,
    ]
}

/// `v_interp_p1lv_f16` (opcode 0x343), whose third source is a VGPR.
fn p1lv(vdst: u32, attr: u32, vi: u32, vp0: u32) -> [u32; 2] {
    [
        0xD743_0000 | vdst,
        attr | (256 + vi) << 9 | (256 + vp0) << 18,
    ]
}

fn input_of(program: &Program, reg: Reg) -> Value {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("missing program input {reg:?}"))
}

/// `v0`/`v1` are the perspective-centre I and J, `v2`/`v3` the linear-centroid
/// pair and `v6` the fragment's x, for whichever of them the program reads.
fn io_of(program: &Program) -> Io {
    let mut inputs = Vec::new();
    for (reg, input) in [
        (
            0,
            Input::Barycentric {
                kind: Barycentric::PerspectiveCenter,
                index: 0,
            },
        ),
        (
            1,
            Input::Barycentric {
                kind: Barycentric::PerspectiveCenter,
                index: 1,
            },
        ),
        (
            2,
            Input::Barycentric {
                kind: Barycentric::LinearCentroid,
                index: 0,
            },
        ),
        (
            3,
            Input::Barycentric {
                kind: Barycentric::LinearCentroid,
                index: 1,
            },
        ),
        (6, Input::Position(0)),
    ] {
        if let Some((_, value)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            inputs.push((*value, input));
        }
    }
    Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn fragment(words: &[u32], widths: &ParamWidths) -> Result<SpirvModule, ShaderError> {
    let mut words = words.to_vec();
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let root = RootBlock::layout(&[], false).expect("empty root");
    emit_fragment_root_with(&program, &io_of(&program), &root, &[], widths)
}

fn refusal(result: Result<SpirvModule, ShaderError>) -> &'static str {
    match result {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    }
}

fn half_row_0() -> ParamWidths {
    ParamWidths::with_half_rows([0])
}

/// Every finite non-negative f16 magnitude as an exact f64, by bit pattern.
fn magnitudes() -> Vec<f64> {
    (0..0x7C00u32)
        .map(|h| {
            let (e, m) = (h >> 10, f64::from(h & 0x3FF));
            if e == 0 {
                m * 2f64.powi(-24)
            } else {
                (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15)
            }
        })
        .collect()
}

/// IEEE round to nearest even of `x` to binary16, from the definition: the
/// nearest representable value, a tie going to the even bit pattern, with the
/// first value past the largest finite half (2^16) as the upper neighbour of
/// 65504. A NaN is the canonical quiet NaN `0x7E00`.
fn rne16(table: &[f64], x: f32) -> u32 {
    if x.is_nan() {
        return 0x7E00;
    }
    let sign = (x.to_bits() >> 31) << 15;
    let m = f64::from(x.abs());
    if m.is_infinite() {
        return sign | 0x7C00;
    }
    // The last pattern whose value is at most `m`, and its upper neighbour.
    let below = table.partition_point(|&v| v <= m) - 1;
    let lo = table[below];
    let hi = table.get(below + 1).copied().unwrap_or(65536.0);
    let (d_lo, d_hi) = (m - lo, hi - m);
    let h = if d_lo < d_hi || (d_lo == d_hi && below % 2 == 0) {
        below
    } else {
        below + 1
    };
    // The upper neighbour of 0x7BFF is 0x7C00, infinity.
    sign | h as u32
}

/// One pair `p1ll`/`p2h` on row 0 channel `chan`, written to v3 and exported
/// as the low half of mrt0's four components: `run` returns that dword.
fn one_pair(word: u32, chan: u32) -> SpirvModule {
    let mut words = Vec::new();
    words.extend(p1ll(3, 0, chan, word, 0));
    words.extend(p2h(3, 0, chan, word, 1, 3, false));
    words.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
    fragment(&words, &half_row_0()).expect("emit")
}

fn run(module: &SpirvModule, row: [u32; 4]) -> Vec<u32> {
    let mut memory = std::collections::BTreeMap::new();
    let mut outs = eval_spirv_stage(&module.words, &[], &mut memory, &[(30, 0, row)]);
    outs.remove(&(30, 0)).expect("colour")
}

#[test]
fn the_p2_rounds_the_loaded_f32_once_to_nearest_even() {
    let module = one_pair(0, 0);
    dump_module("fs_half_interp_pair", &module.words);
    let table = magnitudes();
    let mut vectors: Vec<f32> = vec![
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        65504.0,
        65519.996,
        65520.0,
        65520.004,
        -65520.0,
        3.0e38,
        1.0e-45,
        2f32.powi(-25),
        2f32.powi(-24),
        2f32.powi(-14),
    ];
    // The midpoints of neighbouring halves and the f32 values on either
    // side, where a double rounding or a truncation would show.
    for h in (0..0x7BFFu32).step_by(13).chain([0x3BFF, 0x3C00, 0x7BFE]) {
        let (lo, hi) = (table[h as usize], table[h as usize + 1]);
        let mid = ((lo + hi) / 2.0) as f32;
        for x in [lo as f32, hi as f32, mid] {
            vectors.push(x);
            vectors.push(f32::from_bits(x.to_bits().wrapping_add(1)));
            vectors.push(f32::from_bits(x.to_bits().wrapping_sub(1)));
            vectors.push(-x);
        }
    }
    // A fixed pseudo-random sweep of f32 bit patterns, NaNs included.
    let mut state = 0x9E37_79B9u32;
    for _ in 0..4000 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        vectors.push(f32::from_bits(state));
    }
    vectors.extend([0x7FC0_0000, 0xFFC0_0001, 0x7F80_0001, 0xFFFF_FFFF].map(f32::from_bits));
    for x in vectors {
        let want = rne16(&table, x);
        let got = run(&module, [x.to_bits(), 0, 0, 0]);
        assert_eq!(got, vec![want; 4], "{:#010x} -> {want:#06x}", x.to_bits());
    }
}

#[test]
fn the_section_5_3_vector_is_one_rounding_not_two() {
    // P0 = 1.0, P1 = P2 = 1 + 8 ulp, I = J = 3/16: the exact value is
    // 1 + 3 ulp (0x3C03). The same weights through a rounded intermediate
    // land on 0x3C04, which is what the pair must not produce. The f32 value
    // the fixed function evaluates is exact here (all dyadic).
    let ulp = 2f32.powi(-10);
    let exact = 1.0 + 3.0 * ulp;
    assert_eq!(rne16(&magnitudes(), exact), 0x3C03);
    let stepped_mid = 1.0 + 3.5 * ulp;
    assert_eq!(rne16(&magnitudes(), stepped_mid), 0x3C04);
    assert_eq!(
        run(&one_pair(0, 0), [exact.to_bits(), 0, 0, 0]),
        [0x3C03; 4]
    );
}

#[test]
fn the_half_read_is_component_two_chan_plus_word() {
    // The RFC 0015 section 4 shape, once per channel: word 0 writes the low
    // half of the destination, word 1 (`op_sel[3]`) the high half, so one
    // dword per channel holds the channel's two halves.
    let mut words = Vec::new();
    for (chan, vd) in [(0, 3u32), (1, 5)] {
        words.extend(p1ll(vd, 0, chan, 0, 0));
        words.extend(p2h(vd, 0, chan, 0, 1, vd, false));
        words.extend(p1ll(vd + 1, 0, chan, 1, 0));
        words.extend(p2h(vd, 0, chan, 1, 1, vd + 1, true));
    }
    words.extend(exp_inst(0, 0x3, [3, 5, 0, 0], true));
    let module = fragment(&words, &half_row_0()).expect("emit");
    dump_module("fs_half_interp_four_halves", &module.words);
    let table = magnitudes();
    // Four values whose halves are all different and that need rounding.
    let comps = [
        1.0f32 + 3.0 * 2f32.powi(-10),
        -2.0 - 3.0 * 2f32.powi(-9),
        0.333_333_34,
        6.0e-8,
    ];
    let h = comps.map(|x| rne16(&table, x));
    assert!(h.iter().all(|&v| v != 0));
    let got = run(&module, comps.map(f32::to_bits));
    assert_eq!(got[0], h[0] | h[1] << 16, "channel x");
    assert_eq!(got[1], h[2] | h[3] << 16, "channel y");
}

#[test]
fn the_p2_keeps_the_half_it_does_not_write() {
    // v7 holds 0xAAAA_BBBB; the p2's destination is v7, not its source 2.
    let program = |high| {
        let mut words = vec![vop1(0x01, 7, 255), 0xAAAA_BBBB];
        words.extend(p1ll(4, 0, 0, 0, 0));
        words.extend(p2h(7, 0, 0, 0, 1, 4, high));
        words.extend(exp_inst(0, 0xF, [7, 7, 7, 7], true));
        fragment(&words, &half_row_0()).expect("emit")
    };
    let x = 1.5f32;
    assert_eq!(run(&program(false), [x.to_bits(); 4]), [0xAAAA_3E00; 4]);
    assert_eq!(run(&program(true), [x.to_bits(); 4]), [0x3E00_BBBB; 4]);
}

#[test]
fn a_p2_into_its_own_p1_register_keeps_a_zero_half() {
    // The recorded fidelity gap (RFC 0015 section 9.3): with `D == S2` the
    // other half is the placeholder's, 0, not the console's f32 intermediate.
    let build = |high| {
        let mut words = Vec::new();
        words.extend(p1ll(3, 0, 0, 0, 0));
        words.extend(p2h(3, 0, 0, 0, 1, 3, high));
        words.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
        fragment(&words, &half_row_0()).expect("emit")
    };
    let bits = 3.0f32.to_bits();
    assert_eq!(run(&build(false), [bits; 4]), [0x0000_4200; 4]);
    assert_eq!(run(&build(true), [bits; 4]), [0x4200_0000; 4]);
}

#[test]
fn a_pair_under_a_narrowed_exec_keeps_inactive_lanes() {
    // v2 = 0xAAAAAAAA; the pair runs only for lanes with fragment x > 0.5.
    let mut words = vec![
        vop1(0x01, 2, 255),
        0xAAAA_AAAA,
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec
        vopc(0x11, 240, 6),      // v_cmpx_lt_f32 0.5, v6
    ];
    words.extend(p1ll(2, 0, 0, 0, 0));
    words.extend(p2h(2, 0, 0, 0, 1, 2, false));
    words.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13]
    words.extend(exp_inst(0, 0xF, [2, 2, 2, 2], true));
    let module = fragment(&words, &half_row_0()).expect("emit");
    dump_module("fs_half_interp_narrow_exec", &module.words);
    let mut memory = std::collections::BTreeMap::new();
    let mut at = |x: f32| {
        let inputs = [
            (11, 15, [x.to_bits(), 0, 0, 0]),
            (30, 0, [2.0f32.to_bits(), 0, 0, 0]),
        ];
        eval_spirv_stage(&module.words, &[], &mut memory, &inputs)[&(30, 0)].clone()
    };
    assert_eq!(at(0.75), vec![0x4000; 4]);
    assert_eq!(at(0.25), vec![0xAAAA_AAAA; 4]);
}

fn has_decoration(module: &SpirvModule, dec: u32) -> bool {
    instructions(&module.words)
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&dec))
}

#[test]
fn the_barycentric_kind_picks_the_row_decoration() {
    let pair = |vi, vj| {
        let mut words = Vec::new();
        words.extend(p1ll(4, 0, 0, 0, vi));
        words.extend(p2h(4, 0, 0, 0, vj, 4, false));
        words.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
        fragment(&words, &half_row_0()).expect("emit")
    };
    let centre = pair(0, 1);
    assert!(!has_decoration(&centre, 13) && !has_decoration(&centre, 16));
    let linear = pair(2, 3);
    assert!(has_decoration(&linear, 13), "NoPerspective");
    assert!(has_decoration(&linear, 16), "Centroid");
}

#[test]
fn the_default_widths_are_the_existing_entry_point() {
    let mut words = vec![vintrp(0, 8, 0, 0, 0), vintrp(1, 8, 0, 0, 1)];
    words.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let root = RootBlock::layout(&[], false).expect("empty root");
    let io = io_of(&program);
    let plain = emit_fragment_root(&program, &io, &root, &[]).expect("plain");
    let with =
        emit_fragment_root_with(&program, &io, &root, &[], &ParamWidths::default()).expect("with");
    assert_eq!(plain.words, with.words);
}

#[test]
fn the_32_bit_pair_and_the_f16_pair_share_no_row() {
    // Row 0 is a half row read by f16 pairs, row 1 a 32-bit row read by an
    // f32 pair in the same module.
    let mut words = Vec::new();
    words.extend(p1ll(3, 0, 0, 0, 0));
    words.extend(p2h(3, 0, 0, 0, 1, 3, false));
    words.extend([vintrp(0, 8, 1, 0, 0), vintrp(1, 8, 1, 0, 1)]);
    words.extend(exp_inst(0, 0xF, [3, 8, 3, 8], true));
    let module = fragment(&words, &half_row_0()).expect("emit");
    let mut memory = std::collections::BTreeMap::new();
    let inputs = [
        (30, 0, [2.0f32.to_bits(), 0, 0, 0]),
        (30, 1, [0.25f32.to_bits(), 0, 0, 0]),
    ];
    let outs = eval_spirv_stage(&module.words, &[], &mut memory, &inputs);
    assert_eq!(
        outs[&(30, 0)],
        vec![0x4000, 0.25f32.to_bits(), 0x4000, 0.25f32.to_bits()]
    );
}

#[test]
fn a_pair_through_a_phi_of_p1_values_is_paired() {
    // Both arms of a uniform branch run the same p1; the p2 completes the phi.
    let words = [
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF84_0003, // s_cbranch_scc0 +3 -> else
        p1ll(8, 0, 0, 0, 0)[0],
        p1ll(8, 0, 0, 0, 0)[1],
        0xBF82_0002, // s_branch +2 -> join
        p1ll(8, 0, 0, 0, 0)[0],
        p1ll(8, 0, 0, 0, 0)[1],
        p2h(8, 0, 0, 0, 1, 8, false)[0],
        p2h(8, 0, 0, 0, 1, 8, false)[1],
        exp_inst(0, 0xF, [8, 8, 8, 8], true)[0],
        exp_inst(0, 0xF, [8, 8, 8, 8], true)[1],
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0, SgprBinding::Constant { field: 0, dword: 0 })];
    let module =
        emit_fragment_root_with(&program, &io_of(&program), &root, &bindings, &half_row_0())
            .expect("emit");
    dump_module("fs_half_interp_phi", &module.words);
    let mut memory = std::collections::BTreeMap::new();
    for s0 in [0, 1] {
        let outs = eval_spirv_stage(
            &module.words,
            &[s0],
            &mut memory,
            &[(30, 0, [1.5f32.to_bits(), 0, 0, 0])],
        );
        assert_eq!(outs[&(30, 0)], vec![0x3E00; 4], "s0 = {s0}");
    }
}

#[test]
fn an_unpaired_p1_after_a_phi_is_refused() {
    // One arm's p1 is read by an export, not by a p2.
    let mut words = vec![
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF84_0003, // s_cbranch_scc0 +3 -> else
        p1ll(8, 0, 0, 0, 0)[0],
        p1ll(8, 0, 0, 0, 0)[1],
        0xBF82_0001, // s_branch +1 -> join
        vop1(0x01, 8, 240),
    ];
    words.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0, SgprBinding::Constant { field: 0, dword: 0 })];
    assert_eq!(
        refusal(emit_fragment_root_with(
            &program,
            &io_of(&program),
            &root,
            &bindings,
            &half_row_0()
        )),
        "unpaired interp p1"
    );
}

#[test]
fn the_kept_half_follows_a_destination_that_arrives_through_a_phi() {
    // v7 is one of two literals by a uniform branch; the p2 after the join
    // writes the high half of it and keeps the low half of whichever arrived.
    let words = [
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF84_0003, // s_cbranch_scc0 +3 -> else
        vop1(0x01, 7, 255),
        0x1111_1111,
        0xBF82_0002, // s_branch +2 -> join
        vop1(0x01, 7, 255),
        0x2222_2222,
        p1ll(4, 0, 0, 0, 0)[0],
        p1ll(4, 0, 0, 0, 0)[1],
        p2h(7, 0, 0, 0, 1, 4, true)[0],
        p2h(7, 0, 0, 0, 1, 4, true)[1],
        exp_inst(0, 0xF, [7, 7, 7, 7], true)[0],
        exp_inst(0, 0xF, [7, 7, 7, 7], true)[1],
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0, SgprBinding::Constant { field: 0, dword: 0 })];
    let module =
        emit_fragment_root_with(&program, &io_of(&program), &root, &bindings, &half_row_0())
            .expect("emit");
    dump_module("fs_half_interp_phi_destination", &module.words);
    let mut memory = std::collections::BTreeMap::new();
    for (s0, kept) in [(0, 0x1111), (1, 0x2222)] {
        let outs = eval_spirv_stage(
            &module.words,
            &[s0],
            &mut memory,
            &[(30, 0, [2.0f32.to_bits(), 0, 0, 0])],
        );
        assert_eq!(outs[&(30, 0)], vec![0x4000_0000 | kept; 4], "s0 = {s0}");
    }
}

#[test]
fn a_destination_that_was_never_written_is_refused() {
    // The p2 keeps half of v9, which nothing wrote: there is no value to keep.
    // v9 is declared a barycentric so the #351 undeclared-input rule exempts
    // it (a declared barycentric is governed by the interpolation lowering);
    // the translator never loads a barycentric VGPR, so the kept half still
    // has no defined value and the refusal below is the one that fires.
    let mut words = p1ll(4, 0, 0, 0, 0).to_vec();
    words.extend(p2h(9, 0, 0, 0, 1, 4, true));
    words.extend(exp_inst(0, 0xF, [9, 9, 9, 9], true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let mut io = io_of(&program);
    io.inputs.push((
        input_of(&program, Reg::V(9)),
        Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index: 0,
        },
    ));
    let root = RootBlock::layout(&[], false).expect("empty root");
    let err = emit_fragment_root_with(&program, &io, &root, &[], &half_row_0()).unwrap_err();
    match err {
        ShaderError::Unsupported { what, .. } => assert_eq!(what, "old value is not defined"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn a_p2_kept_half_of_a_barycentric_input_is_refused_under_exec() {
    // #351 round 2: the p2 keeps a half of v9, a declared barycentric input
    // nothing wrote. Without EXEC the emission-time refusal in
    // `a_destination_that_was_never_written_is_refused` fires; with EXEC
    // (keeps_old) the entry block would define v9 as OpUndef and the kept
    // half would export that undefined value, so the p2 itself refuses.
    // v0/v1/v9 are barycentrics, v3 is the position's y for the compare.
    let refusal_at = |words: Vec<u32>| {
        let mut words = words;
        words.push(S_ENDPGM);
        let program = build(&words, false);
        let bary = |index| Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index,
        };
        let io = Io {
            inputs: vec![
                (input_of(&program, Reg::V(0)), bary(0)),
                (input_of(&program, Reg::V(1)), bary(1)),
                (input_of(&program, Reg::V(9)), bary(0)),
                (input_of(&program, Reg::V(3)), Input::Position(1)),
            ],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let root = RootBlock::layout(&[], false).expect("empty root");
        match emit_fragment_root_with(&program, &io, &root, &[], &half_row_0()) {
            Err(ShaderError::Unsupported { offset, what }) => (offset, what),
            other => panic!("expected Unsupported(old value is not defined), got {other:?}"),
        }
    };

    // Compare after the p2 (the reviewer's counterexample).
    let mut after = p1ll(4, 0, 0, 0, 0).to_vec();
    after.extend(p2h(9, 0, 0, 0, 1, 4, true));
    after.push(vop1(0x01, 2, 240)); // v_mov_b32 v2, 0.5
    after.push(vopc(0x11, 240, 3)); // v_cmpx_lt_f32 0.5, v3
    after.extend(exp_inst(0, 0xF, [9, 9, 9, 9], true));
    assert_eq!(refusal_at(after), (8, "old value is not defined"));

    // Compare before the p1: the p1's placeholder then carries v4's
    // undefined input in the narrowed lanes (the pair-exec rule also bars a
    // compare between p1 and p2). No hardware count is supplied, so the
    // gate is inert and the refusal is the p2 kept-half one at emission.
    let mut before = vec![vopc(0x11, 240, 3)];
    before.extend(p1ll(4, 0, 0, 0, 0));
    before.extend(p2h(9, 0, 0, 0, 1, 4, true));
    before.extend(exp_inst(0, 0xF, [9, 9, 9, 9], true));
    assert_eq!(refusal_at(before), (12, "old value is not defined"));
}

#[test]
fn a_p2_kept_half_of_a_derived_barycentric_value_is_refused() {
    // #351 round 3: the p2's old destination need not be the input itself;
    // a value derived from it (a narrowed-EXEC write, an all-active SDWA
    // preserve, a phi) carries the undefined kept lanes into the p2 result.
    let refusal_at = |words: Vec<u32>,
                      root: &RootBlock,
                      bindings: &[(u8, SgprBinding)],
                      widths: &ParamWidths|
     -> (usize, &'static str) {
        let mut words = words;
        words.push(S_ENDPGM);
        let program = build(&words, false);
        let bary = |index| Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index,
        };
        let mut inputs = Vec::new();
        for (reg, input) in [
            (0, bary(0)),
            (1, bary(1)),
            (9, bary(0)),
            (3, Input::Position(1)),
        ] {
            if let Some((_, value)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
                inputs.push((*value, input));
            }
        }
        let io = Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        match emit_fragment_root_with(&program, &io, root, bindings, widths) {
            Err(ShaderError::Unsupported { offset, what }) => (offset, what),
            other => panic!("expected a refusal, got {other:?}"),
        }
    };
    let empty_root = RootBlock::layout(&[], false).expect("empty root");

    // The reviewer's counterexample: under a narrowed EXEC, v_mov writes
    // v9 (OpSelect(narrow, 0.5, OpUndef)); the p2 then keeps half of it.
    let counter = vec![
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 3),
        vop1(0x01, 9, 240),
        sop1(0x04, EXEC_LO, 12),
    ]
    .into_iter()
    .chain(p1ll(4, 0, 0, 0, 0))
    .chain(p2h(9, 0, 0, 0, 1, 4, true))
    .chain(exp_inst(0, 0xF, [9, 9, 9, 9], true))
    .collect();
    assert_eq!(
        refusal_at(counter, &empty_root, &[], &half_row_0()),
        (32, "raw barycentric read")
    );

    // All-active SDWA preserve of WORD_0 into v9, then p2 writes the low
    // half so it keeps the preserved high half (`bary(0).hi`) in every lane.
    let sdwa = vec![0x0612_06F9, 0x0606_1403]
        .into_iter()
        .chain(p1ll(4, 0, 0, 0, 0))
        .chain(p2h(9, 0, 0, 0, 1, 4, false))
        .chain(exp_inst(0, 0xF, [9, 9, 9, 9], true))
        .collect();
    assert_eq!(
        refusal_at(sdwa, &empty_root, &[], &half_row_0()),
        (24, "raw barycentric read")
    );

    // A phi of the barycentric input (else arm) and a written 1.0 (then
    // arm) reaches the p2's old destination.
    let phi_root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let phi_bindings = [(0u8, SgprBinding::Constant { field: 0, dword: 0 })];
    let phi = vec![
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF84_0002, // s_cbranch_scc0 +2 -> join
        vop1(0x01, 9, 255),
        1.0f32.to_bits(),
    ]
    .into_iter()
    .chain(p1ll(4, 0, 0, 0, 0))
    .chain(p2h(9, 0, 0, 0, 1, 4, true))
    .chain(exp_inst(0, 0xF, [9, 9, 9, 9], true))
    .collect();
    assert_eq!(
        refusal_at(phi, &phi_root, &phi_bindings, &half_row_0()),
        (32, "raw barycentric read")
    );

    // A p1 result written under a narrowed EXEC over v4's undefined input
    // can now propagate across a matching narrowed-EXEC `v_mov_b32 v9, v4`
    // copy, and `v9` keeps its `bary(0)` input on inactive lanes so the
    // `exp` read is still refused as "raw barycentric read".
    let narrowed_p1 = vec![
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 3),
        p1ll(4, 0, 0, 0, 0)[0],
        p1ll(4, 0, 0, 0, 0)[1],
        vop1(0x01, 9, 256 + 4),
    ]
    .into_iter()
    .chain(p2h(9, 0, 0, 0, 1, 4, true))
    .chain(exp_inst(0, 0xF, [9, 9, 9, 9], true))
    .collect();
    assert_eq!(
        refusal_at(
            narrowed_p1,
            &empty_root,
            &[],
            &half_row_0().with_hardware_vgprs(6)
        ),
        (28, "raw barycentric read")
    );
}

fn pair_words(edit: impl Fn(&mut [u32; 2], &mut [u32; 2])) -> Vec<u32> {
    let (mut a, mut b) = (p1ll(4, 0, 0, 0, 0), p2h(4, 0, 0, 0, 1, 4, false));
    edit(&mut a, &mut b);
    let mut words = a.to_vec();
    words.extend(b);
    words.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
    words
}

#[test]
fn f16_interpolation_refuses_a_32_bit_row_and_the_32_bit_forms_a_half_row() {
    let words = pair_words(|_, _| {});
    assert_eq!(
        refusal(fragment(&words, &ParamWidths::default())),
        "interp f16 on a 32-bit row"
    );
    // Only the pair's own row counts.
    assert_eq!(
        refusal(fragment(&words, &ParamWidths::with_half_rows([1]))),
        "interp f16 on a 32-bit row"
    );
    let mut f32_pair = vec![vintrp(0, 8, 0, 0, 0), vintrp(1, 8, 0, 0, 1)];
    f32_pair.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    assert_eq!(
        refusal(fragment(&f32_pair, &half_row_0())),
        "interp f32 on a 16-bit row"
    );
    let mut flat = vec![vintrp(2, 8, 0, 0, 2)];
    flat.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    let flat_half =
        fragment(&flat, &half_row_0()).expect("flat read of a 16-bit row (RFC 0015 F3)");
    dump_module("fs_half_interp_flat_mov", &flat_half.words);
    for (lo, hi) in [
        (0x0001u32, 0x7BFFu32),
        (0xFBFF, 0x03FF),
        (0x0000, 0x8000),
        (0x7C00, 0xFC00),
        (0x3C00, 0xC000),
    ] {
        let got = run(
            &flat_half,
            [
                super::half_export::widen(lo),
                super::half_export::widen(hi),
                0,
                0,
            ],
        );
        assert_eq!(got, vec![lo | (hi << 16); 4], "flat mov ({lo:#x}, {hi:#x})");
    }
    // A flat read of a 32-bit row next to a half row is unaffected.
    flat[0] = vintrp(2, 8, 1, 0, 2);
    fragment(&flat, &half_row_0()).expect("flat read of a 32-bit row");
}

#[test]
fn flat_half_mov_handles_per_vertex_and_preserves_round_mode_refusal() {
    // Word-for-word mirror of `compile_flat_half_fragment` in `gfxstage/f16io.rs`.
    let mut demo_words = vec![
        vintrp(2, 0, 0, 0, 2), // attr0.x -> [0x0001, 0x7BFF]
        vintrp(2, 1, 0, 1, 2), // attr0.y -> [0xFBFF, 0x03FF]
        vintrp(2, 2, 2, 0, 2), // attr2.x -> [0x7C00, 0xFC00]
        vintrp(2, 3, 2, 1, 2), // attr2.y -> [0x8000, 0x3C00]
        vintrp(2, 4, 3, 0, 2), // attr3.x..w -> 32-bit [0.5, 1.0, 2.0, 4.0]
        vintrp(2, 5, 3, 1, 2),
        vintrp(2, 6, 3, 2, 2),
        vintrp(2, 7, 3, 3, 2),
    ];
    let mut mrt0 = exp_inst(0, 0xF, [0, 1, 0, 0], false);
    mrt0[0] |= 1 << 10; // compr
    let mut mrt1 = exp_inst(1, 0xF, [2, 3, 0, 0], false);
    mrt1[0] |= 1 << 10; // compr
    demo_words.extend(mrt0);
    demo_words.extend(mrt1);
    demo_words.extend(exp_inst(2, 0xF, [4, 5, 6, 7], true));
    let widths = ParamWidths::with_half_rows([0, 1, 2]);
    let demo_mod = fragment(&demo_words, &widths).expect("flat half mov demo");
    dump_module("fs_gfxstage_f16io_flat_mov", &demo_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &demo_mod.words,
        &[],
        &mut mem,
        &[
            (
                30,
                0,
                [0x0001u32, 0x7BFF, 0xFBFF, 0x03FF].map(super::half_export::widen),
            ),
            (
                30,
                2,
                [0x7C00u32, 0xFC00, 0x8000, 0x3C00].map(super::half_export::widen),
            ),
            (30, 3, [0.5f32, 1.0, 2.0, 4.0].map(f32::to_bits)),
        ],
    );
    assert_eq!(
        outs[&(30, 0)],
        [0x0001u32, 0x7BFF, 0xFBFF, 0x03FF].map(super::half_export::widen).to_vec()
    );
    assert_eq!(
        outs[&(30, 1)],
        [0x7C00u32, 0xFC00, 0x8000, 0x3C00].map(super::half_export::widen).to_vec()
    );
    assert_eq!(
        outs[&(30, 2)],
        [0.5f32, 1.0, 2.0, 4.0].map(f32::to_bits).to_vec()
    );

    // PerVertexKHR-promoted 16-bit row with `v_interp_mov_f32 p0`: loads vertex 0
    // components `(base, base + 1)` and repacks `(lo, hi)` accurately.
    let mut pv_words = Vec::new();
    pv_words.extend(p1ll(4, 0, 0, 0, 0)); // unpaired p1 promotes Loc 0 to PerVertexKHR
    pv_words.push(vintrp(2, 8, 0, 1, 2)); // v_interp_mov_f32 v8, p0, attr0.y (chan 1 -> base 2)
    pv_words.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    let pv_widths = half_row_0().with_raw_barycentrics(true);
    let pv_mod = fragment(&pv_words, &pv_widths).expect("PerVertexKHR flat half mov");
    dump_module("fs_half_mov_per_vertex", &pv_mod.words);
    let mut pv_mem = std::collections::BTreeMap::new();
    let pv_out = eval_spirv_stage(
        &pv_mod.words,
        &[],
        &mut pv_mem,
        &[
            (
                11,
                5286,
                [0.5f32.to_bits(), 0.25f32.to_bits(), 0.25f32.to_bits(), 0],
            ),
            (
                30,
                0,
                [
                    0,
                    0,
                    super::half_export::widen(0x0001),
                    super::half_export::widen(0xFBFF),
                ],
            ),
            (30, 0, [0; 4]),
            (30, 0, [0; 4]),
        ],
    );
    assert_eq!(pv_out[&(30, 0)], vec![0xFBFF_0001; 4]);

    // `uses_half_mov` must NOT relax `s_round_mode` / `s_denorm_mode` policy.
    let mut rtz_words = vec![0xBFA4_0003, vintrp(2, 8, 0, 0, 2)]; // s_round_mode 3 (RTZ)
    rtz_words.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    assert_eq!(
        refusal(fragment(&rtz_words, &half_row_0())),
        "s_round_mode"
    );
    let mut denorm_words = vec![0xBFA5_0000, vintrp(2, 8, 0, 0, 2)]; // s_denorm_mode 0
    denorm_words.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    assert_eq!(
        refusal(fragment(&denorm_words, &half_row_0())),
        "s_denorm_mode"
    );

    // Non-p0 `v_interp_mov_f32` on a 16-bit row keeps `"interp mov vertex"`.
    let mut p10_words = vec![vintrp(2, 8, 0, 0, 0)];
    p10_words.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    assert_eq!(
        refusal(fragment(&p10_words, &pv_widths)),
        "interp mov vertex"
    );
}

#[test]
fn f16_interpolation_refuses_what_it_cannot_carry() {
    let with = |words: Vec<u32>| refusal(fragment(&words, &half_row_0()));
    for chan in [2, 3] {
        let mut words = Vec::new();
        words.extend(p1ll(4, 0, chan, 0, 0));
        words.extend(p2h(4, 0, chan, 0, 1, 4, false));
        words.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
        assert_eq!(with(words), "interp f16 channel", "chan {chan}");
    }
    let mut lv = p1lv(4, 0, 0, 5).to_vec();
    lv.extend(p2h(4, 0, 0, 0, 1, 4, false));
    lv.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
    assert_eq!(with(lv), "interp p1lv");
    // Each modifier bit of each opcode, and op_sel[3] on the p1 (its result
    // is a whole f32 dword).
    type Edit = fn(&mut [u32; 2]);
    let modifiers: [(&str, Edit); 8] = [
        ("neg", |w| w[1] |= 1 << 29),
        ("neg src2", |w| w[1] |= 1 << 31),
        ("abs", |w| w[0] |= 1 << 8),
        ("clamp", |w| w[0] |= 1 << 15),
        ("omod", |w| w[1] |= 1 << 27),
        ("op_sel[0]", |w| w[0] |= 1 << 11),
        ("op_sel[1]", |w| w[0] |= 1 << 12),
        ("op_sel[2]", |w| w[0] |= 1 << 13),
    ];
    for (name, edit) in modifiers {
        assert_eq!(
            with(pair_words(|a, _| edit(a))),
            "interp f16 modifier",
            "p1 {name}"
        );
        assert_eq!(
            with(pair_words(|_, b| edit(b))),
            "interp f16 modifier",
            "p2 {name}"
        );
    }
    assert_eq!(
        with(pair_words(|a, _| a[0] |= 1 << 14)),
        "interp f16 modifier",
        "p1 op_sel[3]"
    );
    // op_sel[3] is the p2's half and is accepted.
    fragment(&pair_words(|_, b| b[0] |= 1 << 14), &half_row_0()).expect("op_sel[3]");
}

#[test]
fn a_pair_must_agree_with_its_p1() {
    let with = |words: Vec<u32>| refusal(fragment(&words, &half_row_0()));
    let widths_both = ParamWidths::with_half_rows([0, 1]);
    let pair = |edit: &dyn Fn(&mut [u32; 2], &mut [u32; 2])| pair_words(|a, b| edit(a, b));
    // attr_word, attr_chan and the row must match.
    assert_eq!(
        with(pair(&|_, b| b[1] |= 1 << 8)),
        "interp attribute mismatch"
    );
    assert_eq!(
        with(pair(&|_, b| b[1] |= 1 << 6)),
        "interp attribute mismatch"
    );
    assert_eq!(
        refusal(fragment(&pair(&|_, b| b[1] += 1), &widths_both)),
        "interp attribute mismatch"
    );
    // I and J must be one kind's pair: v0 with the linear centroid's J (v3).
    assert_eq!(
        with(pair(&|_, b| b[1] = (b[1] & !(0x1FF << 9)) | (256 + 3) << 9)),
        "interp barycentric mismatch"
    );
    // The p2's J is a barycentric index 1 and its I operand index 0.
    assert_eq!(
        with(pair(&|_, b| b[1] = (b[1] & !(0x1FF << 9)) | 256 << 9)),
        "interp p2 barycentric"
    );
}

#[test]
fn a_p2_needs_an_f16_p1_in_its_source_2() {
    let with = |words: Vec<u32>| refusal(fragment(&words, &half_row_0()));
    // Source 2 is an ordinary register, not a p1 result.
    let mut words = vec![vop1(0x01, 5, 240)];
    words.extend(p2h(4, 0, 0, 0, 1, 5, false));
    words.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
    assert_eq!(with(words), "unpaired interp p2");
    // Source 2 is a 32-bit pair's p1, on a 32-bit row next to the half row.
    let mut words = vec![vintrp(0, 5, 1, 0, 0)];
    words.extend(p2h(4, 0, 0, 0, 1, 5, false));
    words.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
    assert_eq!(with(words), "unpaired interp p2");
    // An f32 p2 completing an f16 p1.
    let mut words = p1ll(5, 0, 0, 0, 0).to_vec();
    words.push(vintrp(1, 5, 1, 0, 1));
    words.extend(exp_inst(0, 0xF, [5, 5, 5, 5], true));
    assert_eq!(with(words), "unpaired interp p2");
    // A p1 that nothing completes but an export reads.
    let mut words = p1ll(4, 0, 0, 0, 0).to_vec();
    words.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
    assert_eq!(with(words), "unpaired interp p1");
    // A p1 read by something else as well as its p2.
    let mut words = p1ll(4, 0, 0, 0, 0).to_vec();
    words.extend(exp_inst(1, 0xF, [4, 4, 4, 4], false));
    words.extend(p2h(5, 0, 0, 0, 1, 4, false));
    words.extend(exp_inst(0, 0xF, [5, 5, 5, 5], true));
    assert_eq!(with(words), "unpaired interp p1");
}

#[test]
fn a_pair_split_by_an_exec_change_is_refused() {
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),
        vop1(0x01, 2, 242),
        vopc(0x11, 240, 2),
    ];
    words.extend(p1ll(8, 0, 0, 0, 0));
    words.push(sop1(0x04, EXEC_LO, 12));
    words.extend(p2h(8, 0, 0, 0, 1, 8, false));
    assert_eq!(
        refusal(fragment(&words, &half_row_0())),
        "interp pair exec mismatch"
    );
}

#[test]
fn only_the_default_modes_are_accepted_next_to_an_interpolation() {
    // The translator assumes every precision rounds to nearest even
    // (`s_round_mode 0`) and allows denormals (`s_denorm_mode 0xF`).
    let round = |imm: u32| 0xBFA4_0000 | imm;
    let denorm = |imm: u32| 0xBFA5_0000 | imm;
    let with_mode = |mode: u32, before: bool| {
        let mut words = pair_words(|_, _| {});
        if before {
            words.insert(0, mode);
        } else {
            words.push(mode);
        }
        fragment(&words, &half_row_0())
    };
    for before in [true, false] {
        // Half precision not nearest even (bits [3:2]: +inf, -inf, zero),
        // and single precision not nearest even (bits [1:0]).
        for imm in [0x4, 0x8, 0xC, 0xF, 0x1, 0x3] {
            assert_eq!(
                refusal(with_mode(round(imm), before)),
                "interp f16 round mode",
                "round {imm:#x}"
            );
        }
        // Denormals flushed for the half precision (bits [3:2] not 3), or
        // for the single precision.
        for imm in [0x0, 0x4, 0x8, 0x3, 0xC] {
            assert_eq!(
                refusal(with_mode(denorm(imm), before)),
                "interp f16 round mode",
                "denorm {imm:#x}"
            );
        }
        with_mode(round(0x0), before).expect("default round mode");
        with_mode(denorm(0xF), before).expect("default denorm mode");
    }
    // Without an f16 interpolation both stay refused by their own names, as
    // before this slice.
    for (mode, name) in [(round(0), "s_round_mode"), (denorm(0xF), "s_denorm_mode")] {
        let mut words = vec![mode, vintrp(0, 8, 1, 0, 0), vintrp(1, 8, 1, 0, 1)];
        words.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
        assert_eq!(refusal(fragment(&words, &half_row_0())), name);
    }
}

#[test]
fn a_vertex_stage_refuses_an_f16_interpolation() {
    let mut words = pair_words(|_, _| {});
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let root = RootBlock::layout(&[], false).expect("empty root");
    let result = emit_vertex_root_with(
        &program,
        &no_io(),
        &root,
        &[],
        VertexOptions::default(),
        &half_row_0(),
    );
    assert_eq!(refusal(result), "interp in non-fragment stage");
}

/// The vertex export of F1 feeds the pair of F2: a half row written by a
/// compressed export and read back through the f16 pair round-trips every
/// finite half exactly, since the widening and the one rounding are inverse.
#[test]
fn an_exported_half_survives_the_interpolation_round_trip() {
    let table = magnitudes();
    let module = one_pair(0, 0);
    for h in (0..0x7C00u32)
        .step_by(5)
        .chain([0x7BFF, 0x0001, 0x03FF, 0x0400])
    {
        for sign in [0, 0x8000] {
            let half = h | sign;
            let magnitude = table[h as usize] as f32;
            let value = if sign == 0 { magnitude } else { -magnitude };
            assert_eq!(
                run(&module, [value.to_bits(), 0, 0, 0]),
                vec![half; 4],
                "half {half:#06x}"
            );
        }
    }
}

/// `gfxstage --f16io`'s F2 pair, word for word (`bin/gfxstage/f16interp.rs`;
/// change both): the vertex program passes a packed half row through a
/// compressed export, the pixel program reads it with four pairs and writes
/// the two result dwords and two kept-half dwords with compressed exports.
#[test]
fn the_demo_pair_reproduces_the_oracle_at_every_pixel_of_the_triangle() {
    let vertex_halves: [(u32, u32); 4] = [
        (0x3C00, 0x3C08),
        (0x3555, 0x3555),
        (0x3C00, 0x3C02),
        (0xC000, 0xC008),
    ];
    let widen = |h: u32| -> f32 {
        let m = magnitudes()[(h & 0x7FFF) as usize] as f32;
        if h & 0x8000 != 0 { -m } else { m }
    };
    // The vertex program: v0, v1 position, v2, v3 the packed halves.
    let mut vs = vec![vop1(0x01, 4, 128), vop1(0x01, 5, 242)];
    vs.extend(exp_inst_c(32, 0xF, [2, 3, 0, 0], true, false));
    vs.extend(exp_inst_c(12, 0xF, [0, 1, 4, 5], false, true));
    vs.push(S_ENDPGM);
    let vprogram = build(&vs, false);
    let input = |reg| input_of(&vprogram, Reg::V(reg));
    let vio = Io {
        inputs: vec![
            (input(0), Input::Attribute { row: 0, channel: 0 }),
            (input(1), Input::Attribute { row: 0, channel: 1 }),
            (input(2), Input::Attribute { row: 1, channel: 0 }),
            (input(3), Input::Attribute { row: 1, channel: 1 }),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).expect("empty root");
    let vertex = emit_vertex_root_with(
        &vprogram,
        &vio,
        &root,
        &[],
        VertexOptions::default(),
        &half_row_0(),
    )
    .expect("vertex");
    let pack = |sel: fn(&(u32, u32)) -> u32| {
        let h = vertex_halves.map(|v| sel(&v));
        [h[0] | h[1] << 16, h[2] | h[3] << 16]
    };
    let mut memory = std::collections::BTreeMap::new();
    for (corner, packed) in [(0, pack(|v| v.0)), (1, pack(|v| v.1))] {
        let attributes = [(30, 0, [0, 0, 0, 0]), (30, 1, [packed[0], packed[1], 0, 0])];
        let outs = eval_spirv_stage(&vertex.words, &[], &mut memory, &attributes);
        let want: Vec<u32> = vertex_halves
            .iter()
            .map(|v| widen(if corner == 0 { v.0 } else { v.1 }).to_bits())
            .collect();
        assert_eq!(outs[&(30, 0)], want, "vertex row, corner {corner}");
    }

    // The pixel program.
    let mut w = Vec::new();
    for (chan, d, p1) in [(0, 3, 4), (1, 5, 6)] {
        w.extend(p1ll(d, 0, chan, 0, 0));
        w.extend(p2h(d, 0, chan, 0, 1, d, false));
        w.extend(p1ll(p1, 0, chan, 1, 0));
        w.extend(p2h(d, 0, chan, 1, 1, p1, true));
    }
    w.extend(exp_inst_c(0, 0xF, [3, 5, 0, 0], true, false));
    w.extend([
        vop1(0x01, 10, 255),
        0x4400 << 16,
        vop1(0x01, 11, 255),
        0x4400,
    ]);
    w.extend(p1ll(7, 0, 0, 0, 0));
    w.extend(p2h(10, 0, 0, 0, 1, 7, false));
    w.extend(p1ll(8, 0, 0, 1, 0));
    w.extend(p2h(11, 0, 0, 1, 1, 8, true));
    w.extend(exp_inst_c(1, 0xF, [10, 11, 0, 0], true, true));
    let fragment = fragment(&w, &half_row_0()).expect("fragment");
    dump_module("fs_half_interp_demo", &fragment.words);
    let table = magnitudes();
    let value = |h: u32| {
        let m = table[(h & 0x7FFF) as usize];
        if h & 0x8000 != 0 { -m } else { m }
    };
    for y in 0..8u32 {
        for x in 0..7 - y {
            // The f32 the fixed function evaluates for P0 + (i + j)(P1 - P0).
            let (i, j) = ((f64::from(x) + 0.5) / 8.0, (f64::from(y) + 0.5) / 8.0);
            let comps = vertex_halves
                .map(|(p0, p1)| (value(p0) + (i + j) * (value(p1) - value(p0))) as f32);
            let want: Vec<u32> = comps.iter().map(|&c| rne16(&table, c)).collect();
            let inputs = [(30, 0, comps.map(f32::to_bits))];
            let outs = eval_spirv_stage(&fragment.words, &[], &mut memory, &inputs);
            let as_f32 = |h: u32| widen(h).to_bits();
            let first: Vec<u32> = want.iter().map(|&h| as_f32(h)).collect();
            assert_eq!(outs[&(30, 0)], first, "mrt0 at ({x},{y})");
            let kept = vec![
                as_f32(want[0]),
                as_f32(0x4400),
                as_f32(0x4400),
                as_f32(want[1]),
            ];
            assert_eq!(outs[&(30, 1)], kept, "mrt1 at ({x},{y})");
            if (x, y) == (1, 1) {
                assert_eq!(want, [0x3C03, 0x3555, 0x3C01, 0xC003], "section 12.2");
            }
        }
    }
}

fn exp_inst_c(target: u32, en: u32, v: [u32; 4], compr: bool, done: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((done as u32) << 11) | ((compr as u32) << 10) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn hwreg(id: u32, offset: u32, size: u32) -> u32 {
    id | (offset << 6) | ((size - 1) << 11)
}

const fn setreg_mode_imm(value: u32) -> [u32; 2] {
    [0xBA80_0000 | hwreg(1, 2, 2), value]
}

const fn setreg_mode_b32(sgpr: u32) -> u32 {
    0xB980_0000 | (sgpr << 16) | hwreg(1, 2, 2)
}

fn mov_s_lit(w: &mut Vec<u32>, sgpr: u32, value: u32) {
    w.extend([0xBE80_0000 | (sgpr << 16) | (3 << 8) | 0xFF, value]);
}

/// IEEE round toward zero of `x` to binary16 from the magnitude table,
/// clamping finite overflow above 65504 to `±0x7BFF` (RDNA2 ISA §3.5),
/// preserving `±0x7C00` for infinity, and canonical `0x7E00` for NaN.
fn rtz16(table: &[f64], x: f32) -> u32 {
    if x.is_nan() {
        return 0x7E00;
    }
    let sign = (x.to_bits() >> 31) << 15;
    let m = f64::from(x.abs());
    if m.is_infinite() {
        return sign | 0x7C00;
    }
    // `table.partition_point(|&v| v <= m) - 1` is the largest representable
    // magnitude `<= m`, which caps at `0x7BFF` (65504.0) for any larger finite
    // value including 65520.0 and >= 65536.0.
    let below = table.partition_point(|&v| v <= m) - 1;
    sign | (below as u32)
}

#[test]
fn the_p2_under_tracked_rtz_rounds_toward_zero() {
    let mut words = Vec::new();
    words.extend(setreg_mode_imm(3)); // MODE.FP_ROUND[3:2] = RTZ
    words.extend(p1ll(3, 0, 0, 0, 0));
    words.extend(p2h(3, 0, 0, 0, 1, 3, false));
    words.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
    let module = fragment(&words, &half_row_0()).expect("emit");
    dump_module("fs_half_interp_rtz", &module.words);
    let table = magnitudes();
    let mut vectors: Vec<f32> = vec![
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        65504.0,
        65519.996,
        65520.0,
        65520.004,
        -65520.0,
        65536.0,
        -65536.0,
        3.0e38,
        -3.0e38,
        1.0e-45,
        -1.0e-45,
        f32::from_bits(0x3F80_3000), // 1.0 + 1.5 ulp: RNE 0x3C02, RTZ 0x3C01
        f32::from_bits(0xBF80_3000), // -(1.0 + 1.5 ulp): RNE 0xBC02, RTZ 0xBC01
        f32::from_bits(0x3F80_1800), // 1.0 + 0.75 ulp: RNE 0x3C01, RTZ 0x3C00
        f32::from_bits(0xBF80_1800), // -(1.0 + 0.75 ulp): RNE 0xBC01, RTZ 0xBC00
        f32::from_bits(0xBF7F_E000), // -(1.0 - 0.5*2^-11): RNE 0xBC00, RTZ 0xBBFF
        f32::from_bits(0x387F_F000), // largest subnormal + 0.5 ulp: RNE 0x0400, RTZ 0x03FF
        f32::from_bits(0xB87F_F000), // negative largest subnormal - 0.5 ulp: RNE 0x8400, RTZ 0x83FF
        f32::from_bits(0x33C0_0000), // 1.5 * 2^-24: RNE 0x0002, RTZ 0x0001
        f32::from_bits(0xB3C0_0000), // -1.5 * 2^-24: RNE 0x8002, RTZ 0x8001
        2f32.powi(-25),
        -2f32.powi(-25),
        2f32.powi(-24),
        -2f32.powi(-24),
        2f32.powi(-14),
    ];
    for h in (0..0x7BFFu32).step_by(17).chain([0x3BFF, 0x3C00, 0x7BFE]) {
        let (lo, hi) = (table[h as usize], table[h as usize + 1]);
        let mid = ((lo + hi) / 2.0) as f32;
        for x in [lo as f32, hi as f32, mid] {
            vectors.push(x);
            vectors.push(f32::from_bits(x.to_bits().wrapping_add(1)));
            vectors.push(f32::from_bits(x.to_bits().wrapping_sub(1)));
            vectors.push(-x);
        }
    }
    let mut state = 0x1357_9BDFu32;
    for _ in 0..4000 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        vectors.push(f32::from_bits(state));
    }
    vectors.extend([0x7FC0_0000, 0xFFC0_0001, 0x7F80_0001, 0xFFFF_FFFF].map(f32::from_bits));
    for x in vectors {
        let want = rtz16(&table, x);
        let got = run(&module, [x.to_bits(), 0, 0, 0]);
        assert_eq!(got, vec![want; 4], "{:#010x} -> {want:#06x}", x.to_bits());
    }
}

#[test]
fn switching_rtz_to_rne_in_one_shader_uses_each_sites_tracked_mode() {
    // Same interpolant (attr0.x word 0) read first under RTZ (into v3.lo) and
    // then under RNE (into v3.hi), plus a second shader setting RTZ via
    // s_setreg_b32 through a provable SGPR constant.
    let mut words = Vec::new();
    words.extend(setreg_mode_imm(3)); // RTZ
    words.extend(p1ll(3, 0, 0, 0, 0));
    words.extend(p2h(3, 0, 0, 0, 1, 3, false));
    words.extend(setreg_mode_imm(0)); // RNE
    words.extend(p1ll(4, 0, 0, 0, 0));
    words.extend(p2h(3, 0, 0, 0, 1, 4, true));
    words.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
    let module = fragment(&words, &half_row_0()).expect("emit");
    dump_module("fs_half_interp_rtz_to_rne", &module.words);
    let table = magnitudes();
    for x in [
        f32::from_bits(0x3F80_3000),
        f32::from_bits(0xBF80_3000),
        65520.0f32,
        -65520.0f32,
        f32::from_bits(0x387F_F000),
        f32::from_bits(0x7FC0_0000),
    ] {
        let lo = rtz16(&table, x);
        let hi = rne16(&table, x);
        let got = run(&module, [x.to_bits(), 0, 0, 0]);
        assert_eq!(got, vec![lo | (hi << 16); 4], "{:#010x}", x.to_bits());
    }

    // s_setreg_b32 from a provable constant SGPR + uniform diamond agreeing on RTZ.
    let mut b32_words = Vec::new();
    mov_s_lit(&mut b32_words, 9, 3);
    b32_words.push(setreg_mode_b32(9));
    b32_words.extend(p1ll(3, 0, 0, 0, 0));
    b32_words.extend(p2h(3, 0, 0, 0, 1, 3, false));
    b32_words.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
    let b32_mod = fragment(&b32_words, &half_row_0()).expect("emit b32");
    assert_eq!(
        run(&b32_mod, [0x3F80_3000, 0, 0, 0]),
        vec![0x3C01; 4],
        "s_setreg_b32 RTZ"
    );
}

#[test]
fn non_rtz_round_modes_and_other_f16_ops_under_rtz_refuse_fp_round_mode() {
    // +inf (1), -inf (2) on v_interp_p2_f16 -> "fp round mode".
    for mode in [1u32, 2] {
        let mut words = Vec::new();
        words.extend(setreg_mode_imm(mode));
        words.extend(p1ll(3, 0, 0, 0, 0));
        words.extend(p2h(3, 0, 0, 0, 1, 3, false));
        words.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
        assert_eq!(
            refusal(fragment(&words, &half_row_0())),
            "fp round mode",
            "mode {mode}"
        );
    }

    // Unknown mode at a diamond join (taken arm sets RTZ, fall-through keeps RNE).
    let mut join_words = vec![
        0x8008_8182, // s_sub_u32 s8, 2, 1
        0xBF84_0001, // s_cbranch_scc0 +1 -> taken (word 3)
        0xBF82_0002, // s_branch +2 -> join (word 5)
    ];
    join_words.extend(setreg_mode_imm(3));
    join_words.extend(p1ll(3, 0, 0, 0, 0));
    join_words.extend(p2h(3, 0, 0, 0, 1, 3, false));
    join_words.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
    assert_eq!(
        refusal(fragment(&join_words, &half_row_0())),
        "fp round mode"
    );

    // Other f16 ops (`v_cvt_f16_f32`, `v_add_f16`) under RTZ still refuse
    // even alongside a valid RTZ `v_interp_p2_f16`.
    {
        let mut words = Vec::new();
        words.extend(setreg_mode_imm(3));
        words.extend(p1ll(3, 0, 0, 0, 0));
        words.extend(p2h(3, 0, 0, 0, 1, 3, false));
        words.push(vop1(0x0A, 5, 256 + 6)); // v_cvt_f16_f32 v5, v6
        words.extend(exp_inst(0, 0xF, [5, 5, 5, 5], true));
        assert_eq!(refusal(fragment(&words, &half_row_0())), "fp round mode");
    }
    {
        let mut words = Vec::new();
        words.extend(setreg_mode_imm(3));
        words.extend(p1ll(3, 0, 0, 0, 0));
        words.extend(p2h(3, 0, 0, 0, 1, 3, false));
        words.push(vop2(0x32, 3, 256 + 3, 3)); // v_add_f16 v3, v3, v3
        words.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
        assert_eq!(refusal(fragment(&words, &half_row_0())), "fp round mode");
    }
}

#[test]
fn dead_old_dst_overwrite_of_p1_is_allowed_while_real_reads_stay_refused() {
    // 1. p1 in v4, p2 writes v3 != v4, then v4 is completely overwritten under
    //    full EXEC -> accepted and exact (both without EXEC changes and with
    //    EXEC restored after an earlier v_cmpx region).
    let mut words = vec![vop1(0x01, 3, 255), 0x4400 << 16];
    words.extend(p1ll(4, 0, 0, 0, 0));
    words.extend(p2h(3, 0, 0, 0, 1, 4, false));
    words.extend([vop1(0x01, 4, 255), 0x3F80_0000]); // full overwrite of dead v4
    words.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    let module = fragment(&words, &half_row_0()).expect("dead overwrite");
    dump_module("fs_half_interp_dead_p1_overwrite", &module.words);
    assert_eq!(
        run(&module, [1.5f32.to_bits(), 0, 0, 0]),
        vec![0x4400_3E00, 0x3F80_0000, 0x4400_3E00, 0x3F80_0000]
    );

    // Same pattern with `uses_exec == true` elsewhere in the shader, while the
    // dead-p1 overwrite itself runs under restored all-active EXEC.
    let mut exec_words = vec![
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 6), // v_cmpx_lt_f32 0.5, v6
        vop1(0x01, 8, 242), // v_mov_b32 v8, 1.0 under narrowed exec
        sop1(0x04, EXEC_LO, 12),
        vop1(0x01, 3, 255),
        0x4400 << 16,
    ];
    exec_words.extend(p1ll(4, 0, 0, 0, 0));
    exec_words.extend(p2h(3, 0, 0, 0, 1, 4, false));
    exec_words.extend([vop1(0x01, 4, 255), 0x3F80_0000]);
    exec_words.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    let exec_mod = fragment(&exec_words, &half_row_0()).expect("dead overwrite with uses_exec");
    let mut memory = std::collections::BTreeMap::new();
    let inputs = [
        (11, 15, [0.75f32.to_bits(), 0, 0, 0]),
        (30, 0, [1.5f32.to_bits(), 0, 0, 0]),
    ];
    let outs = eval_spirv_stage(&exec_mod.words, &[], &mut memory, &inputs);
    assert_eq!(
        outs[&(30, 0)],
        vec![0x4400_3E00, 0x3F80_0000, 0x4400_3E00, 0x3F80_0000]
    );

    // 2. Partial-EXEC overwrite of p1.dst v4 -> refused as "unpaired interp p1".
    let mut narrow = Vec::new();
    narrow.extend(p1ll(4, 0, 0, 0, 0));
    narrow.extend(p2h(3, 0, 0, 0, 1, 4, false));
    narrow.push(vopc(0x11, 240, 6)); // narrow EXEC
    narrow.extend([vop1(0x01, 4, 255), 0x3F80_0000]);
    narrow.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    assert_eq!(
        refusal(fragment(&narrow, &half_row_0())),
        "unpaired interp p1"
    );

    // 3. Kept-half write (`v_add_f16` and `v_cvt_f16_f32`) to p1.dst v4 -> refused.
    let mut kept_add = Vec::new();
    kept_add.extend(p1ll(4, 0, 0, 0, 0));
    kept_add.extend(p2h(3, 0, 0, 0, 1, 4, false));
    kept_add.push(vop2(0x32, 4, 256 + 3, 3)); // v_add_f16 v4, v3, v3
    kept_add.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    assert_eq!(
        refusal(fragment(&kept_add, &half_row_0())),
        "unpaired interp p1"
    );

    let mut kept_cvt = Vec::new();
    kept_cvt.extend(p1ll(4, 0, 0, 0, 0));
    kept_cvt.extend(p2h(3, 0, 0, 0, 1, 4, false));
    kept_cvt.push(vop1(0x0A, 4, 256 + 6)); // v_cvt_f16_f32 v4, v6
    kept_cvt.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    assert_eq!(
        refusal(fragment(&kept_cvt, &half_row_0())),
        "unpaired interp p1"
    );

    // 4. Accumulator (`v_fmac_f32`) or SDWA preserve into v4 -> refused.
    let mut accum = Vec::new();
    accum.extend(p1ll(4, 0, 0, 0, 0));
    accum.extend(p2h(3, 0, 0, 0, 1, 4, false));
    accum.push(vop2(0x2B, 4, 256 + 6, 6)); // v_fmac_f32 v4, v6, v6
    accum.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    assert_eq!(
        refusal(fragment(&accum, &half_row_0())),
        "unpaired interp p1"
    );

    let mut sdwa = Vec::new();
    sdwa.extend(p1ll(4, 0, 0, 0, 0));
    sdwa.extend(p2h(3, 0, 0, 0, 1, 4, false));
    sdwa.extend([vop1(0x01, 4, 0xF9), 0x0006_1403]); // v_mov_b32_sdwa v4, v3 dst_sel:WORD_0 dst_unused:PRESERVE
    sdwa.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    assert_eq!(
        refusal(fragment(&sdwa, &half_row_0())),
        "unpaired interp p1"
    );

    // 5. Explicit operand read of p1.dst v4 after p2 -> refused.
    let mut explicit = Vec::new();
    explicit.extend(p1ll(4, 0, 0, 0, 0));
    explicit.extend(p2h(3, 0, 0, 0, 1, 4, false));
    explicit.push(vop1(0x01, 5, 256 + 4)); // v_mov_b32 v5, v4
    explicit.extend(exp_inst(0, 0xF, [3, 5, 3, 5], true));
    assert_eq!(
        refusal(fragment(&explicit, &half_row_0())),
        "unpaired interp p1"
    );
}

#[test]
fn the_demo_rtz_and_dead_p1_pair_matches_the_oracle() {
    // Mirrors `bin/gfxstage/f16interp.rs`'s RTZ + dead-p1-overwrite draw.
    let mut w = Vec::new();
    w.extend([vop1(0x01, 10, 255), 0x4400 << 16]); // v10.hi = 0x4400
    w.extend(setreg_mode_imm(3)); // RTZ
    w.extend(p1ll(4, 0, 1, 0, 0));
    w.extend(p2h(10, 0, 1, 0, 1, 4, false)); // half 2 under RTZ into v10.lo (vdst != src2)
    w.extend([vop1(0x01, 4, 255), 0x3C00_4400]); // dead overwrite of p1.dst v4
    w.extend(setreg_mode_imm(0)); // RNE
    w.extend(p1ll(7, 0, 1, 0, 0));
    w.extend(p2h(4, 0, 1, 0, 1, 7, true)); // half 2 under RNE into v4.hi, keeping v4.lo = 0x4400
    w.extend(exp_inst_c(0, 0xF, [10, 4, 0, 0], true, true));
    let module = fragment(&w, &half_row_0()).expect("emit rtz demo");
    dump_module("fs_half_interp_rtz_demo", &module.words);
    let table = magnitudes();
    let widen = |h: u32| -> f32 {
        let m = table[(h & 0x7FFF) as usize] as f32;
        if h & 0x8000 != 0 { -m } else { m }
    };
    let mut memory = std::collections::BTreeMap::new();
    for x in [
        f32::from_bits(0x3F80_1800), // 1.0 + 0.75 ulp: RTZ 0x3C00, RNE 0x3C01
        f32::from_bits(0x3F80_3800), // 1.0 + 1.75 ulp: RTZ 0x3C01, RNE 0x3C02
    ] {
        let want_rtz = rtz16(&table, x);
        let want_rne = rne16(&table, x);
        assert_ne!(want_rtz, want_rne);
        let inputs = [(30, 0, [0, 0, x.to_bits(), 0])];
        let outs = eval_spirv_stage(&module.words, &[], &mut memory, &inputs);
        assert_eq!(
            outs[&(30, 0)],
            vec![
                widen(want_rtz).to_bits(),
                widen(0x4400).to_bits(),
                widen(0x4400).to_bits(),
                widen(want_rne).to_bits(),
            ],
            "x = {:#010x}",
            x.to_bits()
        );
    }
}

#[test]
fn s_round_mode_zero_resets_rtz_to_rne_in_straight_line_and_diamond_join() {
    // Straight-line: `s_setreg MODE[3:2], 3; s_round_mode 0` resets to RNE.
    let mut words = Vec::new();
    words.extend(setreg_mode_imm(3));
    words.push(0xBFA4_0000); // s_round_mode 0
    words.extend(p1ll(3, 0, 0, 0, 0));
    words.extend(p2h(3, 0, 0, 0, 1, 3, false));
    words.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
    let module = fragment(&words, &half_row_0()).expect("s_round_mode 0 reset");
    dump_module("fs_half_interp_s_round_mode_reset", &module.words);
    assert_eq!(run(&module, [0x3F80_3000, 0, 0, 0]), vec![0x3C02; 4]);

    // Diamond join: arm A sets RTZ (3), arm B sets RTZ then `s_round_mode 0` ->
    // post-join `v_interp_p2_f16` sees Unknown and refuses as "fp round mode".
    let mut join = vec![
        0x8008_8182, // s_sub_u32 s8, 2, 1
        0xBF84_0003, // s_cbranch_scc0 +3 -> taken (word 5)
    ];
    join.extend(setreg_mode_imm(3)); // fall-through: words 2..4
    join.push(0xBF82_0003); // s_branch +3 -> join (word 8)
    join.extend(setreg_mode_imm(3)); // taken: words 5..7
    join.push(0xBFA4_0000); // word 7: s_round_mode 0
    join.extend(p1ll(3, 0, 0, 0, 0)); // word 8: join
    join.extend(p2h(3, 0, 0, 0, 1, 3, false));
    join.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
    assert_eq!(refusal(fragment(&join, &half_row_0())), "fp round mode");
}

#[test]
fn dead_overwrite_with_full_mask_dpp_accepts_f32_and_f16_p1_and_refuses_partial_dpp() {
    // Full-mask `bound_ctrl:1` DPP (`v_add_f32_dpp v4, v5, v5 quad_perm:[1,0,3,2]
    // row_mask:0xf bank_mask:0xf bound_ctrl:1 fi:0`) with `!uses_exec`:
    // 1. Overwriting a dead f32 `v_interp_p1_f32` placeholder (whose live slot
    //    IS emitted as OpCopyObject %uint %zero when `!uses_exec && live`) MUST
    //    succeed, pass `spirv-val`, and evaluate `v4` accurately.
    let mut f32_dpp = vec![
        vop1(0x01, 5, 242),    // v_mov_b32 v5, 1.0
        vintrp(0, 4, 0, 0, 0), // v_interp_p1_f32 v4, v0, attr0.x
        vop2(0x03, 4, 0xFA, 5),
        dpp16_ext(0x0B1, 0xF, 0xF, true, false, 5),
    ];
    f32_dpp.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
    let f32_mod = fragment(&f32_dpp, &ParamWidths::default()).expect("f32 p1 + full-mask DPP");
    dump_module("fs_f32_interp_dead_p1_dpp", &f32_mod.words);
    let mut f32_mem = std::collections::BTreeMap::new();
    let f32_quad_outs = eval_spirv_stage_wave(&f32_mod.words, &[], 4, &mut f32_mem, &[]);
    assert_eq!(f32_quad_outs[&(30, 0)], vec![2.0f32.to_bits(); 4]);
    assert_eq!(run(&f32_mod, [0; 4]), vec![1.0f32.to_bits(); 4]);

    // Partial-mask DPP (`row_mask: 0x1`) over f32 `p1` stays refused as "unpaired interp p1".
    let mut f32_partial_dpp = vec![
        vop1(0x01, 5, 242),
        vintrp(0, 4, 0, 0, 0),
        vop2(0x03, 4, 0xFA, 5),
        dpp16_ext(0x0B1, 0x1, 0xF, true, false, 5),
    ];
    f32_partial_dpp.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
    assert_eq!(
        refusal(fragment(&f32_partial_dpp, &ParamWidths::default())),
        "unpaired interp p1"
    );

    // 2. Overwriting a dead f16 `v_interp_p1ll_f16` placeholder (whose slot IS
    //    always emitted) after `v_interp_p2_f16 v3, ..., v4` MUST succeed, pass
    //    `spirv-val`, and evaluate both `v3` and `v4` accurately.
    let mut f16_dpp = vec![
        vop1(0x01, 3, 255),
        0x4400 << 16,
        vop1(0x01, 5, 242), // v_mov_b32 v5, 1.0
    ];
    f16_dpp.extend(p1ll(4, 0, 0, 0, 0));
    f16_dpp.extend(p2h(3, 0, 0, 0, 1, 4, false));
    f16_dpp.extend([
        vop2(0x03, 4, 0xFA, 5),
        dpp16_ext(0x0B1, 0xF, 0xF, true, false, 5),
    ]);
    f16_dpp.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    let module = fragment(&f16_dpp, &half_row_0()).expect("f16 p1 + full-mask DPP");
    dump_module("fs_half_interp_dead_p1_dpp", &module.words);
    let mut memory = std::collections::BTreeMap::new();
    let inputs = [(30, 0, [1.5f32.to_bits(), 0, 0, 0])];
    // 4-lane wave: quad_perm:[1,0,3,2] reads lane 1 (1.0) -> 1.0 + 1.0 = 2.0.
    let quad_outs = eval_spirv_stage_wave(&module.words, &[], 4, &mut memory, &inputs);
    assert_eq!(
        quad_outs[&(30, 0)],
        vec![0x4400_3E00, 2.0f32.to_bits(), 0x4400_3E00, 2.0f32.to_bits()]
    );
    // 1-lane wave: lane 1 is out of bounds -> bound_ctrl:1 yields 0.0 -> 1.0.
    assert_eq!(
        run(&module, [1.5f32.to_bits(), 0, 0, 0]),
        vec![0x4400_3E00, 1.0f32.to_bits(), 0x4400_3E00, 1.0f32.to_bits()]
    );
}

const fn vop3p_pk(op: u32, vdst: u32, src0: u32, src1: u32) -> [u32; 2] {
    [
        0xCC00_0000 | (op << 16) | vdst,
        (3 << 27) | (src1 << 9) | src0,
    ]
}

#[test]
fn cross_pair_p2_into_dead_f16_p1_placeholder_is_accepted_and_exact() {
    // 1. Moved from `dead_old_dst_overwrite_of_p1`:
    //    p1ll v4 (ch0.lo) -> p2 v3, ..., v4 (ch0.lo) -> p1ll v5 (ch1.lo) ->
    //    p2 v4, ..., v5 (ch1.lo, into dead p1 v4!) -> exp [v3, v4, v3, v4].
    //    Per RFC 0015 §9.3, v4 keeps 0 in its untouched high half.
    let mut kept_p2 = vec![vop1(0x01, 3, 255), 0x4400 << 16];
    kept_p2.extend(p1ll(4, 0, 0, 0, 0));
    kept_p2.extend(p2h(3, 0, 0, 0, 1, 4, false));
    kept_p2.extend(p1ll(5, 0, 1, 0, 0));
    kept_p2.extend(p2h(4, 0, 1, 0, 1, 5, false));
    kept_p2.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    let module = fragment(&kept_p2, &half_row_0()).expect("cross-pair p2 into dead p1");
    dump_module("fs_half_interp_cross_pair_p2", &module.words);
    assert_eq!(
        run(&module, [1.5f32.to_bits(), 0, 2.0f32.to_bits(), 0]),
        vec![0x4400_3E00, 0x0000_4000, 0x4400_3E00, 0x0000_4000]
    );

    // 2. Cross-pair packing both halves (`op_sel[3]=0` then `op_sel[3]=1`) into
    //    dead f16 p1 v4 under all-active EXEC, then unpacking both halves via
    //    `v_cvt_f32_f16` and exporting.
    let mut pack = vec![vop1(0x01, 3, 255), 0x4400 << 16];
    pack.extend(p1ll(4, 0, 0, 0, 0)); // v4 = p1(ch0.lo)
    pack.extend(p2h(3, 0, 0, 0, 1, 4, false)); // v3.lo = 1.5 (0x3E00), v3.hi = 0x4400
    pack.extend(p1ll(5, 0, 1, 0, 0)); // v5 = p1(ch1.lo)
    pack.extend(p2h(4, 0, 1, 0, 1, 5, false)); // v4.lo = 2.0 (0x4000), kept hi = 0
    pack.extend(p1ll(5, 0, 1, 1, 0)); // v5 = p1(ch1.hi)
    pack.extend(p2h(4, 0, 1, 1, 1, 5, true)); // v4.hi = 3.0 (0x4200), kept lo = 2.0
    pack.push(vop1(0x0B, 6, 256 + 4)); // v_cvt_f32_f16 v6, v4.lo
    pack.push(vop2(0x16, 7, 128 + 16, 4)); // v_lshrrev_b32 v7, 16, v4
    pack.push(vop1(0x0B, 7, 256 + 7)); // v_cvt_f32_f16 v7, v4.hi
    pack.extend(exp_inst(0, 0xF, [6, 7, 3, 4], true));
    let pack_mod = fragment(&pack, &half_row_0()).expect("cross-pair pack both halves");
    dump_module("fs_half_interp_cross_pair_pack", &pack_mod.words);
    assert_eq!(
        run(
            &pack_mod,
            [1.5f32.to_bits(), 0, 2.0f32.to_bits(), 3.0f32.to_bits()]
        ),
        vec![2.0f32.to_bits(), 3.0f32.to_bits(), 0x4400_3E00, 0x4200_4000,]
    );

    // 3. Cross-pair `v_interp_p2_f16` under the SAME narrowed EXEC
    //    (`h_old.exec == cur_exec`, `!p1_inactive_tainted`), restoring EXEC and
    //    exporting: active lanes write new half + 0 kept half; inactive lanes
    //    keep pre-p1 clean value `0x1111_2222`.
    let mut same_exec = vec![
        vop1(0x01, 3, 255),
        0x4400 << 16,
        vop1(0x01, 4, 255),
        0x1111_2222,
        sop1(0x04, 12, EXEC_LO), // s[12:13] = exec
        vopc(0x11, 240, 6),      // v_cmpx_lt_f32 0.5, v6
    ];
    same_exec.extend(p1ll(4, 0, 0, 0, 0));
    same_exec.extend(p2h(3, 0, 0, 0, 1, 4, false));
    same_exec.extend(p1ll(5, 0, 1, 0, 0));
    same_exec.extend(p2h(4, 0, 1, 0, 1, 5, false));
    same_exec.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13]
    same_exec.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
    let same_mod = fragment(&same_exec, &half_row_0()).expect("cross-pair same narrowed exec");
    dump_module("fs_half_interp_cross_pair_same_exec", &same_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let mut at = |x: f32| {
        let inputs = [
            (11, 15, [x.to_bits(), 0, 0, 0]),
            (30, 0, [1.5f32.to_bits(), 0, 2.0f32.to_bits(), 0]),
        ];
        eval_spirv_stage(&same_mod.words, &[], &mut mem, &inputs)[&(30, 0)].clone()
    };
    assert_eq!(at(0.75), vec![0x0000_4000; 4]);
    assert_eq!(at(0.25), vec![0x1111_2222; 4]);
}

#[test]
fn dead_narrowed_exec_overwrites_of_f16_p1_cleaned_before_read_are_accepted() {
    // 1. Dead narrowed-EXEC `v_interp_p1ll_f16` overwriting an earlier dead
    //    f16 `p1` (creating `p1_inactive_tainted`), then overwritten dead under
    //    restored all-active EXEC (via `s_and_saveexec_b64` + `s_mov_b64`)
    //    before reading v4.
    let mut words = vec![
        vop1(0x01, 3, 255),
        0x4400 << 16,
        vop1(0x01, 5, 240),
        vopc(0xC4, 136, 6), // v_cmp_gt_u32 vcc, 8, v6
    ];
    words.extend(p1ll(4, 0, 0, 0, 0));
    words.extend(p2h(3, 0, 0, 0, 1, 4, false));
    words.push(sop1(0x24, 12, 106)); // s_and_saveexec_b64 s[12:13], vcc
    words.extend(p1ll(4, 0, 1, 0, 0)); // narrowed p1ll over dead f16 p1 v4
    words.extend(p2h(5, 0, 1, 0, 1, 4, false));
    words.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13] (restored all-active)
    words.extend([vop1(0x01, 4, 255), 0x3F80_0000]); // full overwrite v4 = 1.0
    words.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    let mod1 = fragment(&words, &half_row_0()).expect("cleaned narrowed p1ll overwrite");
    dump_module("fs_half_interp_cleaned_narrow_p1ll", &mod1.words);
    let mut mem = std::collections::BTreeMap::new();
    let inputs = [
        (11, 15, [0.0f32.to_bits(), 0, 0, 0]),
        (30, 0, [1.5f32.to_bits(), 0, 2.0f32.to_bits(), 0]),
    ];
    assert_eq!(
        eval_spirv_stage(&mod1.words, &[], &mut mem, &inputs)[&(30, 0)],
        vec![0x4400_3E00, 0x3F80_0000, 0x4400_3E00, 0x3F80_0000]
    );

    // 2. Same with narrowed-EXEC `v_interp_p1_f32` (on 32-bit row 1) +
    //    `v_interp_p2_f32` overwriting dead f16 `p1` v4, followed by wave32
    //    `s_and_saveexec_b32` + `s_mov_b32 exec_lo, s12` restore and full
    //    overwrite before reading v4.
    let mut w32 = vec![
        vop1(0x01, 3, 255),
        0x4400 << 16,
        vopc(0xC4, 136, 6), // v_cmp_gt_u32 vcc, 8, v6
    ];
    w32.extend(p1ll(4, 0, 0, 0, 0));
    w32.extend(p2h(3, 0, 0, 0, 1, 4, false));
    w32.push(sop1(0x3C, 12, 106)); // s_and_saveexec_b32 s12, vcc_lo
    w32.push(vintrp(0, 4, 1, 0, 0)); // v_interp_p1_f32 v4, v0, attr1.x
    w32.push(vintrp(1, 4, 1, 0, 1)); // v_interp_p2_f32 v4, v1, attr1.x
    w32.push(sop1(0x03, EXEC_LO, 12)); // s_mov_b32 exec_lo, s12 (wave32 restore)
    w32.extend([vop1(0x01, 4, 255), 0x4000_0000]); // full overwrite v4 = 2.0
    w32.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    let mod2 = fragment(&w32, &half_row_0()).expect("cleaned narrowed p1_f32 overwrite");
    dump_module("fs_half_interp_cleaned_narrow_p1_f32", &mod2.words);
    assert_eq!(
        eval_spirv_stage(&mod2.words, &[], &mut mem, &inputs)[&(30, 0)],
        vec![0x4400_3E00, 0x4000_0000, 0x4400_3E00, 0x4000_0000]
    );

    // 3. Dead narrowed-EXEC `v_mov_b32` over a dead f16 `p1` followed by an
    //    all-active overwrite (after `s_and_saveexec_b64` restore) and read.
    let mut mov_narrow = vec![
        vop1(0x01, 3, 255),
        0x4400 << 16,
        vopc(0xC4, 136, 6), // v_cmp_gt_u32 vcc, 8, v6
    ];
    mov_narrow.extend(p1ll(4, 0, 0, 0, 0));
    mov_narrow.extend(p2h(3, 0, 0, 0, 1, 4, false));
    mov_narrow.push(sop1(0x24, 12, 106)); // s_and_saveexec_b64 s[12:13], vcc
    mov_narrow.extend([vop1(0x01, 4, 255), 0x4040_0000]); // narrowed mov over dead p1
    mov_narrow.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13]
    mov_narrow.extend([vop1(0x01, 4, 255), 0x4080_0000]); // full overwrite v4 = 4.0
    mov_narrow.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    let mod3 = fragment(&mov_narrow, &half_row_0()).expect("cleaned narrowed mov overwrite");
    dump_module("fs_half_interp_cleaned_narrow_mov", &mod3.words);
    assert_eq!(
        eval_spirv_stage(&mod3.words, &[], &mut mem, &inputs)[&(30, 0)],
        vec![0x4400_3E00, 0x4080_0000, 0x4400_3E00, 0x4080_0000]
    );
}

#[test]
fn dead_mixed_phi_of_f16_p1_overwritten_without_operand_read_is_accepted() {
    // 1. `!keeps_old` path with `v_pk_add_f16` overwriting the join register
    //    `v8` of a dead mixed `Phi(p1_f16, unwritten_v8)`. Requires narrowed
    //    `uses_destination` so `live_values` does not mark the dead mixed phi live.
    // Build clean diamond: then writes p1ll v8 (and pairs p2 -> v9), else leaves v8 as unwritten v8!
    let mut pk_words = vec![
        vop1(0x01, 3, 255),
        0x3C00_3C00,        // v3 = (1.0h, 1.0h)
        vop1(0x01, 9, 240), // v9 = 0.0
        0xBF06_8000,        // s_cmp_eq_u32 s0, 0
        0xBF84_0005,        // s_cbranch_scc0 +5 -> else
        p1ll(8, 0, 0, 0, 0)[0],
        p1ll(8, 0, 0, 0, 0)[1],
        p2h(9, 0, 0, 0, 1, 8, false)[0],
        p2h(9, 0, 0, 0, 1, 8, false)[1],
        0xBF82_0001, // s_branch +1 -> join
        0xBF80_0000, // else: s_nop 0 (v8 stays unwritten program input)
    ];
    pk_words.extend(vop3p_pk(0x0F, 8, 256 + 3, 256 + 3)); // join: v_pk_add_f16 v8, v3, v3
    pk_words.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    pk_words.push(S_ENDPGM);
    let pk_prog = build(&pk_words, false);
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0, SgprBinding::Constant { field: 0, dword: 0 })];
    let pk_mod =
        emit_fragment_root_with(&pk_prog, &io_of(&pk_prog), &root, &bindings, &half_row_0())
            .expect("dead mixed phi overwritten by v_pk_add_f16 under !keeps_old");
    dump_module("fs_half_interp_dead_mixed_phi_pk", &pk_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(&pk_mod.words, &[0], &mut mem, &[]);
    assert_eq!(outs[&(30, 0)], vec![0x4000_4000; 4]);

    // 2. Under `uses_exec == true`: dead mixed `Phi(p1_f16, 1.0)` overwritten
    //    cleanly by `v_mov_b32 v8, 2.0` at the join.
    let mut exec_words = vec![
        vop1(0x01, 9, 128),
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 6), // narrow EXEC
        vop1(0x01, 5, 242), // v5 = 1.0 under narrowed EXEC
        sop1(0x04, EXEC_LO, 12),
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF84_0005, // s_cbranch_scc0 +5 -> else
        p1ll(8, 0, 0, 0, 0)[0],
        p1ll(8, 0, 0, 0, 0)[1],
        p2h(9, 0, 0, 0, 1, 8, false)[0],
        p2h(9, 0, 0, 0, 1, 8, false)[1],
        0xBF82_0001,        // s_branch +1 -> join
        vop1(0x01, 8, 242), // else: v_mov_b32 v8, 1.0
    ];
    exec_words.extend([vop1(0x01, 8, 255), 0x4000_0000]); // join: v8 = 2.0
    exec_words.extend(exp_inst(0, 0xF, [8, 9, 8, 9], true));
    exec_words.push(S_ENDPGM);
    let exec_prog = build(&exec_words, false);
    let exec_mod = emit_fragment_root_with(
        &exec_prog,
        &io_of(&exec_prog),
        &root,
        &bindings,
        &half_row_0(),
    )
    .expect("dead mixed phi overwritten under uses_exec");
    dump_module("fs_half_interp_dead_mixed_phi_exec", &exec_mod.words);
    let inputs = [
        (11, 15, [0.75f32.to_bits(), 0, 0, 0]),
        (30, 0, [1.5f32.to_bits(), 0, 0, 0]),
    ];
    let outs_then = eval_spirv_stage(&exec_mod.words, &[0], &mut mem, &inputs);
    assert_eq!(
        outs_then[&(30, 0)],
        vec![2.0f32.to_bits(), 0x0000_3E00, 2.0f32.to_bits(), 0x0000_3E00]
    );
    let outs_else = eval_spirv_stage(&exec_mod.words, &[1], &mut mem, &inputs);
    assert_eq!(
        outs_else[&(30, 0)],
        vec![2.0f32.to_bits(), 0, 2.0f32.to_bits(), 0]
    );
}

#[test]
fn adversarial_p1_placeholder_reuse_shapes_are_refused_by_name() {
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0, SgprBinding::Constant { field: 0, dword: 0 })];

    // 1. Direct f16 p1 read as `v_interp_p2_f16`'s `vJ` (`src[1]`) -> "interp p2 barycentric".
    let mut as_vj = Vec::new();
    as_vj.extend(p1ll(4, 0, 0, 0, 0));
    as_vj.extend(p1ll(5, 0, 1, 0, 0));
    as_vj.extend(p2h(3, 0, 1, 0, 4, 5, false)); // vJ = v4 (direct p1)
    as_vj.extend(exp_inst(0, 0xF, [3, 3, 3, 3], true));
    assert_eq!(
        refusal(fragment(&as_vj, &half_row_0())),
        "interp p2 barycentric"
    );

    // 2. Counterexample A: cross-pair `v_interp_p2_f16` under wider/all-active
    //    EXEC overwriting a narrowed-EXEC f16 `p1` (whose !e1 lanes hold
    //    0xAAAA_BBBB) -> "unpaired interp p1".
    let mut ce_a = vec![
        vop1(0x01, 3, 255),
        0x4400 << 16,
        vop1(0x01, 4, 255),
        0xAAAA_BBBB,
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 6), // narrow e1
    ];
    ce_a.extend(p1ll(4, 0, 0, 0, 0));
    ce_a.extend(p2h(3, 0, 0, 0, 1, 4, false));
    ce_a.push(sop1(0x04, EXEC_LO, 12)); // restore all-active
    ce_a.extend(p1ll(5, 0, 1, 0, 0));
    ce_a.extend(p2h(4, 0, 1, 0, 1, 5, false)); // cross-pair p2 under wider EXEC
    ce_a.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    assert_eq!(
        refusal(fragment(&ce_a, &half_row_0())),
        "unpaired interp p1"
    );

    // 3. Counterexample B: cross-pair `v_interp_p2_f16` under all-active EXEC
    //    overwriting a narrowed-EXEC f16 `p1` that overwrote raw barycentric `v0`
    //    -> refused with default widths, while `raw_barycentrics(true)`
    //    selectively promotes `attr0` (PerspectiveCenter) to PerVertexKHR and
    //    leaves `attr1` (LinearCentroid) paired.
    //    Pair 2 reads `attr1` with `LinearCentroid` (`v2`/`v3`) so it does not
    //    read the overwritten `v0` as its `vI`.
    let mut ce_b = vec![
        vop1(0x01, 7, 255),
        0x4400 << 16,
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 6),
    ];
    ce_b.extend(p1ll(0, 0, 0, 0, 0)); // overwrites raw barycentric v0 under e1
    ce_b.extend(p2h(7, 0, 0, 0, 1, 0, false));
    ce_b.push(sop1(0x04, EXEC_LO, 12));
    ce_b.extend(p1ll(5, 1, 0, 0, 2));
    ce_b.extend(p2h(0, 1, 0, 0, 3, 5, false)); // cross-pair p2 into v0
    ce_b.extend(exp_inst(0, 0xF, [7, 0, 7, 0], true));
    let mut ce_b_full = ce_b.clone();
    ce_b_full.push(S_ENDPGM);
    let ce_b_prog = build(&ce_b_full, false);
    let empty_root = RootBlock::layout(&[], false).expect("empty");
    let widths_01 = ParamWidths::with_half_rows([0, 1]);
    assert!(matches!(
        emit_fragment_root_with(&ce_b_prog, &io_of(&ce_b_prog), &empty_root, &[], &widths_01),
        Err(ShaderError::Unsupported {
            what: "unpaired interp p1" | "raw barycentric read",
            ..
        })
    ));
    let ce_b_pv = emit_fragment_root_with(
        &ce_b_prog,
        &io_of(&ce_b_prog),
        &empty_root,
        &[],
        &widths_01.clone().with_raw_barycentrics(true),
    )
    .expect("raw_barycentrics selectively promotes attr0 to PerVertexKHR");
    dump_module("fs_ce_b_selective_per_vertex", &ce_b_pv.words);
    let insts = instructions(&ce_b_pv.words);
    let loc_of = |var_id: u32| {
        insts.iter().find_map(|&(op, ops)| {
            (op == 71 && ops.len() == 3 && ops[0] == var_id && ops[1] == 30).then(|| ops[2])
        })
    };
    let pv_locs: std::collections::BTreeSet<u32> = insts
        .iter()
        .filter_map(|&(op, ops)| {
            (op == 71 && ops.len() == 2 && ops[1] == 5285)
                .then(|| loc_of(ops[0]))
                .flatten()
        })
        .collect();
    assert_eq!(pv_locs, [0].into_iter().collect());
    let mut ce_b_mem = std::collections::BTreeMap::new();
    let ce_b_outs = eval_spirv_stage(
        &ce_b_pv.words,
        &[],
        &mut ce_b_mem,
        &[
            (11, 15, [1.0f32.to_bits(), 0, 0, 0]),
            (
                11,
                5286,
                [0.5f32.to_bits(), 0.25f32.to_bits(), 0.25f32.to_bits(), 0],
            ),
            (30, 0, [1.0f32.to_bits(), 0, 0, 0]),
            (30, 0, [3.0f32.to_bits(), 0, 0, 0]),
            (30, 0, [5.0f32.to_bits(), 0, 0, 0]),
            (30, 1, [2.5f32.to_bits(), 0, 0, 0]),
        ],
    );
    let ce_b_col = &ce_b_outs[&(30, 0)];
    assert_eq!(
        ce_b_col[0] & 0xFFFF,
        0x4100,
        "attr0.x promoted to PerVertexKHR: 0.5*1 + 0.25*3 + 0.25*5 = 2.5 (f16 0x4100)"
    );
    assert_eq!(
        ce_b_col[1] & 0xFFFF,
        0x4100,
        "attr1.x stays paired LinearCentroid: 2.5 (f16 0x4100)"
    );

    // 4. Narrowed-EXEC `v_interp_p1ll_f16` + `v_interp_p2_f16` and
    //    `v_interp_p1_f32` + `v_interp_p2_f32` over an earlier all-active dead
    //    f16 `p1`, then restoring EXEC and exporting (`p1_inactive_tainted` leak).
    let mut leak_f16 = vec![vop1(0x01, 3, 255), 0x4400 << 16, vopc(0xC4, 136, 6)];
    leak_f16.extend(p1ll(4, 0, 0, 0, 0));
    leak_f16.extend(p2h(3, 0, 0, 0, 1, 4, false));
    leak_f16.push(sop1(0x24, 12, 106)); // s_and_saveexec_b64 s[12:13], vcc
    leak_f16.extend(p1ll(4, 0, 1, 0, 0));
    leak_f16.extend(p2h(4, 0, 1, 0, 1, 4, false));
    leak_f16.push(sop1(0x04, EXEC_LO, 12));
    leak_f16.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    assert_eq!(
        refusal(fragment(&leak_f16, &half_row_0())),
        "unpaired interp p1"
    );

    let mut leak_f32 = vec![vop1(0x01, 3, 255), 0x4400 << 16, vopc(0xC4, 136, 6)];
    leak_f32.extend(p1ll(4, 0, 0, 0, 0));
    leak_f32.extend(p2h(3, 0, 0, 0, 1, 4, false));
    leak_f32.push(sop1(0x24, 12, 106));
    leak_f32.push(vintrp(0, 4, 1, 0, 0));
    leak_f32.push(vintrp(1, 4, 1, 0, 1));
    leak_f32.push(sop1(0x04, EXEC_LO, 12));
    leak_f32.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    assert_eq!(
        refusal(fragment(&leak_f32, &half_row_0())),
        "unpaired interp p1"
    );

    // 5. `v_interp_p2_f16` whose `old_dst` is a mixed `Phi(p1_f16, 1.0)`
    //    (derived `p1_tainted`) -> "unpaired interp p1".
    let mut phi_p2 = vec![
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF84_0003, // s_cbranch_scc0 +3 -> else
        p1ll(8, 0, 0, 0, 0)[0],
        p1ll(8, 0, 0, 0, 0)[1],
        0xBF82_0001,        // s_branch +1 -> join
        vop1(0x01, 8, 242), // else: v8 = 1.0
    ];
    phi_p2.extend(p1ll(9, 0, 1, 0, 0));
    phi_p2.extend(p2h(8, 0, 1, 0, 1, 9, false)); // old_dst = mixed Phi(p1_f16, 1.0)
    phi_p2.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    phi_p2.push(S_ENDPGM);
    let phi_p2_prog = build(&phi_p2, false);
    assert_eq!(
        refusal(emit_fragment_root_with(
            &phi_p2_prog,
            &io_of(&phi_p2_prog),
            &root,
            &bindings,
            &half_row_0(),
        )),
        "unpaired interp p1"
    );

    // 6. Mixed `Phi(p1_f16, 1.0)` read as an explicit operand after join -> "unpaired interp p1".
    let mut phi_read = vec![
        0xBF06_8000,
        0xBF84_0003,
        p1ll(8, 0, 0, 0, 0)[0],
        p1ll(8, 0, 0, 0, 0)[1],
        0xBF82_0001,
        vop1(0x01, 8, 242),
    ];
    phi_read.push(vop2(0x03, 9, 242, 8)); // v_add_f32 v9, 1.0, v8
    phi_read.extend(exp_inst(0, 0xF, [9, 9, 9, 9], true));
    phi_read.push(S_ENDPGM);
    let phi_read_prog = build(&phi_read, false);
    assert_eq!(
        refusal(emit_fragment_root_with(
            &phi_read_prog,
            &io_of(&phi_read_prog),
            &root,
            &bindings,
            &half_row_0(),
        )),
        "unpaired interp p1"
    );

    // 7. Partial DPP (`bound_ctrl: 0`) and `v_movreld_b32` over a dead f16 `p1`,
    //    followed by reading the VGPR -> "unpaired interp p1".
    let mut dpp_partial = vec![vop1(0x01, 3, 255), 0x4400 << 16, vop1(0x01, 5, 242)];
    dpp_partial.extend(p1ll(4, 0, 0, 0, 0));
    dpp_partial.extend(p2h(3, 0, 0, 0, 1, 4, false));
    dpp_partial.extend([
        vop1(0x01, 4, 0xFA),
        dpp16_ext(0x0B1, 0xF, 0xF, false, false, 5), // bound_ctrl: 0
    ]);
    dpp_partial.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    assert_eq!(
        refusal(fragment(&dpp_partial, &half_row_0())),
        "unpaired interp p1"
    );

    let mut movreld = vec![
        0xBEFC_0380, // s_mov_b32 m0, 0
        vop1(0x01, 5, 242),
    ];
    movreld.extend(p1ll(4, 0, 0, 0, 0));
    movreld.extend(p2h(3, 0, 0, 0, 1, 4, false));
    movreld.push(vop1(66, 4, 256 + 5)); // v_movreld_b32 v4, v5
    movreld.extend(exp_inst(0, 0xF, [3, 4, 3, 4], true));
    assert_eq!(
        refusal(fragment(&movreld, &half_row_0())),
        "unpaired interp p1"
    );

    // 8. f32 `v_interp_p1_f32` dead overwrite by `v_interp_p2_f16` or mixed `Phi`
    //    must stay refused as "unpaired interp p1".
    let mut f32_over = vec![vintrp(0, 4, 1, 0, 0)]; // v_interp_p1_f32 v4, v0, attr1.x
    f32_over.extend(p1ll(5, 0, 0, 0, 0));
    f32_over.extend(p2h(4, 0, 0, 0, 1, 5, false));
    f32_over.extend(exp_inst(0, 0xF, [4, 4, 4, 4], true));
    assert_eq!(
        refusal(fragment(&f32_over, &half_row_0())),
        "unpaired interp p1"
    );

    let mut f32_phi = vec![
        0xBF06_8000,
        0xBF84_0002,
        vintrp(0, 8, 1, 0, 0),
        0xBF82_0001,
        vop1(0x01, 8, 242),
    ];
    f32_phi.push(vintrp(1, 8, 1, 0, 1));
    f32_phi.extend(exp_inst(0, 0xF, [8, 8, 8, 8], true));
    f32_phi.push(S_ENDPGM);
    let f32_phi_prog = build(&f32_phi, false);
    assert_eq!(
        refusal(emit_fragment_root_with(
            &f32_phi_prog,
            &io_of(&f32_phi_prog),
            &root,
            &bindings,
            &half_row_0(),
        )),
        "unpaired interp p2"
    );

    let mut f32_phi_read = vec![
        0xBF06_8000,
        0xBF84_0002,
        vintrp(0, 8, 1, 0, 0),
        0xBF82_0001,
        vop1(0x01, 8, 242),
    ];
    f32_phi_read.push(vop2(0x03, 9, 242, 8)); // v_add_f32 v9, 1.0, v8
    f32_phi_read.extend(exp_inst(0, 0xF, [9, 9, 9, 9], true));
    f32_phi_read.push(S_ENDPGM);
    let f32_phi_read_prog = build(&f32_phi_read, false);
    assert_eq!(
        refusal(emit_fragment_root_with(
            &f32_phi_read_prog,
            &io_of(&f32_phi_read_prog),
            &root,
            &bindings,
            &half_row_0(),
        )),
        "unpaired interp p1"
    );
}

#[test]
fn entry_preheader_block_zero_loop_header_phi_never_promotes_p1_halves() {
    // Hand-built `Program` with `entry_preheader == true` (block 0 is a loop
    // header whose back-edge feeds a `p1` placeholder, while its entry edge is
    // an unwritten/undefined input). Both f16 and f32 must refuse rather than
    // promoting the block-0 Phi into `p1_halves`.
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0, SgprBinding::Constant { field: 0, dword: 0 })];

    // f16 back-edge `v10_p1` feeding `p2 v11, ..., v10` at loop header:
    // refused as "unpaired interp p2" (or "unpaired interp p1" if read).
    let mut f16_words = vec![
        vop1(0x01, 10, 128), // 0: stripped entry pre-block
    ];
    let hdr_off = f16_words.len() * 4;
    f16_words.push(vop1(0x01, 11, 128)); // 4: v11 = 0
    f16_words.extend(p2h(11, 0, 0, 0, 1, 10, false)); // 8..12
    f16_words.extend([
        0x8005_8105, // 16: s_add_u32 s5, s5, 1
        0xBF07_8205, // 20: s_cmp_lg_u32 s5, 2
        0xBF85_0003, // 24: s_cbranch_scc1 -> latch (40)
    ]);
    f16_words.extend(exp_inst(0, 0xF, [11, 11, 11, 11], true)); // 28..32
    f16_words.push(S_ENDPGM); // 36
    let latch_off = f16_words.len() * 4; // 40
    f16_words.extend(p1ll(10, 0, 0, 0, 0)); // 40..44
    f16_words.push(0xBF82_FFF4); // 48: s_branch -> hdr_off (4)

    let mut f16_prog = build(&f16_words, false);
    let mut header = f16_prog.blocks.remove(
        f16_prog
            .blocks
            .iter()
            .position(|b| b.offset == hdr_off)
            .expect("header"),
    );
    let mut exit = f16_prog.blocks.remove(
        f16_prog
            .blocks
            .iter()
            .position(|b| b.insts.last().is_some_and(|i| i.name() == "s_endpgm"))
            .expect("exit"),
    );
    let mut latch = f16_prog.blocks.remove(
        f16_prog
            .blocks
            .iter()
            .position(|b| b.offset == latch_off)
            .expect("latch"),
    );
    let v10_back = latch.insts[0].write(Reg::V(10)).expect("v10_back");
    let s5_add = header
        .insts
        .iter()
        .find(|i| i.name() == "s_add_u32")
        .expect("s_add_u32")
        .writes[0]
        .1;
    header
        .phis
        .retain(|p| matches!(p.reg, Reg::V(10) | Reg::S(5)));
    for phi in &mut header.phis {
        match phi.reg {
            Reg::V(10) => phi.args = vec![v10_back],
            Reg::S(5) => phi.args = vec![s5_add],
            other => panic!("unexpected phi {other:?}"),
        }
    }
    header.exit = Exit::Branch {
        taken: 2,
        not_taken: 1,
    };
    header.preds = vec![2];
    exit.preds = vec![0];
    latch.exit = Exit::Jump(0);
    latch.preds = vec![0];
    f16_prog.blocks = vec![header, exit, latch];
    f16_prog.inputs.retain(|(reg, _)| *reg != Reg::V(10));
    assert_eq!(
        refusal(emit_fragment_root_with(
            &f16_prog,
            &io_of(&f16_prog),
            &root,
            &bindings,
            &half_row_0(),
        )),
        "unpaired interp p2"
    );

    // f32 back-edge `v10_p1` feeding `v_interp_p2_f32 v10` at loop header:
    // refused as "unpaired interp p2".
    let mut f32_words = vec![
        vop1(0x01, 10, 240),    // 0: stripped entry pre-block
        vintrp(1, 10, 1, 0, 1), // 4: loop header: v_interp_p2_f32 v10, v1, attr1.x
        0x8005_8105,            // 8: s_add_u32 s5, s5, 1
        0xBF07_8205,            // 12: s_cmp_lg_u32 s5, 2
        0xBF85_0003,            // 16: s_cbranch_scc1 -> latch (32)
    ];
    f32_words.extend(exp_inst(0, 0xF, [10, 10, 10, 10], true));
    f32_words.push(S_ENDPGM);
    f32_words.push(vintrp(0, 10, 1, 0, 0)); // latch: v_interp_p1_f32 v10, v0, attr1.x
    f32_words.push(0xBF82_FFF7);
    let mut f32_prog = build(&f32_words, false);
    let mut hdr32 = f32_prog.blocks.remove(
        f32_prog
            .blocks
            .iter()
            .position(|b| b.offset == 4)
            .expect("hdr32"),
    );
    let mut exit32 = f32_prog.blocks.remove(
        f32_prog
            .blocks
            .iter()
            .position(|b| b.insts.last().is_some_and(|i| i.name() == "s_endpgm"))
            .expect("exit32"),
    );
    let mut latch32 = f32_prog.blocks.remove(
        f32_prog
            .blocks
            .iter()
            .position(|b| b.insts[0].name() == "v_interp_p1_f32")
            .expect("latch32"),
    );
    let v10_back32 = latch32.insts[0].write(Reg::V(10)).expect("v10_back32");
    let s5_add32 = hdr32
        .insts
        .iter()
        .find(|i| i.name() == "s_add_u32")
        .expect("s_add_u32")
        .writes[0]
        .1;
    for phi in &mut hdr32.phis {
        match phi.reg {
            Reg::V(10) => phi.args = vec![v10_back32],
            Reg::S(5) => phi.args = vec![s5_add32],
            other => panic!("unexpected phi {other:?}"),
        }
    }
    hdr32.exit = Exit::Branch {
        taken: 2,
        not_taken: 1,
    };
    hdr32.preds = vec![2];
    exit32.preds = vec![0];
    latch32.exit = Exit::Jump(0);
    latch32.preds = vec![0];
    f32_prog.blocks = vec![hdr32, exit32, latch32];
    f32_prog.inputs.retain(|(reg, _)| *reg != Reg::V(10));
    assert_eq!(
        refusal(emit_fragment_root_with(
            &f32_prog,
            &io_of(&f32_prog),
            &root,
            &bindings,
            &half_row_0(),
        )),
        "unpaired interp p2"
    );

    // f32 back-edge `v10_p1` exported at loop exit (header Phi is live):
    // refused as "unpaired interp p1".
    let mut f32_exp_words = vec![
        vop1(0x01, 10, 240), // 0: stripped entry pre-block
        0x8005_8105,         // 4: loop header: s_add_u32 s5, s5, 1
        0xBF07_8205,         // 8: s_cmp_lg_u32 s5, 2
        0xBF85_0003,         // 12: s_cbranch_scc1 -> latch (28)
    ];
    f32_exp_words.extend(exp_inst(0, 0xF, [10, 10, 10, 10], true));
    f32_exp_words.push(S_ENDPGM);
    f32_exp_words.push(vintrp(0, 10, 1, 0, 0)); // latch: v_interp_p1_f32 v10, v0, attr1.x (offset 28)
    f32_exp_words.push(0xBF82_FFF8); // offset 32 -> 36 - 32 = 4
    let mut f32_exp_prog = build(&f32_exp_words, false);
    let mut hdr32e = f32_exp_prog.blocks.remove(
        f32_exp_prog
            .blocks
            .iter()
            .position(|b| b.offset == 4)
            .expect("hdr32e"),
    );
    let mut exit32e = f32_exp_prog.blocks.remove(
        f32_exp_prog
            .blocks
            .iter()
            .position(|b| b.insts.last().is_some_and(|i| i.name() == "s_endpgm"))
            .expect("exit32e"),
    );
    let mut latch32e = f32_exp_prog.blocks.remove(
        f32_exp_prog
            .blocks
            .iter()
            .position(|b| b.insts[0].name() == "v_interp_p1_f32")
            .expect("latch32e"),
    );
    let v10_back32e = latch32e.insts[0].write(Reg::V(10)).expect("v10_back32e");
    let s5_add32e = hdr32e
        .insts
        .iter()
        .find(|i| i.name() == "s_add_u32")
        .expect("s_add_u32")
        .writes[0]
        .1;
    for phi in &mut hdr32e.phis {
        match phi.reg {
            Reg::V(10) => phi.args = vec![v10_back32e],
            Reg::S(5) => phi.args = vec![s5_add32e],
            other => panic!("unexpected phi {other:?}"),
        }
    }
    hdr32e.exit = Exit::Branch {
        taken: 2,
        not_taken: 1,
    };
    hdr32e.preds = vec![2];
    exit32e.preds = vec![0];
    latch32e.exit = Exit::Jump(0);
    latch32e.preds = vec![0];
    f32_exp_prog.blocks = vec![hdr32e, exit32e, latch32e];
    f32_exp_prog.inputs.retain(|(reg, _)| *reg != Reg::V(10));
    assert_eq!(
        refusal(emit_fragment_root_with(
            &f32_exp_prog,
            &io_of(&f32_exp_prog),
            &root,
            &bindings,
            &half_row_0(),
        )),
        "unpaired interp p1"
    );
}

#[test]
fn slice_1a_f16_copy_and_narrowed_dst_ne_src2_pair_accurately() {
    // 1. Transparent copy `v_mov_b32` of f16 `p1` into `v_interp_p2_f16` (both
    //    all_active and narrowed-EXEC dst != src2).
    let mut words = Vec::new();
    words.extend(p1ll(4, 0, 0, 0, 0));
    words.push(vop1(0x01, 5, 256 + 4)); // v_mov_b32 v5, v4
    words.extend(p1ll(8, 0, 1, 0, 0));
    words.push(vop1(0x01, 7, 256 + 8)); // v_mov_b32 v7, v8
    words.extend([vop1(0x01, 10, 255), 0x4400_4400]); // v10 = [4.0h, 4.0h]
    words.extend(p2h(10, 0, 0, 0, 1, 5, false)); // v10.lo = attr0.x (half 0)
    words.push(sop1(0x04, 12, EXEC_LO)); // s_mov_b64 s[12:13], exec
    words.push(vopc(0x11, 246, 6)); // v_cmpx_lt_f32 4.0, v6 (FragCoord.x > 4.0)
    words.extend(p2h(10, 0, 1, 0, 1, 7, true)); // v10.hi = attr0.z (half 2) on x > 4.0
    words.push(sop1(0x04, EXEC_LO, 12)); // restore exec
    words.extend(exp_inst_c(0, 0xF, [10, 10, 0, 0], true, true));

    let module = fragment(&words, &half_row_0()).expect("f16 copy + narrowed p2");
    dump_module("fs_slice1a_f16_copy_narrow_p2", &module.words);

    // FragCoord.x = 1.5 (inactive in narrowed EXEC) -> lo = 1.5h (0x3E00), hi kept = 4.0h (0x4400).
    let mut mem = std::collections::BTreeMap::new();
    let out_inactive = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            (11, 15, [1.5f32.to_bits(), 0, 0, 0]),
            (
                30,
                0,
                [1.5f32.to_bits(), 0.25f32.to_bits(), 2.5f32.to_bits(), 0],
            ),
        ],
    );
    assert_eq!(
        out_inactive[&(30, 0)][..2],
        [1.5f32.to_bits(), 4.0f32.to_bits()]
    );

    // FragCoord.x = 5.5 (active in narrowed EXEC) -> lo = 1.5, hi = 2.5.
    let out_active = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            (11, 15, [5.5f32.to_bits(), 0, 0, 0]),
            (
                30,
                0,
                [1.5f32.to_bits(), 0.25f32.to_bits(), 2.5f32.to_bits(), 0],
            ),
        ],
    );
    assert_eq!(
        out_active[&(30, 0)][..2],
        [1.5f32.to_bits(), 2.5f32.to_bits()]
    );

    // 2. HelperOff p1ll_f16 -> s_wqm_b64 -> narrowed p2_f16 (dst != src2) must
    //    stay refused as "interp pair exec mismatch".
    let mut wqm_mismatch = p1ll(4, 0, 0, 0, 0).to_vec();
    wqm_mismatch.push(sop1(0x0A, EXEC_LO, EXEC_LO)); // s_wqm_b64 exec, exec
    wqm_mismatch.push(vopc(0x11, 246, 6));
    wqm_mismatch.push(vop1(0x01, 5, 128));
    wqm_mismatch.extend(p2h(5, 0, 0, 0, 1, 4, false));
    wqm_mismatch.extend(exp_inst(0, 0xF, [5, 5, 5, 5], true));
    assert_eq!(
        refusal(fragment(&wqm_mismatch, &half_row_0())),
        "interp pair exec mismatch"
    );
}

/// Mirror of `gfxstage --f16io`'s `compile_p1_copy_fragment` shader word for
/// word (`bin/gfxstage/f16interp.rs`; change both).
#[test]
fn the_gfxstage_p1_copy_f16_shader_matches_the_model() {
    const KEPT: u32 = 0x4400;
    let mut w = Vec::new();
    w.extend(p1ll(4, 0, 0, 0, 0));
    w.push(vop1(0x01, 5, 256 + 4));
    w.extend(p1ll(8, 0, 1, 0, 0));
    w.push(vop1(0x01, 7, 256 + 8));
    w.extend([vop1(0x01, 10, 255), KEPT << 16 | KEPT]);
    w.extend(p2h(10, 0, 0, 0, 1, 5, false));
    w.push(sop1(0x04, 12, EXEC_LO));
    w.push(vopc(0x11, 246, 6));
    w.extend(p2h(10, 0, 1, 0, 1, 7, true));
    w.push(sop1(0x04, EXEC_LO, 12));
    w.extend(exp_inst_c(0, 0xF, [10, 10, 0, 0], true, true));

    let module = fragment(&w, &half_row_0()).expect("gfxstage p1-copy f16 fs");
    dump_module("fs_slice1a_gfxstage_p1_copy_f16", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    assert_eq!(
        eval_spirv_stage(
            &module.words,
            &[],
            &mut mem,
            &[
                (11, 15, [1.5f32.to_bits(), 0, 0, 0]),
                (
                    30,
                    0,
                    [1.5f32.to_bits(), 0.25f32.to_bits(), 2.5f32.to_bits(), 0]
                ),
            ],
        )[&(30, 0)][..2],
        [1.5f32.to_bits(), 4.0f32.to_bits()]
    );
    assert_eq!(
        eval_spirv_stage(
            &module.words,
            &[],
            &mut mem,
            &[
                (11, 15, [5.5f32.to_bits(), 0, 0, 0]),
                (
                    30,
                    0,
                    [1.5f32.to_bits(), 0.25f32.to_bits(), 2.5f32.to_bits(), 0]
                ),
            ],
        )[&(30, 0)][..2],
        [1.5f32.to_bits(), 2.5f32.to_bits()]
    );
}

#[test]
fn gfxstage_f16interp_fresh_vgpr_half_live_matches_gpu_demo() {
    // Word-for-word mirror of Draw 4 (`fresh_vgpr_half_live_words`) in `gfxstage/f16interp.rs`.
    let mut words = Vec::new();
    words.extend(p1ll(4, 0, 0, 0, 0));
    words.extend(p1ll(6, 0, 0, 1, 0));
    words.extend(p2h(5, 0, 0, 0, 1, 4, false));
    words.extend(p2h(5, 0, 0, 1, 1, 6, true));
    words.extend([0xD532_1008, ((256 + 5) << 9) | (256 + 5)]);
    words.extend([
        0xCC21_0007,
        (0b010 << 27) | (240 << 18) | ((256 + 8) << 9) | 242,
    ]);
    words.extend([
        0xCC22_1007,
        (0b010 << 27) | (240 << 18) | ((256 + 5) << 9) | 242,
    ]);
    words.extend([0xF800_1C0F, 0x0000_0705]); // exp mrt0, v5, v5, v7, v7 compr done vm=1
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let root = RootBlock::layout(&[], false).expect("empty root");
    let widths = half_row_0().with_hardware_vgprs(4);
    let module = emit_fragment_root_with(&program, &io_of(&program), &root, &[], &widths)
        .expect("fresh-vgpr half-live demo fragment compiles");
    dump_module("gfxstage_f16interp_fresh_vgpr_half_live", &module.words);

    // Feed pixel (1,1)-style inputs for attr0.x: lo=1.0029297 (0x3C03), hi=0.33325195 (0x3555)
    let table = magnitudes();
    let half_to_f32 = |h: u32| -> f32 {
        let m = table[(h & 0x7FFF) as usize] as f32;
        if h & 0x8000 != 0 { -m } else { m }
    };
    let in_lo = half_to_f32(0x3C03);
    let in_hi = half_to_f32(0x3555);
    let got = run(&module, [in_lo.to_bits(), in_hi.to_bits(), 0, 0]);
    let exp_sum = rne16(&table, in_lo + in_hi);
    let exp_z = half_to_f32(rne16(&table, half_to_f32(exp_sum) + 0.5));
    let exp_w = half_to_f32(rne16(&table, in_hi + 0.5));
    assert_eq!(got[0], in_lo.to_bits());
    assert_eq!(got[1], in_hi.to_bits());
    assert_eq!(got[2], exp_z.to_bits());
    assert_eq!(got[3], exp_w.to_bits());
}

#[test]
fn fragment_p1_to_p2_single_half_read_and_dead_barycentric_reuse() {
    let widths = half_row_0().with_hardware_vgprs(4);

    // 1. p1 -> p2 into fresh v5.lo read ONLY as a single half via v_cvt_f32_f16 (v5.hi never written).
    let mut single_w = Vec::new();
    single_w.extend(p1ll(4, 0, 0, 0, 0));
    single_w.extend(p2h(5, 0, 0, 0, 1, 4, false));
    single_w.push(vop1(0x0B, 7, 256 + 5)); // v_cvt_f32_f16 v7, v5.lo
    single_w.extend(exp_inst(0, 0xF, [7, 7, 7, 7], true));
    let single_mod = fragment(&single_w, &widths).expect("single-half p2 read compiles");
    dump_module("fs_p2_fresh_single_half_lo", &single_mod.words);
    assert_eq!(run(&single_mod, [1.5f32.to_bits(), 0, 0, 0])[0], 1.5f32.to_bits());

    // 2. Dead-half barycentric `v0` reuse: after both p1s finish reading `v0`,
    //    packing both `.lo` and `.hi` of `v0` via `p2` leaves zero bits of `bary(0)` live!
    let mut reuse_w = Vec::new();
    reuse_w.extend(p1ll(4, 0, 0, 0, 0));
    reuse_w.extend(p1ll(5, 0, 0, 1, 0));
    reuse_w.extend(p2h(0, 0, 0, 0, 1, 4, false)); // overwrites v0.lo (v0.hi overwritten next!)
    reuse_w.extend(p2h(0, 0, 0, 1, 1, 5, true)); // overwrites v0.hi
    reuse_w.extend([0xF800_1C0F, 0x0000_0000]); // exp mrt0, v0, v0 compr done vm=1
    let reuse_mod = fragment(&reuse_w, &widths).expect("overwritten barycentric lo+hi compiles");
    dump_module("fs_p2_dead_barycentric_v0_reuse", &reuse_mod.words);
    let out = run(&reuse_mod, [2.0f32.to_bits(), 3.0f32.to_bits(), 0, 0]);
    assert_eq!(out[0], 2.0f32.to_bits());
    assert_eq!(out[1], 3.0f32.to_bits());

    // 3. Reusing barycentric `v0` for only one half while exporting all 32 bits
    //    must STILL refuse as "old value is not defined"!
    let mut live_kept_w = Vec::new();
    live_kept_w.extend(p1ll(4, 0, 0, 0, 0));
    live_kept_w.extend(p2h(0, 0, 0, 0, 1, 4, false)); // keeps v0.hi = bary(0).hi!
    live_kept_w.extend([0xF800_1C0F, 0x0000_0000]);
    assert_eq!(refusal(fragment(&live_kept_w, &widths)), "old value is not defined");
}

#[test]
fn dead_kept_half_sdwa_into_p2_accepts_while_live_kept_half_refuses() {
    let empty_root = RootBlock::layout(&[], false).expect("empty root");
    // v_add_f32_sdwa v9, v3, v3 dst_sel:WORD_0 PRESERVE -> p2 writes v9.hi (overwrites kept v9.hi!).
    let mut words: Vec<u32> = vec![0x0612_06F9, 0x0606_1403]
        .into_iter()
        .chain(p1ll(4, 0, 0, 0, 0))
        .chain(p2h(9, 0, 0, 0, 1, 4, true))
        .chain([0xF800_1C0F, 0x0000_0909])
        .collect();
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let bary = |index| Input::Barycentric {
        kind: Barycentric::PerspectiveCenter,
        index,
    };
    let mut inputs = Vec::new();
    for (reg, input) in [(0, bary(0)), (1, bary(1)), (9, bary(0)), (3, Input::Position(1))] {
        if let Some((_, value)) = prog.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            inputs.push((*value, input));
        }
    }
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_fragment_root_with(&prog, &io, &empty_root, &[], &half_row_0())
        .expect("dead-kept SDWA preserve overwritten by p2.hi compiles");
    dump_module("fs_sdwa_dead_kept_half_into_p2", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            (11, 15, [0, 0x3F80_1C00, 0, 0]), // v_add_f32_sdwa WORD_0 = (2 * x) & 0xFFFF = 0x1C00 (2^-8)
            (30, 0, [2.0f32.to_bits(), 0, 0, 0]),
        ],
    );
    let got = &outs[&(30, 0)];
    assert_eq!(got[0], (1.0f32 / 256.0f32).to_bits());
    assert_eq!(got[1], 2.0f32.to_bits());
}
