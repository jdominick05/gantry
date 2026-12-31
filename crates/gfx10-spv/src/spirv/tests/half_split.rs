//! #363: a plain 4-dword export to a 16-bit row split into two half rows.
//!
//! The caller declares row `r` split (`with_split_half_rows([r])` beside
//! declaring `r` and `r + 1` half rows, on both stages): dwords 0 and 1 go
//! to `Location r` and dwords 2 and 3 to `Location r + 1`, and the pixel
//! side's `attr r` channels 2 and 3 read `Location r + 1`. Values are
//! checked against the format oracle (`half_export::widen`); refusals
//! assert their `what`. Without the split declaration these shapes keep
//! their previous refusals and modules.

use super::half_export::widen;
use super::half_interp::{p1ll, p2h};
use super::*;
use crate::io::{Barycentric, Input, Io};

const S_ENDPGM: u32 = 0xBF81_0000;

fn exp_inst(target: u32, en: u32, v: [u32; 4], compr: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((compr as u32) << 10) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

fn fexp_inst(target: u32, en: u32, v: [u32; 4], compr: bool, done: bool) -> [u32; 2] {
    let mut e = exp_inst(target, en, v, compr);
    e[0] |= u32::from(done) << 11;
    e
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

/// Row 1 split into rows 1 and 2, the widths every test here starts from.
fn split_widths() -> ParamWidths {
    ParamWidths::with_half_rows([1, 2]).with_split_half_rows([1])
}

fn vertex_program(exports: &[[u32; 2]]) -> (Program, Io) {
    let mut words = Vec::new();
    for e in exports {
        words.extend(e);
    }
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let inputs = (0..4u8)
        .filter_map(|c| {
            let (_, value) = program.inputs.iter().find(|(r, _)| *r == Reg::V(c))?;
            Some((*value, Input::Attribute { row: 0, channel: c }))
        })
        .collect();
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    (program, io)
}

fn vertex(exports: &[[u32; 2]], widths: &ParamWidths) -> Result<SpirvModule, ShaderError> {
    let (program, io) = vertex_program(exports);
    let root = RootBlock::layout(&[], false).expect("empty root");
    emit_vertex_root_with(&program, &io, &root, &[], VertexOptions::default(), widths)
}

fn run_vertex(
    module: &SpirvModule,
    dwords: [u32; 4],
) -> std::collections::HashMap<(u32, u32), Vec<u32>> {
    let mut memory = std::collections::BTreeMap::new();
    eval_spirv_stage(&module.words, &[], &mut memory, &[(30, 0, dwords)])
}

fn refusal(result: Result<SpirvModule, ShaderError>) -> &'static str {
    match result {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    }
}

/// The widened halves of one packed dword, low half first.
fn halves(dword: u32) -> [u32; 2] {
    [widen(dword & 0xFFFF), widen(dword >> 16)]
}

#[test]
fn a_split_plain_export_widens_eight_halves_into_rows_r_and_r_plus_1() {
    let module = vertex(&[exp_inst(33, 0xF, [0, 1, 2, 3], false)], &split_widths())
        .expect("split plain export");
    dump_module("vs_half_row_split", &module.words);
    // The named halves of RFC 0015 section 12.3, then a stride over patterns
    // in every dword position.
    let named = [0x7BFF_0001, 0x03FF_FBFF, 0xBC00_3C00, 0x4000_3555];
    let mut cases = vec![named];
    for lo in (0..=0xFFFFu32).step_by(4099).chain([0xFFFE, 0xFFFF]) {
        let hi = !lo & 0xFFFF;
        cases.push([lo | hi << 16, hi | lo << 16, lo << 16 | hi, hi << 16 | lo]);
    }
    for dwords in cases {
        let outs = run_vertex(&module, dwords);
        let want1: Vec<u32> = [halves(dwords[0]), halves(dwords[1])].concat();
        let want2: Vec<u32> = [halves(dwords[2]), halves(dwords[3])].concat();
        assert_eq!(outs[&(30, 1)][..], want1[..], "row 1 of {dwords:x?}");
        assert_eq!(outs[&(30, 2)][..], want2[..], "row 2 of {dwords:x?}");
    }
}

#[test]
fn split_enables_cover_each_dword_of_the_pair() {
    // Dword `d` of the plain export lands in row 1 + d / 2 at components
    // 2 (d mod 2) and 2 (d mod 2) + 1; a row no enabled dword reaches is
    // not written at all. Row 1 is also unwritten when a split export
    // enables neither dword 0 nor 1 (#363 round 1: storing its zeroed
    // vector would erase an earlier export's row, as the mesh stage's
    // enabled-channel stores keep it); alone, that row's declared output
    // reads back as the interpreter's zero, and the two-export test below
    // is what proves no store happened.
    let dwords = [0x3C00_0001, 0x7BFF_FBFF, 0x3555_4000, 0xFC00_8000];
    let model = |en: u32| -> (Option<Vec<u32>>, Option<Vec<u32>>) {
        let (mut r1, mut r2) = (vec![0; 4], vec![0; 4]);
        for d in 0..4usize {
            if en >> d & 1 == 0 {
                continue;
            }
            let (row, at) = if d < 2 {
                (&mut r1, d * 2)
            } else {
                (&mut r2, (d - 2) * 2)
            };
            let [lo, hi] = halves(dwords[d]);
            row[at] = lo;
            row[at + 1] = hi;
        }
        (Some(r1), (en & 0xC != 0).then_some(r2))
    };
    for en in [0xF, 0x7, 0xB, 0x4, 0x8, 0xC, 0x5, 0xD, 0xE] {
        let module = vertex(&[exp_inst(33, en, [0, 1, 2, 3], false)], &split_widths())
            .unwrap_or_else(|e| panic!("EN {en:#x}: {e}"));
        let outs = run_vertex(&module, dwords);
        let (want1, want2) = model(en);
        match want1 {
            Some(want) => assert_eq!(outs[&(30, 1)][..], want[..], "row 1 EN {en:#x}"),
            None => assert!(!outs.contains_key(&(30, 1)), "row 1 written at EN {en:#x}"),
        }
        match want2 {
            Some(want) => assert_eq!(outs[&(30, 2)][..], want[..], "row 2 EN {en:#x}"),
            None => assert!(!outs.contains_key(&(30, 2)), "row 2 written at EN {en:#x}"),
        }
    }
    // No enabled dword 2/3 under a split declaration: the program never
    // writes the second row, so the declaration is refused (#363 round 1).
    for en in [0x0, 0x1, 0x3] {
        assert_eq!(
            refusal(vertex(
                &[exp_inst(33, en, [0, 1, 2, 3], false)],
                &split_widths()
            )),
            "split half row",
            "EN {en:#x}"
        );
    }
}

#[test]
fn compressed_and_two_dword_packed_refuse_an_unused_split_declaration() {
    // The forms accepted before #363 emit under the half widths alone, but
    // under a split declaration they never write dwords 2/3, so the
    // declaration and the program disagree (#363 round 1, fix 4).
    let half_only = ParamWidths::with_half_rows([1, 2]);
    for export in [
        exp_inst(33, 0xF, [0, 1, 0, 0], true),
        exp_inst(33, 0x3, [0, 1, 0, 0], false),
        exp_inst(33, 0x1, [0, 1, 0, 0], false),
    ] {
        vertex(&[export], &half_only).expect("half widths");
        assert_eq!(
            refusal(vertex(&[export], &split_widths())),
            "split half row",
            "{export:x?}"
        );
    }
}

#[test]
fn a_split_export_without_first_dwords_does_not_erase_row_r() {
    // #363 round 1, fix 2: a split export enabling only dwords 2/3 must not
    // store row r's zeroed vector over an earlier export's row, in either
    // program order.
    let dwords = [0x3C00_0001, 0x7BFF_FBFF, 0x3555_4000, 0xFC00_8000];
    let first_two = exp_inst(33, 0x3, [0, 1, 0, 0], false);
    let last_two = exp_inst(33, 0xC, [0, 0, 2, 3], false);
    let want1: Vec<u32> = [halves(dwords[0]), halves(dwords[1])].concat();
    let want2: Vec<u32> = [halves(dwords[2]), halves(dwords[3])].concat();
    for exports in [[first_two, last_two], [last_two, first_two]] {
        let module = vertex(&exports, &split_widths()).expect("two split exports");
        let outs = run_vertex(&module, dwords);
        assert_eq!(outs[&(30, 1)][..], want1[..], "row 1 {exports:x?}");
        assert_eq!(outs[&(30, 2)][..], want2[..], "row 2 {exports:x?}");
    }
}

#[test]
fn a_split_export_on_one_branch_only_translates_and_writes_the_second_row() {
    // #363 round 2: dwords 2/3 exported only on the taken arm of a diamond
    // still satisfy the split declaration (the export is in the program),
    // and the taken arm writes the second row.
    //
    //   s_mov_b32 s4, 1 ; s_cmp_lg_u32 s4, 0 ; s_cbranch_scc1 -> taken
    //   exp param1 EN 0x3 v0, v1            ; not taken: row 1 only
    //   s_branch -> end
    //   taken: exp param1 EN 0xC v2, v3     ; row 2 only
    //   end: s_endpgm
    let mut words = vec![0xBE84_0381, 0xBF07_8004, 0xBF85_0003];
    words.extend(exp_inst(33, 0x3, [0, 1, 2, 3], false));
    words.push(0xBF82_0002);
    words.extend(exp_inst(33, 0xC, [0, 1, 2, 3], false));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let inputs = (0..4u8)
        .filter_map(|c| {
            let (_, value) = program.inputs.iter().find(|(r, _)| *r == Reg::V(c))?;
            Some((*value, Input::Attribute { row: 0, channel: c }))
        })
        .collect();
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).expect("empty root");
    let module = emit_vertex_root_with(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
        &split_widths(),
    )
    .expect("conditional split export");
    dump_module("vs_half_row_split_branch", &module.words);
    let dwords = [0x3C00_0001, 0x7BFF_FBFF, 0x3555_4000, 0xFC00_8000];
    let outs = run_vertex(&module, dwords);
    let want2: Vec<u32> = [halves(dwords[2]), halves(dwords[3])].concat();
    assert_eq!(outs[&(30, 2)][..], want2[..], "taken arm writes row 2");
    // The not-taken arm's row 1 export did not run: the output is unwritten.
    assert!(
        outs.get(&(30, 1)).is_none_or(|r| r.iter().all(|&v| v == 0)),
        "row 1 written on the taken arm: {:?}",
        outs.get(&(30, 1))
    );
}

#[test]
fn vertex_split_refusals_by_name() {
    let four = exp_inst(33, 0xF, [0, 1, 2, 3], false);
    let packed_next = exp_inst(34, 0x3, [0, 1, 0, 0], false);
    let compr_next = exp_inst(34, 0xF, [0, 1, 0, 0], true);
    let no_split = ParamWidths::with_half_rows([1, 2]);
    let cases: Vec<(Vec<[u32; 2]>, ParamWidths, &str)> = vec![
        // No split declaration: the previous refusal, whatever r + 1 holds.
        (vec![four], no_split.clone(), "16-bit row dword"),
        // The one-away class without a split declaration: r + 1 is another
        // exported element, so the plain export cannot split.
        (
            vec![four, packed_next],
            no_split.clone(),
            "16-bit row dword",
        ),
        // A split declaration whose pair is not two half rows.
        (
            vec![four],
            ParamWidths::with_half_rows([1]).with_split_half_rows([1]),
            "split half row",
        ),
        (
            vec![four],
            ParamWidths::with_half_rows([2]).with_split_half_rows([1]),
            "split half row",
        ),
        // r + 1 written as its own row, before or after the split export,
        // plain or compressed, is a conflict.
        (
            vec![four, packed_next],
            split_widths(),
            "split half row conflict",
        ),
        (
            vec![packed_next, four],
            split_widths(),
            "split half row conflict",
        ),
        (
            vec![four, compr_next],
            split_widths(),
            "split half row conflict",
        ),
        (vec![packed_next], split_widths(), "split half row conflict"),
        // A split at the last parameter row would declare Location 32.
        (
            vec![exp_inst(63, 0xF, [0, 1, 2, 3], false)],
            ParamWidths::with_half_rows([31, 32]).with_split_half_rows([31]),
            "split half row",
        ),
    ];
    for (exports, widths, want) in cases {
        assert_eq!(refusal(vertex(&exports, &widths)), want, "{exports:x?}");
    }
}

fn fragment_io(program: &Program) -> Io {
    let mut inputs = Vec::new();
    for (reg, index) in [(0u8, 0u8), (1, 1)] {
        if let Some((_, value)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            inputs.push((
                *value,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index,
                },
            ));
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
    emit_fragment_root_with(&program, &fragment_io(&program), &root, &[], widths)
}

/// One channel of row 1 as its two halves: a p1/p2 pair per half-word into
/// destination `d` (temps `t` for the high half's p1).
fn channel_pairs(w: &mut Vec<u32>, attr: u32, chan: u32, d: u32, t: u32) {
    w.extend(p1ll(d, attr, chan, 0, 0));
    w.extend(p2h(d, attr, chan, 0, 1, d, false));
    w.extend(p1ll(t, attr, chan, 1, 0));
    w.extend(p2h(d, attr, chan, 1, 1, t, true));
}

#[test]
fn split_pixel_pairs_read_both_rows_and_round_once() {
    let halves8 = [
        0x0001, 0x7BFF, 0xFBFF, 0x03FF, // row 1
        0x3C00, 0xC000, 0x3555, 0x4000, // row 2 (the split row's dwords 2, 3)
    ];
    let mut w = Vec::new();
    for (chan, (d, t)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        channel_pairs(&mut w, 1, chan as u32, d, t);
    }
    w.extend(fexp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    w.extend(fexp_inst(1, 0xF, [7, 9, 0, 0], true, true));
    let module = fragment(&w, &split_widths()).expect("split pairs");
    dump_module("fs_half_row_split", &module.words);
    let row1: [u32; 4] = halves8[..4]
        .iter()
        .map(|&h| widen(h))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let row2: [u32; 4] = halves8[4..]
        .iter()
        .map(|&h| widen(h))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let mut memory = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &module.words,
        &[],
        &mut memory,
        &[(30, 1, row1), (30, 2, row2)],
    );
    assert_eq!(outs[&(30, 0)][..], row1[..], "halves 0 to 3");
    assert_eq!(outs[&(30, 1)][..], row2[..], "halves 4 to 7");

    // Channel 2 rounds the loaded f32 once: the tie 1 + 1.5 ulp goes to the
    // even neighbour 0x3C02, and the kept half is the p1 placeholder's zero.
    let mut w = Vec::new();
    channel_pairs(&mut w, 1, 2, 3, 4);
    w.extend(fexp_inst(0, 0xF, [3, 3, 3, 3], false, true));
    let module = fragment(&w, &split_widths()).expect("tie pair");
    let tie = (1.0f32 + 3.0 / 2048.0).to_bits();
    let mut memory = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &module.words,
        &[],
        &mut memory,
        &[(30, 1, [0; 4]), (30, 2, [tie, 0, 0, 0])],
    );
    assert_eq!(
        outs[&(30, 0)][0],
        0x3C02,
        "channel 2 tie rounds once to even"
    );
    assert_eq!(
        outs[&(30, 0)][0] & 0xFFFF_0000,
        0,
        "kept half is the placeholder"
    );
}

#[test]
fn an_unused_split_declaration_emits_identical_fragment_words() {
    let mut w = Vec::new();
    channel_pairs(&mut w, 1, 0, 3, 4);
    w.extend(fexp_inst(0, 0xF, [3, 3, 3, 3], false, true));
    let half_only = ParamWidths::with_half_rows([1, 2]);
    let plain = fragment(&w, &half_only).expect("half widths");
    let split = fragment(&w, &split_widths()).expect("split widths");
    assert_eq!(plain.words, split.words);
}

#[test]
fn split_pixel_refusals_by_name() {
    let pair = |attr: u32, chan: u32| {
        let mut w = Vec::new();
        channel_pairs(&mut w, attr, chan, 3, 4);
        w
    };
    let no_split = ParamWidths::with_half_rows([1, 2]);
    let cases: Vec<(Vec<u32>, ParamWidths, &str)> = vec![
        // Channel 2 without the split declaration keeps its refusal, on
        // the default widths too (#363 round 1, fix 1: the base name, not
        // `interp f16 on a 32-bit row`).
        (pair(1, 2), no_split.clone(), "interp f16 channel"),
        (pair(1, 3), no_split.clone(), "interp f16 channel"),
        (pair(0, 2), ParamWidths::default(), "interp f16 channel"),
        // A split declaration whose pair is not two half rows, whichever
        // side of the pair is missing (#363 round 1, fix 1).
        (
            pair(1, 2),
            ParamWidths::with_half_rows([1]).with_split_half_rows([1]),
            "split half row",
        ),
        (
            pair(1, 2),
            ParamWidths::with_half_rows([2]).with_split_half_rows([1]),
            "split half row",
        ),
        // A split at the last parameter row would declare Location 32.
        (
            pair(31, 2),
            ParamWidths::with_half_rows([31, 32]).with_split_half_rows([31]),
            "split half row",
        ),
        // Row 2 read directly is the split row's second row used as its
        // own, by either interpolation form.
        (pair(2, 0), split_widths(), "split half row conflict"),
        (pair(2, 2), split_widths(), "split half row conflict"),
        (
            vec![vintrp(2, 4, 2, 0, 2)],
            split_widths(),
            "split half row conflict",
        ),
        // The previous names are unchanged where they applied.
        (
            pair(1, 0),
            ParamWidths::default(),
            "interp f16 on a 32-bit row",
        ),
        (
            vec![vintrp(2, 4, 1, 2, 2)],
            ParamWidths::with_half_rows([1]),
            "split half row",
        ),
    ];
    for (words, widths, want) in cases {
        assert_eq!(refusal(fragment(&words, &widths)), want);
    }

    // RFC 0015 F3: `v_interp_mov_f32 p0` on a split half row reads both slot 0
    // (`Location 1`) and slot 1 (`Location 2`) and repacks `(lo, hi)` exactly.
    let mut split_mov = vec![
        vintrp(2, 4, 1, 0, 2),
        vintrp(2, 5, 1, 1, 2),
        vintrp(2, 6, 1, 2, 2),
        vintrp(2, 7, 1, 3, 2),
    ];
    split_mov.extend(fexp_inst(0, 0xF, [4, 5, 6, 7], false, true));
    let split_mod = fragment(&split_mov, &split_widths()).expect("split 16-bit v_interp_mov_f32");
    dump_module("fs_half_split_mov", &split_mod.words);
    let dwords = [0x7BFF_0001u32, 0x03FF_FBFF, 0x8000_0000, 0xFC00_7C00];
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(
        &split_mod.words,
        &[],
        &mut mem,
        &[
            (
                30,
                1,
                [
                    widen(dwords[0] & 0xFFFF),
                    widen(dwords[0] >> 16),
                    widen(dwords[1] & 0xFFFF),
                    widen(dwords[1] >> 16),
                ],
            ),
            (
                30,
                2,
                [
                    widen(dwords[2] & 0xFFFF),
                    widen(dwords[2] >> 16),
                    widen(dwords[3] & 0xFFFF),
                    widen(dwords[3] >> 16),
                ],
            ),
        ],
    );
    assert_eq!(out[&(30, 0)], dwords);
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

/// `gfxstage --f16io`'s split pair (#363), word for word
/// (`bin/gfxstage/f16split.rs`; change both): the vertex program exports
/// rows 0 and 1 as one plain 4-dword export split across them, the pixel
/// program reads `attr0` channels 0 to 3 (2 and 3 are row 1's) and writes
/// both rows' halves to two targets.
#[test]
fn the_vertex_split_demo_pair_carries_eight_halves_through_both_rows() {
    let halves8 = [
        0x0001, 0x7BFF, 0xFBFF, 0x03FF, 0x3C00, 0xC000, 0x3555, 0x4000,
    ];
    let pack = |i: usize| halves8[2 * i] | halves8[2 * i + 1] << 16;
    let mut vs = vec![
        vop1(0x01, 2, 128),
        vop1(0x01, 3, 242),
        vop1(0x01, 4, 255),
        pack(0),
        vop1(0x01, 5, 255),
        pack(1),
        vop1(0x01, 6, 255),
        pack(2),
        vop1(0x01, 7, 255),
        pack(3),
    ];
    vs.extend(exp_inst(32, 0xF, [4, 5, 6, 7], false));
    let mut pos = exp_inst(12, 0xF, [0, 1, 2, 3], false);
    pos[0] |= 1 << 11;
    vs.extend(pos);
    let widths = ParamWidths::with_half_rows([0, 1]).with_split_half_rows([0]);
    let mut words = vs;
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let inputs = (0..2u8)
        .filter_map(|c| {
            let (_, value) = program.inputs.iter().find(|(r, _)| *r == Reg::V(c))?;
            Some((*value, Input::Attribute { row: 0, channel: c }))
        })
        .collect();
    let vio = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).expect("empty root");
    let vertex = emit_vertex_root_with(
        &program,
        &vio,
        &root,
        &[],
        VertexOptions::default(),
        &widths,
    )
    .expect("vertex");
    dump_module("vs_half_row_split_demo", &vertex.words);
    let mut memory = std::collections::BTreeMap::new();
    let rows = eval_spirv_stage(&vertex.words, &[], &mut memory, &[(30, 0, [0; 4])]);
    let row = |r: u32| -> [u32; 4] { rows[&(30, r)].clone().try_into().unwrap() };
    let want1: [u32; 4] = halves8[..4]
        .iter()
        .map(|&h| widen(h))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let want2: [u32; 4] = halves8[4..]
        .iter()
        .map(|&h| widen(h))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert_eq!(row(0), want1, "vertex row 0");
    assert_eq!(row(1), want2, "vertex row 1");

    let mut w = Vec::new();
    for (chan, (d, t)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        channel_pairs(&mut w, 0, chan as u32, d, t);
    }
    w.extend(fexp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    w.extend(fexp_inst(1, 0xF, [7, 9, 0, 0], true, true));
    let pixel = fragment(&w, &widths).expect("fragment");
    dump_module("fs_half_row_split_demo", &pixel.words);
    let colours = eval_spirv_stage(
        &pixel.words,
        &[],
        &mut memory,
        &[(30, 0, want1), (30, 1, want2)],
    );
    assert_eq!(colours[&(30, 0)][..], want1[..], "target 0");
    assert_eq!(colours[&(30, 1)][..], want2[..], "target 1");
}

#[test]
fn check_param_link_sees_the_split_declaration() {
    let split = split_widths();
    let no_split = ParamWidths::with_half_rows([1, 2]);
    assert!(check_param_link(&split, &split, &[1, 2]).is_ok());
    assert!(check_param_link(&ParamWidths::default(), &ParamWidths::default(), &[1, 2]).is_ok());
    for rows in [&[1][..], &[1, 2][..]] {
        assert!(matches!(
            check_param_link(&split, &no_split, rows),
            Err(ShaderError::Unsupported {
                what: "param width mismatch",
                ..
            })
        ));
        assert!(matches!(
            check_param_link(&no_split, &split, rows),
            Err(ShaderError::Unsupported {
                what: "param width mismatch",
                ..
            })
        ));
    }
    // Row 2 alone does not name the split; the caller passes the split row.
    assert!(check_param_link(&split, &no_split, &[2]).is_ok());
}

fn eval_fs_with_memory(
    module: &SpirvModule,
    inputs: &[(u32, u32, [u32; 4])],
) -> std::collections::HashMap<(u32, u32), Vec<u32>> {
    let mut memory = std::collections::BTreeMap::new();
    eval_spirv_stage(&module.words, &[], &mut memory, inputs)
}

fn s_mov_b32_lit(sgpr: u32, lit: u32) -> [u32; 2] {
    [0xBE80_0000 | (sgpr << 16) | (3 << 8) | 0xFF, lit]
}

fn v_mov_b32_lit(vdst: u32, lit: u32) -> [u32; 2] {
    [vop1(1, vdst, 255), lit]
}

#[test]
fn s1_one_away_16bit_neighbor_pack_and_explicit_target() {
    // VS exports param0 (EN=0xF, 8 halves) + param1 (EN=0x3, 4 halves)
    // and also with compressed param1 (compr EN=0xF).
    // FS reads attr0.xyzw + attr1.xy and writes 3 targets (MRT0..2).
    let named_dwords: [u32; 6] = [
        0x7BFF_0001,
        0x03FF_FBFF,
        0xC000_3C00,
        0x4000_3555,
        0xFC00_7C00,
        0x7E00_8000,
    ];
    let mut vs_words_plain = Vec::new();
    vs_words_plain.extend(exp_inst(32, 0xF, [0, 1, 2, 3], false));
    vs_words_plain.extend(exp_inst(33, 0x3, [4, 5, 0, 0], false));
    vs_words_plain.push(S_ENDPGM);
    let vs_prog_plain = build(&vs_words_plain, false);
    let vs_io_of = |prog: &Program| {
        let mut inputs = Vec::new();
        for i in 0..6u8 {
            if let Some((_, val)) = prog.inputs.iter().find(|(r, _)| *r == Reg::V(i)) {
                inputs.push((
                    *val,
                    Input::Attribute {
                        row: i / 4,
                        channel: i % 4,
                    },
                ));
            }
        }
        Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        }
    };

    let mut vs_words_compr = Vec::new();
    vs_words_compr.extend(exp_inst(32, 0xF, [0, 1, 2, 3], false));
    vs_words_compr.extend(exp_inst(33, 0xF, [4, 5, 0, 0], true));
    vs_words_compr.push(S_ENDPGM);
    let vs_prog_compr = build(&vs_words_compr, false);

    let mut fs_w = Vec::new();
    for (chan, (d, t)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        channel_pairs(&mut fs_w, 0, chan as u32, d, t);
    }
    for (chan, (d, t)) in [(11, 12), (13, 14)].into_iter().enumerate() {
        channel_pairs(&mut fs_w, 1, chan as u32, d, t);
    }
    fs_w.extend(fexp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    fs_w.extend(fexp_inst(1, 0xF, [7, 9, 0, 0], true, false));
    fs_w.extend(fexp_inst(2, 0xF, [11, 13, 0, 0], true, true));
    let fs_prog = {
        let mut w = fs_w.clone();
        w.push(S_ENDPGM);
        build(&w, false)
    };

    let root = RootBlock::layout(&[], false).expect("empty root");
    let packed =
        ParamWidths::pack_locations([(0, true, true), (1, true, false)]).expect("pack S1 16-bit");
    let explicit = ParamWidths::with_half_rows([0, 1]).with_split_half_row_targets([(0, 2)]);
    assert_eq!(packed.primary_location(0), 0);
    assert_eq!(packed.split_location(0), Some(1));
    assert_eq!(packed.primary_location(1), 2);
    assert_eq!(explicit.primary_location(0), 0);
    assert_eq!(explicit.split_location(0), Some(2));
    assert_eq!(explicit.primary_location(1), 1);

    for (tag, widths) in [("pack", &packed), ("explicit", &explicit)] {
        check_param_link(widths, widths, &[0, 1]).expect("link");
        let fs_mod = emit_fragment_root_with(&fs_prog, &fragment_io(&fs_prog), &root, &[], widths)
            .expect("fs");
        dump_module(&format!("fs_s1_16bit_{tag}"), &fs_mod.words);

        for (vtag, vs_prog) in [("plain", &vs_prog_plain), ("compr", &vs_prog_compr)] {
            let vs_mod = emit_vertex_root_with(
                vs_prog,
                &vs_io_of(vs_prog),
                &root,
                &[],
                VertexOptions::default(),
                widths,
            )
            .expect("vs");
            dump_module(&format!("vs_s1_16bit_{tag}_{vtag}"), &vs_mod.words);

            let mut patterns = vec![named_dwords];
            for lo in (0..=0xFFFFu32).step_by(8191).chain([0xFFFE, 0xFFFF]) {
                let hi = !lo & 0xFFFF;
                patterns.push([
                    lo | (hi << 16),
                    hi | (lo << 16),
                    (lo ^ 0x5555) | (hi << 16),
                    (hi ^ 0xAAAA) | (lo << 16),
                    lo | ((lo ^ 0x0F0F) << 16),
                    hi | ((hi ^ 0xF0F0) << 16),
                ]);
            }
            for dwords in patterns {
                let mut memory = std::collections::BTreeMap::new();
                let vs_out = eval_spirv_stage(
                    &vs_mod.words,
                    &[],
                    &mut memory,
                    &[
                        (30, 0, [dwords[0], dwords[1], dwords[2], dwords[3]]),
                        (30, 1, [dwords[4], dwords[5], 0, 0]),
                    ],
                );
                let l0: [u32; 4] = vs_out[&(30, u32::from(widths.primary_location(0)))]
                    .clone()
                    .try_into()
                    .unwrap();
                let l1: [u32; 4] = vs_out[&(30, u32::from(widths.split_location(0).unwrap()))]
                    .clone()
                    .try_into()
                    .unwrap();
                let l2: [u32; 4] = vs_out[&(30, u32::from(widths.primary_location(1)))]
                    .clone()
                    .try_into()
                    .unwrap();
                assert_eq!(l0[..], [halves(dwords[0]), halves(dwords[1])].concat()[..]);
                assert_eq!(l1[..], [halves(dwords[2]), halves(dwords[3])].concat()[..]);
                assert_eq!(l2[..], [halves(dwords[4]), halves(dwords[5])].concat()[..]);

                let fs_in = [
                    (30, u32::from(widths.primary_location(0)), l0),
                    (30, u32::from(widths.split_location(0).unwrap()), l1),
                    (30, u32::from(widths.primary_location(1)), l2),
                ];
                let canonicalize_nan = |dword: u32, widened: &[u32]| {
                    let h0 = dword & 0xFFFF;
                    let h1 = dword >> 16;
                    let c0 = if (h0 & 0x7FFF) > 0x7C00 {
                        widen(0x7E00)
                    } else {
                        widened[0]
                    };
                    let c1 = if (h1 & 0x7FFF) > 0x7C00 {
                        widen(0x7E00)
                    } else {
                        widened[1]
                    };
                    [c0, c1]
                };
                let want_fs0 = [
                    canonicalize_nan(dwords[0], &l0[0..2]),
                    canonicalize_nan(dwords[1], &l0[2..4]),
                ]
                .concat();
                let want_fs1 = [
                    canonicalize_nan(dwords[2], &l1[0..2]),
                    canonicalize_nan(dwords[3], &l1[2..4]),
                ]
                .concat();
                let want_fs2 = [
                    canonicalize_nan(dwords[4], &l2[0..2]),
                    canonicalize_nan(dwords[5], &l2[2..4]),
                ]
                .concat();
                let fs_out = eval_fs_with_memory(&fs_mod, &fs_in);
                assert_eq!(fs_out[&(30, 0)][..], want_fs0[..], "{tag}/{vtag} mrt0");
                assert_eq!(fs_out[&(30, 1)][..], want_fs1[..], "{tag}/{vtag} mrt1");
                assert_eq!(fs_out[&(30, 2)][..], want_fs2[..], "{tag}/{vtag} mrt2");
            }
        }
    }

    // RNE single-rounding tie (1 + 1.5 ulp -> 0x3C02) on attr0.z/w and attr1.x/y.
    let tie = (1.0f32 + 3.0 / 2048.0).to_bits();
    let fs_mod = emit_fragment_root_with(&fs_prog, &fragment_io(&fs_prog), &root, &[], &packed)
        .expect("fs tie");
    let fs_out = eval_fs_with_memory(
        &fs_mod,
        &[
            (30, 0, [0; 4]),
            (30, 1, [tie, tie, tie, tie]),
            (30, 2, [tie, tie, tie, tie]),
        ],
    );
    assert_eq!(fs_out[&(30, 1)], [widen(0x3C02); 4]);
    assert_eq!(fs_out[&(30, 2)], [widen(0x3C02); 4]);
}

#[test]
fn s1_one_away_32bit_neighbor_interpolated_and_flat() {
    // VS exports param0 (EN=0xF, 8 halves) + param1 (EN=0xF, 4 f32s).
    let mut vs_words = Vec::new();
    vs_words.extend(exp_inst(32, 0xF, [0, 1, 2, 3], false));
    vs_words.extend(exp_inst(33, 0xF, [4, 5, 6, 7], false));
    vs_words.push(S_ENDPGM);
    let vs_prog = build(&vs_words, false);
    let vs_inputs = (0..8u8)
        .filter_map(|i| {
            let (_, v) = vs_prog.inputs.iter().find(|(r, _)| *r == Reg::V(i))?;
            Some((
                *v,
                Input::Attribute {
                    row: i / 4,
                    channel: i % 4,
                },
            ))
        })
        .collect();
    let vs_io = Io {
        inputs: vs_inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths =
        ParamWidths::pack_locations([(0, true, true), (1, false, false)]).expect("pack S1 32-bit");
    check_param_link(&widths, &widths, &[0, 1]).expect("link");
    let root = RootBlock::layout(&[], false).expect("empty root");
    let vs_mod = emit_vertex_root_with(
        &vs_prog,
        &vs_io,
        &root,
        &[],
        VertexOptions::default(),
        &widths,
    )
    .expect("vs");
    dump_module("vs_s1_32bit_neighbor", &vs_mod.words);

    let halves_in = [0x7BFF_0001u32, 0x03FF_FBFF, 0xC000_3C00, 0x4000_3555];
    let f32_in = [0x0000_0001u32, 0x7FC0_1234, 0xFFFF_FFFF, 0x3F80_0000];
    let mut mem = std::collections::BTreeMap::new();
    let vs_out = eval_spirv_stage(
        &vs_mod.words,
        &[],
        &mut mem,
        &[(30, 0, halves_in), (30, 1, f32_in)],
    );
    let loc0: [u32; 4] = vs_out[&(30, 0)].clone().try_into().unwrap();
    let loc1: [u32; 4] = vs_out[&(30, 1)].clone().try_into().unwrap();
    let loc2: [u32; 4] = vs_out[&(30, 2)].clone().try_into().unwrap();
    assert_eq!(
        loc0[..],
        [halves(halves_in[0]), halves(halves_in[1])].concat()[..]
    );
    assert_eq!(
        loc1[..],
        [halves(halves_in[2]), halves(halves_in[3])].concat()[..]
    );
    assert_eq!(loc2, f32_in);

    // FS 1: attr0.xyzw (f16) + attr1.xyzw (interpolated f32).
    let mut fs_interp = Vec::new();
    for (chan, (d, t)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        channel_pairs(&mut fs_interp, 0, chan as u32, d, t);
    }
    for ch in 0..4u32 {
        fs_interp.push(vintrp(0, 11 + ch, 1, ch, 0));
        fs_interp.push(vintrp(1, 11 + ch, 1, ch, 1));
    }
    fs_interp.extend(fexp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    fs_interp.extend(fexp_inst(1, 0xF, [7, 9, 0, 0], true, false));
    fs_interp.extend(fexp_inst(2, 0xF, [11, 12, 13, 14], false, true));
    let fs_interp_mod = fragment(&fs_interp, &widths).expect("fs interp");
    dump_module("fs_s1_32bit_interp", &fs_interp_mod.words);
    let out1 = eval_fs_with_memory(
        &fs_interp_mod,
        &[(30, 0, loc0), (30, 1, loc1), (30, 2, loc2)],
    );
    assert_eq!(out1[&(30, 0)][..], loc0[..]);
    assert_eq!(out1[&(30, 1)][..], loc1[..]);
    assert_eq!(out1[&(30, 2)][..], f32_in[..]);

    // FS 2: attr0.xyzw (f16) + attr1.xyzw (flat v_interp_mov_f32).
    let mut fs_flat = Vec::new();
    for (chan, (d, t)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        channel_pairs(&mut fs_flat, 0, chan as u32, d, t);
    }
    for ch in 0..4u32 {
        fs_flat.push(vintrp(2, 11 + ch, 1, ch, 2)); // v_interp_mov_f32 v[11+ch], p0, attr1.ch
    }
    fs_flat.extend(fexp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    fs_flat.extend(fexp_inst(1, 0xF, [7, 9, 0, 0], true, false));
    fs_flat.extend(fexp_inst(2, 0xF, [11, 12, 13, 14], false, true));
    let fs_flat_mod = fragment(&fs_flat, &widths).expect("fs flat");
    dump_module("fs_s1_32bit_flat", &fs_flat_mod.words);
    let out2 = eval_fs_with_memory(&fs_flat_mod, &[(30, 0, loc0), (30, 1, loc1), (30, 2, loc2)]);
    assert_eq!(out2[&(30, 0)][..], loc0[..]);
    assert_eq!(out2[&(30, 1)][..], loc1[..]);
    assert_eq!(out2[&(30, 2)][..], f32_in[..]);
}

#[test]
fn s2_consecutive_split_rows_pack_locations() {
    let mut vs_words = Vec::new();
    vs_words.extend(exp_inst(32, 0xF, [0, 1, 2, 3], false));
    vs_words.extend(exp_inst(33, 0xF, [4, 5, 6, 7], false));
    vs_words.push(S_ENDPGM);
    let vs_prog = build(&vs_words, false);
    let vs_inputs = (0..8u8)
        .filter_map(|i| {
            let (_, v) = vs_prog.inputs.iter().find(|(r, _)| *r == Reg::V(i))?;
            Some((
                *v,
                Input::Attribute {
                    row: i / 4,
                    channel: i % 4,
                },
            ))
        })
        .collect();
    let vs_io = Io {
        inputs: vs_inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let widths = ParamWidths::pack_locations([(0, true, true), (1, true, true)])
        .expect("pack consecutive splits");
    assert_eq!(widths.primary_location(0), 0);
    assert_eq!(widths.split_location(0), Some(1));
    assert_eq!(widths.primary_location(1), 2);
    assert_eq!(widths.split_location(1), Some(3));
    check_param_link(&widths, &widths, &[0, 1]).expect("link");

    let root = RootBlock::layout(&[], false).expect("empty root");
    let vs_mod = emit_vertex_root_with(
        &vs_prog,
        &vs_io,
        &root,
        &[],
        VertexOptions::default(),
        &widths,
    )
    .expect("vs s2");
    dump_module("vs_s2_consecutive_splits", &vs_mod.words);

    let mut fs_w = Vec::new();
    for (row, regs) in [
        (0u32, [(3, 4), (5, 6), (7, 8), (9, 10)]),
        (1u32, [(11, 12), (13, 14), (15, 16), (17, 18)]),
    ] {
        for (chan, (d, t)) in regs.into_iter().enumerate() {
            channel_pairs(&mut fs_w, row, chan as u32, d, t);
        }
    }
    fs_w.extend(fexp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    fs_w.extend(fexp_inst(1, 0xF, [7, 9, 0, 0], true, false));
    fs_w.extend(fexp_inst(2, 0xF, [11, 13, 0, 0], true, false));
    fs_w.extend(fexp_inst(3, 0xF, [15, 17, 0, 0], true, true));
    let fs_mod = fragment(&fs_w, &widths).expect("fs s2");
    dump_module("fs_s2_consecutive_splits", &fs_mod.words);

    let r0 = [0x7BFF_0001u32, 0x03FF_FBFF, 0xC000_3C00, 0x4000_3555];
    let r1 = [0xFC00_7C00u32, 0x7E00_8000, 0x0400_03FF, 0xBC01_3C01];
    let mut mem = std::collections::BTreeMap::new();
    let vs_out = eval_spirv_stage(&vs_mod.words, &[], &mut mem, &[(30, 0, r0), (30, 1, r1)]);
    let locs: [[u32; 4]; 4] =
        std::array::from_fn(|l| vs_out[&(30, l as u32)].clone().try_into().unwrap());
    assert_eq!(locs[0][..], [halves(r0[0]), halves(r0[1])].concat()[..]);
    assert_eq!(locs[1][..], [halves(r0[2]), halves(r0[3])].concat()[..]);
    assert_eq!(locs[2][..], [halves(r1[0]), halves(r1[1])].concat()[..]);
    assert_eq!(locs[3][..], [halves(r1[2]), halves(r1[3])].concat()[..]);

    let fs_out = eval_fs_with_memory(
        &fs_mod,
        &[
            (30, 0, locs[0]),
            (30, 1, locs[1]),
            (30, 2, locs[2]),
            (30, 3, locs[3]),
        ],
    );
    for l in 0..4u32 {
        assert_eq!(fs_out[&(30, l)][..], locs[l as usize][..], "mrt {l}");
    }
}

#[test]
fn s3_param31_split_pack_and_explicit_target() {
    let packed = ParamWidths::pack_locations([(31, true, true)]).expect("pack param31");
    let explicit = ParamWidths::with_half_rows([31]).with_split_half_row_targets([(31, 0)]);
    let vs_export = [exp_inst(63, 0xF, [0, 1, 2, 3], false)];

    let mut fs_w = Vec::new();
    for (chan, (d, t)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        channel_pairs(&mut fs_w, 31, chan as u32, d, t);
    }
    fs_w.extend(fexp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    fs_w.extend(fexp_inst(1, 0xF, [7, 9, 0, 0], true, true));

    let dwords = [0x7BFF_0001u32, 0x03FF_FBFF, 0xC000_3C00, 0x4000_3555];
    let want0 = [halves(dwords[0]), halves(dwords[1])].concat();
    let want1 = [halves(dwords[2]), halves(dwords[3])].concat();

    for (tag, widths, loc0, loc1) in [
        ("pack", &packed, 0u32, 1u32),
        ("explicit", &explicit, 31u32, 0u32),
    ] {
        check_param_link(widths, widths, &[31]).expect("link");
        let vs_mod = vertex(&vs_export, widths).expect("vs param31");
        let fs_mod = fragment(&fs_w, widths).expect("fs param31");
        dump_module(&format!("vs_s3_param31_{tag}"), &vs_mod.words);
        dump_module(&format!("fs_s3_param31_{tag}"), &fs_mod.words);
        let vs_out = run_vertex(&vs_mod, dwords);
        assert_eq!(vs_out[&(30, loc0)][..], want0[..]);
        assert_eq!(vs_out[&(30, loc1)][..], want1[..]);
        let fs_out = eval_fs_with_memory(
            &fs_mod,
            &[
                (30, loc0, want0.clone().try_into().unwrap()),
                (30, loc1, want1.clone().try_into().unwrap()),
            ],
        );
        assert_eq!(fs_out[&(30, 0)][..], want0[..]);
        assert_eq!(fs_out[&(30, 1)][..], want1[..]);
    }
}

#[test]
fn s4_unpacked_4x_f16_across_xyzw_ignores_hi_poison() {
    // VS packs 4 scalar f16s into low halves of v0..v3 with poison in high halves.
    let mut vs_w = Vec::new();
    let vals = [0x7E01_0001u32, 0xBEEF_7BFF, 0xDEAD_FBFF, 0xCAFE_3C00];
    for (i, &val) in vals.iter().enumerate() {
        vs_w.extend(v_mov_b32_lit(i as u32, val));
    }
    vs_w.extend(exp_inst(32, 0xF, [0, 1, 2, 3], false));
    let widths = ParamWidths::pack_locations([(0, true, true)]).expect("pack s4");
    let vs_mod = {
        let mut w = vs_w;
        w.push(S_ENDPGM);
        let program = build(&w, false);
        let io = Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let root = RootBlock::layout(&[], false).expect("empty root");
        emit_vertex_root_with(&program, &io, &root, &[], VertexOptions::default(), &widths)
            .expect("vs s4")
    };
    dump_module("vs_s4_unpacked_4x_f16", &vs_mod.words);
    let vs_out = run_vertex(&vs_mod, [0; 4]);
    let loc0: [u32; 4] = vs_out[&(30, 0)].clone().try_into().unwrap();
    let loc1: [u32; 4] = vs_out[&(30, 1)].clone().try_into().unwrap();

    // FS reads only word = 0 of attr0.x/.y/.z/.w into 2 output VGPRs (op_sel[3]=0/1).
    let mut fs_w = Vec::new();
    // chan 0 word 0 -> v3.lo, chan 1 word 0 -> v3.hi
    fs_w.extend(p1ll(3, 0, 0, 0, 0));
    fs_w.extend(p2h(3, 0, 0, 0, 1, 3, false));
    fs_w.extend(p1ll(4, 0, 1, 0, 0));
    fs_w.extend(p2h(3, 0, 1, 0, 1, 4, true));
    // chan 2 word 0 -> v5.lo, chan 3 word 0 -> v5.hi
    fs_w.extend(p1ll(5, 0, 2, 0, 0));
    fs_w.extend(p2h(5, 0, 2, 0, 1, 5, false));
    fs_w.extend(p1ll(6, 0, 3, 0, 0));
    fs_w.extend(p2h(5, 0, 3, 0, 1, 6, true));
    fs_w.extend(fexp_inst(0, 0xF, [3, 5, 0, 0], true, true));
    let fs_mod = fragment(&fs_w, &widths).expect("fs s4");
    dump_module("fs_s4_unpacked_4x_f16", &fs_mod.words);
    let fs_out = eval_fs_with_memory(&fs_mod, &[(30, 0, loc0), (30, 1, loc1)]);
    assert_eq!(
        fs_out[&(30, 0)],
        [widen(0x0001), widen(0x7BFF), widen(0xFBFF), widen(0x3C00)]
    );
}

#[test]
fn s6_partial_multi_export_vertex_preservation() {
    let dwords = [0x7BFF_0001u32, 0x03FF_FBFF, 0xC000_3C00, 0x4000_3555];
    let split = ParamWidths::pack_locations([(0, true, true)]).expect("split");
    let half = ParamWidths::with_half_rows([0]);
    let want0 = [halves(dwords[0]), halves(dwords[1])].concat();
    let want1 = [halves(dwords[2]), halves(dwords[3])].concat();

    // (1) EN=0x1 then EN=0x2 on half row 0 (same Loc 0).
    let m1 = vertex(
        &[
            exp_inst(32, 0x1, [0, 0, 0, 0], false),
            exp_inst(32, 0x2, [0, 1, 0, 0], false),
        ],
        &half,
    )
    .expect("en 0x1+0x2");
    dump_module("vs_s6_en1_en2", &m1.words);
    assert_eq!(run_vertex(&m1, dwords)[&(30, 0)][..], want0[..]);

    // (2) EN=0x5 then EN=0xA interleaved across both Locations.
    let m2 = vertex(
        &[
            exp_inst(32, 0x5, [0, 0, 2, 0], false),
            exp_inst(32, 0xA, [0, 1, 0, 3], false),
        ],
        &split,
    )
    .expect("en 0x5+0xA");
    dump_module("vs_s6_en5_enA", &m2.words);
    let o2 = run_vertex(&m2, dwords);
    assert_eq!(o2[&(30, 0)][..], want0[..]);
    assert_eq!(o2[&(30, 1)][..], want1[..]);

    // (3) EN=0x4 then EN=0x8 on Loc 1 (with EN=0x3 on Loc 0 first).
    let m3 = vertex(
        &[
            exp_inst(32, 0x3, [0, 1, 0, 0], false),
            exp_inst(32, 0x4, [0, 0, 2, 0], false),
            exp_inst(32, 0x8, [0, 0, 0, 3], false),
        ],
        &split,
    )
    .expect("en 0x4+0x8");
    dump_module("vs_s6_en4_en8", &m3.words);
    let o3 = run_vertex(&m3, dwords);
    assert_eq!(o3[&(30, 0)][..], want0[..]);
    assert_eq!(o3[&(30, 1)][..], want1[..]);

    // (4) Compressed EN=0x3 then plain EN=0xE.
    let m4 = vertex(
        &[
            exp_inst(32, 0x3, [0, 0, 0, 0], true),
            exp_inst(32, 0xE, [0, 1, 2, 3], false),
        ],
        &split,
    )
    .expect("compr 0x3 + plain 0xE");
    dump_module("vs_s6_compr3_plainE", &m4.words);
    let o4 = run_vertex(&m4, dwords);
    assert_eq!(o4[&(30, 0)][..], want0[..]);
    assert_eq!(o4[&(30, 1)][..], want1[..]);

    // (5) 32-bit partial multi-export EN=0x1 then EN=0x2.
    let m5 = vertex(
        &[
            exp_inst(32, 0x1, [0, 0, 0, 0], false),
            exp_inst(32, 0x2, [0, 1, 0, 0], false),
        ],
        &ParamWidths::default(),
    )
    .expect("f32 en 0x1+0x2");
    dump_module("vs_s6_f32_en1_en2", &m5.words);
    assert_eq!(
        run_vertex(&m5, dwords)[&(30, 0)][..],
        [dwords[0], dwords[1], 0, 0][..]
    );

    // (6) Diamond branch: entry EN=0x1, taken EN=0x2, not-taken EN=0x4, join EN=0x8.
    let mut bw = Vec::new();
    bw.extend(exp_inst(32, 0x1, [0, 0, 0, 0], false)); // entry writes d0
    bw.push(0xBF07_8000); // s_cmp_lg_u32 s0, 0
    bw.push(0xBF85_0003); // s_cbranch_scc1 -> taken (+3 dwords)
    bw.extend(exp_inst(32, 0x4, [0, 0, 2, 0], false)); // not_taken writes d2
    bw.push(0xBF82_0002); // s_branch -> join (+2 dwords)
    bw.extend(exp_inst(32, 0x2, [0, 1, 0, 0], false)); // taken writes d1
    bw.extend(exp_inst(32, 0x8, [0, 0, 0, 3], false)); // join writes d3
    bw.push(S_ENDPGM);
    let bprog = build(&bw, false);
    let b_inputs: Vec<(Value, Input)> = (0..4u8)
        .filter_map(|c| {
            let (_, v) = bprog.inputs.iter().find(|(r, _)| *r == Reg::V(c))?;
            Some((*v, Input::Attribute { row: 0, channel: c }))
        })
        .collect();
    let bio = Io {
        inputs: b_inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bmod = emit_vertex_root_with(
        &bprog,
        &bio,
        &root,
        &[(0, SgprBinding::Constant { field: 0, dword: 0 })],
        VertexOptions::default(),
        &split,
    )
    .expect("diamond s6");
    dump_module("vs_s6_diamond_partial", &bmod.words);
    let mut mem = std::collections::BTreeMap::new();
    let out_taken = eval_spirv_stage(&bmod.words, &[1], &mut mem, &[(30, 0, dwords)]);
    assert_eq!(out_taken[&(30, 0)][..], want0[..]);
    assert_eq!(out_taken[&(30, 1)][..], [0, 0, want1[2], want1[3]][..]);
    let out_not = eval_spirv_stage(&bmod.words, &[0], &mut mem, &[(30, 0, dwords)]);
    assert_eq!(out_not[&(30, 0)][..], [want0[0], want0[1], 0, 0][..]);
    assert_eq!(out_not[&(30, 1)][..], want1[..]);

    // (7) VS f16 ALU chain + OpPhi feeding exp param0 EN=0xF.
    let mut aw = Vec::new();
    aw.extend(v_mov_b32_lit(4, 1.0f32.to_bits()));
    aw.extend(v_mov_b32_lit(5, (-2.0f32).to_bits()));
    // v6 = v_cvt_pkrtz_f16_f32 v4, v5 -> (1.0, -2.0) = 0xC000_3C00
    aw.push((0x2F << 25) | (6 << 17) | (5 << 9) | (256 + 4));
    // v7 = v_pack_b32_f16 v4(=0x3C00), v5(=0x4000)
    aw.extend(v_mov_b32_lit(8, 0x3C00));
    aw.extend(v_mov_b32_lit(9, 0x4000));
    aw.extend([0xD711_0007, (256 + 9) << 9 | (256 + 8)]); // v_pack_b32_f16 v7, v8, v9
    // v7 = v_add_f16 v7, v8, v8 op_sel[3]=1 -> hi = 2.0 (0x4000), lo preserved (0x3C00)
    aw.extend([0xD532_4007, (256 + 8) << 9 | (256 + 8)]);
    // v10 = branch phi over v_fma_mixlo_f16 / v_fma_mixhi_f16
    aw.push(0xBF07_8000); // s_cmp_lg_u32 s0, 0
    aw.push(0xBF85_0003); // s_cbranch_scc1 -> taken
    aw.extend(v_mov_b32_lit(10, 0x3555_0001));
    aw.push(0xBF82_0002); // s_branch -> join
    aw.extend(v_mov_b32_lit(10, 0x7BFF_FBFF));
    aw.extend(exp_inst(32, 0xF, [6, 7, 10, 10], false));
    aw.push(S_ENDPGM);
    let aprog = build(&aw, false);
    let amod = emit_vertex_root_with(
        &aprog,
        &Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        },
        &root,
        &[(0, SgprBinding::Constant { field: 0, dword: 0 })],
        VertexOptions::default(),
        &split,
    )
    .expect("vs alu phi s6");
    dump_module("vs_s6_alu_phi", &amod.words);
    let aout = eval_spirv_stage(&amod.words, &[0], &mut mem, &[]);
    assert_eq!(
        aout[&(30, 0)][..],
        [widen(0x3C00), widen(0xC000), widen(0x3C00), widen(0x4000)][..]
    );
    assert_eq!(
        aout[&(30, 1)][..],
        [widen(0x0001), widen(0x3555), widen(0x0001), widen(0x3555)][..]
    );

    // (8) FS: cross-pair D != S2 keeping phi-merged old_dst, p1 merged across branch OpPhi,
    // plus tracked RTZ on attr0.z.
    let mut fw = Vec::new();
    // old_dst v8 merged across branch phi: 0x1111_0000 or 0x2222_0000
    fw.push(0xBF07_8000); // s_cmp_lg_u32 s0, 0
    fw.push(0xBF85_0003); // s_cbranch_scc1 -> taken
    fw.extend(v_mov_b32_lit(8, 0x1111_0000));
    fw.push(0xBF82_0002);
    fw.extend(v_mov_b32_lit(8, 0x2222_0000));
    // p1 merged across branch phi into v4
    fw.push(0xBF07_8000);
    fw.push(0xBF85_0003);
    fw.extend(p1ll(4, 0, 2, 0, 0));
    fw.push(0xBF82_0002);
    fw.extend(p1ll(4, 0, 2, 0, 0));
    // RTZ mode on attr0.z -> writes v8.lo, keeps v8.hi!
    fw.extend([0xBA80_0000 | (1 << 11) | (2 << 6) | 1, 3]);
    fw.extend(p2h(8, 0, 2, 0, 1, 4, false));
    fw.extend(fexp_inst(0, 0xF, [8, 8, 8, 8], false, true));
    fw.push(S_ENDPGM);
    let fprog = build(&fw, false);
    let fmod = emit_fragment_root_with(
        &fprog,
        &fragment_io(&fprog),
        &root,
        &[(0, SgprBinding::Constant { field: 0, dword: 0 })],
        &split,
    )
    .expect("fs s6 rtz phi");
    dump_module("fs_s6_rtz_phi", &fmod.words);
    let tie = (1.0f32 + 3.0 / 2048.0).to_bits();
    let fout = eval_spirv_stage(&fmod.words, &[1], &mut mem, &[(30, 1, [tie, 0, 0, 0])]);
    // Under RTZ, tie rounds to 0x3C01 and keeps 0x2222 in upper 16 bits!
    assert_eq!(fout[&(30, 0)][0], 0x2222_3C01);
}

#[test]
fn param_location_and_split_refusals_by_name() {
    let vs_two = [
        exp_inst(32, 0x3, [0, 1, 0, 0], false),
        exp_inst(33, 0x3, [2, 3, 0, 0], false),
    ];
    let vs_split0 = [exp_inst(32, 0xF, [0, 1, 2, 3], false)];
    let vs_split0_1 = [
        exp_inst(32, 0xF, [0, 1, 2, 3], false),
        exp_inst(33, 0xF, [0, 1, 2, 3], false),
    ];

    // (1) "param location"
    assert_eq!(
        refusal(
            ParamWidths::pack_locations([(32, false, false)]).map(|_| SpirvModule {
                words: vec![],
                texture: None,
                required_subgroup_size: None,
                lds_array_bytes: 0,
                uses_subgroup_shuffle: false,
                uses_subgroup_ballot: false,
                uses_subgroup_vote: false,
                uses_subgroup_arithmetic: false,
                bvh_loop_bound: Default::default(),
                loop_bound: Default::default(),
            })
        ),
        "param location"
    );
    assert_eq!(
        refusal(
            ParamWidths::pack_locations([(0, false, false), (0, false, false)]).map(|_| {
                SpirvModule {
                    words: vec![],
                    texture: None,
                    required_subgroup_size: None,
                    lds_array_bytes: 0,
                    uses_subgroup_shuffle: false,
                    uses_subgroup_ballot: false,
                    uses_subgroup_vote: false,
                    uses_subgroup_arithmetic: false,
                    bvh_loop_bound: Default::default(),
                    loop_bound: Default::default(),
                }
            })
        ),
        "param location"
    );
    assert_eq!(
        refusal(vertex(
            &vs_split0,
            &ParamWidths::with_half_rows([0]).with_param_locations([(0, 32)]),
        )),
        "param location"
    );
    assert_eq!(
        refusal(vertex(
            &vs_split0,
            &ParamWidths::with_half_rows([0]).with_param_locations([(0, 1), (0, 2)]),
        )),
        "param location"
    );

    // (2) "param location conflict"
    let dup_loc = ParamWidths::default().with_param_locations([(0, 5), (1, 5)]);
    assert_eq!(
        refusal(vertex(&vs_two, &dup_loc)),
        "param location conflict"
    );
    let mut fs_two = Vec::new();
    fs_two.push(vintrp(2, 4, 0, 0, 2));
    fs_two.push(vintrp(2, 5, 1, 0, 2));
    assert_eq!(
        refusal(fragment(&fs_two, &dup_loc)),
        "param location conflict"
    );
    assert_eq!(
        refusal(
            check_param_link(&dup_loc, &dup_loc, &[0, 1]).map(|_| SpirvModule {
                words: vec![],
                texture: None,
                required_subgroup_size: None,
                lds_array_bytes: 0,
                uses_subgroup_shuffle: false,
                uses_subgroup_ballot: false,
                uses_subgroup_vote: false,
                uses_subgroup_arithmetic: false,
                bvh_loop_bound: Default::default(),
                loop_bound: Default::default(),
            })
        ),
        "param location conflict"
    );

    // (3) "param location limit": 33 Locations in pack_locations
    let too_many = (0..31u8)
        .map(|r| (r, false, false))
        .chain([(31, true, true)]);
    assert_eq!(
        refusal(ParamWidths::pack_locations(too_many).map(|_| SpirvModule {
            words: vec![],
            texture: None,
            required_subgroup_size: None,
            lds_array_bytes: 0,
            uses_subgroup_shuffle: false,
            uses_subgroup_ballot: false,
            uses_subgroup_vote: false,
            uses_subgroup_arithmetic: false,
            bvh_loop_bound: Default::default(),
            loop_bound: Default::default(),
        })),
        "param location limit"
    );

    // (4) "split half row"
    assert_eq!(
        refusal(
            ParamWidths::pack_locations([(1, false, true)]).map(|_| SpirvModule {
                words: vec![],
                texture: None,
                required_subgroup_size: None,
                lds_array_bytes: 0,
                uses_subgroup_shuffle: false,
                uses_subgroup_ballot: false,
                uses_subgroup_vote: false,
                uses_subgroup_arithmetic: false,
                bvh_loop_bound: Default::default(),
                loop_bound: Default::default(),
            })
        ),
        "split half row"
    );
    assert_eq!(
        refusal(vertex(
            &[exp_inst(33, 0x3, [0, 1, 0, 0], false)],
            &ParamWidths::with_half_rows([1]).with_split_half_row_targets([(1, 2)]),
        )),
        "split half row"
    );
    assert_eq!(
        refusal(vertex(
            &[exp_inst(33, 0xF, [0, 1, 2, 3], false)],
            &ParamWidths::with_half_rows([1, 2])
                .with_split_half_rows([1])
                .with_split_half_row_targets([(1, 3)]),
        )),
        "split half row"
    );
    assert_eq!(
        refusal(vertex(
            &[exp_inst(33, 0xF, [0, 1, 2, 3], false)],
            &ParamWidths::with_half_rows([1]).with_split_half_row_targets([(1, 32)]),
        )),
        "split half row"
    );
    assert_eq!(
        refusal(vertex(
            &[exp_inst(33, 0xF, [0, 1, 2, 3], false)],
            &ParamWidths::default().with_split_half_row_targets([(1, 2)]),
        )),
        "split half row"
    );

    // (5) "split half row conflict"
    assert_eq!(
        refusal(vertex(
            &vs_split0,
            &ParamWidths::with_half_rows([0]).with_split_half_row_targets([(0, 0)]),
        )),
        "split half row conflict"
    );
    assert_eq!(
        refusal(vertex(
            &vs_split0_1,
            &ParamWidths::with_half_rows([0, 1]).with_split_half_row_targets([(0, 4), (1, 4)]),
        )),
        "split half row conflict"
    );
    assert_eq!(
        refusal(vertex(
            &[exp_inst(34, 0x3, [0, 1, 0, 0], false)],
            &ParamWidths::with_half_rows([0, 2]).with_split_half_row_targets([(0, 2)]),
        )),
        "split half row conflict"
    );
    let mut fs_chan0 = Vec::new();
    channel_pairs(&mut fs_chan0, 2, 0, 3, 4);
    assert_eq!(
        refusal(fragment(
            &fs_chan0,
            &ParamWidths::with_half_rows([0, 2]).with_split_half_row_targets([(0, 2)]),
        )),
        "split half row conflict"
    );

    // (6) "param width mismatch" on primary_location / split_location
    let a = ParamWidths::with_half_rows([0]).with_param_locations([(0, 1)]);
    let b = ParamWidths::with_half_rows([0]).with_param_locations([(0, 2)]);
    assert!(matches!(
        check_param_link(&a, &b, &[0]),
        Err(ShaderError::Unsupported {
            what: "param width mismatch",
            ..
        })
    ));
    let sa = ParamWidths::with_half_rows([0]).with_split_half_row_targets([(0, 2)]);
    let sb = ParamWidths::with_half_rows([0]).with_split_half_row_targets([(0, 3)]);
    assert!(matches!(
        check_param_link(&sa, &sb, &[0]),
        Err(ShaderError::Unsupported {
            what: "param width mismatch",
            ..
        })
    ));
}

/// `gfxstage --f16io`'s one-away + partial multi-export pair (#437), word for word
/// (`bin/gfxstage/f16split.rs`: `one_away_partial_vertex_words` / `one_away_partial_pixel_words`;
/// change both): exports `param0` via `EN=0x5` then `EN=0xA` across `Loc 0, 1` and `param1`
/// (4 `f32` values) at `Loc 2`, read back through f16 pairs and flat `v_interp_mov_f32`.
#[test]
fn the_one_away_partial_demo_pair_carries_halves_and_f32() {
    let halves8 = [
        0x0001u32, 0x7BFF, 0xFBFF, 0x03FF, 0x3C00, 0xC000, 0x3555, 0x4000,
    ];
    let f32_neighbor: [f32; 4] = [0.25, -1.5, 3.5, 42.0];
    let pack = |i: usize| halves8[2 * i] | (halves8[2 * i + 1] << 16);
    let mut vs = vec![vop1(0x01, 2, 128), vop1(0x01, 3, 242)];
    for (i, reg) in (4..8u32).enumerate() {
        vs.extend([vop1(0x01, reg, 255), pack(i)]);
    }
    for (i, &val) in f32_neighbor.iter().enumerate() {
        vs.extend([vop1(0x01, 8 + i as u32, 255), val.to_bits()]);
    }
    vs.extend(exp_inst(32, 0x5, [4, 0, 6, 0], false));
    vs.extend(exp_inst(32, 0xA, [0, 5, 0, 7], false));
    vs.extend(exp_inst(33, 0xF, [8, 9, 10, 11], false));
    let mut pos = exp_inst(12, 0xF, [0, 1, 2, 3], false);
    pos[0] |= 1 << 11;
    vs.extend(pos);
    vs.push(S_ENDPGM);

    let widths =
        ParamWidths::pack_locations([(0, true, true), (1, false, false)]).expect("pack demo");
    let program = build(&vs, false);
    let inputs = (0..2u8)
        .filter_map(|c| {
            let (_, value) = program.inputs.iter().find(|(r, _)| *r == Reg::V(c))?;
            Some((*value, Input::Attribute { row: 0, channel: c }))
        })
        .collect();
    let vio = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).expect("empty root");
    let vertex = emit_vertex_root_with(
        &program,
        &vio,
        &root,
        &[],
        VertexOptions::default(),
        &widths,
    )
    .expect("vertex");
    dump_module("vs_one_away_partial_demo", &vertex.words);

    let mut memory = std::collections::BTreeMap::new();
    let rows = eval_spirv_stage(&vertex.words, &[], &mut memory, &[(30, 0, [0; 4])]);
    let row = |r: u32| -> [u32; 4] { rows[&(30, r)].clone().try_into().unwrap() };
    let want0: [u32; 4] = halves8[..4]
        .iter()
        .map(|&h| widen(h))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let want1: [u32; 4] = halves8[4..]
        .iter()
        .map(|&h| widen(h))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let want2 = f32_neighbor.map(f32::to_bits);
    assert_eq!(row(0), want0, "vertex loc 0");
    assert_eq!(row(1), want1, "vertex loc 1");
    assert_eq!(row(2), want2, "vertex loc 2");

    let mut fw = Vec::new();
    for (chan, (d, t)) in [(3, 4), (5, 6), (7, 8), (9, 10)].into_iter().enumerate() {
        channel_pairs(&mut fw, 0, chan as u32, d, t);
    }
    for ch in 0..4u32 {
        fw.push(vintrp(2, 11 + ch, 1, ch, 2));
    }
    fw.extend(fexp_inst(0, 0xF, [3, 5, 0, 0], true, false));
    fw.extend(fexp_inst(1, 0xF, [7, 9, 0, 0], true, false));
    fw.extend(fexp_inst(2, 0xF, [11, 12, 13, 14], false, true));
    let pixel = fragment(&fw, &widths).expect("fragment");
    dump_module("fs_one_away_partial_demo", &pixel.words);
    let colours = eval_spirv_stage(
        &pixel.words,
        &[],
        &mut memory,
        &[(30, 0, want0), (30, 1, want1), (30, 2, want2)],
    );
    assert_eq!(colours[&(30, 0)][..], want0[..], "target 0");
    assert_eq!(colours[&(30, 1)][..], want1[..], "target 1");
    assert_eq!(colours[&(30, 2)][..], want2[..], "target 2");
}
