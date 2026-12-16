//! RFC 0015 F1: 16-bit vertex exports. A compressed export, or a plain
//! export of packed halves, to a half row writes each enabled half widened
//! exactly into the row's `Location`; the values are checked against an
//! oracle written from the format (sign, exponent, mantissa), not from the
//! lowering, and every refusal asserts its `what`.

use super::*;
use crate::io::{Input, Io};

const S_ENDPGM: u32 = 0xBF81_0000;

fn exp_inst(target: u32, en: u32, v: [u32; 4], compr: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((compr as u32) << 10) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

/// The exact f32 bits of an f16 pattern, from the format's definition. A NaN
/// is the canonical quiet NaN with its sign, as the 16-bit family has it.
pub(super) fn widen(half: u32) -> u32 {
    let sign = (half >> 15 & 1) << 31;
    let (e, m) = (half >> 10 & 31, half & 0x3FF);
    if e == 31 {
        return sign | if m == 0 { 0x7F80_0000 } else { 0x7FC0_0000 };
    }
    let magnitude = if e == 0 {
        f64::from(m) * 2f64.powi(-24)
    } else {
        (1.0 + f64::from(m) / 1024.0) * 2f64.powi(e as i32 - 15)
    };
    sign | (magnitude as f32).to_bits()
}

/// A vertex program: `v0`, `v1` are attribute row 0 channels 0 and 1 (when
/// the export reads them), then one `exp`.
fn parts(export: [u32; 2]) -> (Program, Io) {
    let mut words = export.to_vec();
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let inputs = (0..2u8)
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

fn vertex(export: [u32; 2], widths: &ParamWidths) -> Result<SpirvModule, ShaderError> {
    let (program, io) = parts(export);
    let root = RootBlock::layout(&[], false).expect("empty root");
    emit_vertex_root_with(&program, &io, &root, &[], VertexOptions::default(), widths)
}

fn run(module: &SpirvModule, row: u32, dwords: [u32; 2]) -> Vec<u32> {
    let mut memory = std::collections::BTreeMap::new();
    let inputs = [(30, 0, [dwords[0], dwords[1], 0, 0])];
    let mut outs = eval_spirv_stage(&module.words, &[], &mut memory, &inputs);
    outs.remove(&(30, row)).expect("row output")
}

fn refusal(result: Result<SpirvModule, ShaderError>) -> &'static str {
    match result {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {:?}", other.map(|m| m.words.len())),
    }
}

#[test]
fn compressed_and_packed_exports_widen_every_half_exactly() {
    let widths = ParamWidths::with_half_rows([1]);
    let compressed = vertex(exp_inst(33, 0xF, [0, 1, 0, 0], true), &widths).expect("compr");
    let packed = vertex(exp_inst(33, 0x3, [0, 1, 0, 0], false), &widths).expect("packed");
    dump_module("vs_half_row_compressed", &compressed.words);
    dump_module("vs_half_row_packed", &packed.words);
    // Every f16 pattern appears in each of the four half positions: the second
    // dword is the first with its halves swapped and complemented.
    for lo in 0..=0xFFFFu32 {
        let all = lo % 17 == 0 || lo > 0xFFF0;
        let hi = !lo & 0xFFFF;
        let d0 = lo | hi << 16;
        let d1 = hi | lo << 16;
        let want = vec![widen(lo), widen(hi), widen(hi), widen(lo)];
        assert_eq!(run(&compressed, 1, [d0, d1]), want, "compressed {d0:#x}");
        if all {
            assert_eq!(run(&packed, 1, [d0, d1]), want, "packed {d0:#x}");
        }
    }
}

#[test]
fn the_named_half_constants_widen_to_their_exact_f32() {
    // A subnormal, the largest finite, its negative, the largest subnormal
    // (RFC 0015 section 12.3), then both infinities, -0 and a NaN.
    let widths = ParamWidths::with_half_rows([1]);
    let module = vertex(exp_inst(33, 0xF, [0, 1, 0, 0], true), &widths).expect("emit");
    assert_eq!(
        run(&module, 1, [0x7BFF_0001, 0x03FF_FBFF]),
        [0x3380_0000, 0x477F_E000, 0xC77F_E000, 0x387F_C000]
    );
    assert_eq!(
        run(&module, 1, [0xFC00_7C00, 0x7E01_8000]),
        [0x7F80_0000, 0xFF80_0000, 0x8000_0000, 0x7FC0_0000]
    );
}

#[test]
fn a_disabled_dword_leaves_its_components_zero() {
    let widths = ParamWidths::with_half_rows([1]);
    let (d0, d1) = (0x3C00_4000, 0x3555_BC00);
    for (export, want) in [
        // A compressed export's VGPR pair enables both halves together.
        (
            exp_inst(33, 0x3, [0, 1, 0, 0], true),
            [widen(0x4000), widen(0x3C00), 0, 0],
        ),
        (
            exp_inst(33, 0xC, [0, 1, 0, 0], true),
            [0, 0, widen(0xBC00), widen(0x3555)],
        ),
        (exp_inst(33, 0x0, [0, 1, 0, 0], true), [0; 4]),
        // A plain export enables a dword per EN bit.
        (
            exp_inst(33, 0x1, [0, 1, 0, 0], false),
            [widen(0x4000), widen(0x3C00), 0, 0],
        ),
        (
            exp_inst(33, 0x2, [0, 1, 0, 0], false),
            [0, 0, widen(0xBC00), widen(0x3555)],
        ),
    ] {
        let module = vertex(export, &widths).expect("emit");
        assert_eq!(run(&module, 1, [d0, d1]), want, "{export:x?}");
    }
}

#[test]
fn only_the_declared_rows_are_half_rows() {
    // Row 2 is a half row; a plain export to row 3 is still four f32 words.
    let widths = ParamWidths::with_half_rows([2]);
    let mut words = exp_inst(34, 0x3, [0, 1, 0, 0], false).to_vec();
    words.extend(exp_inst(35, 0x3, [0, 1, 0, 0], false));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let input = |r| {
        program
            .inputs
            .iter()
            .find(|(x, _)| *x == Reg::V(r))
            .unwrap()
            .1
    };
    let io = Io {
        inputs: vec![
            (input(0), Input::Attribute { row: 0, channel: 0 }),
            (input(1), Input::Attribute { row: 0, channel: 1 }),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).expect("empty root");
    let module =
        emit_vertex_root_with(&program, &io, &root, &[], VertexOptions::default(), &widths)
            .expect("emit");
    dump_module("vs_half_and_f32_rows", &module.words);
    let mut memory = std::collections::BTreeMap::new();
    let outs = eval_spirv_stage(
        &module.words,
        &[],
        &mut memory,
        &[(30, 0, [0x3C00_4000, 0x1111_2222, 0, 0])],
    );
    assert_eq!(
        outs[&(30, 2)],
        [widen(0x4000), widen(0x3C00), widen(0x2222), widen(0x1111)]
    );
    assert_eq!(outs[&(30, 3)], [0x3C00_4000, 0x1111_2222, 0, 0]);
}

#[test]
fn the_default_widths_are_the_existing_entry_point() {
    let (program, io) = parts(exp_inst(33, 0x3, [0, 1, 0, 0], false));
    let root = RootBlock::layout(&[], false).expect("empty root");
    let options = VertexOptions { flip_y: true };
    let plain = emit_vertex_root(&program, &io, &root, &[], options).expect("plain");
    let with = emit_vertex_root_with(&program, &io, &root, &[], options, &ParamWidths::default())
        .expect("with");
    assert_eq!(plain.words, with.words);
}

#[test]
fn half_row_exports_refuse_what_they_cannot_carry() {
    let widths = ParamWidths::with_half_rows([1]);
    let with = |export, w: &ParamWidths| refusal(vertex(export, w));
    // A compressed export to a row the caller did not declare 16-bit.
    let compr = exp_inst(33, 0xF, [0, 1, 0, 0], true);
    assert_eq!(
        with(compr, &ParamWidths::default()),
        "16-bit export on a 32-bit row"
    );
    assert_eq!(
        with(exp_inst(34, 0xF, [0, 1, 0, 0], true), &widths),
        "16-bit export on a 32-bit row"
    );
    // A plain export reaches dwords 0 and 1 only.
    for en in [0x4, 0x8, 0xF, 0x7] {
        assert_eq!(
            with(exp_inst(33, en, [0, 1, 0, 1], false), &widths),
            "16-bit row dword",
            "EN {en:#x}"
        );
    }
    // A compressed export enables a VGPR's two halves together.
    for en in [0x1, 0x2, 0x4, 0x8, 0x7] {
        assert_eq!(
            with(exp_inst(33, en, [0, 1, 0, 0], true), &widths),
            "compressed export enable",
            "EN {en:#x}"
        );
    }
    // A compressed position export stays refused, half rows or not.
    assert_eq!(
        with(exp_inst(12, 0xF, [0, 1, 0, 0], true), &widths),
        "compressed export"
    );
}

#[test]
fn check_param_link_names_the_first_row_the_stages_disagree_on() {
    let half = |rows: &[u8]| ParamWidths::with_half_rows(rows.iter().copied());
    let check = |vs: &ParamWidths, fs: &ParamWidths, rows: &[u8]| check_param_link(vs, fs, rows);
    assert!(check(&half(&[1, 2]), &half(&[1, 2]), &[0, 1, 2]).is_ok());
    assert!(check(&half(&[]), &ParamWidths::default(), &[0, 1, 2]).is_ok());
    for (vs, fs) in [(half(&[1]), half(&[])), (half(&[]), half(&[1]))] {
        assert!(matches!(
            check(&vs, &fs, &[0, 1]),
            Err(ShaderError::Unsupported {
                what: "param width mismatch",
                ..
            })
        ));
    }
    // A row the pixel stage does not read is not checked.
    assert!(check(&half(&[3]), &half(&[]), &[0, 1, 2]).is_ok());
    assert!(check(&half(&[1]), &half(&[]), &[]).is_ok());
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

/// `gfxstage --f16io`'s pair, word for word (`bin/gfxstage/f16io.rs`; change
/// both): the vertex program writes four rows, the pixel program (the default
/// widths) copies each component of each row through a flat read to the
/// colour target of that row.
#[test]
fn the_demo_pair_reads_back_the_exact_f32_of_every_half() {
    let mut vs = vec![
        vop1(0x01, 2, 128),
        vop1(0x01, 3, 242),
        vop1(0x01, 4, 255),
        0x7BFF_0001,
        vop1(0x01, 5, 255),
        0x03FF_FBFF,
        vop1(0x01, 6, 255),
        0xFC00_7C00,
        vop1(0x01, 7, 255),
        0x3C00_8000,
        vop1(0x01, 8, 240),
        vop1(0x01, 9, 242),
        vop1(0x01, 10, 244),
        vop1(0x01, 11, 246),
    ];
    vs.extend(exp_inst(12, 0xF, [0, 1, 2, 3], false));
    vs.extend(exp_inst(32, 0xF, [4, 5, 0, 0], true));
    vs.extend(exp_inst(33, 0x3, [4, 5, 0, 0], false));
    vs.extend(exp_inst(34, 0xF, [6, 7, 0, 0], true));
    vs.extend(exp_inst(35, 0xF, [8, 9, 10, 11], false));
    let last = vs.len() - 2;
    vs[last] |= 1 << 11; // done, on the last export only
    vs.push(S_ENDPGM);
    let program = build(&vs, false);
    let input = |r| {
        program
            .inputs
            .iter()
            .find(|(x, _)| *x == Reg::V(r))
            .unwrap()
            .1
    };
    let io = Io {
        inputs: vec![
            (input(0), Input::Attribute { row: 0, channel: 0 }),
            (input(1), Input::Attribute { row: 0, channel: 1 }),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).expect("empty root");
    let widths = ParamWidths::with_half_rows([0, 1, 2]);
    let vertex =
        emit_vertex_root_with(&program, &io, &root, &[], VertexOptions::default(), &widths)
            .expect("vertex");
    let mut memory = std::collections::BTreeMap::new();
    let rows = eval_spirv_stage(&vertex.words, &[], &mut memory, &[(30, 0, [0, 0, 0, 0])]);
    let want = [
        [widen(0x0001), widen(0x7BFF), widen(0xFBFF), widen(0x03FF)],
        [widen(0x0001), widen(0x7BFF), widen(0xFBFF), widen(0x03FF)],
        [0x7F80_0000, 0xFF80_0000, 0x8000_0000, 0x3F80_0000],
        [
            0.5f32.to_bits(),
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            4.0f32.to_bits(),
        ],
    ];
    for (row, expected) in want.iter().enumerate() {
        assert_eq!(
            rows[&(30, row as u32)][..],
            expected[..],
            "vertex row {row}"
        );
    }

    let mut fs = Vec::new();
    for row in 0..4u32 {
        for chan in 0..4 {
            fs.push(vintrp(2, 4 * row + chan, row, chan, 2));
        }
    }
    for row in 0..4u32 {
        let v = 4 * row;
        fs.extend(exp_inst(row, 0xF, [v, v + 1, v + 2, v + 3], false));
    }
    let last = fs.len() - 2;
    fs[last] |= 1 << 11;
    fs.push(S_ENDPGM);
    let fragment = emit_fragment_root(&build(&fs, false), &no_io(), &root, &[]).expect("fragment");
    dump_module("fs_half_rows_flat", &fragment.words);
    let inputs: Vec<(u32, u32, [u32; 4])> = want
        .iter()
        .enumerate()
        .map(|(row, w)| (30, row as u32, *w))
        .collect();
    let colours = eval_spirv_stage(&fragment.words, &[], &mut memory, &inputs);
    for (row, expected) in want.iter().enumerate() {
        assert_eq!(colours[&(30, row as u32)][..], expected[..], "colour {row}");
    }
}
