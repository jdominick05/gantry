//! `v_dot4_i32_i8` and `v_dot4c_i32_i8`: decoding, the words emitted, and
//! values from the interpreter in `tests/mod.rs` against a Rust reference of
//! the RDNA2 ISA formulas.
use super::*;

const OUT: u64 = 0x0000_0001_0000_1000;
const V: u32 = 256;
const S_ENDPGM: u32 = 0xBF81_0000;
const OP_SDOT: u32 = 4450;
const OP_SDOT_ACC_SAT: u32 = 4453;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

/// `v_dot4c_i32_i8 v[vdst], src0, v[vsrc1]` (VOP2 0x0d).
const fn dot4c(vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    0x0d << 25 | vdst << 17 | vsrc1 << 9 | src0
}

/// The fields of one `v_dot4_i32_i8` (VOP3P 0x16).
#[derive(Clone, Copy)]
struct Dot4 {
    vdst: u32,
    src: [u32; 3],
    opsel: u32,
    opsel_hi: u32,
    neg: u32,
    neg_hi: u32,
    clamp: u32,
}

impl Default for Dot4 {
    fn default() -> Self {
        Self {
            vdst: 4,
            src: [V + 1, V + 2, V + 3],
            opsel: 0,
            opsel_hi: 7,
            neg: 0,
            neg_hi: 0,
            clamp: 0,
        }
    }
}

impl Dot4 {
    fn words(self) -> [u32; 2] {
        [
            0xCC00_0000
                | 0x16 << 16
                | self.clamp << 15
                | (self.opsel_hi >> 2) << 14
                | self.opsel << 11
                | self.neg_hi << 8
                | self.vdst,
            self.src[0]
                | self.src[1] << 9
                | self.src[2] << 18
                | (self.opsel_hi & 3) << 27
                | self.neg << 29,
        ]
    }
}

/// `global_store_dword v[0], v[data], s[0:1] offset:4*slot`, with `v0 = 0`.
fn store(data: u32, slot: u32) -> [u32; 3] {
    [vop1(1, 10, 0x80), 0xDC70_8000 | 4 * slot, data << 8 | 10]
}

/// `v1 = s2`, `v2 = s3`, `v3 = s4`.
fn loads() -> Vec<u32> {
    vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 3, 4)]
}

fn emit(name: &str, words: &[u32]) -> SpirvModule {
    let program = build(words, false);
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1])
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    dump_module(name, &module.words);
    module
}

fn run(module: &SpirvModule, operands: [u32; 3], count: u32) -> Vec<u32> {
    let mut push = vec![OUT as u32, (OUT >> 32) as u32];
    push.extend(operands);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &push, &mut mem);
    (0..count).map(|i| mem[&(OUT + 4 * u64::from(i))]).collect()
}

fn dot(x: u32, y: u32) -> i32 {
    x.to_le_bytes()
        .iter()
        .zip(y.to_le_bytes())
        .map(|(&a, b)| i32::from(a as i8) * i32::from(b as i8))
        .sum()
}

/// `word` with half `low` below half `high`.
fn halves(word: u32, low: u32, high: u32) -> u32 {
    let half = |i: u32| word >> (16 * i) & 0xFFFF;
    half(low) | half(high) << 16
}

/// Words with every sign in every byte, and accumulators at both ends.
const PACKED: [u32; 12] = [
    0,
    0x0101_0101,
    0x7F7F_7F7F,
    0x8080_8080,
    0xFFFF_FFFF,
    0x0000_0080,
    0x0000_8000,
    0x0080_0000,
    0x8000_0000,
    0x807F_01FF,
    0x1234_5678,
    0x9ABC_DEF0,
];
const ADDENDS: [u32; 7] = [
    0,
    1,
    0xFFFF_FFFF,
    0x7FFF_FFFF,
    0x7FFF_FFF0,
    0x8000_0000,
    0x8000_0010,
];

fn count_op(words: &[u32], opcode: u32) -> usize {
    let (mut at, mut found) = (5, 0);
    while at < words.len() {
        if words[at] & 0xFFFF == opcode {
            found += 1;
        }
        at += (words[at] >> 16) as usize;
    }
    found
}

fn capabilities(words: &[u32]) -> Vec<u32> {
    let (mut at, mut found) = (5, Vec::new());
    while at < words.len() {
        if words[at] & 0xFFFF == 17 {
            found.push(words[at + 1]);
        }
        at += (words[at] >> 16) as usize;
    }
    found
}

#[test]
fn the_packed_and_the_accumulating_form_decode_with_their_operands() {
    let packed = Dot4 {
        opsel: 2,
        opsel_hi: 5,
        clamp: 1,
        ..Dot4::default()
    };
    let [w0, w1] = packed.words();
    let program = build(&[w0, w1, dot4c(5, V + 1, 2), S_ENDPGM], false);
    let insts: Vec<_> = program.blocks.iter().flat_map(|b| &b.insts).collect();
    assert_eq!(insts[0].name(), "v_dot4_i32_i8");
    let crate::gfx10::Fields::Valu(value) = &insts[0].fields else {
        panic!("not a vector ALU instruction");
    };
    assert_eq!(
        (value.src.len(), value.opsel, value.opsel_hi, value.clamp),
        (3, 2, 5, true)
    );
    assert_eq!(insts[1].name(), "v_dot4c_i32_i8");
    assert!(insts[1].read(crate::ir::Reg::V(5)).is_some());
}

/// The encodings `llvm/test/MC/AMDGPU/gfx1011_dlops.s` gives for these instructions. The plain
/// `v_dot4_i32_i8` has `op_sel` 0 and `op_sel_hi` 7.
#[test]
fn llvms_encodings_decode() {
    let word = u32::from_le_bytes;
    // v_dot4_i32_i8 v0, v1, v2, v3
    let plain = [
        word([0x00, 0x40, 0x16, 0xcc]),
        word([0x01, 0x05, 0x0e, 0x1c]),
    ];
    // v_dot4c_i32_i8 v5, v1, v2
    let accumulating = word([0x01, 0x05, 0x0a, 0x1a]);
    assert_eq!(
        plain,
        Dot4 {
            vdst: 0,
            ..Dot4::default()
        }
        .words()
    );
    assert_eq!(accumulating, dot4c(5, V + 1, 2));
    let program = build(&[plain[0], plain[1], accumulating, S_ENDPGM], false);
    let insts: Vec<_> = program.blocks.iter().flat_map(|b| &b.insts).collect();
    assert_eq!(insts[0].name(), "v_dot4_i32_i8");
    let crate::gfx10::Fields::Valu(value) = &insts[0].fields else {
        panic!("not a vector ALU instruction");
    };
    assert_eq!((value.opsel, value.opsel_hi, value.clamp), (0, 7, false));
    assert_eq!(insts[1].name(), "v_dot4c_i32_i8");

    // v_dot4_u32_u8 v0, v1, v2, v3
    let mut words = loads();
    words.extend([
        word([0x00, 0x40, 0x17, 0xcc]),
        word([0x01, 0x05, 0x0e, 0x1c]),
    ]);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let names: Vec<_> = program
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().map(|inst| inst.name()))
        .collect();
    assert!(names.contains(&"v_dot4_u32_u8"), "{names:?}");
}

#[test]
fn a_dot_product_is_one_op_sdot_and_declares_its_capabilities() {
    let mut w = loads();
    w.extend(Dot4::default().words());
    w.extend(
        Dot4 {
            vdst: 5,
            clamp: 1,
            ..Dot4::default()
        }
        .words(),
    );
    w.extend([dot4c(5, V + 1, 2)]);
    w.extend(store(4, 0));
    w.extend(store(5, 1));
    w.push(S_ENDPGM);
    let module = emit("dot4_words", &w);
    assert_eq!(count_op(&module.words, OP_SDOT), 2);
    assert_eq!(count_op(&module.words, OP_SDOT_ACC_SAT), 1);
    let declared = capabilities(&module.words);
    assert!(declared.contains(&6018) && declared.contains(&6019));

    let mut plain = loads();
    plain.extend(store(1, 0));
    plain.push(S_ENDPGM);
    let declared = capabilities(&emit("dot4_absent", &plain).words);
    assert!(!declared.contains(&6018) && !declared.contains(&6019));
}

#[test]
fn values_match_the_isa_at_the_byte_signs_and_at_overflow() {
    let mut w = loads();
    let forms = [
        Dot4::default(),
        Dot4 {
            clamp: 1,
            ..Dot4::default()
        },
    ];
    for (slot, form) in (0..).zip(forms) {
        w.extend(form.words());
        w.extend(store(4, slot));
    }
    // `v5 = s4`, then two accumulations into it.
    w.extend([vop1(1, 5, 4), dot4c(5, V + 1, 2)]);
    w.extend(store(5, 2));
    w.push(dot4c(5, V + 1, 2));
    w.extend(store(5, 3));
    // A 32-bit literal as `src0`.
    w.extend([vop1(1, 6, 4), dot4c(6, 0xFF, 2), 0x80FF_7F01]);
    w.extend(store(6, 4));
    w.push(S_ENDPGM);
    let module = emit("dot4_values", &w);
    for x in PACKED {
        for y in PACKED {
            for acc in ADDENDS {
                let got = run(&module, [x, y, acc], 5);
                let (one, old) = (dot(x, y), acc as i32);
                let want = [
                    one.wrapping_add(old),
                    one.saturating_add(old),
                    old.wrapping_add(one),
                    old.wrapping_add(one).wrapping_add(one),
                    old.wrapping_add(dot(0x80FF_7F01, y)),
                ]
                .map(|v| v as u32);
                assert_eq!(got, want, "x={x:#x} y={y:#x} acc={acc:#x}");
            }
        }
    }
}

#[test]
fn operand_selects_pick_the_half_of_each_source_and_of_the_result_halves() {
    // (low half of src0, high half of src0, low half of src1, high half of src1)
    let selects: Vec<[u32; 4]> = (0..16)
        .map(|n| [n & 1, n >> 1 & 1, n >> 2 & 1, n >> 3 & 1])
        .collect();
    let mut w = loads();
    for (slot, &[low0, high0, low1, high1]) in (0..).zip(&selects) {
        let form = Dot4 {
            opsel: low0 | low1 << 1,
            opsel_hi: high0 | high1 << 1 | 4,
            ..Dot4::default()
        };
        w.extend(form.words());
        w.extend(store(4, slot));
    }
    w.push(S_ENDPGM);
    let module = emit("dot4_selects", &w);
    for x in [0x807F_01FF, 0x1234_5678, 0x9ABC_DEF0] {
        for y in [0x0102_0304, 0x7F80_FF81, 0xF00D_8001] {
            let got = run(&module, [x, y, 5], 16);
            for (slot, &[low0, high0, low1, high1]) in selects.iter().enumerate() {
                let want = dot(halves(x, low0, high0), halves(y, low1, high1)) + 5;
                assert_eq!(got[slot], want as u32, "selects={:?}", selects[slot]);
            }
        }
    }
}

#[test]
fn an_inactive_lane_keeps_its_accumulator() {
    let (zero, scratch) = (0x80, 0xFF);
    let mut w = vec![
        vop1(1, 1, scratch),
        0x0202_0202,
        vop1(1, 2, scratch),
        0x0303_0303,
        vop1(1, 5, scratch),
        100,
        0x7D84_0000 | zero, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A,        // s_and_saveexec_b64 s[12:13], vcc
        dot4c(5, V + 1, 2),
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0 (4 * lane)
    ];
    w.extend([0xDC70_8000, 5 << 8 | 3, S_ENDPGM]);
    let program = build(&w, false);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [2, 1, 1]).expect("emit");
    dump_module("dot4c_exec", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut mem,
    );
    assert_eq!((mem[&OUT], mem[&(OUT + 4)]), (124, 100));
}

#[test]
fn forms_the_documents_do_not_cover_are_refused_by_name() {
    let refusal = |words: &[u32]| {
        let mut w = loads();
        w.extend(words);
        w.extend(store(4, 0));
        w.push(S_ENDPGM);
        compute_refusal(&build(&w, false), 5)
    };
    let base = Dot4::default();
    for (form, what) in [
        (
            Dot4 { opsel: 4, ..base },
            "dot product operand select on src2",
        ),
        (
            Dot4 {
                opsel_hi: 3,
                ..base
            },
            "dot product operand select on src2",
        ),
        (Dot4 { neg: 1, ..base }, "dot product source modifier"),
        (Dot4 { neg_hi: 2, ..base }, "dot product source modifier"),
    ] {
        assert_eq!(refusal(&form.words()), what);
    }
    // SDWA and both DPP encodings of the accumulating form.
    assert_eq!(
        refusal(&[dot4c(4, 0xF9, 2), 0x0606_0601]),
        "dot product with SDWA"
    );
    assert_eq!(
        refusal(&[dot4c(4, 0xFA, 2), 0xFF00_E401]),
        "dot product with DPP"
    );
    assert_eq!(
        refusal(&[dot4c(4, 0xE9, 2), 0x0000_0001]),
        "dot product with DPP"
    );
}

#[test]
fn an_inline_constant_is_a_32_bit_value_before_the_selects() {
    // (source code, its 32-bit value): 1, 30, 64, -1, -6 and 2.0.
    let constants = [
        (0x81, 1),
        (0x9E, 30),
        (0xC0, 64),
        (0xC1, 0xFFFF_FFFF),
        (0xC6, 0xFFFF_FFFA),
        (0xF4, 2.0f32.to_bits()),
    ];
    // Identity, halves swapped, low half twice, high half twice.
    let selects = [(0, 1), (1, 0), (0, 0), (1, 1)];
    let mut w = loads();
    let mut slot = 0;
    for (code, _) in constants {
        for (low, high) in selects {
            let form = Dot4 {
                src: [V + 1, code, V + 3],
                opsel: low << 1,
                opsel_hi: 5 | high << 1,
                ..Dot4::default()
            };
            w.extend(form.words());
            w.extend(store(4, slot));
            slot += 1;
        }
    }
    w.push(S_ENDPGM);
    let module = emit("dot4_constants", &w);
    for x in [0x7F81_0180, 0x0102_0304, 0xFFFF_FFFF] {
        let got = run(&module, [x, 0, 7], slot);
        let mut at = 0;
        for (code, value) in constants {
            for (low, high) in selects {
                let want = dot(x, halves(value, low, high)) + 7;
                assert_eq!(
                    got[at], want as u32,
                    "code={code:#x} selects=({low},{high})"
                );
                at += 1;
            }
        }
    }
}

#[test]
fn a_zero_inline_addend_is_taken_as_zero() {
    let mut w = loads();
    w.extend(
        Dot4 {
            src: [V + 1, V + 2, 0x80],
            ..Dot4::default()
        }
        .words(),
    );
    w.extend(store(4, 0));
    w.push(S_ENDPGM);
    let module = emit("dot4_zero_addend", &w);
    let got = run(&module, [0x7F7F_7F7F, 0x8080_8080, 9], 1);
    assert_eq!(got[0], dot(0x7F7F_7F7F, 0x8080_8080) as u32);
}
