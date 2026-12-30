//! 64-bit floating-point compares, class, `ldexp`, and `frexp`:
//! `v_cmp[x]_*_f64`, `v_cmp[x]_class_f64`, `v_ldexp_f64`,
//! `v_frexp_mant_f64`, and `v_frexp_exp_i32_f64`.
use super::*;

const OUT: u64 = 0x0000_0001_0000_7000;
const V: u32 = 256;
const S_ENDPGM: u32 = 0xBF81_0000;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vopc(op: u32, vsrc1: u32, src0: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}

#[allow(clippy::too_many_arguments)]
const fn vop3(
    op: u32,
    vdst: u32,
    src0: u32,
    src1: u32,
    src2: u32,
    abs: u32,
    neg: u32,
    clamp: u32,
    omod: u32,
) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | clamp << 15 | abs << 8 | vdst,
        neg << 29 | omod << 27 | src2 << 18 | src1 << 9 | src0,
    ]
}

fn store(data: u32, slot: u32) -> [u32; 3] {
    [vop1(1, 10, 0x80), 0xDC70_8000 | (4 * slot), data << 8 | 10]
}

fn emit_w(name: &str, words: &[u32], wave64: bool, push_dwords: u32) -> SpirvModule {
    let program = build(words, wave64);
    let module = emit_compute(&program, &no_io(), push_dwords, [1, 1, 1])
        .unwrap_or_else(|e| panic!("{name} (wave64={wave64}): {e:?}"));
    let lanes = if wave64 { 64 } else { 32 };
    dump_module(&format!("{name}_wave{lanes}"), &module.words);
    module
}

fn run(module: &SpirvModule, args: &[u32], count: u32) -> Vec<u32> {
    let mut push = vec![OUT as u32, (OUT >> 32) as u32];
    push.extend_from_slice(args);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &push, &mut mem);
    (0..count).map(|i| mem[&(OUT + 4 * u64::from(i))]).collect()
}

fn ref_cmp_f64(pred: u32, a: f64, b: f64) -> bool {
    let unord = a.is_nan() || b.is_nan();
    match pred {
        0 => false,
        1 => a < b,
        2 => a == b,
        3 => a <= b,
        4 => a > b,
        5 => !unord && a != b,
        6 => a >= b,
        7 => !unord,
        8 => unord,
        9 => a < b || unord,
        10 => a == b || unord,
        11 => a <= b || unord,
        12 => a > b || unord,
        13 => a != b,
        14 => a >= b || unord,
        15 => true,
        _ => unreachable!(),
    }
}

#[test]
fn all_16_v_cmp_f64_predicates_and_modifiers_match_ieee() {
    let mut w = vec![vop1(1, 2, 2), vop1(1, 3, 3), vop1(1, 4, 4), vop1(1, 5, 5)];
    for pred in 0..16u32 {
        // VOPC 0x20 + pred writes VCC; materialise with v_cndmask_b32.
        w.push(vopc(0x20 + pred, 4, V + 2));
        w.extend(vop3(0x101, 12, 0x80, 0x81, 106, 0, 0, 0, 0));
        w.extend(store(12, pred));
    }
    // Slot 16: VOP3 v_cmp_eq_f64 s[6:7], |v[2:3]|, -v[4:5]
    w.extend(vop3(0x22, 6, V + 2, V + 4, 0, 1, 2, 0, 0));
    w.extend(vop3(0x101, 13, 0x80, 0x81, 6, 0, 0, 0, 0));
    w.extend(store(13, 16));
    w.push(S_ENDPGM);

    let vals = [
        -f64::INFINITY,
        -2.5,
        -0.0,
        0.0,
        2.5,
        f64::INFINITY,
        f64::NAN,
    ];
    for wave64 in [false, true] {
        let module = emit_w("v_cmp_f64_all", &w, wave64, 6);
        for &a in &vals {
            for &b in &vals {
                let ab = a.to_bits();
                let bb = b.to_bits();
                let got = run(
                    &module,
                    &[ab as u32, (ab >> 32) as u32, bb as u32, (bb >> 32) as u32],
                    17,
                );
                for pred in 0..16u32 {
                    assert_eq!(
                        got[pred as usize],
                        u32::from(ref_cmp_f64(pred, a, b)),
                        "wave64={wave64} pred={pred} a={a:?} b={b:?}"
                    );
                }
                assert_eq!(got[16], u32::from(a.abs() == -b));
            }
        }
    }
}

#[test]
fn v_cmpx_f64_and_v_cmpx_class_f64_update_exec_in_wave32_and_wave64() {
    // Lane 0: v[2:3] = 0.0, Lane 1: v[2:3] = 1.0 (via v_cvt_f64_u32 v[2:3], v0).
    // v_cmpx_lt_f64 (0x31): 0.0 < v[2:3] -> only lane 1 stays active and writes 77 into v4.
    let w = [
        vop1(0x16, 2, V + 0), // v_cvt_f64_u32 v[2:3], v0
        vop1(1, 4, 0x80 + 11),
        0xBE8C_047E,         // s_mov_b64 s[12:13], exec
        vopc(0x31, 2, 0x80), // v_cmpx_lt_f64 0.0, v[2:3] -> lane 1 true
        vop1(1, 4, 0xFF),
        77,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        // Also test v_cmpx_class_f64 (0xb8): class bit 6 (+0.0 -> mask 0x40) -> lane 0 writes 99 into v5.
        vop1(1, 5, 0x80 + 22),
        vop1(1, 6, 0xFF),
        0x40,
        0xBE8C_047E,
        vopc(0xb8, 6, V + 2), // v_cmpx_class_f64 v[2:3], v6
        vop1(1, 5, 0xFF),
        99,
        0xBEFE_040C,
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        4 << 8 | 3,
        0xDC70_8010,
        5 << 8 | 3,
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let program = build(&w, wave64);
        let module = emit_compute(&program, &thread_id_io(&program), 2, [2, 1, 1]).expect("emit");
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32],
            2,
            &mut mem,
        );
        assert_eq!((mem[&OUT], mem[&(OUT + 4)]), (11, 77), "wave64={wave64}");
        assert_eq!(
            (mem[&(OUT + 16)], mem[&(OUT + 20)]),
            (99, 22),
            "wave64={wave64}"
        );
    }
}

#[test]
fn v_cmp_class_f64_identifies_all_10_ieee_classes_and_refuses_src1_mod() {
    let mut w = vec![vop1(1, 2, 2), vop1(1, 3, 3)];
    for bit in 0..10u32 {
        w.extend([vop1(1, 4, 0xFF), 1u32 << bit]);
        w.push(vopc(0xa8, 4, V + 2));
        w.extend(vop3(0x101, 5, 0x80, 0x81, 106, 0, 0, 0, 0));
        w.extend(store(5, bit));
    }
    w.push(S_ENDPGM);

    let classes: [(u64, usize); 10] = [
        (0x7FF0_0000_0000_0001, 0), // sNaN
        (0x7FF8_0000_0000_0000, 1), // qNaN
        (f64::NEG_INFINITY.to_bits(), 2),
        ((-1.5f64).to_bits(), 3),
        (0x8000_0000_0000_0001, 4), // -subnormal
        ((-0.0f64).to_bits(), 5),
        (0.0f64.to_bits(), 6),
        (0x0000_0000_0000_0001, 7), // +subnormal
        (1.5f64.to_bits(), 8),
        (f64::INFINITY.to_bits(), 9),
    ];
    for wave64 in [false, true] {
        let module = emit_w("v_cmp_class_f64", &w, wave64, 4);
        for (bits, want_bit) in classes {
            let got = run(&module, &[bits as u32, (bits >> 32) as u32], 10);
            let mut want = [0u32; 10];
            want[want_bit] = 1;
            assert_eq!(got, want, "wave64={wave64} bits={bits:#018x}");
        }
    }

    // Modifier refusal: abs/neg on src1 (the bitmask) is refused.
    let mut bad = vec![vop1(1, 2, 2), vop1(1, 3, 3), vop1(1, 4, 4)];
    bad.extend(vop3(0xa8, 106, V + 2, V + 4, 0, 2, 0, 0, 0));
    bad.push(S_ENDPGM);
    assert_eq!(compute_refusal(&build(&bad, false), 5), "valu modifier");
}

#[test]
fn v_ldexp_f64_and_v_frexp_f64_cover_normals_subnormals_rne_and_specials() {
    let mut w = vec![vop1(1, 2, 2), vop1(1, 3, 3), vop1(1, 4, 4)];
    // 0..1: v_ldexp_f64 (VOP3 0x168)
    w.extend(vop3(0x168, 6, V + 2, V + 4, 0, 0, 0, 0, 0));
    w.extend(store(6, 0));
    w.extend(store(7, 1));
    // 2..3: v_frexp_mant_f64 (VOP1 0x3d)
    w.push(vop1(0x3d, 8, V + 2));
    w.extend(store(8, 2));
    w.extend(store(9, 3));
    // 4: v_frexp_exp_i32_f64 (VOP1 0x3c)
    w.push(vop1(0x3c, 12, V + 2));
    w.extend(store(12, 4));
    w.push(S_ENDPGM);

    let cases: [(u64, i32, u64, u64, i32); 11] = [
        // Normal scale up/down
        (1.5f64.to_bits(), 3, 12.0f64.to_bits(), 0.75f64.to_bits(), 1),
        (
            (-3.0f64).to_bits(),
            -2,
            (-0.75f64).to_bits(),
            (-0.75f64).to_bits(),
            2,
        ),
        // Subnormal input normalized by ldexp & frexp
        (1u64, 52, 0x0010_0000_0000_0000, 0.5f64.to_bits(), -1073),
        (
            1u64 << 51,
            1,
            0x0010_0000_0000_0000,
            0.5f64.to_bits(),
            -1022,
        ),
        // Normal -> subnormal with RNE ties-to-even:
        // 1.0 * 2^-1075 = half of min subnormal -> ties to even 0
        (
            1.0f64.to_bits(),
            -1075,
            0.0f64.to_bits(),
            0.5f64.to_bits(),
            1,
        ),
        // (1 + 2^-52) * 2^-1075 > half of min subnormal -> rounds up to 1 (min subnormal)
        (0x3FF0_0000_0000_0001, -1075, 1u64, 0x3FE0_0000_0000_0001, 1),
        // Overflow to +Inf / -Inf
        (
            1.0f64.to_bits(),
            2000,
            f64::INFINITY.to_bits(),
            0.5f64.to_bits(),
            1,
        ),
        (
            (-1.0f64).to_bits(),
            2000,
            f64::NEG_INFINITY.to_bits(),
            (-0.5f64).to_bits(),
            1,
        ),
        // Underflow preserving sign
        (
            (-1.0f64).to_bits(),
            -2000,
            (-0.0f64).to_bits(),
            (-0.5f64).to_bits(),
            1,
        ),
        // Specials: -0, +Inf, NaN pass through; frexp_exp == 0
        (
            (-0.0f64).to_bits(),
            50,
            (-0.0f64).to_bits(),
            (-0.0f64).to_bits(),
            0,
        ),
        (
            f64::INFINITY.to_bits(),
            -50,
            f64::INFINITY.to_bits(),
            f64::INFINITY.to_bits(),
            0,
        ),
    ];
    for wave64 in [false, true] {
        let module = emit_w("v_ldexp_frexp_f64", &w, wave64, 5);
        for (x, exp, want_ld, want_mant, want_exp) in cases {
            let got = run(&module, &[x as u32, (x >> 32) as u32, exp as u32], 5);
            let got_ld = u64::from(got[0]) | (u64::from(got[1]) << 32);
            let got_mant = u64::from(got[2]) | (u64::from(got[3]) << 32);
            assert_eq!(got_ld, want_ld, "ldexp wave64={wave64} x={x:#x} exp={exp}");
            assert_eq!(got_mant, want_mant, "frexp_mant wave64={wave64} x={x:#x}");
            assert_eq!(
                got[4], want_exp as u32,
                "frexp_exp wave64={wave64} x={x:#x}"
            );
        }
    }

    // Refusal of clamp/omod on v_frexp_exp_i32_f64 (VOP3 0x1BC).
    let mut bad = vec![vop1(1, 2, 2), vop1(1, 3, 3)];
    bad.extend(vop3(0x1bc, 4, V + 2, 0, 0, 0, 0, 1, 0));
    bad.extend(store(4, 0));
    bad.push(S_ENDPGM);
    assert_eq!(compute_refusal(&build(&bad, false), 4), "valu modifier");
}

/// The float operations of a double that a device may evaluate as if a `NaN`,
/// an infinity or the sign of a zero did not occur: `FAbs`, `FClamp`,
/// `OpFNegate` and `OpIsNan`.
fn assumed_double_ops(words: &[u32]) -> Vec<&'static str> {
    const OP_EXT_INST: u32 = 12;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_FNEGATE: u32 = 127;
    const OP_IS_NAN: u32 = 156;
    let all = instructions(words);
    let f64_type = all
        .iter()
        .find(|(op, args)| *op == OP_TYPE_FLOAT && args[1] == 64)
        .map(|(_, args)| args[0])
        .expect("a double type");
    all.iter()
        .filter_map(|(op, args)| match *op {
            OP_FNEGATE if args[0] == f64_type => Some("FNegate"),
            OP_EXT_INST if args[0] == f64_type && args[3] == 4 => Some("FAbs"),
            OP_IS_NAN => Some("IsNan"),
            _ => None,
        })
        .collect()
}

#[test]
fn abs_and_neg_of_a_double_source_change_the_sign_bit_only() {
    // `v_cmp_class_f64 s[0:1]`-style results for each modifier alone, on a
    // register and on an inline constant (`0xF2` is 1.0).
    const NEG_ZERO: u64 = 0x8000_0000_0000_0000;
    let cases: [(u32, u32, u32, u64, u64); 5] = [
        // (abs, neg, source, register bits, value the class test sees)
        (1, 0, V + 2, 0xFFF0_0000_0000_0001, 0x7FF0_0000_0000_0001),
        (0, 1, V + 2, 0, NEG_ZERO),
        (1, 1, V + 2, 0x7FF0_0000_0000_0001, 0xFFF0_0000_0000_0001),
        (0, 1, 0xF2, 0, (-1.0f64).to_bits()),
        (1, 1, 0x80, 0, NEG_ZERO),
    ];
    for (case, (abs, neg, src, bits, seen)) in cases.into_iter().enumerate() {
        let mut w = vec![vop1(1, 2, 2), vop1(1, 3, 3)];
        for bit in 0..10u32 {
            w.extend([vop1(1, 4, 0xFF), 1u32 << bit]);
            w.extend(vop3(0xa8, 106, src, V + 4, 0, abs, neg, 0, 0));
            w.extend(vop3(0x101, 5, 0x80, 0x81, 106, 0, 0, 0, 0));
            w.extend(store(5, bit));
        }
        w.push(S_ENDPGM);
        let negative = seen >> 63 != 0;
        let magnitude = seen & !NEG_ZERO;
        let class = if magnitude > f64::INFINITY.to_bits() {
            usize::from(magnitude >= 0x7FF8_0000_0000_0000)
        } else if magnitude == 0 {
            if negative { 5 } else { 6 }
        } else {
            assert_eq!(magnitude, 1.0f64.to_bits(), "case {case}");
            if negative { 3 } else { 8 }
        };
        let module = emit_w(&format!("f64_source_modifiers_{case}"), &w, false, 4);
        assert_eq!(
            assumed_double_ops(&module.words),
            Vec::<&str>::new(),
            "case {case}"
        );
        let got = run(&module, &[bits as u32, (bits >> 32) as u32], 10);
        let mut want = [0u32; 10];
        want[class] = 1;
        assert_eq!(got, want, "case {case}");
    }
}

#[test]
fn a_double_to_integer_conversion_tests_for_nan_on_the_bits() {
    // VOP1 0x003 (`v_cvt_i32_f64`) and 0x015 (`v_cvt_u32_f64`), each alone.
    for (op, name, one) in [(0x003, "cvt_i32_f64_bits", 1), (0x015, "cvt_u32_f64_bits", 1)] {
        let mut w = vec![vop1(1, 2, 2), vop1(1, 3, 3), vop1(op, 4, V + 2)];
        w.extend(store(4, 0));
        w.push(S_ENDPGM);
        let module = emit_w(name, &w, false, 4);
        assert_eq!(
            assumed_double_ops(&module.words),
            Vec::<&str>::new(),
            "{name}"
        );
        for (bits, want) in [
            (0x7FF0_0000_0000_0001u64, 0),
            (0xFFF0_0000_0000_0001, 0),
            (0x7FF0_0001_0000_0000, 0),
            (0x7FFF_FFFF_FFFF_FFFF, 0),
            (1.0f64.to_bits(), one),
            (0x7FEF_FFFF_FFFF_FFFF, if op == 0x003 { i32::MAX as u32 } else { u32::MAX }),
            (f64::INFINITY.to_bits(), if op == 0x003 { i32::MAX as u32 } else { u32::MAX }),
        ] {
            let got = run(&module, &[bits as u32, (bits >> 32) as u32], 1);
            assert_eq!(got, [want], "{name} {bits:#018x}");
        }
    }
}
