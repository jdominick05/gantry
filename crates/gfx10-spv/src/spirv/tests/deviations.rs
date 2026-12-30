//! Part A arithmetic deviations: `v_fma_legacy_f32`, `v_fmac_legacy_f32`,
//! saturating `v_cvt_{i,u}32_f64`, and guarded `v_{sqrt,rsq,log}_f32` /
//! `v_{sqrt,rsq}_f64` (including zero-extra-word omission when the operand is
//! statically known to be in range).
use super::*;

const OUT: u64 = 0x0000_0001_0000_2000;
const V: u32 = 256;
const S_ENDPGM: u32 = 0xBF81_0000;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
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

fn count_op(words: &[u32], opcode: u32) -> usize {
    instructions(words)
        .into_iter()
        .filter(|&(op, _)| op == opcode)
        .count()
}

#[test]
fn fma_and_fmac_legacy_f32_decode_single_round_and_zero_override() {
    // VOP3 0x140 (`v_fma_legacy_f32`) and VOP2 0x006 (`v_fmac_legacy_f32`).
    let mut w = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 3, 4)];
    w.extend(vop3(0x140, 4, V + 1, V + 2, V + 3, 0, 0, 0, 0));
    w.extend(store(4, 0));
    w.push(vop1(1, 5, 4));
    w.push(vop2(0x006, 5, 2, V + 1));
    w.extend(store(5, 1));
    w.push(S_ENDPGM);

    let program = build(&w, false);
    let names: Vec<_> = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .map(crate::ir::Inst::name)
        .collect();
    assert!(names.contains(&"v_fma_legacy_f32"));
    assert!(names.contains(&"v_fmac_legacy_f32"));

    // Single rounding proof: (1 + 2^-23) * (1 + 2^-23) - (1 + 2^-22) == 2^-46.
    // Two roundings would lose 2^-46 and return 0.0.
    let one_p_ulp = f32::from_bits(0x3F80_0001);
    let one_p_2ulp = f32::from_bits(0x3F80_0002);
    let cases: [(f32, f32, f32, u32); 10] = [
        (
            one_p_ulp,
            one_p_ulp,
            -one_p_2ulp,
            f32::from_bits(0x2880_0000).to_bits(), // 2^-46
        ),
        (0.0, f32::INFINITY, 3.5, 3.5f32.to_bits()),
        (-0.0, f32::NEG_INFINITY, -2.0, (-2.0f32).to_bits()),
        (f32::NAN, 0.0, 7.0, 7.0f32.to_bits()),
        (0.0, f32::NAN, -0.0, 0.0f32.to_bits()), // +0.0 + -0.0 == +0.0
        (-0.0, 1.0, -0.0, 0.0f32.to_bits()),     // legacy product is +0.0 -> +0.0
        (
            f32::from_bits(0x0000_0001),
            f32::INFINITY,
            5.0,
            5.0f32.to_bits(),
        ), // denormal flushes to +0.0
        (2.0, 3.0, 4.0, 10.0f32.to_bits()),
        (-2.5, 4.0, 1.25, (-8.75f32).to_bits()),
        (0.0, 0.0, -0.0, 0.0f32.to_bits()),
    ];
    for wave64 in [false, true] {
        let module = emit_w("fma_legacy_f32", &w, wave64, 5);
        for (a, b, c, want) in cases {
            let got = run(&module, &[a.to_bits(), b.to_bits(), c.to_bits()], 2);
            assert_eq!(got, [want, want], "wave64={wave64} a={a:?} b={b:?} c={c:?}");
        }
    }
}

#[test]
fn fma_legacy_modifiers_and_fmac_legacy_exec_dpp_sdwa() {
    // VOP3 modifiers: abs(src0), neg(src1), clamp, omod(*2).
    let mut w = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 3, 4)];
    w.extend(vop3(0x140, 4, V + 1, V + 2, V + 3, 1, 2, 1, 1));
    w.extend(store(4, 0));
    // SDWA on v_fmac_legacy_f32: dst_sel=DWORD(6), src0=DWORD(6), src1=DWORD(6), abs(src0).
    // ext = src1_sel=6<<24 | abs0=1<<21 | src0_sel=6<<16 | dst_sel=6<<8 | v1(1)
    let sdwa_ext = 6 << 24 | 1 << 21 | 6 << 16 | 6 << 8 | 1;
    w.extend([vop1(1, 5, 4), vop2(0x006, 5, 2, 0xF9), sdwa_ext]);
    w.extend(store(5, 1));
    w.push(S_ENDPGM);
    let module = emit_w("fma_legacy_mods", &w, false, 5);
    // |(-0.25)| * -(1.0) + 0.5 = 0.25; *2 = 0.5; clamp = 0.5.
    // SDWA: |(-0.25)| * 1.0 + 0.5 = 0.75.
    let got = run(
        &module,
        &[(-0.25f32).to_bits(), 1.0f32.to_bits(), 0.5f32.to_bits()],
        2,
    );
    assert_eq!(got, [0.5f32.to_bits(), 0.75f32.to_bits()]);

    // DPP16 quad_perm:[1,0,3,2] on v_fmac_legacy_f32 + EXEC inactive lane preservation.
    let wave = [
        vop1(1, 1, 0xF2),     // v1 = 1.0
        vop1(1, 2, 0x80),     // v2 = 0.0
        vop1(0x06, 2, V + 0), // v_cvt_f32_u32 v2, v0 (lane as f32)
        vop1(1, 5, 0xF4),     // v5 = 2.0 (acc)
        // v_fmac_legacy_f32 v5, v2, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        vop2(0x006, 5, 1, 0xFA),
        0xFF00_B102, // row_mask=f bank_mask=f ctrl=0xB1 ([1,0,3,2]) src0=v2
        // Narrow EXEC to lane 0 only, then run v_fmac_legacy_f32 v5, 0.0, Inf -> adds 0 on lane 0, preserves lane 1.
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        vop1(1, 6, 0xFF),
        f32::INFINITY.to_bits(),
        vop2(0x006, 5, 6, 0x80), // v5 += 0.0 * Inf => v5 unchanged (legacy zero)
        0xBEFE_040C,             // s_mov_b64 exec, s[12:13]
        0x3406_0082,             // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        5 << 8 | 3,
        S_ENDPGM,
    ];
    let program = build(&wave, false);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [2, 1, 1]).expect("emit");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut mem,
    );
    // Lane 0 fetched v2 from lane 1 (1.0): 1.0*1.0 + 2.0 = 3.0.
    // Lane 1 fetched v2 from lane 0 (0.0): 0.0*1.0 + 2.0 = 2.0.
    assert_eq!(
        (mem[&OUT], mem[&(OUT + 4)]),
        (3.0f32.to_bits(), 2.0f32.to_bits())
    );
}

#[test]
fn cvt_i32_and_u32_f64_saturate_and_map_nan_to_zero() {
    // VOP1 0x003 (`v_cvt_i32_f64`) and VOP1 0x015 (`v_cvt_u32_f64`), plus VOP3 abs/neg.
    let mut w = vec![
        vop1(1, 2, 2),
        vop1(1, 3, 3),
        vop1(0x003, 4, V + 2),
        vop1(0x015, 5, V + 2),
    ];
    // VOP3 v_cvt_i32_f64 (0x183) with neg(src0)
    w.extend(vop3(0x183, 6, V + 2, 0, 0, 0, 1, 0, 0));
    w.extend(store(4, 0));
    w.extend(store(5, 1));
    w.extend(store(6, 2));
    w.push(S_ENDPGM);

    let cases: [(f64, i32, u32, i32); 13] = [
        (0.0, 0, 0, 0),
        (-0.0, 0, 0, 0),
        (42.9, 42, 42, -42),
        (-42.9, -42, 0, 42),
        (f64::from(i32::MAX), i32::MAX, i32::MAX as u32, -i32::MAX),
        (f64::from(i32::MIN), i32::MIN, 0, i32::MAX),
        (f64::from(u32::MAX), i32::MAX, u32::MAX, i32::MIN),
        (1e20, i32::MAX, u32::MAX, i32::MIN),
        (-1e20, i32::MIN, 0, i32::MAX),
        (f64::INFINITY, i32::MAX, u32::MAX, i32::MIN),
        (f64::NEG_INFINITY, i32::MIN, 0, i32::MAX),
        (f64::NAN, 0, 0, 0),
        (f64::from_bits(0xFFF8_0000_0000_0001), 0, 0, 0),
    ];
    for wave64 in [false, true] {
        let module = emit_w("cvt_int_f64", &w, wave64, 4);
        for (x, want_i, want_u, want_neg_i) in cases {
            let bits = x.to_bits();
            let got = run(&module, &[bits as u32, (bits >> 32) as u32], 3);
            assert_eq!(
                got,
                [want_i as u32, want_u, want_neg_i as u32],
                "wave64={wave64} x={x:?}"
            );
        }
    }
}

#[test]
fn f32_sqrt_rsq_log_match_rdna2_at_undefined_edges() {
    // VOP1: v_sqrt_f32 (0x33), v_rsq_f32 (0x2e), v_log_f32 (0x27) on dynamic VGPR.
    let mut w = vec![
        vop1(1, 1, 2),
        vop1(0x33, 4, V + 1),
        vop1(0x2e, 5, V + 1),
        vop1(0x27, 6, V + 1),
    ];
    w.extend(store(4, 0));
    w.extend(store(5, 1));
    w.extend(store(6, 2));
    w.push(S_ENDPGM);

    let edges: [(u32, u32, u32, u32); 9] = [
        (
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
        ),
        (
            (-0.0f32).to_bits(),
            (-0.0f32).to_bits(),
            f32::NEG_INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
        ),
        ((-1.0f32).to_bits(), 0xFFC0_0000, 0xFFC0_0000, 0xFFC0_0000),
        (
            f32::NEG_INFINITY.to_bits(),
            0xFFC0_0000,
            0xFFC0_0000,
            0xFFC0_0000,
        ),
        (
            f32::INFINITY.to_bits(),
            f32::INFINITY.to_bits(),
            0.0f32.to_bits(),
            f32::INFINITY.to_bits(),
        ),
        (0x7FC0_0001, 0x7FC0_0000, 0x7FC0_0000, 0x7FC0_0000),
        (0xFF80_0001, 0x7FC0_0000, 0x7FC0_0000, 0x7FC0_0000),
        (
            4.0f32.to_bits(),
            2.0f32.to_bits(),
            0.5f32.to_bits(),
            2.0f32.to_bits(),
        ),
        (
            1.0f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
        ),
    ];
    // A denormal answers as the zero of its sign.
    let (inf, neg_inf) = (f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits());
    let denormals = [
        (0x0000_0001, 0, inf, neg_inf),
        (0x007F_FFFF, 0, inf, neg_inf),
        (0x8000_0001, 0x8000_0000, neg_inf, neg_inf),
        (0x807F_FFFF, 0x8000_0000, neg_inf, neg_inf),
    ];
    // A legacy multiply asks for the hardware flush, which declares
    // `DenormFlushToZero 32` over the guards as well.
    let mut with_legacy_mul = w.clone();
    with_legacy_mul.insert(1, vop2(0x07, 8, 1, V + 1)); // v_mul_legacy_f32 v8, v1, v1
    let flush_mode = EmitOptions::default().with_f32_denorm_mode(F32DenormMode::HardwareFtz32);
    for wave64 in [false, true] {
        let software = emit_w("transcend_f32_edges", &w, wave64, 3);
        let program = build(&with_legacy_mul, wave64);
        let options = flush_mode.clone();
        let hardware = emit_compute_with_options(&program, &no_io(), 3, [1, 1, 1], 0, options)
            .expect("emit under hardware FTZ");
        // OpExecutionMode %main DenormFlushToZero 32
        assert!(
            instructions(&hardware.words)
                .iter()
                .any(|(op, a)| *op == 16 && a[1..] == [4460, 32])
        );
        for (mode, module) in [("software", &software), ("hardware", &hardware)] {
            super::validate_vulkan_spirv(
                &format!("transcend_f32_edges_{mode}_{wave64}"),
                &module.words,
            );
            // Whether or not the device flushes the operand.
            for flush in [false, true] {
                super::FLUSH_DENORMAL_OPERANDS.set(flush);
                for (x, want_sqrt, want_rsq, want_log) in edges.into_iter().chain(denormals) {
                    let got = run(module, &[x], 3);
                    assert_eq!(
                        got,
                        [want_sqrt, want_rsq, want_log],
                        "{mode} wave64={wave64} flush={flush} x={x:#010x}"
                    );
                }
            }
            super::FLUSH_DENORMAL_OPERANDS.set(false);
        }
    }
}

#[test]
fn f32_sqrt_of_a_denormal_constant_is_zero() {
    // v_sqrt_f32 v4, 1: the inline integer 1 is the bits of the least denormal.
    let mut w = vec![vop1(0x33, 4, 129)];
    w.extend(store(4, 0));
    w.push(S_ENDPGM);
    for wave64 in [false, true] {
        let module = emit_w("sqrt_f32_denormal_constant", &w, wave64, 2);
        assert_eq!(run(&module, &[], 1), [0], "wave64={wave64}");
    }
}

#[test]
fn f64_rsq_of_a_denormal_holds_whether_or_not_the_device_flushes() {
    // VOP1: v_rsq_f64 (0x31) on a dynamic VGPR pair.
    let mut w = vec![vop1(1, 2, 2), vop1(1, 3, 3), vop1(0x31, 6, V + 2)];
    w.extend(store(6, 0));
    w.extend(store(7, 1));
    w.push(S_ENDPGM);

    for wave64 in [false, true] {
        let module = emit_w("rsq_f64_denormal", &w, wave64, 4);
        super::validate_vulkan_spirv(&format!("rsq_f64_denormal_{wave64}"), &module.words);
        for flush in [false, true] {
            super::FLUSH_DENORMAL_OPERANDS.set(flush);
            for x in [1u64, 4, 0x0008_0000_0000_0000, 0x000F_FFFF_FFFF_FFFF] {
                let got = run(&module, &[x as u32, (x >> 32) as u32], 2);
                let got = u64::from(got[0]) | (u64::from(got[1]) << 32);
                let want = 1.0 / f64::from_bits(x).sqrt();
                assert_eq!(
                    got,
                    want.to_bits(),
                    "wave64={wave64} flush={flush} x={x:#018x}"
                );
            }
        }
        super::FLUSH_DENORMAL_OPERANDS.set(false);
    }
}

#[test]
fn f64_sqrt_and_rsq_match_rdna2_at_undefined_edges() {
    // VOP1: v_sqrt_f64 (0x34), v_rsq_f64 (0x31) on dynamic VGPR pair.
    let mut w = vec![
        vop1(1, 2, 2),
        vop1(1, 3, 3),
        vop1(0x34, 4, V + 2),
        vop1(0x31, 6, V + 2),
    ];
    w.extend(store(4, 0));
    w.extend(store(5, 1));
    w.extend(store(6, 2));
    w.extend(store(7, 3));
    w.push(S_ENDPGM);

    let edges: [(u64, u64, u64); 8] = [
        (0.0f64.to_bits(), 0.0f64.to_bits(), f64::INFINITY.to_bits()),
        (
            (-0.0f64).to_bits(),
            (-0.0f64).to_bits(),
            f64::NEG_INFINITY.to_bits(),
        ),
        (
            (-4.0f64).to_bits(),
            0xFFF8_0000_0000_0000,
            0xFFF8_0000_0000_0000,
        ),
        (
            f64::NEG_INFINITY.to_bits(),
            0xFFF8_0000_0000_0000,
            0xFFF8_0000_0000_0000,
        ),
        (
            f64::INFINITY.to_bits(),
            f64::INFINITY.to_bits(),
            0.0f64.to_bits(),
        ),
        (
            0x7FF8_0000_0000_0005,
            0x7FF8_0000_0000_0000,
            0x7FF8_0000_0000_0000,
        ),
        (4.0f64.to_bits(), 2.0f64.to_bits(), 0.5f64.to_bits()),
        (16.0f64.to_bits(), 4.0f64.to_bits(), 0.25f64.to_bits()),
    ];
    for wave64 in [false, true] {
        let module = emit_w("transcend_f64_edges", &w, wave64, 4);
        for (x, want_sqrt, want_rsq) in edges {
            let got = run(&module, &[x as u32, (x >> 32) as u32], 4);
            let got_sqrt = u64::from(got[0]) | (u64::from(got[1]) << 32);
            let got_rsq = u64::from(got[2]) | (u64::from(got[3]) << 32);
            assert_eq!(
                (got_sqrt, got_rsq),
                (want_sqrt, want_rsq),
                "wave64={wave64} x={x:#018x}"
            );
        }
    }
}

#[test]
fn in_range_transcendentals_emit_zero_extra_guard_selects() {
    // 1. Dynamic VGPR (not proven in range): emits OpSelect guards.
    let mut dynamic = vec![vop1(1, 1, 2), vop1(0x33, 4, V + 1)];
    dynamic.extend(store(4, 0));
    dynamic.push(S_ENDPGM);
    let dyn_mod = emit_w("sqrt_f32_dynamic", &dynamic, false, 3);
    assert!(
        count_op(&dyn_mod.words, 169) >= 2,
        "dynamic sqrt must emit guards"
    );

    // 2. Proven in-range f32 operands: constant 4.0, v_cvt_f32_u32 (for sqrt),
    //    clamped v_max_f32(x, 1.0) (for rsq & log).
    let mut proven = vec![
        vop1(1, 1, 2),
        vop1(0x33, 4, 0xF6),  // v_sqrt_f32 v4, 4.0 -> 2.0
        vop1(0x06, 2, V + 1), // v_cvt_f32_u32 v2, v1 (>= 0)
        vop1(0x33, 5, V + 2), // v_sqrt_f32 v5, v2
    ];
    proven.extend(vop3(0x110, 3, 0xF2, V + 1, 0, 0, 0, 1, 0)); // v_max_f32 v3, 1.0, v1 clamp
    proven.extend([
        vop1(0x2e, 6, V + 3), // v_rsq_f32 v6, v3
        vop1(0x27, 7, V + 3), // v_log_f32 v7, v3
    ]);
    proven.extend(store(4, 0));
    proven.extend(store(5, 1));
    proven.extend(store(6, 2));
    proven.extend(store(7, 3));
    proven.push(S_ENDPGM);
    let proven_mod = emit_w("transcend_f32_proven", &proven, false, 3);
    assert_eq!(
        count_op(&proven_mod.words, 169),
        // The two are the clamp's own.
        2,
        "proven in-range f32 transcendentals must emit no OpSelect guard words"
    );
    let got = run(&proven_mod, &[9u32], 4);
    assert_eq!(got[0], 2.0f32.to_bits());
    assert_eq!(got[1], 3.0f32.to_bits());
    assert_eq!(got[2], 1.0f32.to_bits()); // max(1.0, f32::from_bits(9)) == 1.0 -> rsq=1.0
    assert_eq!(got[3], 0.0f32.to_bits()); // log2(1.0) == 0.0

    // 3. Proven in-range f64 operands: inline 4.0, v_cvt_f64_u32 (for sqrt),
    //    v_max_f64(x, 1.0) (for rsq).
    let mut proven64 = vec![
        vop1(1, 1, 2),
        vop1(0x34, 4, 0xF6),  // v_sqrt_f64 v[4:5], 4.0
        vop1(0x16, 2, V + 1), // v_cvt_f64_u32 v[2:3], v1
        vop1(0x34, 6, V + 2), // v_sqrt_f64 v[6:7], v[2:3]
    ];
    proven64.extend(vop3(0x167, 8, V + 2, 0xF2, 0, 0, 0, 1, 0)); // v_max_f64 v[8:9], v[2:3], 1.0 clamp
    proven64.push(vop1(0x31, 12, V + 8)); // v_rsq_f64 v[12:13], v[8:9]
    proven64.extend(store(4, 0));
    proven64.extend(store(5, 1));
    proven64.extend(store(6, 2));
    proven64.extend(store(7, 3));
    proven64.extend(store(12, 4));
    proven64.extend(store(13, 5));
    proven64.push(S_ENDPGM);
    let proven64_mod = emit_w("transcend_f64_proven", &proven64, false, 3);
    assert_eq!(
        count_op(&proven64_mod.words, 169),
        // The two are the clamp's own.
        2,
        "proven in-range f64 transcendentals must emit no OpSelect guard words"
    );
    let got64 = run(&proven64_mod, &[16u32], 6);
    assert_eq!(
        u64::from(got64[0]) | (u64::from(got64[1]) << 32),
        2.0f64.to_bits()
    );
    assert_eq!(
        u64::from(got64[2]) | (u64::from(got64[3]) << 32),
        4.0f64.to_bits()
    );
    // The clamp leaves max(16.0, 1.0) at 1.0.
    assert_eq!(
        u64::from(got64[4]) | (u64::from(got64[5]) << 32),
        1.0f64.to_bits()
    );
}

#[test]
fn the_root_of_a_clamped_denormal_is_zero() {
    // The clamp to [0, 1] keeps a denormal, so it proves nothing for the root.
    let mut w = vec![vop1(1, 1, 2)];
    w.extend(vop3(0x181, 2, V + 1, 0, 0, 0, 0, 1, 0)); // v_mov_b32_e64 v2, v1 clamp
    w.push(vop1(0x33, 4, V + 2)); // v_sqrt_f32 v4, v2
    w.extend(store(4, 0));
    w.push(S_ENDPGM);
    let module = emit_w("sqrt_f32_clamped", &w, false, 3);
    for (input, root) in [
        (0x0000_0001, 0.0f32),
        (0x007F_FFFF, 0.0),
        (0.25f32.to_bits(), 0.5),
        (4.0f32.to_bits(), 1.0),
        ((-4.0f32).to_bits(), 0.0),
    ] {
        let got = run(&module, &[input], 1);
        assert_eq!(got[0], root.to_bits(), "sqrt(clamp({input:#010x}))");
    }
}

#[test]
fn a_guarded_root_or_logarithm_costs_a_site_one_call() {
    // Sites of each, and a `v_rcp_f32`, whose denormal flush has the same
    // function type as the guards.
    let module = |sites: usize| {
        let mut w = vec![vop1(1, 1, 2)];
        for _ in 0..sites {
            // Each takes the one before it, so that none is dead.
            w.extend([
                vop1(0x33, 1, V + 1),
                vop1(0x2e, 1, V + 1),
                vop1(0x27, 1, V + 1),
            ]);
        }
        w.push(vop1(0x2A, 1, V + 1)); // v_rcp_f32 v1, v1
        w.extend(store(1, 0));
        w.push(S_ENDPGM);
        emit_w(&format!("guard_calls_{sites}"), &w, false, 3)
    };
    let (one, three) = (module(1), module(3));
    // OpFunctionEnd: the guards are shared, however many sites call them.
    assert_eq!(count_op(&one.words, 56), count_op(&three.words, 56));
    // OpSelect: none at a site.
    assert_eq!(count_op(&one.words, 169), count_op(&three.words, 169));
    // Six more sites, a call of five words each.
    assert_eq!(three.words.len() - one.words.len(), 6 * 5);
    super::validate_vulkan_spirv("guard_calls", &three.words);
}
