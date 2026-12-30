//! Newly lowered 16-bit float forms: `v_fmamk_f16`, `v_fmaak_f16`,
//! `v_ldexp_f16`, `v_frexp_mant_f16`, `v_frexp_exp_i16_f16`,
//! `v_cvt_norm_i16_f16`, and `v_cvt_norm_u16_f16`.
use super::*;

const OUT: u64 = 0x0000_0001_0000_8000;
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
    opsel: u32,
    abs: u32,
    neg: u32,
    clamp: u32,
    omod: u32,
) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | clamp << 15 | opsel << 11 | abs << 8 | vdst,
        neg << 29 | omod << 27 | src1 << 9 | src0,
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

#[test]
fn v_fmamk_f16_and_v_fmaak_f16_round_once_and_preserve_high_half() {
    // s2 = src0.lo, s3 = src1.lo, s4 = initial dst (high half sentinel 0xBEEF_0000).
    let mut w = vec![
        vop1(1, 1, 2),
        vop1(1, 2, 3),
        vop1(1, 4, 4),
        vop1(1, 5, 4),
        // v_fmamk_f16 v4, v1, 0x3C01 (1 + 2^-10), v2: (1+2^-10)*(1+2^-10) - (1+2^-9) = 2^-20 (0x0010, exact single rounding!)
        vop2(0x37, 4, 2, V + 1),
        0x0000_3C01,
        // v_fmaak_f16 v5, v1, v2, 0xBC02 (-(1 + 2^-9))
        vop2(0x38, 5, 2, V + 1),
        0x0000_BC02,
    ];
    w.extend(store(4, 0));
    w.extend(store(5, 1));
    w.push(S_ENDPGM);

    for wave64 in [false, true] {
        let module = emit_w("v_fma_mk_ak_f16", &w, wave64, 5);
        // fmamk: (1+2^-10) * (1+2^-10) + -(1+2^-9) = 2^-20 = subnormal f16 0x0010.
        let got = run(&module, &[0x3C01, 0xBC02, 0xBEEF_1234], 2);
        assert_eq!(got[0], 0xBEEF_0010, "fmamk single rounding + hi preserve");
        // fmaak: (1+2^-10) * (1+2^-10) + -(1+2^-9) = 2^-20 (0x0010).
        let got2 = run(&module, &[0x3C01, 0x3C01, 0xCAFE_0000], 2);
        assert_eq!(got2[1], 0xCAFE_0010, "fmaak single rounding + hi preserve");
    }
}

#[test]
fn v_ldexp_f16_and_v_frexp_f16_cover_normals_subnormals_rne_and_specials() {
    let mut w = vec![
        vop1(1, 1, 2),
        vop1(1, 2, 3),
        vop1(1, 4, 4), // sentinel hi half
        vop1(1, 5, 4),
        vop1(1, 6, 4),
        vop2(0x3b, 4, 2, V + 1), // v_ldexp_f16 v4, v1, v2
        vop1(0x59, 5, V + 1),    // v_frexp_mant_f16 v5, v1
        vop1(0x5a, 6, V + 1),    // v_frexp_exp_i16_f16 v6, v1
    ];
    w.extend(store(4, 0));
    w.extend(store(5, 1));
    w.extend(store(6, 2));
    w.push(S_ENDPGM);

    let hi = 0xA5A5_0000u32;
    let cases: [(u16, i16, u16, u16, i16); 11] = [
        // (h16, exp, want_ldexp, want_mant, want_exp)
        (0x3E00, 3, 0x4A00, 0x3A00, 1), // 1.5 * 8 = 12.0; frexp(1.5) = (0.75, 1)
        (0xC200, -2, 0xBA00, 0xBA00, 2), // -3.0 * 0.25 = -0.75; frexp(-3.0) = (-0.75, 2)
        (0x0001, 10, 0x0400, 0x3800, -23), // min subnormal 2^-24 * 2^10 = 2^-14; frexp = (0.5, -23)
        (0x0200, 1, 0x0400, 0x3800, -14), // 2^-15 * 2 = 2^-14; frexp = (0.5, -14)
        (0x3C00, -25, 0x0000, 0x3800, 1), // 1.0 * 2^-25 ties-to-even -> +0.0
        (0x3C01, -25, 0x0001, 0x3801, 1), // (1+2^-10) * 2^-25 > half -> rounds up to 2^-24 (0x0001)
        (0x3C00, 20, 0x7C00, 0x3800, 1), // overflow -> +Inf
        (0xBC00, 20, 0xFC00, 0xB800, 1), // overflow -> -Inf
        (0xBC00, -40, 0x8000, 0xB800, 1), // underflow -> -0.0
        (0x8000, 10, 0x8000, 0x8000, 0), // -0.0 -> -0.0, exp=0
        (0x7C00, -10, 0x7C00, 0x7C00, 0), // +Inf -> +Inf, exp=0
    ];
    for wave64 in [false, true] {
        let module = emit_w("v_ldexp_frexp_f16", &w, wave64, 5);
        for (h, exp, want_ld, want_mant, want_exp) in cases {
            let got = run(&module, &[u32::from(h), u32::from(exp as u16), hi], 3);
            assert_eq!(got[0], hi | u32::from(want_ld), "ldexp h={h:#x} exp={exp}");
            assert_eq!(got[1], hi | u32::from(want_mant), "frexp_mant h={h:#x}");
            assert_eq!(
                got[2],
                hi | u32::from(want_exp as u16),
                "frexp_exp h={h:#x}"
            );
        }
    }

    // Refusals: abs/neg on src1 of v_ldexp_f16 (VOP3 0x13b), opsel on v_ldexp_f16,
    // omod on v_frexp_mant_f16 (VOP3 0x1d9), clamp on v_frexp_exp_i16_f16 (VOP3 0x1da).
    for bad in [
        vop3(0x13b, 4, V + 1, V + 2, 0, 2, 0, 0, 0),
        vop3(0x13b, 4, V + 1, V + 2, 1, 0, 0, 0, 0),
        vop3(0x1d9, 4, V + 1, 0, 0, 0, 0, 0, 1),
        vop3(0x1da, 4, V + 1, 0, 0, 0, 0, 1, 0),
    ] {
        let mut r = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 4, 4)];
        r.extend(bad);
        r.extend(store(4, 0));
        r.push(S_ENDPGM);
        assert_eq!(compute_refusal(&build(&r, false), 5), "valu modifier");
    }
}

#[test]
fn v_cvt_norm_i16_and_u16_f16_clamp_round_preserve_hi_and_support_sdwa_dpp() {
    let mut w = vec![
        vop1(1, 1, 2),
        vop1(1, 4, 3), // sentinel hi half
        vop1(1, 5, 3),
        vop1(0x63, 4, V + 1), // v_cvt_norm_i16_f16
        vop1(0x64, 5, V + 1), // v_cvt_norm_u16_f16
    ];
    w.extend(store(4, 0));
    w.extend(store(5, 1));
    w.push(S_ENDPGM);

    let hi = 0x5A5A_0000u32;
    let cases: [(u16, i16, u16); 9] = [
        (0x0000, 0, 0),         // +0.0
        (0x8000, 0, 0),         // -0.0
        (0x3C00, 32767, 65535), // +1.0
        (0xBC00, -32767, 0),    // -1.0 -> snorm16 -32767, unorm16 0
        (0x4000, 32767, 65535), // +2.0 clamped to 1.0
        (0xC000, -32767, 0),    // -2.0 clamped to -1.0 / 0.0
        (0x3800, 16384, 32768), // 0.5 -> round_ties_even(16383.5)=16384, (32767.5)=32768
        (0xB800, -16384, 0),    // -0.5 -> -16384, 0
        (0x7E00, 0, 0),         // NaN -> 0
    ];
    for wave64 in [false, true] {
        let module = emit_w("v_cvt_norm_f16", &w, wave64, 4);
        for (h, want_i, want_u) in cases {
            let got = run(&module, &[u32::from(h), hi], 2);
            assert_eq!(got[0], hi | u32::from(want_i as u16), "snorm h={h:#x}");
            assert_eq!(got[1], hi | u32::from(want_u), "unorm h={h:#x}");
        }
    }

    // DPP quad_perm:[1,0,3,2] on v_cvt_norm_u16_f16.
    let wave = [
        vop1(1, 1, 0x80),
        0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0 -> lane 1 gets 1.0 (0x3C00)
        0xD400_0000 | 0x101 << 16 | 1,
        106 << 18 | 0xFF << 9 | 0x80,
        0x3C00,
        vop1(1, 4, 0x80),
        vop1(0x64, 4, 0xFA),
        0xFF00_B101, // quad_perm:[1,0,3,2] src0=v1 -> lane 0 gets lane 1's 1.0 -> 65535
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        4 << 8 | 3,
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
    assert_eq!((mem[&OUT], mem[&(OUT + 4)]), (65535, 0));
}
