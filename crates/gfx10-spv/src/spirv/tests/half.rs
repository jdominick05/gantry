//! Value-based tests for the 16-bit and packed 16-bit VALU family.
use super::*;

const OUT: u64 = 0x0000_0001_0000_2000;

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

fn mov_lit(w: &mut Vec<u32>, vreg: u32, lit: u32) {
    w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
}

fn store_v(w: &mut Vec<u32>, vreg: u32, idx: u32) {
    mov_lit(w, 15, 4 * idx);
    w.extend([0xDC70_8000, (vreg << 8) | 15]);
}

fn run_words(name: &str, words: &[u32], push_extra: &[u32], count: u64) -> Vec<u32> {
    let program = build(words, false);
    let push_dwords = 2 + push_extra.len() as u32;
    let module = emit_compute(&program, &no_io(), push_dwords, [1, 1, 1]).expect(name);
    dump_module(name, &module.words);
    let mut push = vec![OUT as u32, (OUT >> 32) as u32];
    push.extend_from_slice(push_extra);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &push, &mut mem);
    (0..count).map(|i| mem[&(OUT + 4 * i)]).collect()
}

#[test]
fn standalone_half_families_register_all_literals() {
    // Each family emitted in isolation with no other instructions providing
    // literals, proving `half_literals` registers every pre-pass constant.
    let mut cases: Vec<(&str, Vec<u32>, u32)> = Vec::new();

    // Packed f16 VOP3P
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, 0x3C00_3800);
        mov_lit(&mut w, 2, 0x4000_3C00);
        w.extend(vop3p(0x00F, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_pk_f16", w, 0x4200_3E00));
    }
    // v_pk_fmac_f16
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 4, 0x3800_3C00);
        mov_lit(&mut w, 1, 0x4000_4000);
        mov_lit(&mut w, 2, 0x3C00_3800);
        w.push(vop2(0x3C, 4, 257, 2));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_pk_fmac", w, 0x4100_4000));
    }
    // v_fma_mixlo_f16
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 4, 0xABCD_0000);
        mov_lit(&mut w, 1, 2.0f32.to_bits());
        mov_lit(&mut w, 2, 0x3E00_0000);
        mov_lit(&mut w, 3, 1.0f32.to_bits());
        w.extend(vop3p(0x021, 4, 257, 258, 259, 0, 0, 0b010, 0b010, false));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_mixlo", w, 0xABCD_4400));
    }
    // Scalar f16 (v_med3_f16 with clamp)
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 4, 0x1234_5678);
        mov_lit(&mut w, 1, 0x3800);
        mov_lit(&mut w, 2, 0x4000);
        mov_lit(&mut w, 3, 0xBC00);
        w.extend(vop3(0x357, 4, 257, 258, 259, 0, 0, true, 0, 0b1000));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_scalar_f16", w, 0x3800_5678));
    }
    // Packed int (v_pk_add_i16 clamp)
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, 0x8AD0_7530);
        mov_lit(&mut w, 2, 0xD8F0_2710);
        w.extend(vop3p(0x002, 4, 257, 258, 0, 0, 0, 0, 0b111, true));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_pk_int", w, 0x8000_7FFF));
    }
    // Scalar int (v_mad_i32_i16)
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, 0xFFFE);
        mov_lit(&mut w, 2, 0x000A_0000);
        mov_lit(&mut w, 3, 100);
        w.extend(vop3(0x375, 4, 257, 258, 259, 0, 0, false, 0, 0b0010));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_mad32", w, 80));
    }
    // Pack int convert (v_cvt_pk_i16_i32)
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, (-50_000i32) as u32);
        mov_lit(&mut w, 2, 50_000);
        w.extend(vop3(0x36B, 4, 257, 258, 0, 0, 0, false, 0, 0));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_cvt_pk", w, 0x7FFF_8000));
    }
    // Pack norm convert (v_cvt_pknorm_i16_f32)
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, (-1.0f32).to_bits());
        mov_lit(&mut w, 2, 1.0f32.to_bits());
        w.extend(vop3(0x368, 4, 257, 258, 0, 0, 0, false, 0, 0));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_pknorm", w, 0x7FFF_8001));
    }
    // Scalar f16 <-> int16
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 4, 0x1111_2222);
        mov_lit(&mut w, 1, 0xFFFB); // -5
        w.push(vop1(0x51, 4, 257));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_cvt_f16_i16", w, 0x1111_C500));
    }
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 4, 0x1111_2222);
        mov_lit(&mut w, 1, 0xC500); // -5.0
        w.push(vop1(0x53, 4, 257));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_cvt_i16_f16", w, 0x1111_FFFB));
    }
    // v_fmac_f16
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 4, 0xDEAD_3C00);
        mov_lit(&mut w, 1, 0x4000);
        mov_lit(&mut w, 2, 0x3800);
        w.push(vop2(0x36, 4, 257, 2));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_fmac_f16", w, 0xDEAD_4000));
    }
    // v_rcp_f16
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 4, 0xCAFE_0000);
        mov_lit(&mut w, 1, 0x3800);
        w.push(vop1(0x54, 4, 257));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_rcp_f16", w, 0xCAFE_4000));
    }
    // v_rsq_f16
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 4, 0xBEEF_0000);
        mov_lit(&mut w, 1, 0x4400);
        w.push(vop1(0x56, 4, 257));
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_rsq_f16", w, 0xBEEF_3800));
    }
    // v_cmp_lt_f16 & v_cmp_class_f16
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, 0x3800);
        mov_lit(&mut w, 2, 0x3C00);
        w.push((0b0111_110 << 25) | (0xC9 << 17) | (2 << 9) | 257);
        w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_cmp_f16", w, 1));
    }
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, 0x0001);
        mov_lit(&mut w, 2, 0x0080);
        w.push((0b0111_110 << 25) | (0x8F << 17) | (2 << 9) | 257);
        w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_cmp_class_f16", w, 1));
    }
    // SDWA v_add_f16_sdwa
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, 0x3C00);
        mov_lit(&mut w, 2, 0x3800);
        w.extend([vop2(0x32, 4, 0xF9, 2), 0x0404_0401]);
        store_v(&mut w, 4, 0);
        w.push(0xBF81_0000);
        cases.push(("half_standalone_sdwa_f16", w, 0x3E00));
    }

    for (name, words, want) in cases {
        let got = run_words(name, &words, &[], 1);
        assert_eq!(got[0], want, "{name}");
    }
}

#[test]
fn packed_f16_and_mix_ops_handle_edges_and_single_rounding() {
    let mut w = vec![
        0x7E02_0202, // v1 = s2
        0x7E04_0203, // v2 = s3
        0x7E06_0204, // v3 = s4
    ];
    // 0: v_pk_add_f16 v4, v1, v2 (default opsel=0, opsel_hi=0b111)
    w.extend(vop3p(0x00F, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 0);
    // 1: v_pk_add_f16 v4, v1, v2 with opsel=0b11 (sel_hi for lo), opsel_hi=0b00 (sel_lo for hi), neg=0b01, neg_hi=0b10, clamp=true
    w.extend(vop3p(0x00F, 4, 257, 258, 0, 0b01, 0b10, 0b11, 0b100, true));
    store_v(&mut w, 4, 1);
    // 2: v_pk_mul_f16 v4, v1, v2
    w.extend(vop3p(0x010, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 2);
    // 3: v_pk_fma_f16 v4, v1, v2, v3
    w.extend(vop3p(0x00E, 4, 257, 258, 259, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 3);
    // 4: v_pk_min_f16 v4, v1, v2
    w.extend(vop3p(0x011, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 4);
    // 5: v_pk_max_f16 v4, v1, v2
    w.extend(vop3p(0x012, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 5);
    // 6: v_pk_fmac_f16 v4(=v3), v1, v2
    w.push(0x7E08_0303); // v4 = v3
    w.push(vop2(0x3C, 4, 257, 2));
    store_v(&mut w, 4, 6);
    // 7: v_fma_mixlo_f16 v4(=0xDEAD_BEEF), |v1.lo|, -v2, v3.hi (all f16/f32 mix)
    mov_lit(&mut w, 4, 0xDEAD_BEEF);
    w.extend(vop3p(
        0x021, 4, 257, 258, 259, 0b010, 0b001, 0b100, 0b101, false,
    ));
    store_v(&mut w, 4, 7);
    // 8: v_fma_mixhi_f16 v4(=preserved lo), v1.hi, v2.lo, v3.hi clamp (all f16 -> exact path)
    w.extend(vop3p(0x022, 4, 257, 258, 259, 0, 0, 0b101, 0b111, true));
    store_v(&mut w, 4, 8);
    // 9: v_pk_add_f16 v4, 1.0 (inline const), v2 with sel_lo(1.0)
    w.extend(vop3p(0x00F, 4, 242, 258, 0, 0, 0, 0, 0b110, false));
    store_v(&mut w, 4, 9);
    // 10: v_pk_add_f16 v4, 1.0 (inline const), v2 with default opsel_hi=0b111 (hi reads 0.0)
    w.extend(vop3p(0x00F, 4, 242, 258, 0, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 10);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit packed f16");
    dump_module("half_packed_f16", &module.words);

    let run3 = |a: u32, b: u32, c: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        (0..11u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    // Single-rounding FMA: (16 + 2^-6) + 2^-3*(1+2^-10) * 2^-4*(1-2^-10) = 16 + 2^-6 + 2^-7 - 2^-27 -> 0x4C01
    // Also test RNE tie-to-even in hi lane: 1.0 + 2^-11 -> 1.0 (0x3C00)
    let r_fma = run3(0x3800_3001, 0x1000_2BFE, 0x3C00_4C01);
    assert_eq!(r_fma[3], 0x3C00_4C01);

    // Subnormal add/mul & RNE tie-to-odd: (1+2^-10) + 2^-11 = 1+2^-9 (0x3C02), 2^-24 + 2^-24 = 2^-23 (0x0002)
    let r_sub = run3(0x0001_3C01, 0x0001_1000, 0x3C00_3800);
    assert_eq!(r_sub[0], 0x0002_3C02);
    // v_pk_fmac_f16: lo = (1+2^-10)*2^-11 + 0.5 = 0.5 + 2^-11 + 2^-21 -> 0x3801, hi = 2^-24*2^-24 + 1.0 = 1.0
    assert_eq!(r_sub[6], 0x3C00_3801);

    // Signed zero & Inf & NaN
    let r_zero = run3(0x8000_8000, 0x0000_8000, 0);
    assert_eq!(r_zero[0], 0x0000_8000); // (-0)+(+0)=+0 in hi, (-0)+(-0)=-0 in lo
    assert_eq!(r_zero[2], 0x8000_0000); // (-0)*(+0)=-0 in hi, (-0)*(-0)=+0 in lo
    assert_eq!(r_zero[4], 0x8000_8000); // min(-0,+0)=-0
    assert_eq!(r_zero[5], 0x0000_8000); // max(-0,+0)=+0

    let r_inf = run3(0x7C00_7C00, 0xFC00_3C00, 0x7E00_0000);
    assert_eq!(r_inf[0], 0x7E00_7C00); // +Inf+1=+Inf, +Inf+-Inf=qNaN
    assert_eq!(r_inf[2], 0xFC00_7C00); // +Inf*-Inf=-Inf, +Inf*1=+Inf
    // Overflow to +Inf: 65504 + 32 = 65536 -> 0x7C00
    let r_ov = run3(0x7BFF_7BFF, 0x5000_5000, 0);
    assert_eq!(r_ov[0], 0x7C00_7C00);

    // NaN skipping in min/max & opsel permutations & neg/neg_hi & clamp
    let r_nan = run3(0xBC00_7E01, 0x4000_3C00, 0); // v1=(qNaN,-1), v2=(1,2)
    assert_eq!(r_nan[4], 0xBC00_3C00); // min(qNaN,1)=1, min(-1,2)=-1
    assert_eq!(r_nan[5], 0x4000_3C00); // max(qNaN,1)=1, max(-1,2)=2
    // opsel=0b11 (-v1.hi + v2.hi = -(-1)+2 = 3 -> clamp 1.0), opsel_hi=0b00 (v1.lo + -v2.lo = qNaN -> clamp 0.0)
    assert_eq!(r_nan[1], 0x0000_3C00);

    // Inline constant 1.0 in src0: sel_lo adds 1.0 to both lanes; default opsel_hi adds 0.0 in hi
    let r_inline = run3(0, 0x4000_3C00, 0);
    assert_eq!(r_inline[9], 0x4200_4000);
    assert_eq!(r_inline[10], 0x4000_4000);

    // mixlo (f16*f32+f16) and mixhi (all f16) preserving opposite half
    // v1 = (lo=0xC000=-2.0f16, hi=0x3C00=1.0f16), v2 = 0.5f32, v3 = (lo=0x3C00=1.0f16, hi=0x4000=2.0f16)
    // mixlo: |-2.0| * (-0.5f32) + 2.0 = 1.0 (0x3C00), keeps 0xDEAD in hi -> 0xDEAD_3C00
    // mixhi (clamp=true): 1.0 * 0.0(f16 lo of 0.5f32 is 0!) + 2.0 = 2.0 -> clamp 1.0 (0x3C00) -> 0x3C00_3C00
    let r_mix = run3(0x3C00_C000, 0.5f32.to_bits(), 0x4000_3C00);
    assert_eq!(r_mix[7], 0xDEAD_3C00);
    assert_eq!(r_mix[8], 0x3C00_3C00);
}

#[test]
fn scalar_f16_ops_preserve_untouched_half_and_apply_modifiers() {
    let mut w = vec![
        0x7E02_0202, // v1 = s2
        0x7E04_0203, // v2 = s3
        0x7E06_0204, // v3 = s4
    ];
    // Seed v4 = 0xCAFE_BABE
    mov_lit(&mut w, 4, 0xCAFE_BABE);
    // 0: v_add_f16 VOP2 v4, v1, v2 (writes lo, preserves hi=0xCAFE)
    w.push(vop2(0x32, 4, 257, 2));
    store_v(&mut w, 4, 0);
    // 1: v_sub_f16 VOP3 v4, |v1.hi|, -v2.lo * 2 -> hi (opsel=0b1001, abs=1, neg=2, omod=1)
    w.extend(vop3(0x133, 4, 257, 258, 0, 0b01, 0b10, false, 1, 0b1001));
    store_v(&mut w, 4, 1);
    // 2: v_subrev_f16 VOP2 v4, v1, v2 (v2.lo - v1.lo -> lo, preserves hi)
    w.push(vop2(0x34, 4, 257, 2));
    store_v(&mut w, 4, 2);
    // 3: v_mul_f16 VOP3 v4, v1.lo, v2.hi * 0.5 clamp -> lo (opsel=0b0010, clamp, omod=3)
    w.extend(vop3(0x135, 4, 257, 258, 0, 0, 0, true, 3, 0b0010));
    store_v(&mut w, 4, 3);
    // 4: v_fma_f16 v4, v1.lo, v2.lo, v3.hi -> hi (opsel=0b1100)
    w.extend(vop3(0x34B, 4, 257, 258, 259, 0, 0, false, 0, 0b1100));
    store_v(&mut w, 4, 4);
    // 5: v_min_f16 VOP2 v4, v1, v2 (writes lo, preserves hi)
    w.push(vop2(0x3A, 4, 257, 2));
    store_v(&mut w, 4, 5);
    // 6: v_max_f16 VOP3 v4, v1.hi, v2.hi -> hi (opsel=0b1011)
    w.extend(vop3(0x139, 4, 257, 258, 0, 0, 0, false, 0, 0b1011));
    store_v(&mut w, 4, 6);
    // 7: v_med3_f16 v4, v1, v2, v3 -> lo (opsel=0)
    w.extend(vop3(0x357, 4, 257, 258, 259, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 7);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit scalar f16");
    dump_module("half_scalar_f16", &module.words);

    let run3 = |a: u32, b: u32, c: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        (0..8u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    // v1 = (lo=1.0=0x3C00, hi=-2.0=0xC000), v2 = (lo=-0.5=0xB800, hi=3.0=0x4200), v3 = (lo=2.0=0x4000, hi=-1.0=0xBC00)
    let r = run3(0xC000_3C00, 0x4200_B800, 0xBC00_4000);
    // 0: 1.0 + (-0.5) = 0.5 (0x3800), hi preserved 0xCAFE
    assert_eq!(r[0], 0xCAFE_3800);
    // 1: (|-2.0| - (-(-0.5))) * 2 = (2.0 - 0.5) * 2 = 3.0 (0x4200) -> hi, lo=0x3800
    assert_eq!(r[1], 0x4200_3800);
    // 2: -0.5 - 1.0 = -1.5 (0xBE00) -> lo, hi=0x4200
    assert_eq!(r[2], 0x4200_BE00);
    // 3: clamp(1.0 * 3.0 * 0.5) = 1.0 (0x3C00) -> lo, hi=0x4200
    assert_eq!(r[3], 0x4200_3C00);
    // 4: 1.0 * (-0.5) + (-1.0) = -1.5 (0xBE00) -> hi, lo=0x3C00
    assert_eq!(r[4], 0xBE00_3C00);
    // 5: min(1.0, -0.5) = -0.5 (0xB800) -> lo, hi=0xBE00
    assert_eq!(r[5], 0xBE00_B800);
    // 6: max(-2.0, 3.0) = 3.0 (0x4200) -> hi, lo=0xB800
    assert_eq!(r[6], 0x4200_B800);
    // 7: med3(1.0, -0.5, 2.0) = 1.0 (0x3C00) -> lo, hi=0x4200
    assert_eq!(r[7], 0x4200_3C00);

    // v_med3_f16 NaN and signed-zero rules:
    // 1 NaN -> min of other two; 2 NaNs -> non-NaN; 3 NaNs -> 0x7E00; -0.0 < +0.0
    assert_eq!(run3(0x7E00, 0x8000, 0x0000)[7] & 0xFFFF, 0x8000);
    assert_eq!(run3(0x7E00, 0x7D01, 0x3C00)[7] & 0xFFFF, 0x3C00);
    assert_eq!(run3(0x7E00, 0x7D01, 0xFE00)[7] & 0xFFFF, 0x7E00);
    assert_eq!(run3(0x8000, 0x0000, 0x0000)[7] & 0xFFFF, 0x0000);
    assert_eq!(run3(0x8000, 0x8000, 0x0000)[7] & 0xFFFF, 0x8000);
}

#[test]
fn packed_and_scalar_int16_ops_saturate_shift_and_preserve() {
    let mut w = vec![
        0x7E02_0202, // v1 = s2
        0x7E04_0203, // v2 = s3
        0x7E06_0204, // v3 = s4
    ];
    // Packed VOP3P int ops (0..11)
    let pk_ops = [
        (0x002, false), // 0: v_pk_add_i16 wrap
        (0x002, true),  // 1: v_pk_add_i16 clamp (saturating)
        (0x00A, false), // 2: v_pk_add_u16 wrap
        (0x00A, true),  // 3: v_pk_add_u16 clamp
        (0x003, false), // 4: v_pk_sub_i16 wrap
        (0x003, true),  // 5: v_pk_sub_i16 clamp
        (0x00B, false), // 6: v_pk_sub_u16 wrap
        (0x00B, true),  // 7: v_pk_sub_u16 clamp
        (0x001, false), // 8: v_pk_mul_lo_u16
        (0x008, false), // 9: v_pk_min_i16
        (0x00D, false), // 10: v_pk_min_u16
        (0x007, false), // 11: v_pk_max_i16
        (0x00C, false), // 12: v_pk_max_u16
        (0x004, false), // 13: v_pk_lshlrev_b16
        (0x005, false), // 14: v_pk_lshrrev_b16
        (0x006, false), // 15: v_pk_ashrrev_i16
    ];
    for (idx, (op, clamp)) in pk_ops.into_iter().enumerate() {
        w.extend(vop3p(op, 4, 257, 258, 0, 0, 0, 0, 0b111, clamp));
        store_v(&mut w, 4, idx as u32);
    }

    // Scalar 16-bit int ops (16..31) with v4 seeded to 0xAABB_CCDD
    mov_lit(&mut w, 4, 0xAABB_CCDD);
    // 16: v_add_nc_i16 clamp -> hi (opsel=0b1000)
    w.extend(vop3(0x30D, 4, 257, 258, 0, 0, 0, true, 0, 0b1000));
    store_v(&mut w, 4, 16);
    // 17: v_sub_nc_u16 clamp -> lo (opsel=0b0010, s0.lo - s1.hi)
    w.extend(vop3(0x304, 4, 257, 258, 0, 0, 0, true, 0, 0b0010));
    store_v(&mut w, 4, 17);
    // 18: v_add_nc_u16 wrap -> hi
    w.extend(vop3(0x303, 4, 257, 258, 0, 0, 0, false, 0, 0b1000));
    store_v(&mut w, 4, 18);
    // 19: v_sub_nc_i16 wrap -> lo
    w.extend(vop3(0x30E, 4, 257, 258, 0, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 19);
    // 20: v_mul_lo_u16 -> hi
    w.extend(vop3(0x305, 4, 257, 258, 0, 0, 0, false, 0, 0b1000));
    store_v(&mut w, 4, 20);
    // 21..24: min/max i16/u16 -> lo
    for (i, op) in [0x30Cu32, 0x30B, 0x30A, 0x309].into_iter().enumerate() {
        w.extend(vop3(op, 4, 257, 258, 0, 0, 0, false, 0, 0));
        store_v(&mut w, 4, 21 + i as u32);
    }
    // 25..26: med3 i16/u16 -> hi
    w.extend(vop3(0x358, 4, 257, 258, 259, 0, 0, false, 0, 0b1000));
    store_v(&mut w, 4, 25);
    w.extend(vop3(0x359, 4, 257, 258, 259, 0, 0, false, 0, 0b1000));
    store_v(&mut w, 4, 26);
    // 27..29: lshlrev / lshrrev / ashrrev -> lo
    for (i, op) in [0x314u32, 0x307, 0x308].into_iter().enumerate() {
        w.extend(vop3(op, 4, 257, 258, 0, 0, 0, false, 0, 0));
        store_v(&mut w, 4, 27 + i as u32);
    }
    // 30..31: v_mad_u16 / v_mad_i16 -> hi
    w.extend(vop3(0x340, 4, 257, 258, 259, 0, 0, false, 0, 0b1000));
    store_v(&mut w, 4, 30);
    w.extend(vop3(0x35E, 4, 257, 258, 259, 0, 0, false, 0, 0b1000));
    store_v(&mut w, 4, 31);
    // 32..33: v_mad_u32_u16 / v_mad_i32_i16 (32-bit dst, opsel=0b01)
    w.extend(vop3(0x373, 4, 257, 258, 259, 0, 0, false, 0, 0b0001));
    store_v(&mut w, 4, 32);
    w.extend(vop3(0x375, 4, 257, 258, 259, 0, 0, false, 0, 0b0001));
    store_v(&mut w, 4, 33);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit int16");
    dump_module("half_int16", &module.words);

    let run3 = |a: u32, b: u32, c: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        (0..34u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    // a = (lo=30000=0x7530, hi=-30000=0x8AD0), b = (lo=10000=0x2710, hi=-10000=0xD8F0), c = (lo=5, hi=0)
    let r = run3(0x8AD0_7530, 0xD8F0_2710, 5);
    assert_eq!(r[0], 0x63C0_9C40); // pk_add_i16 wrap
    assert_eq!(r[1], 0x8000_7FFF); // pk_add_i16 sat
    assert_eq!(r[2], 0x63C0_9C40); // pk_add_u16 wrap
    assert_eq!(r[3], 0xFFFF_9C40); // pk_add_u16 sat: lo=30000+10000=40000, hi=sat(35536+55536)=65535
    assert_eq!(r[4], 0xB1E0_4E20); // pk_sub_i16 wrap: (-30000 - -10000=-20000=0xB1E0, 30000-10000=20000=0x4E20)
    assert_eq!(r[5], 0xB1E0_4E20);
    assert_eq!(r[6], 0xB1E0_4E20);
    assert_eq!(r[7], 0x0000_4E20); // pk_sub_u16 sat: 0x8AD0 < 0xD8F0 -> 0
    assert_eq!(
        r[8],
        (0x8AD0u16.wrapping_mul(0xD8F0) as u32) << 16 | (0x7530u16.wrapping_mul(0x2710) as u32)
    );
    assert_eq!(r[9], 0x8AD0_2710); // pk_min_i16
    assert_eq!(r[10], 0x8AD0_2710); // pk_min_u16 (0x8AD0 < 0xD8F0, 0x2710 < 0x7530)
    assert_eq!(r[11], 0xD8F0_7530); // pk_max_i16
    assert_eq!(r[12], 0xD8F0_7530); // pk_max_u16

    // Shifts with amount >= 16 (& 15): a = (lo=17 -> 1, hi=20 -> 4), b = (lo=0x8004, hi=0xFFF0)
    let r_sh = run3(0x0014_0011, 0xFFF0_8004, 0);
    assert_eq!(r_sh[13], 0xFF00_0008); // pk_lshlrev_b16
    assert_eq!(r_sh[14], 0x0FFF_4002); // pk_lshrrev_b16
    assert_eq!(r_sh[15], 0xFFFF_C002); // pk_ashrrev_i16
    assert_eq!(r_sh[27] & 0xFFFF, 0x0008); // v_lshlrev_b16
    assert_eq!(r_sh[28] & 0xFFFF, 0x4002); // v_lshrrev_b16
    assert_eq!(r_sh[29] & 0xFFFF, 0xC002); // v_ashrrev_i16

    // Scalar half preservation & clamp & med3 & mad32
    // a = (lo=30000=0x7530, hi=40000=0x9C40), b = (lo=10000=0x2710, hi=50000=0xC350), c = 100
    let r_sc = run3(0x9C40_7530, 0xC350_2710, 100);
    assert_eq!(r_sc[16], 0x7FFF_CCDD); // add_nc_i16 sat hi, lo kept 0xCCDD
    assert_eq!(r_sc[17], 0x7FFF_0000); // sub_nc_u16 sat (30000 - 50000 -> 0) lo, hi kept 0x7FFF
    assert_eq!(r_sc[18], 0x9C40_0000); // add_nc_u16 wrap (30000+10000=40000=0x9C40) hi, lo=0
    assert_eq!(r_sc[19], 0x9C40_4E20); // sub_nc_i16 wrap (30000-10000=20000=0x4E20) lo, hi=0x9C40
    assert_eq!(
        r_sc[20],
        ((0x7530u16.wrapping_mul(0x2710) as u32) << 16) | 0x4E20
    );
    assert_eq!(r_sc[21] & 0xFFFF, 0x2710); // min_i16
    assert_eq!(r_sc[22] & 0xFFFF, 0x2710); // min_u16
    assert_eq!(r_sc[23] & 0xFFFF, 0x7530); // max_i16
    assert_eq!(r_sc[24] & 0xFFFF, 0x7530); // max_u16
    assert_eq!(r_sc[25] >> 16, 10000); // med3_i16(30000, 10000, 100) = 10000
    assert_eq!(r_sc[26] >> 16, 10000); // med3_u16
    let mad16 = (0x7530u16.wrapping_mul(0x2710)).wrapping_add(100);
    assert_eq!(r_sc[30] >> 16, u32::from(mad16));
    assert_eq!(r_sc[31] >> 16, u32::from(mad16));
    // mad_u32_u16 (opsel=1 -> a.hi=40000, b.lo=10000, c=100): 400_000_100
    assert_eq!(r_sc[32], 40_000 * 10_000 + 100);
    // mad_i32_i16 (opsel=1 -> a.hi=-25536, b.lo=10000, c=100): -255_359_900
    assert_eq!(r_sc[33], ((-25_536i32) * 10_000 + 100) as u32);
}

#[test]
fn conversions_cover_saturation_ties_nan_and_half_preservation() {
    let mut w = vec![
        0x7E02_0202, // v1 = s2
        0x7E04_0203, // v2 = s3
    ];
    // 0: v_cvt_pk_i16_i32
    w.extend(vop3(0x36B, 4, 257, 258, 0, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 0);
    // 1: v_cvt_pk_u16_u32
    w.extend(vop3(0x36A, 4, 257, 258, 0, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 1);
    // 2: v_cvt_pknorm_i16_f32 (with abs on s0, neg on s1)
    w.extend(vop3(0x368, 4, 257, 258, 0, 0b01, 0b10, false, 0, 0));
    store_v(&mut w, 4, 2);
    // 3: v_cvt_pknorm_u16_f32 (plain)
    w.extend(vop3(0x369, 4, 257, 258, 0, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 3);
    // 4: v_cvt_pknorm_i16_f16 (opsel=0b10 -> s0.lo, s1.hi)
    w.extend(vop3(0x312, 4, 257, 258, 0, 0, 0, false, 0, 0b0010));
    store_v(&mut w, 4, 4);
    // 5: v_cvt_pknorm_u16_f16 (opsel=0b01 -> s0.hi, s1.lo)
    w.extend(vop3(0x313, 4, 257, 258, 0, 0, 0, false, 0, 0b0001));
    store_v(&mut w, 4, 5);
    // 6..7: v_cvt_f16_i16 (hi, omod*2) and v_cvt_f16_u16 (lo, clamp)
    mov_lit(&mut w, 4, 0xAAAA_BBBB);
    w.extend(vop3(0x1D1, 4, 257, 0, 0, 0, 0, false, 1, 0b1000));
    store_v(&mut w, 4, 6);
    w.extend(vop3(0x1D0, 4, 258, 0, 0, 0, 0, true, 0, 0));
    store_v(&mut w, 4, 7);
    // 8..9: v_cvt_i16_f16 (lo, neg) and v_cvt_u16_f16 (hi, abs, opsel=0b1001)
    w.extend(vop3(0x1D3, 4, 257, 0, 0, 0, 1, false, 0, 0));
    store_v(&mut w, 4, 8);
    w.extend(vop3(0x1D2, 4, 258, 0, 0, 1, 0, false, 0, 0b1001));
    store_v(&mut w, 4, 9);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit cvt");
    dump_module("half_converts", &module.words);

    let run2 = |a: u32, b: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b],
            &mut mem,
        );
        (0..10u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    // Int packing saturation
    let r_pk = run2((-32_769i32) as u32, 70_000);
    assert_eq!(r_pk[0], 0x7FFF_8000);
    assert_eq!(r_pk[1], 0xFFFF_FFFF);

    // Norm RNE ties:
    // +0.5 * 32767 = 16383.5 -> 16384 (even, 0x4000)
    // +1.5 / 32767 = exact tie at 1.5 -> 2; +0.5 / 32767 = exact tie at 0.5 -> 0
    // Test negative tie in pknorm_i16_f32: s0 = -(0.5/32767) with abs -> +0.5 -> 0; s1 = +(0.5/32767) with neg -> -0.5 -> 0
    // Test s1 = +(1.5/32767) with neg -> -1.5 -> -2 (0xFFFE)
    let r_tie = run2((0.5f32 / 32767.0).to_bits(), (1.5f32 / 32767.0).to_bits());
    assert_eq!(r_tie[2], 0xFFFE_0000);
    // pknorm_u16_f32: (0.5/65535 -> 0, 1.5/65535 -> 2)
    let r_utie = run2((0.5f32 / 65535.0).to_bits(), (1.5f32 / 65535.0).to_bits());
    assert_eq!(r_utie[3], 0x0002_0000);
    // pknorm NaN -> 0 and clamping [-1,1] / [0,1]
    let r_norm_edge = run2(0x7FC0_0000, (-0.5f32).to_bits());
    assert_eq!(r_norm_edge[2], 0x4000_0000); // s0=NaN->0, s1=-(-0.5)=0.5->16384
    assert_eq!(r_norm_edge[3], 0x0000_0000); // s0=NaN->0, s1=-0.5->0

    // pknorm_*_f16: v1 = (lo=-1.0=0xBC00, hi=qNaN=0x7E00), v2 = (lo=0.5=0x3800, hi=2.0=0x4000)
    let r_f16n = run2(0x7E00_BC00, 0x4000_3800);
    assert_eq!(r_f16n[4], 0x7FFF_8001); // i16: (-1.0 -> -32767, 2.0 -> 32767)
    assert_eq!(r_f16n[5], 0x8000_0000); // u16: (qNaN -> 0, 0.5 -> 32768)

    // v_cvt_f16_i16 / v_cvt_f16_u16:
    // v1.lo = -3 -> (-3)*2 = -6.0 (0xC600) in hi; v2.lo = 65535 -> clamp to 1.0 (0x3C00) in lo
    let r_c1 = run2(0x0000_FFFD, 0x0000_FFFF);
    assert_eq!(r_c1[6], 0xC600_BBBB);
    assert_eq!(r_c1[7], 0xC600_3C00);

    // v_cvt_i16_f16 / v_cvt_u16_f16:
    // v1.lo = 3.75 (0x4380) -> test 6 wrote 17280*2 = 34560.0 (0x7838) into v4.hi, then -3.75 -> -3 (0xFFFD) into lo
    // v2.hi = -Inf (0xFC00) -> |-Inf| = +Inf -> 65535 (0xFFFF) in hi
    let r_c2 = run2(0x0000_4380, 0xFC00_0000);
    assert_eq!(r_c2[8], 0x7838_FFFD);
    assert_eq!(r_c2[9], 0xFFFF_FFFD);

    // NaN -> 0 and overflow saturation for i16/u16_f16
    let r_c3 = run2(0x0000_7E00, 0xFC00_0000);
    assert_eq!(r_c3[8] & 0xFFFF, 0);
    let r_c4 = run2(0x0000_7C00, 0x7E00_0000);
    assert_eq!(r_c4[8] & 0xFFFF, (-32768i16) as u16 as u32); // -(+Inf) saturates to -32768
    assert_eq!(r_c4[9] >> 16, 0); // |qNaN| -> 0
}

#[test]
fn exec_masked_lanes_preserve_old_vdst_and_f32_vgprs_coerce() {
    // 4-lane wave:
    // v0 = lane id (0..3)
    // v1 = v_add_f32(v0, 1.0) -> F32-typed VGPR (lane 0: 1.0=0x3F80_0000, lane 1: 1.0+1.0=2.0=0x4000_0000, ...)
    // Seed v4 = 0xDEAD_0000 | lane_id
    // Narrow EXEC to lanes < 2 (lanes 0, 1 active; lanes 2, 3 inactive):
    //   v_add_f16 v4, 0x3C00(1.0), 0x3800(0.5) (writes lo=0x3E00, keeps hi=0xDEAD for lanes 0,1; lanes 2,3 keep 0xDEAD_0002, 0xDEAD_0003)
    //   v_add_nc_u16 v5, v1, 1 (F32-typed VGPR v1 coerced to U32!)
    let mut w = Vec::new();
    // v1 = v_add_f32(1.0, v0) then v_add_f32(0.5, v1) -> F32-typed 1.5 (0x3FC0_0000 -> hi=0x3FC0, lo=0x0000)
    w.push(0x0602_00F2); // v_add_f32 v1, 1.0, v0 (reads v0 so ThreadIdInGroup(0) is in program.inputs)
    mov_lit(&mut w, 1, 0x3F80_0000); // 1.0f32
    w.push(0x0602_02F0); // v_add_f32 v1, 0.5, v1 -> F32-typed 1.5 (0x3FC0_0000)
    // v4 = 0xDEAD_0000 + v0
    mov_lit(&mut w, 4, 0xDEAD_0000);
    w.push(0x4A08_0900); // v_add_nc_u32 v4, v0, v4
    // v5 = 0xBEEF_1111
    mov_lit(&mut w, 5, 0xBEEF_1111);
    // Narrow EXEC: s[4:5] = exec; v_cmpx_gt_u32 exec, 2, v0 (lanes 0, 1 active)
    w.extend([
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0x7DA8_0082, // v_cmpx_gt_u32 exec, 2, v0
    ]);
    // Active lanes only:
    // v_add_f16 v4, 1.0, 0.5 (VOP2: src0=242 (1.0), v2=0.5f16)
    mov_lit(&mut w, 2, 0x3800);
    w.push(vop2(0x32, 4, 242, 2));
    // v_add_nc_u16 v5, v1.hi, 7 -> lo (v1 is F32-typed! v1.hi = 0x3FC0)
    w.extend(vop3(0x303, 5, 257, 128 + 7, 0, 0, 0, false, 0, 0b0001));
    // Restore EXEC
    w.push(0xBEFE_0404); // s_mov_b64 exec, s[4:5]
    // Store v4 at 16 * v0 and v5 at 16 * v0 + 4
    w.push(0x340C_0084); // v_lshlrev_b32 v6, 4, v0
    w.extend([0xDC70_8000, 0x0000_0406]);
    w.push(0x4A0C_0C84); // v_add_nc_u32 v6, 4, v6
    w.extend([0xDC70_8000, 0x0000_0506]);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let io = thread_id_io(&program);
    let module = emit_compute(&program, &io, 2, [4, 1, 1]).expect("emit exec half");
    dump_module("half_exec_f32_coerce", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
        &mut mem,
    );
    for lane in 0..4u64 {
        let got_v4 = mem[&(OUT + 16 * lane)];
        let got_v5 = mem[&(OUT + 16 * lane + 4)];
        if lane < 2 {
            assert_eq!(got_v4, 0xDEAD_3E00, "active lane {lane} v4");
            assert_eq!(got_v5, 0xBEEF_3FC7, "active lane {lane} v5");
        } else {
            assert_eq!(got_v4, 0xDEAD_0000 | lane as u32, "inactive lane {lane} v4");
            assert_eq!(got_v5, 0xBEEF_1111, "inactive lane {lane} v5");
        }
    }
}

#[test]
fn invalid_half_modifiers_and_forms_are_refused_by_name() {
    let refuse = |words: &[u32]| -> &'static str {
        let program = build(words, false);
        compute_refusal(&program, 0)
    };

    // SDWA on v_fmac_f16 and v_pk_fmac_f16, sext on scalar f16 SDWA, abs/neg on
    // integer SDWA, clamp/omod on v_cvt_i16_f16 SDWA, omod on v_rcp_f16/v_rsq_f16
    // SDWA, and SDWA with literal -> "valu modifier"
    assert_eq!(
        refuse(&[vop2(0x36, 4, 0xF9, 2), 0x0606_0601, 0xBF81_0000]), // SDWA on v_fmac_f16
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop2(0x3C, 4, 0xF9, 2), 0x0606_0601, 0xBF81_0000]),
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop2(0x32, 4, 0xF9, 2), 0x0608_0601, 0xBF81_0000]), // sext on v_add_f16
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop1(0x51, 4, 0xF9), 0x0610_0601, 0xBF81_0000]), // neg on v_cvt_f16_i16
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop1(0x53, 4, 0xF9), 0x0606_2601, 0xBF81_0000]), // clamp on v_cvt_i16_f16
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop1(0x53, 4, 0xF9), 0x0606_4601, 0xBF81_0000]), // omod on v_cvt_i16_f16
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop1(0x54, 4, 0xF9), 0x0608_0601, 0xBF81_0000]), // sext on v_rcp_f16
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop1(0x54, 4, 0xF9), 0x0606_4601, 0xBF81_0000]), // omod on v_rcp_f16 SDWA
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop1(0x56, 4, 0xF9), 0x0606_C601, 0xBF81_0000]), // omod on v_rsq_f16 SDWA
        "valu modifier"
    );

    // Invalid DPP modifiers on scalar/packed f16 & cvt -> "valu modifier"
    assert_eq!(
        refuse(&[vop1(0x51, 4, 0xFA), dpp16_ext(0x111, 0xF, 0xF, false, false, 1) | (1 << 20), 0xBF81_0000]), // neg on v_cvt_f16_i16_dpp
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop2(0x3C, 4, 0xFA, 2), dpp16_ext(0x111, 0xF, 0xF, false, false, 1) | (1 << 20), 0xBF81_0000]), // neg on v_pk_fmac_f16_dpp
        "valu modifier"
    );
    {
        let mut bad_dpp8 = build(&[vop2(0x32, 4, 0xE9, 2), 0x0539_7701, 0xBF81_0000], false);
        if let Fields::Valu(v) = &mut bad_dpp8.blocks[0].insts[0].fields {
            v.neg = 1;
        }
        assert_eq!(compute_refusal(&bad_dpp8, 0), "valu modifier");

        let mut bad_clamp = build(&[vop2(0x32, 4, 0xFA, 2), 0x0100_0001, 0xBF81_0000], false);
        if let Fields::Valu(v) = &mut bad_clamp.blocks[0].insts[0].fields {
            v.clamp = true;
        }
        assert_eq!(compute_refusal(&bad_clamp, 0), "valu modifier");

        let mut bad_opsel = build(&[vop2(0x32, 4, 0xFA, 2), 0x0100_0001, 0xBF81_0000], false);
        if let Fields::Valu(v) = &mut bad_opsel.blocks[0].insts[0].fields {
            v.opsel = 1;
        }
        assert_eq!(compute_refusal(&bad_opsel, 0), "valu modifier");

        let fma_w = vop3(0x34B, 4, 257, 258, 259, 0, 0, false, 0, 0);
        let mut bad_vop3_dpp = build(&[fma_w[0], fma_w[1], 0xBF81_0000], false);
        if let Fields::Valu(v) = &mut bad_vop3_dpp.blocks[0].insts[0].fields {
            v.dpp = Some(crate::gfx10::Dpp::Row {
                ctrl: 0x111,
                row_mask: 0xF,
                bank_mask: 0xF,
                bound_ctrl: false,
                fi: false,
            });
        }
        assert_eq!(compute_refusal(&bad_vop3_dpp, 0), "valu modifier");
    }

    // VOP3P packed int refuses neg / neg_hi
    assert_eq!(
        refuse(&[
            vop3p(0x002, 4, 257, 258, 0, 1, 0, 0, 0b111, false)[0],
            vop3p(0x002, 4, 257, 258, 0, 1, 0, 0, 0b111, false)[1],
            0xBF81_0000
        ]),
        "valu modifier"
    );
    assert_eq!(
        refuse(&[
            vop3p(0x00A, 4, 257, 258, 0, 0, 1, 0, 0b111, false)[0],
            vop3p(0x00A, 4, 257, 258, 0, 0, 1, 0, 0b111, false)[1],
            0xBF81_0000
        ]),
        "valu modifier"
    );

    // clamp refused on non-add/sub packed/scalar int, mad32, cvt_pk, pknorm, cvt_i16_f16
    for words in [
        vop3p(0x001, 4, 257, 258, 0, 0, 0, 0, 0b111, true), // v_pk_mul_lo_u16
        vop3p(0x008, 4, 257, 258, 0, 0, 0, 0, 0b111, true), // v_pk_min_i16
        vop3p(0x004, 4, 257, 258, 0, 0, 0, 0, 0b111, true), // v_pk_lshlrev_b16
        vop3(0x305, 4, 257, 258, 0, 0, 0, true, 0, 0),      // v_mul_lo_u16
        vop3(0x352, 4, 257, 258, 259, 0, 0, true, 0, 0),    // v_min3_i16
        vop3(0x356, 4, 257, 258, 259, 0, 0, true, 0, 0),    // v_max3_u16
        vop3(0x36B, 4, 257, 258, 0, 0, 0, true, 0, 0),      // v_cvt_pk_i16_i32
        vop3(0x368, 4, 257, 258, 0, 0, 0, true, 0, 0),      // v_cvt_pknorm_i16_f32
        vop3(0x1D3, 4, 257, 0, 0, 0, 0, true, 0, 0),        // v_cvt_i16_f16
    ] {
        assert_eq!(refuse(&[words[0], words[1], 0xBF81_0000]), "valu modifier");
    }

    // abs/neg refused on integer sources; omod refused on integer/pknorm/cvt_int; invalid opsel
    for words in [
        vop3(0x30D, 4, 257, 258, 0, 1, 0, false, 0, 0), // abs on v_add_nc_i16
        vop3(0x1D1, 4, 257, 0, 0, 0, 1, false, 0, 0),   // neg on v_cvt_f16_i16
        vop3(0x36B, 4, 257, 258, 0, 1, 0, false, 0, 0), // abs on v_cvt_pk_i16_i32
        vop3(0x373, 4, 257, 258, 259, 0, 1, false, 0, 0), // neg on v_mad_u32_u16
        vop3(0x30D, 4, 257, 258, 0, 0, 0, false, 1, 0), // omod on v_add_nc_i16
        vop3(0x368, 4, 257, 258, 0, 0, 0, false, 1, 0), // omod on v_cvt_pknorm_i16_f32
        vop3(0x1D3, 4, 257, 0, 0, 0, 0, false, 1, 0),   // omod on v_cvt_i16_f16
        vop3(0x13C, 4, 257, 258, 0, 0, 0, true, 0, 0),  // clamp on VOP3 v_pk_fmac_f16
        vop3(0x373, 4, 257, 258, 259, 0, 0, false, 0, 0b1000), // opsel[3] on v_mad_u32_u16
        vop3(0x373, 4, 257, 258, 259, 0, 0, false, 0, 0b0100), // opsel[2] on v_mad_u32_u16
        vop3(0x312, 4, 257, 258, 0, 0, 0, false, 0, 0b1000), // opsel[3] on v_cvt_pknorm_i16_f16
        vop3(0x368, 4, 257, 258, 0, 0, 0, false, 0, 0b0001), // opsel[0] on v_cvt_pknorm_i16_f32
        vop3(0x132, 4, 257, 258, 0, 0, 0, false, 0, 0b0100), // opsel[2] on 2-src v_add_f16
        vop3p(0x00F, 4, 257, 258, 0, 0, 0, 0b100, 0b111, false), // opsel[2] on 2-src v_pk_add_f16
        vop3(0x136, 4, 257, 258, 0, 0, 0, false, 0, 0b0001), // opsel[0] on non-OPSEL v_fmac_f16
        vop3(0x136, 4, 257, 258, 0, 0, 0, false, 0, 0b1000), // opsel[3] on non-OPSEL v_fmac_f16
        vop3(0x1D4, 4, 257, 0, 0, 0, 0, false, 0, 0b0001), // opsel[0] on non-OPSEL v_rcp_f16
        vop3(0x1D4, 4, 257, 0, 0, 0, 0, false, 0, 0b1000), // opsel[3] on non-OPSEL v_rcp_f16
        vop3(0x1D6, 4, 257, 0, 0, 0, 0, false, 0, 0b0001), // opsel[0] on non-OPSEL v_rsq_f16
        vop3(0x1D6, 4, 257, 0, 0, 0, 0, false, 0, 0b1000), // opsel[3] on non-OPSEL v_rsq_f16
        vop3(0x136, 4, 257, 258, 0, 0, 0, false, 1, 0), // omod on v_fmac_f16
        vop3(0x1D4, 4, 257, 0, 0, 0, 0, false, 1, 0),   // omod on v_rcp_f16
        vop3(0x1D6, 4, 257, 0, 0, 0, 0, false, 3, 0),   // omod on v_rsq_f16
    ] {
        assert_eq!(refuse(&[words[0], words[1], 0xBF81_0000]), "valu modifier");
    }

    // Mix named refusal: f32 source with half select
    let mix_f32_sel = vop3p(0x022, 4, 257, 258, 259, 0, 0, 0b001, 0b000, false);
    assert_eq!(
        refuse(&[mix_f32_sel[0], mix_f32_sel[1], 0xBF81_0000]),
        "mix f32 half select"
    );

    // Truncated sources refusal
    let mut short = build(
        &[
            0x7E02_0281,
            0x7E04_0282,
            vop3(0x132, 4, 257, 258, 0, 0, 0, false, 0, 0)[0],
            vop3(0x132, 4, 257, 258, 0, 0, 0, false, 0, 0)[1],
            0xBF81_0000,
        ],
        false,
    );
    truncate_sources(&mut short, 2, 1);
    assert_eq!(compute_refusal(&short, 0), "16-bit sources");
}

#[test]
fn alu2_half_sweep_matches_gpu_demo() {
    // Mirrors `build_half_words` and `HALF_EXPECTED` in `crates/gantry-host/src/bin/alu2.rs`.
    let mut w = Vec::new();
    // 0: v_pk_add_f16
    mov_lit(&mut w, 1, 0x4000_3C00);
    mov_lit(&mut w, 2, 0xC200_3800);
    w.extend(vop3p(0x00F, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 0);
    // 1: v_pk_add_f16 opsel/opsel_hi/neg_hi/clamp
    mov_lit(&mut w, 2, 0x3E00_BC00);
    w.extend(vop3p(0x00F, 4, 257, 258, 0, 0, 0b10, 0b01, 0b110, true));
    store_v(&mut w, 4, 1);
    // 2: v_pk_mul_f16 subnormal
    mov_lit(&mut w, 1, 0x0001_3C00);
    mov_lit(&mut w, 2, 0x7800_4000);
    w.extend(vop3p(0x010, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 2);
    // 3: v_pk_fma_f16 single rounding
    mov_lit(&mut w, 1, 0x3C00_3001);
    mov_lit(&mut w, 2, 0x3800_2BFE);
    mov_lit(&mut w, 3, 0xB400_4C01);
    w.extend(vop3p(0x00E, 4, 257, 258, 259, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 3);
    // 4..5: v_pk_min_f16 / v_pk_max_f16
    mov_lit(&mut w, 1, 0x8000_7E00);
    mov_lit(&mut w, 2, 0x0000_3C00);
    w.extend(vop3p(0x011, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 4);
    mov_lit(&mut w, 2, 0x0000_7D00);
    w.extend(vop3p(0x012, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 5);
    // 6: v_pk_fmac_f16
    mov_lit(&mut w, 4, 0x4000_3800);
    mov_lit(&mut w, 1, 0xBC00_3C00);
    mov_lit(&mut w, 2, 0x3800_4000);
    w.push(vop2(0x3C, 4, 257, 2));
    store_v(&mut w, 4, 6);
    // 7..8: v_fma_mixlo_f16 / v_fma_mixhi_f16
    mov_lit(&mut w, 4, 0xBEEF_DEAD);
    mov_lit(&mut w, 1, 2.0f32.to_bits());
    mov_lit(&mut w, 2, 0xC200_1234);
    mov_lit(&mut w, 3, 0.5f32.to_bits());
    w.extend(vop3p(
        0x021, 4, 257, 258, 259, 0, 0b010, 0b010, 0b010, false,
    ));
    store_v(&mut w, 4, 7);
    mov_lit(&mut w, 1, (-1.5f32).to_bits());
    mov_lit(&mut w, 2, 0x0000_4000);
    mov_lit(&mut w, 3, 0x3C00_0000);
    w.extend(vop3p(0x022, 4, 257, 258, 259, 0, 0, 0b100, 0b110, false));
    store_v(&mut w, 4, 8);
    // 9..11: scalar f16
    mov_lit(&mut w, 4, 0x1234_5678);
    mov_lit(&mut w, 1, 0x3800_0000);
    mov_lit(&mut w, 2, 0x0000_B400);
    w.extend(vop3(0x132, 4, 257, 258, 0, 0, 0, true, 1, 0b1001));
    store_v(&mut w, 4, 9);
    mov_lit(&mut w, 1, 0x0000_3C00);
    mov_lit(&mut w, 2, 0x0000_4200);
    w.push(vop2(0x34, 4, 257, 2));
    store_v(&mut w, 4, 10);
    mov_lit(&mut w, 1, 0x7E00_3E00);
    mov_lit(&mut w, 2, 0xC000_0000);
    mov_lit(&mut w, 3, 0x3E00_0000);
    w.extend(vop3(0x357, 4, 257, 258, 259, 0, 0, false, 0, 0b0111));
    store_v(&mut w, 4, 11);
    // 12..15: packed int
    mov_lit(&mut w, 1, 0x8AD0_7530);
    mov_lit(&mut w, 2, 0xD8F0_2710);
    w.extend(vop3p(0x002, 4, 257, 258, 0, 0, 0, 0, 0b111, true));
    store_v(&mut w, 4, 12);
    mov_lit(&mut w, 1, 0x01F4_000A);
    mov_lit(&mut w, 2, 0x0064_0014);
    w.extend(vop3p(0x00B, 4, 257, 258, 0, 0, 0, 0, 0b111, true));
    store_v(&mut w, 4, 13);
    mov_lit(&mut w, 1, 0x0010_1234);
    mov_lit(&mut w, 2, 0x0100_0002);
    w.extend(vop3p(0x001, 4, 257, 258, 0, 0, 0, 0b10, 0b01, false));
    store_v(&mut w, 4, 14);
    mov_lit(&mut w, 1, 0x0004_0011);
    mov_lit(&mut w, 2, 0xFFF0_8004);
    w.extend(vop3p(0x006, 4, 257, 258, 0, 0, 0, 0, 0b111, false));
    store_v(&mut w, 4, 15);
    // 16..20: scalar int + 32-bit mad
    mov_lit(&mut w, 4, 0x1111_2222);
    mov_lit(&mut w, 1, 0xC350_0000);
    mov_lit(&mut w, 2, 0x0000_7530);
    w.extend(vop3(0x303, 4, 257, 258, 0, 0, 0, true, 0, 0b1001));
    store_v(&mut w, 4, 16);
    mov_lit(&mut w, 1, 0x0000_FF9C);
    mov_lit(&mut w, 2, 0x0000_0032);
    mov_lit(&mut w, 3, 0x0000_FFFB);
    w.extend(vop3(0x358, 4, 257, 258, 259, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 17);
    mov_lit(&mut w, 1, 0x0000_FFFD);
    mov_lit(&mut w, 2, 0x0000_000A);
    mov_lit(&mut w, 3, 0x0000_0005);
    w.extend(vop3(0x35E, 4, 257, 258, 259, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 18);
    mov_lit(&mut w, 2, 0x03E8_0000);
    mov_lit(&mut w, 3, 50_000);
    w.extend(vop3(0x375, 4, 257, 258, 259, 0, 0, false, 0, 0b0010));
    store_v(&mut w, 4, 19);
    mov_lit(&mut w, 1, 0x9C40_0000);
    mov_lit(&mut w, 2, 0x0000_0002);
    mov_lit(&mut w, 3, 100_000);
    w.extend(vop3(0x373, 4, 257, 258, 259, 0, 0, false, 0, 0b0001));
    store_v(&mut w, 4, 20);
    // 21..26: pack & 16-bit converts
    mov_lit(&mut w, 1, (-40_000i32) as u32);
    mov_lit(&mut w, 2, 40_000);
    w.extend(vop3(0x36B, 4, 257, 258, 0, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 21);
    mov_lit(&mut w, 1, 0x0001_0000);
    mov_lit(&mut w, 2, 42);
    w.extend(vop3(0x36A, 4, 257, 258, 0, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 22);
    mov_lit(&mut w, 1, (-1.5f32).to_bits());
    mov_lit(&mut w, 2, 0.5f32.to_bits());
    w.extend(vop3(0x368, 4, 257, 258, 0, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 23);
    mov_lit(&mut w, 1, 0x0000_7E00);
    mov_lit(&mut w, 2, 0x3800_0000);
    w.extend(vop3(0x313, 4, 257, 258, 0, 0, 0, false, 0, 0b0010));
    store_v(&mut w, 4, 24);
    mov_lit(&mut w, 4, 0xDEAD_BEEF);
    mov_lit(&mut w, 1, 0xFFE7_0000);
    w.extend(vop3(0x1D1, 4, 257, 0, 0, 0, 0, false, 0, 0b1001));
    store_v(&mut w, 4, 25);
    mov_lit(&mut w, 1, 0x0000_C380);
    w.push(vop1(0x53, 4, 257));
    store_v(&mut w, 4, 26);

    #[allow(clippy::too_many_arguments)]
    const fn sdwa_half_ext(
        src0: u32,
        src0_sel: u32,
        src0_sext: bool,
        src0_neg: bool,
        src0_abs: bool,
        src1_sel: u32,
        src1_sext: bool,
        src1_neg: bool,
        src1_abs: bool,
        dst_sel: u32,
        dst_unused: u32,
        clamp: bool,
        omod: u32,
    ) -> u32 {
        src0 | (dst_sel << 8)
            | (dst_unused << 11)
            | ((clamp as u32) << 13)
            | (omod << 14)
            | (src0_sel << 16)
            | ((src0_sext as u32) << 19)
            | ((src0_neg as u32) << 20)
            | ((src0_abs as u32) << 21)
            | (src1_sel << 24)
            | ((src1_sext as u32) << 27)
            | ((src1_neg as u32) << 28)
            | ((src1_abs as u32) << 29)
    }
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        (0b0111_110 << 25) | (op << 17) | (vsrc1 << 9) | src0
    }

    // 27..28: v_fmac_f16
    mov_lit(&mut w, 4, 0xDEAD_4C01);
    mov_lit(&mut w, 1, 0x3C00_3001);
    mov_lit(&mut w, 2, 0x3800_2BFE);
    w.push(vop2(0x36, 4, 257, 2));
    store_v(&mut w, 4, 27);
    mov_lit(&mut w, 4, 0x1234_3800);
    mov_lit(&mut w, 1, 0x0000_C000);
    mov_lit(&mut w, 2, 0x0000_B800);
    w.extend(vop3(0x136, 4, 257, 258, 0, 1, 2, true, 0, 0));
    store_v(&mut w, 4, 28);

    // 29..30: v_rcp_f16
    mov_lit(&mut w, 4, 0xBEEF_0000);
    mov_lit(&mut w, 1, 0x0000_3800);
    w.push(vop1(0x54, 4, 257));
    store_v(&mut w, 4, 29);
    mov_lit(&mut w, 2, 0x0000_07FF);
    w.extend(vop3(0x1D4, 4, 258, 0, 0, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 30);

    // 31..32: v_rsq_f16
    mov_lit(&mut w, 4, 0xCAFE_0000);
    mov_lit(&mut w, 1, 0x0000_4400);
    w.push(vop1(0x56, 4, 257));
    store_v(&mut w, 4, 31);
    mov_lit(&mut w, 2, 0x0000_BC00);
    w.extend(vop3(0x1D6, 4, 258, 0, 0, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 32);

    // 33..34: f16 compares & class
    mov_lit(&mut w, 1, 0x0000_8000);
    mov_lit(&mut w, 2, 0x0000_0000);
    w.push(vopc(0xCA, 257, 2));
    w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
    store_v(&mut w, 4, 33);
    mov_lit(&mut w, 1, 0x0000_8001);
    mov_lit(&mut w, 2, 0x0080);
    w.extend(vop3(0x08F, 106, 257, 258, 0, 1, 0, false, 0, 0));
    w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
    store_v(&mut w, 4, 34);

    // 35: mix f16 constant
    mov_lit(&mut w, 4, 0xABCD_0000);
    w.extend(vop3p(0x021, 4, 244, 255, 241, 0, 0, 0b010, 0b111, false));
    w.push(0x3E00_BC00);
    store_v(&mut w, 4, 35);

    // 36..38: SDWA on scalar half ops
    mov_lit(&mut w, 4, 0x1111_2222);
    mov_lit(&mut w, 1, 0xC000_0000);
    mov_lit(&mut w, 2, 0x0000_3800);
    w.extend([
        vop2(0x32, 4, 0xF9, 2),
        sdwa_half_ext(
            1, 5, false, false, true, 4, false, true, false, 5, 2, false, 0,
        ),
    ]);
    store_v(&mut w, 4, 36);
    mov_lit(&mut w, 1, 0x0000_FB00);
    w.extend([
        vop1(0x51, 4, 0xF9),
        sdwa_half_ext(
            1, 1, true, false, false, 6, false, false, false, 4, 0, false, 0,
        ),
    ]);
    store_v(&mut w, 4, 37);
    mov_lit(&mut w, 1, 0xC500_0000);
    w.extend([
        vop1(0x53, 4, 0xF9),
        sdwa_half_ext(
            1, 5, false, false, false, 6, false, false, false, 0, 1, false, 0,
        ),
    ]);
    store_v(&mut w, 4, 38);

    // 39..42: opsel on v_pack_b32_f16, v_cvt_f16_f32 clamp preserving hi, integer saturating clamp
    mov_lit(&mut w, 1, 0x4000_3800);
    mov_lit(&mut w, 2, 0xC200_3C00);
    w.extend(vop3(0x311, 4, 257, 258, 0, 0, 0, false, 0, 0b0011));
    store_v(&mut w, 4, 39);
    mov_lit(&mut w, 1, 2.5f32.to_bits());
    w.extend(vop3(0x18A, 4, 257, 0, 0, 0, 0, true, 0, 0));
    store_v(&mut w, 4, 40);
    mov_lit(&mut w, 1, 0xFFFF_FFF0);
    mov_lit(&mut w, 2, 0x0000_0100);
    w.extend(vop3(0x125, 4, 257, 258, 0, 0, 0, true, 0, 0));
    store_v(&mut w, 4, 41);
    mov_lit(&mut w, 4, 0xAAAA_BBBB);
    w.extend([
        vop2(0x25, 4, 0xF9, 2),
        sdwa_half_ext(
            1, 6, false, false, false, 6, false, false, false, 5, 2, true, 0,
        ),
    ]);
    store_v(&mut w, 4, 42);

    w.push(0xBF81_0000);

    let expected = [
        0xBC00_3E00u32,
        0x0000_3C00,
        0x1800_4000,
        0x3400_4C01,
        0x8000_3C00,
        0x0000_7E00,
        0x3E00_4100,
        0xBEEF_4680,
        0xC000_4680,
        0x3800_5678,
        0x3800_4000,
        0x3800_C000,
        0x8000_7FFF,
        0x0190_0000,
        0x0020_3400,
        0xFFFF_C002,
        0xFFFF_2222,
        0xFFFF_FFFB,
        0xFFFF_FFE7,
        47_000,
        180_000,
        0x7FFF_8000,
        0x002A_FFFF,
        0x4000_8001,
        0x8000_0000,
        0xCE40_BEEF,
        0xCE40_FFFD,
        0xDEAD_4C01,
        0x1234_3C00,
        0xBEEF_4000,
        0xBEEF_7001,
        0xCAFE_3800,
        0xCAFE_FE00,
        1,
        1,
        0xABCD_4100,
        0x3E00_2222,
        0x0000_C500,
        0xFFFF_FFFB,
        0xC200_4000,
        0xC200_3C00,
        u32::MAX,
        0xFFFF_BBBB,
    ];
    let got = run_words("alu2_half_sweep", &w, &[], expected.len() as u64);
    assert_eq!(got, expected);
}

#[test]
fn fmac_rcp_rsq_f16_match_isa_model_across_all_65536_and_edges() {
    fn f16_to_f64(h: u16) -> f64 {
        let s = (h >> 15) & 1;
        let e = (h >> 10) & 0x1F;
        let m = h & 0x3FF;
        let mag = if e == 0 {
            f64::from(m) * 2f64.powi(-24)
        } else if e == 31 {
            return if m == 0 {
                if s != 0 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            } else {
                f64::NAN
            };
        } else {
            f64::from(1024 + m) * 2f64.powi(i32::from(e) - 25)
        };
        if s != 0 { -mag } else { mag }
    }
    fn f64_to_f16_rne(x: f64) -> u16 {
        if x.is_nan() {
            return 0x7E00;
        }
        let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
        let ax = x.abs();
        if ax.is_infinite() || ax >= 65520.0 {
            return sign | 0x7C00;
        }
        if ax == 0.0 {
            return sign;
        }
        let bits = ax.to_bits();
        let exp64 = ((bits >> 52) & 0x7FF) as i32 - 1023;
        let mant53 = (1u64 << 52) | (bits & ((1u64 << 52) - 1));
        if exp64 < -14 {
            let shift = (-14 - exp64) + 42;
            if shift >= 64 {
                return sign;
            }
            let q = mant53 >> shift;
            let rem = mant53 & ((1u64 << shift) - 1);
            let half = 1u64 << (shift - 1);
            let round_up = rem > half || (rem == half && (q & 1) != 0);
            let res = q + u64::from(round_up);
            return sign | (res as u16);
        }
        let shift = 42;
        let q = mant53 >> shift;
        let rem = mant53 & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let round_up = rem > half || (rem == half && (q & 1) != 0);
        let mut mant11 = (q + u64::from(round_up)) as u16;
        let mut e = exp64 + 15;
        if mant11 == 2048 {
            mant11 = 1024;
            e += 1;
        }
        if e >= 31 {
            return sign | 0x7C00;
        }
        sign | ((e as u16) << 10) | (mant11 - 1024)
    }
    fn f32_to_f16_rne(x: f32) -> u16 {
        f64_to_f16_rne(f64::from(x))
    }

    // Exhaustive 65,536-value proof: f32 reciprocal / sqrt + RNE to f16 agrees with exact f64 + RNE to f16.
    for h in 0u16..=u16::MAX {
        let x64 = f16_to_f64(h);
        let x32 = x64 as f32;
        let exact_rcp = f64_to_f16_rne(1.0 / x64);
        let f32_rcp = f32_to_f16_rne(1.0f32 / x32);
        assert_eq!(f32_rcp, exact_rcp, "rcp double rounding at h={h:#06x}");

        let exact_rsq = if (h & 0x7FFF) == 0 {
            (h & 0x8000) | 0x7C00
        } else if (h & 0x7FFF) > 0x7C00 {
            0x7E00
        } else if (h & 0x8000) != 0 {
            0xFE00
        } else if h == 0x7C00 {
            0x0000
        } else {
            f64_to_f16_rne(1.0 / x64.sqrt())
        };
        let f32_rsq = if (h & 0x7FFF) == 0 {
            (h & 0x8000) | 0x7C00
        } else if (h & 0x7FFF) > 0x7C00 {
            0x7E00
        } else if (h & 0x8000) != 0 {
            0xFE00
        } else if h == 0x7C00 {
            0x0000
        } else {
            f32_to_f16_rne(1.0f32 / x32.sqrt())
        };
        assert_eq!(f32_rsq, exact_rsq, "rsq double rounding at h={h:#06x}");
    }

    // Exhaustive 65,536-value execution of the emitted integer v_rcp_f16 lowering through eval_spirv.
    let w_all_rcp = [
        0x7E08_0280u32,   // v4 = 0
        0xBE84_0302,      // s4 = s2 (start)
        0xBE85_0303,      // s5 = s3 (end)
        vop1(0x54, 4, 4), // loop (word 3): v_rcp_f16 v4, s4
        0x8F06_8204,      // s_lshl_b32 s6, s4, 2
        vop1(1, 2, 6),    // v_mov_b32 v2, s6
        0xDC70_8000,      // global_store_dword v2, v4, s[0:1]
        0x0000_0402,
        0x8004_8104, // s_add_u32 s4, s4, 1
        0xBF0A_0504, // s_cmp_lt_u32 s4, s5
        0xBF85_FFF8, // s_cbranch_scc1 -> loop (word 3)
        0xBF81_0000,
    ];
    let all_rcp_prog = build(&w_all_rcp, false);
    let all_rcp_mod =
        emit_compute(&all_rcp_prog, &no_io(), 4, [1, 1, 1]).expect("emit all 65536 v_rcp_f16");
    dump_module("half_rcp_f16_all_65536", &all_rcp_mod.words);
    let mut mem_all = std::collections::BTreeMap::new();
    for start in (0u32..65_536).step_by(2048) {
        eval_spirv(
            &all_rcp_mod.words,
            &[OUT as u32, (OUT >> 32) as u32, start, start + 2048],
            &mut mem_all,
        );
    }
    for h in 0u16..=u16::MAX {
        let want = f64_to_f16_rne(1.0 / f16_to_f64(h));
        let got = mem_all[&(OUT + 4 * u64::from(h))];
        assert_eq!(got, u32::from(want), "emitted v_rcp_f16 h={h:#06x}");
    }

    // Targeted edge execution through eval_spirv
    let mut w = vec![
        0x7E02_0202, // v1 = s2
        0x7E04_0203, // v2 = s3
        0x7E06_0204, // v3 = s4
    ];
    // 0: v_rcp_f16 v4(=0xDEAD_0000), v1
    mov_lit(&mut w, 4, 0xDEAD_0000);
    w.push(vop1(0x54, 4, 257));
    store_v(&mut w, 4, 0);
    // 1: v_rcp_f16 VOP3 |v1| clamp (abs=1, clamp=true, preserves hi)
    mov_lit(&mut w, 4, 0x1111_0000);
    w.extend(vop3(0x1D4, 4, 257, 0, 0, 1, 0, true, 0, 0));
    store_v(&mut w, 4, 1);
    // 2: v_rsq_f16 v4(=0xBEEF_0000), v2
    mov_lit(&mut w, 4, 0xBEEF_0000);
    w.push(vop1(0x56, 4, 258));
    store_v(&mut w, 4, 2);
    // 3: v_rsq_f16 VOP3 -v2 clamp (neg=1, clamp=true, preserves hi)
    mov_lit(&mut w, 4, 0x2222_0000);
    w.extend(vop3(0x1D6, 4, 258, 0, 0, 0, 1, true, 0, 0));
    store_v(&mut w, 4, 3);
    // 4: v_fmac_f16 VOP3 |v1.lo| * -v2.lo + v3.lo -> lo preserving v3.hi
    w.push(0x7E08_0303); // v4 = v3
    w.extend(vop3(0x136, 4, 257, 258, 0, 1, 2, false, 0, 0));
    store_v(&mut w, 4, 4);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit rcp/rsq/fmac");
    dump_module("half_fmac_rcp_rsq", &module.words);

    let run3 = |a: u32, b: u32, c: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        (0..5u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    for (h_rcp, h_rsq) in [
        (0x0000u16, 0x0000u16), // +0 -> +Inf
        (0x8000, 0x8000),       // -0 -> -Inf
        (0x7C00, 0x7C00),       // +Inf -> +0
        (0xFC00, 0xFC00),       // -Inf -> -0 / 0xFE00
        (0x7D01, 0x7D01),       // sNaN -> 0x7E00
        (0xFD01, 0xFD01),       // negative sNaN -> 0x7E00
        (0x0001, 0x0001),       // smallest subnormal: rcp->+Inf, rsq->4096
        (0x0200, 0x8001),       // 2^-15 -> 32768; -2^-24 -> 0xFE00
        (0x0101, 0x0004),       // 2^-16+2^-24 -> 0x7BFA; 2^-22 -> 2048
        (0x07FF, 0x3FFE),       // 0x07FF -> 0x7001; closest-to-midpoint
        (0x7BFF, 0x7BFF),       // max finite 65504 -> 0x0100
        (0xBC00, 0xBC00),       // -1.0 -> -1.0 / 0xFE00
    ] {
        let a = (u32::from(h_rcp) << 16) | u32::from(h_rcp);
        let b = (u32::from(h_rsq) << 16) | u32::from(h_rsq);
        let got = run3(a, b, 0x4444_3C00);
        let want_rcp = f64_to_f16_rne(1.0 / f16_to_f64(h_rcp));
        assert_eq!(
            got[0],
            0xDEAD_0000 | u32::from(want_rcp),
            "rcp {h_rcp:#06x}"
        );
        let want_rsq = if (h_rsq & 0x7FFF) == 0 {
            (h_rsq & 0x8000) | 0x7C00
        } else if (h_rsq & 0x7FFF) > 0x7C00 {
            0x7E00
        } else if (h_rsq & 0x8000) != 0 {
            0xFE00
        } else if h_rsq == 0x7C00 {
            0x0000
        } else {
            f32_to_f16_rne(1.0f32 / (f16_to_f64(h_rsq) as f32).sqrt())
        };
        assert_eq!(
            got[2],
            0xBEEF_0000 | u32::from(want_rsq),
            "rsq {h_rsq:#06x}"
        );
    }
    // Single-rounding fmac with abs/neg: |2.0| * -(-1.5) + 1.0 = 4.0 (0x4400) -> lo, hi=0x4444
    let r_fm = run3(0x4000, 0xBE00, 0x4444_3C00);
    assert_eq!(r_fm[4], 0x4444_4400);
    // clamp on rcp(|-0.5|) = 2.0 -> clamp 1.0 (0x3C00); rsq(-(-4.0)) = 0.5 (0x3800)
    let r_mod = run3(0xB800, 0xC400, 0);
    assert_eq!(r_mod[1], 0x1111_3C00);
    assert_eq!(r_mod[3], 0x2222_3800);
}

#[test]
fn f16_compares_and_class_cover_all_16_predicates_exec_and_modifiers() {
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        (0b0111_110 << 25) | (op << 17) | (vsrc1 << 9) | src0
    }
    // 16 IEEE predicates in VOPC: 0xC8..=0xCF (f,lt,eq,le,gt,lg,ge,o) and 0xE8..=0xEF (u,nge,nlg,ngt,nle,neq,nlt,tru)
    let mut w = vec![
        0x7E02_0202, // v1 = s2
        0x7E04_0203, // v2 = s3
    ];
    let mut ops = (0xC8u32..=0xCF).chain(0xE8..=0xEF).collect::<Vec<_>>();
    ops.push(0x8F); // 16: v_cmp_class_f16
    for (idx, op) in ops.iter().enumerate() {
        w.push(vopc(*op, 257, 2));
        w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
        store_v(&mut w, 4, idx as u32);
    }
    // 17: VOP3 v_cmp_lt_f16 s[12:13], |v1.lo|, -v2.lo
    w.extend(vop3(0x0C9, 12, 257, 258, 0, 0b01, 0b10, false, 0, 0));
    w.extend([0xD501_0004, (12 << 18) | (129 << 9) | 128]);
    store_v(&mut w, 4, 17);
    // 18: VOP3 v_cmp_eq_f16 vcc, 1.0 (inline f16 242), v1.lo
    w.extend(vop3(0x0CA, 106, 242, 257, 0, 0, 0, false, 0, 0));
    w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
    store_v(&mut w, 4, 18);
    // 19: SDWA v_cmp_class_f16_sdwa s[14:15], |v1.hi|, sext(v2.byte0)
    w.extend([
        vopc(0x8F, 0xF9, 2),
        (0 << 31) | (0 << 24) | (1 << 27) | (1 << 21) | (5 << 16) | (1 << 15) | (14 << 8) | 1,
    ]);
    w.extend([0xD501_0004, (14 << 18) | (129 << 9) | 128]);
    store_v(&mut w, 4, 19);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit f16 compares");
    dump_module("half_compares_f16", &module.words);

    let run2 = |a: u32, b: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b],
            &mut mem,
        );
        (0..20u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    // (-0.0, +0.0): f/lt/eq/le/gt/lg/ge/o = 0,0,1,1,0,0,1,1; u/nge/nlg/ngt/nle/neq/nlt/tru = 0,0,1,1,0,0,1,1
    let r_zero = run2(0x8000, 0x0000);
    assert_eq!(
        r_zero[..16],
        [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
    );
    // (1.0, 2.0): f,lt,eq,le,gt,lg,ge,o and u,nge,nlg,ngt,nle,neq,nlt,tru
    assert_eq!(
        run2(0x3C00, 0x4000)[..16],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    );
    // (2.0, 1.0):
    assert_eq!(
        run2(0x4000, 0x3C00)[..16],
        [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]
    );
    // (qNaN, 1.0): all ordered (lt..o) 0; all unordered (u..tru) 1
    let r_nan = run2(0x7E00, 0x3C00);
    assert_eq!(
        r_nan[..16],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    );
    // VOP3 |v1.lo| < -v2.lo: |0xC000(-2.0)| = 2.0 < -0xBC00(1.0) -> false (0); |-0.5| < -(-2.0) -> true (1)
    assert_eq!(run2(0x3C00_C000, 0x0000_BC00)[17], 0);
    assert_eq!(run2(0x3C00_B800, 0x0000_C000)[17], 1);
    assert_eq!(run2(0x0000_3C00, 0)[18], 1); // 1.0 == 1.0
    assert_eq!(run2(0x0000_3800, 0)[18], 0); // 1.0 != 0.5

    // v_cmp_class_f16 over all 10 IEEE class bits:
    for (val, expected_bit) in [
        (0x7D01u32, 0u32), // sNaN
        (0x7E00, 1),       // qNaN
        (0xFC00, 2),       // -Inf
        (0xBC00, 3),       // -normal (-1.0)
        (0x8001, 4),       // -subnormal
        (0x8000, 5),       // -0.0
        (0x0000, 6),       // +0.0
        (0x0001, 7),       // +subnormal
        (0x3C00, 8),       // +normal (1.0)
        (0x7C00, 9),       // +Inf
    ] {
        for bit in 0..10u32 {
            assert_eq!(
                run2(val, 1 << bit)[16],
                u32::from(bit == expected_bit),
                "class_f16 val={val:#06x} bit={bit}"
            );
        }
    }
    // SDWA class: |0x8001| = +subnormal (bit 7), sext(0x80) = 0xFFFF_FF80 (has bit 7 set!) -> 1
    assert_eq!(run2(0x8001_0000, 0x0000_0080)[19], 1);

    // Narrowed EXEC + v_cmpx_gt_f16 across 4 lanes:
    let w_cmpx = vec![
        vop1(0x50, 3, 256), // v_cvt_f16_u16 v3, v0
        0x7E02_02FF,        // v1 = 0x3C00 (1.0f16)
        0x0000_3C00,
        0xBE8A_047E,        // s_mov_b64 s[10:11], exec
        vopc(0xDC, 257, 3), // v_cmpx_gt_f16 exec, v1(1.0), v3(lane): lane 0 only (1.0 > 0.0)!
        vopc(0xCA, 259, 3), // v_cmp_eq_f16 vcc, v3, v3 (only active lane 0 is 1, others 0!)
        0xBEFE_040A,        // s_mov_b64 exec, s[10:11]
        0xD501_0004,
        (106 << 18) | (129 << 9) | 128,
        0x3400_0082, // v_lshlrev_b32 v0, 2, v0
        0xDC70_8000,
        0x0000_0400,
        0xBF81_0000,
    ];
    let exec_prog = build(&w_cmpx, false);
    let exec_mod =
        emit_compute(&exec_prog, &thread_id_io(&exec_prog), 2, [4, 1, 1]).expect("emit cmpx_f16");
    dump_module("half_cmpx_f16", &exec_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &exec_mod.words,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
        &mut mem,
    );
    assert_eq!(
        (0..4).map(|l| mem[&(OUT + 4 * l)]).collect::<Vec<_>>(),
        [1, 0, 0, 0]
    );
}

#[allow(clippy::too_many_arguments)]
const fn sdwa_half_ext(
    src0: u32,
    src0_sel: u32,
    src0_sext: bool,
    src0_neg: bool,
    src0_abs: bool,
    src1_sel: u32,
    src1_sext: bool,
    src1_neg: bool,
    src1_abs: bool,
    dst_sel: u32,
    dst_unused: u32,
    clamp: bool,
    omod: u32,
) -> u32 {
    src0 | (dst_sel << 8)
        | (dst_unused << 11)
        | ((clamp as u32) << 13)
        | (omod << 14)
        | (src0_sel << 16)
        | ((src0_sext as u32) << 19)
        | ((src0_neg as u32) << 20)
        | ((src0_abs as u32) << 21)
        | (src1_sel << 24)
        | ((src1_sext as u32) << 27)
        | ((src1_neg as u32) << 28)
        | ((src1_abs as u32) << 29)
}

#[test]
fn sdwa_scalar_half_ops_and_mix_f16_constants_match_isa() {
    let mut w = vec![
        0x7E02_0202, // v1 = s2
        0x7E04_0203, // v2 = s3
    ];
    // 0: v_add_f16_sdwa v4(=0xDEAD_0000), |v1.hi|, -v2.lo mul:2 clamp dst_sel:WORD_1 PRESERVE
    mov_lit(&mut w, 4, 0xDEAD_3C00);
    w.extend([
        vop2(0x32, 4, 0xF9, 2),
        sdwa_half_ext(
            1, 5, false, false, true, 4, false, true, false, 5, 2, true, 1,
        ),
    ]);
    store_v(&mut w, 4, 0);
    // 1: v_rcp_f16_sdwa v4, v1.hi clamp -> WORD_0 PAD
    w.extend([
        vop1(0x54, 4, 0xF9),
        sdwa_half_ext(
            1, 5, false, false, false, 6, false, false, false, 4, 0, true, 0,
        ),
    ]);
    store_v(&mut w, 4, 1);
    // 2: v_rsq_f16_sdwa v4, |v2.lo| -> WORD_0 SEXT
    w.extend([
        vop1(0x56, 4, 0xF9),
        sdwa_half_ext(
            2, 4, false, false, true, 6, false, false, false, 4, 1, false, 0,
        ),
    ]);
    store_v(&mut w, 4, 2);
    // 3: v_cvt_f16_u16_sdwa v4, sext(v1.byte0) -> DWORD
    w.extend([
        vop1(0x50, 4, 0xF9),
        sdwa_half_ext(
            1, 0, true, false, false, 6, false, false, false, 6, 0, false, 0,
        ),
    ]);
    store_v(&mut w, 4, 3);
    // 4: v_cvt_u16_f16_sdwa v4, -v2.hi -> BYTE_1 PRESERVE
    mov_lit(&mut w, 4, 0x1234_5678);
    w.extend([
        vop1(0x52, 4, 0xF9),
        sdwa_half_ext(
            2, 5, false, true, false, 6, false, false, false, 1, 2, false, 0,
        ),
    ]);
    store_v(&mut w, 4, 4);
    // 5: v_fma_mixhi_f16 with inline int 1 (2^-24), literal hi 0x4B80 (2^24? wait 2^24 doesn't fit f16! Use 2^-15=0x0200 * 32768=0x7800 + inline 0.5(240) = 1.5 -> 0x3E00)
    mov_lit(&mut w, 4, 0x0000_BEEF);
    w.extend(vop3p(0x022, 4, 255, 255, 240, 0, 0, 0b010, 0b111, false));
    w.push(0x7800_0200);
    store_v(&mut w, 4, 5);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit sdwa half + mix");
    dump_module("half_sdwa_and_mix_const", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    // v1 = (lo=0x00FF (byte0=-1->u16=65535), hi=0xB800 (-0.5))
    // v2 = (lo=0xC400 (-4.0), hi=0xC000 (-2.0))
    eval_spirv(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 0xB800_00FF, 0xC000_C400],
        &mut mem,
    );
    // 0: add(|-0.5|=0.5, -(-4.0)=4.0) = 4.5 -> *2 = 9.0 -> clamp 1.0 (0x3C00) -> WORD_1 PRESERVE over 0xDEAD_3C00 = 0x3C00_3C00
    assert_eq!(mem[&OUT], 0x3C00_3C00);
    // 1: rcp(-0.5) = -2.0 -> clamp +0.0 (0x0000) -> WORD_0 PAD = 0x0000_0000
    assert_eq!(mem[&(OUT + 4)], 0x0000_0000);
    // 2: rsq(|-4.0|) = 0.5 (0x3800) -> WORD_0 SEXT = 0x0000_3800
    assert_eq!(mem[&(OUT + 8)], 0x0000_3800);
    // 3: sext(0xFF) = 0xFFFF_FFFF -> u16 65535 -> f16 65535 rounds to +Inf (0x7C00)
    assert_eq!(mem[&(OUT + 12)], 0x0000_7C00);
    // 4: cvt_u16_f16(-(-2.0)) = 2 -> BYTE_1 PRESERVE over 0x1234_5678 = 0x1234_0278
    assert_eq!(mem[&(OUT + 16)], 0x1234_0278);
    // 5: mixhi_f16(2^-15 * 32768 + 0.5) = 1.5 (0x3E00) -> hi, lo=0xBEEF
    assert_eq!(mem[&(OUT + 20)], 0x3E00_BEEF);

    // Verify #351 undefined input VGPR gate: SDWA PAD on undeclared v2 succeeds, while SDWA PRESERVE and v_fmac_f16 refuse!
    let root = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    let empty_io = no_io();
    let pad_ok = build(
        &[
            0x7E02_02FF,
            0x3C00_3C00,
            vop2(0x32, 2, 0xF9, 1),
            sdwa_half_ext(
                1, 4, false, false, false, 4, false, false, false, 4, 0, false, 0,
            ),
            0xF800_180F,
            0x0202_0202,
            0xBF81_0000,
        ],
        false,
    );
    assert!(
        emit_fragment_root_with(&pad_ok, &empty_io, &root, &[], &widths).is_ok(),
        "SDWA PAD does not read undeclared v2"
    );
    let preserve_bad = build(
        &[
            0x7E02_02FF,
            0x3C00_3C00,
            vop2(0x32, 2, 0xF9, 1),
            sdwa_half_ext(
                1, 4, false, false, false, 4, false, false, false, 4, 2, false, 0,
            ),
            0xF800_180F,
            0x0202_0202,
            0xBF81_0000,
        ],
        false,
    );
    assert!(matches!(
        emit_fragment_root_with(&preserve_bad, &empty_io, &root, &[], &widths),
        Err(ShaderError::Unsupported {
            what: "undefined input register",
            ..
        })
    ));
    let fmac_bad = build(
        &[
            0x7E02_02FF,
            0x3C00_3C00,
            vop2(0x36, 2, 257, 1), // v_fmac_f16 reads undeclared v2
            0xF800_180F,
            0x0202_0202,
            0xBF81_0000,
        ],
        false,
    );
    assert!(matches!(
        emit_fragment_root_with(&fmac_bad, &empty_io, &root, &[], &widths),
        Err(ShaderError::Unsupported {
            what: "undefined input register",
            ..
        })
    ));
}

#[test]
fn standalone_rsq_f16_clamp_emits_without_rcp_and_matches_isa() {
    // Standalone `v_rsq_f16 clamp` with no `v_rcp_f16` and no inline/literal 1.0:
    // proves `0x3C00` is registered by `HalfOp::Rsq` in `half_literals`.
    let mut w = vec![
        0x7E02_0202, // v1 = s2
        0x7E08_02FF, // v4 = 0xDEAD_0000
        0xDEAD_0000,
    ];
    w.extend(vop3(0x1D6, 4, 257, 0, 0, 0, 0, true, 0, 0)); // v_rsq_f16 v4, v1 clamp
    store_v(&mut w, 4, 0);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 3, [1, 1, 1]).expect("emit rsq_f16 clamp");
    dump_module("half_standalone_rsq_f16_clamp", &module.words);

    for (input, want_lo) in [
        (0xBC00u32, 0x0000u32), // -1.0 -> 0xFE00 -> clamp 0.0
        (0xFC00, 0x0000),       // -Inf -> 0xFE00 -> clamp 0.0
        (0x8000, 0x0000),       // -0.0 -> -Inf -> clamp 0.0
        (0x0000, 0x3C00),       // +0.0 -> +Inf -> clamp 1.0
        (0x0001, 0x3C00),       // 2^-24 -> 4096 -> clamp 1.0
        (0x3400, 0x3C00),       // 0.25 -> 2.0 -> clamp 1.0
        (0x4400, 0x3800),       // 4.0 -> 0.5
        (0x7C00, 0x0000),       // +Inf -> +0.0
        (0x7E00, 0x0000),       // qNaN -> clamp 0.0
    ] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, input],
            &mut mem,
        );
        assert_eq!(
            mem[&OUT],
            0xDEAD_0000 | want_lo,
            "rsq_f16 clamp input={input:#06x}"
        );
    }
}

#[test]
fn unary_f16_ops_special_values_modifiers_and_refusals() {
    let f16_to_f64 = |h: u16| -> f64 {
        let sign = if (h & 0x8000) != 0 { -1.0 } else { 1.0 };
        let exp = (h >> 10) & 0x1F;
        let mant = h & 0x3FF;
        if exp == 0 {
            sign * (f64::from(mant)) * 2f64.powi(-24)
        } else if exp == 31 {
            if mant == 0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        } else {
            sign * (1.0 + f64::from(mant) / 1024.0) * 2f64.powi(i32::from(exp) - 15)
        }
    };
    let f64_to_f16_rne = |x: f64| -> u16 {
        if x.is_nan() {
            return 0x7E00;
        }
        let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
        let ax = x.abs();
        if ax.is_infinite() {
            return sign | 0x7C00;
        }
        if ax == 0.0 {
            return sign;
        }
        let bits = ax.to_bits();
        let exp64 = ((bits >> 52) & 0x7FF) as i32 - 1023;
        let mant53 = (1u64 << 52) | (bits & ((1u64 << 52) - 1));
        if exp64 < -14 {
            let shift = (-14 - exp64) + 42;
            if shift >= 64 {
                return sign;
            }
            let q = mant53 >> shift;
            let rem = mant53 & ((1u64 << shift) - 1);
            let half = 1u64 << (shift - 1);
            let round_up = rem > half || (rem == half && (q & 1) != 0);
            return sign | ((q + u64::from(round_up)) as u16);
        }
        let shift = 42;
        let q = mant53 >> shift;
        let rem = mant53 & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let round_up = rem > half || (rem == half && (q & 1) != 0);
        let mut mant11 = (q + u64::from(round_up)) as u16;
        let mut e = exp64 + 15;
        if mant11 == 2048 {
            mant11 = 1024;
            e += 1;
        }
        if e >= 31 {
            return sign | 0x7C00;
        }
        sign | ((e as u16) << 10) | (mant11 - 1024)
    };

    // 1. All 10 VOP1 unary f16 opcodes preserving hi=0xDEAD across the special-value matrix.
    let mut w = vec![
        0x7E02_0202u32, // v1 = s2
    ];
    let ops = [
        0x55u32, // 0: v_sqrt_f16
        0x57,    // 1: v_log_f16
        0x58,    // 2: v_exp_f16
        0x5B,    // 3: v_floor_f16
        0x5C,    // 4: v_ceil_f16
        0x5D,    // 5: v_trunc_f16
        0x5E,    // 6: v_rndne_f16
        0x5F,    // 7: v_fract_f16
        0x60,    // 8: v_sin_f16
        0x61,    // 9: v_cos_f16
    ];
    for (idx, &op) in ops.iter().enumerate() {
        mov_lit(&mut w, 4, 0xDEAD_0000);
        w.push(vop1(op, 4, 257));
        store_v(&mut w, 4, idx as u32);
    }
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 3, [1, 1, 1]).expect("emit unary f16 ops");
    assert!(
        !module
            .words
            .chunks_exact(2)
            .any(|c| c[0] == 0x0002_0011 && (c[1] == 9 || c[1] == 22)),
        "must not emit Float16 or Int16 capability"
    );
    dump_module("half_unary_f16_ops", &module.words);

    let matrix: [u16; 24] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // +2^-24
        0x8001, // -2^-24
        0x3400, // +0.25
        0xB400, // -0.25
        0x3800, // +0.5
        0xB800, // -0.5
        0x3C00, // +1.0
        0xBC00, // -1.0
        0xBD00, // -1.25
        0xBF00, // -1.75
        0x4000, // +2.0
        0x4100, // +2.5
        0x4200, // +3.0
        0x4400, // +4.0
        0x4800, // +8.0
        0x7BFF, // +65504.0
        0xFBFF, // -65504.0
        0x7C00, // +Inf
        0xFC00, // -Inf
        0x7E00, // qNaN
        0x7D00, // sNaN
        0xFE00, // -qNaN
    ];

    for h in matrix {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, u32::from(h)],
            &mut mem,
        );
        let x = f16_to_f64(h);
        let sign = h & 0x8000;
        let mag = h & 0x7FFF;
        let zero = mag == 0;
        let inf = mag == 0x7C00;
        let nan = mag > 0x7C00;
        let neg = sign != 0;

        let want_sqrt = if zero {
            h
        } else if inf && !neg {
            0x7C00
        } else if nan || neg {
            0x7E00
        } else {
            f64_to_f16_rne(x.sqrt())
        };
        let want_log = if zero {
            0xFC00
        } else if inf && !neg {
            0x7C00
        } else if nan || neg {
            0x7E00
        } else {
            f64_to_f16_rne(x.log2())
        };
        let want_exp = if nan {
            0x7E00
        } else if h == 0xFC00 {
            0x0000
        } else if h == 0x7C00 {
            0x7C00
        } else {
            f64_to_f16_rne(x.exp2())
        };
        let round_op = |r: f64| -> u16 {
            if nan {
                0x7E00
            } else if inf {
                h
            } else {
                let res = f64_to_f16_rne(r);
                if (res & 0x7FFF) == 0 { sign } else { res }
            }
        };
        let want_fract = if !nan && !inf {
            let res = f64_to_f16_rne(x - x.floor());
            if (res & 0x7FFF) == 0 { 0x0000 } else { res }
        } else {
            0x7E00
        };
        let want_sin = if nan || inf {
            0x7E00
        } else if zero {
            h
        } else {
            let res = f64_to_f16_rne((2.0 * std::f64::consts::PI * (x - x.floor())).sin());
            if (res & 0x7FFF) == 0 { 0x0000 } else { res }
        };
        let want_cos = if nan || inf {
            0x7E00
        } else if zero {
            0x3C00
        } else {
            let res = f64_to_f16_rne((2.0 * std::f64::consts::PI * (x - x.floor())).cos());
            if (res & 0x7FFF) == 0 { 0x0000 } else { res }
        };

        let expected = [
            want_sqrt,
            want_log,
            want_exp,
            round_op(x.floor()),
            round_op(x.ceil()),
            round_op(x.trunc()),
            round_op(x.round_ties_even()),
            want_fract,
            want_sin,
            want_cos,
        ];
        for (i, want_lo) in expected.into_iter().enumerate() {
            let got = mem[&(OUT + 4 * i as u64)];
            assert_eq!(got >> 16, 0xDEAD, "hi preserved op={i} h={h:#06x}");
            let got_lo = got & 0xFFFF;
            if i == 8 && (h == 0x0001 || h == 0x8001) {
                assert!(
                    got_lo.abs_diff(u32::from(want_lo)) <= 1,
                    "unary f16 sin tiny subnormal op={i} input={h:#06x} got={got_lo:#06x} want={want_lo:#06x}"
                );
            } else {
                assert_eq!(
                    got_lo,
                    u32::from(want_lo),
                    "unary f16 op={i} input={h:#06x}"
                );
            }
        }
    }

    // 2. Standalone `v_sqrt_f16 clamp` (no other half op -> proves 0x3C00 & 0x8000 registered).
    let mut w_clamp = vec![0x7E02_0202, 0x7E08_02FF, 0xBEEF_0000];
    w_clamp.extend(vop3(0x1D5, 4, 257, 0, 0, 1, 0, true, 0, 0)); // v_sqrt_f16 |v1| clamp
    store_v(&mut w_clamp, 4, 0);
    w_clamp.push(0xBF81_0000);
    let clamp_prog = build(&w_clamp, false);
    let clamp_mod = emit_compute(&clamp_prog, &no_io(), 3, [1, 1, 1]).expect("emit sqrt clamp");
    let mut clamp_mem = std::collections::BTreeMap::new();
    eval_spirv(
        &clamp_mod.words,
        &[OUT as u32, (OUT >> 32) as u32, 0xC400], // |-4.0| -> sqrt=2.0 -> clamp 1.0 (0x3C00)
        &mut clamp_mem,
    );
    assert_eq!(clamp_mem[&OUT], 0xBEEF_3C00);

    // 3. SDWA (src_sel, neg, clamp, dst_sel, dst_unused PRESERVE/SEXT/PAD) + EXEC masking.
    let mut w_sdwa = vec![0x7E02_0202]; // v1 = s2
    mov_lit(&mut w_sdwa, 4, 0xAAAA_BBBB);
    w_sdwa.extend([
        vop1(0x60, 4, 0xF9), // 0: v_sin_f16_sdwa -v1.WORD_1 -> WORD_1 PRESERVE
        sdwa_half_ext(
            1, 5, false, true, false, 6, false, false, false, 5, 2, false, 0,
        ),
    ]);
    store_v(&mut w_sdwa, 4, 0);
    w_sdwa.extend([
        vop1(0x5B, 4, 0xF9), // 1: v_floor_f16_sdwa |v1.WORD_0| -> WORD_0 SEXT
        sdwa_half_ext(
            1, 4, false, false, true, 6, false, false, false, 4, 1, false, 0,
        ),
    ]);
    store_v(&mut w_sdwa, 4, 1);
    w_sdwa.extend([
        vop1(0x58, 4, 0xF9), // 2: v_exp_f16_sdwa v1.WORD_0 clamp -> WORD_0 PAD
        sdwa_half_ext(
            1, 4, false, false, false, 6, false, false, false, 4, 0, true, 0,
        ),
    ]);
    store_v(&mut w_sdwa, 4, 2);
    w_sdwa.push(0xBF81_0000);
    let sdwa_prog = build(&w_sdwa, false);
    let sdwa_mod = emit_compute(&sdwa_prog, &no_io(), 3, [1, 1, 1]).expect("emit unary sdwa");
    let mut sdwa_mem = std::collections::BTreeMap::new();
    // WORD_1 = -0.25 (0xB400), WORD_0 = 2.5 (0x4100):
    // 0: sin(-(-0.25)) = 1.0 (0x3C00) -> WORD_1 PRESERVE => 0x3C00_BBBB
    // 1: floor(|2.5|) = 2.0 (0x4000) -> WORD_0 SEXT => 0x0000_4000
    // 2: exp(2.5) = 5.656.. -> clamp 1.0 (0x3C00) -> WORD_0 PAD => 0x0000_3C00
    eval_spirv(
        &sdwa_mod.words,
        &[OUT as u32, (OUT >> 32) as u32, 0xB400_4100],
        &mut sdwa_mem,
    );
    assert_eq!(sdwa_mem[&OUT], 0x3C00_BBBB);
    assert_eq!(sdwa_mem[&(OUT + 4)], 0x0000_4000);
    assert_eq!(sdwa_mem[&(OUT + 8)], 0x0000_3C00);

    // EXEC masking: lane 0 computes v_sqrt_f16(4.0)=2.0 keeping hi=0xCAFE; lane 1 keeps 0xCAFE_1234.
    let exec_prog = build(
        &[
            0x7E08_02FF,
            0xCAFE_1234, // v4
            0x7E02_02FF,
            0x0000_4400, // v1 = 4.0f16
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            vop1(0x55, 4, 257),
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        false,
    );
    let exec_mod =
        emit_compute(&exec_prog, &thread_id_io(&exec_prog), 2, [2, 1, 1]).expect("emit unary exec");
    let mut exec_mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &exec_mod.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut exec_mem,
    );
    assert_eq!(exec_mem[&OUT], 0xCAFE_4000);
    assert_eq!(exec_mem[&(OUT + 4)], 0xCAFE_1234);

    // 4. Modifier refusals for unary f16 ops ("valu modifier").
    let refuse = |words: &[u32]| -> &'static str {
        let p = build(words, false);
        compute_refusal(&p, 0)
    };
    for bad in [
        vop3(0x1D5, 4, 257, 0, 0, 0, 0, false, 0, 0b0001), // opsel[0] on v_sqrt_f16
        vop3(0x1D5, 4, 257, 0, 0, 0, 0, false, 0, 0b1000), // opsel[3] on v_sqrt_f16
        vop3(0x1D7, 4, 257, 0, 0, 0, 0, false, 1, 0),      // omod on v_log_f16
        vop3(0x1D8, 4, 257, 0, 0, 2, 0, false, 0, 0),      // abs[1] on 1-src v_exp_f16
        vop3(0x1DB, 4, 257, 0, 0, 0, 2, false, 0, 0),      // neg[1] on 1-src v_floor_f16
    ] {
        assert_eq!(refuse(&[bad[0], bad[1], 0xBF81_0000]), "valu modifier");
    }
    assert_eq!(
        refuse(&[vop1(0x5B, 4, 0xF9), 0x0608_0601, 0xBF81_0000]), // SDWA sext on v_floor_f16
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop1(0x5E, 4, 0xF9), 0x0606_4601, 0xBF81_0000]), // SDWA omod on v_rndne_f16
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vop1(0x5F, 4, 0xF9), 0x0680_06FF, 0xBF81_0000]), // SDWA Literal (s0=1, src0=0xFF) on v_fract_f16
        "valu modifier"
    );
    {
        let mut bad_sin_omod = build(&[vop1(0x60, 4, 0xFA), 0x0100_0001, 0xBF81_0000], false);
        if let Fields::Valu(v) = &mut bad_sin_omod.blocks[0].insts[0].fields {
            v.omod = 1;
        }
        assert_eq!(compute_refusal(&bad_sin_omod, 0), "valu modifier");

        let mut bad_sin_dpp8_neg = build(&[vop1(0x60, 4, 0xE9), 0x0539_7701, 0xBF81_0000], false);
        if let Fields::Valu(v) = &mut bad_sin_dpp8_neg.blocks[0].insts[0].fields {
            v.neg = 1;
        }
        assert_eq!(compute_refusal(&bad_sin_dpp8_neg, 0), "valu modifier");
    }
}

#[test]
fn alu2_sweep4a_matches_gpu_demo() {
    // Mirrors `build_sweep4a_words` and `SWEEP4A_EXPECTED` in
    // `crates/gantry-host/src/bin/alu2.rs`.
    let vopc = |op: u32, src0: u32, vsrc1: u32| -> u32 {
        (0b0111_110 << 25) | (op << 17) | (vsrc1 << 9) | src0
    };
    let mut w = Vec::new();
    let store_cmp = |w: &mut Vec<u32>, cmp: &[u32], idx: u32| {
        w.extend_from_slice(cmp);
        w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
        store_v(&mut *w, 4, idx);
    };

    // 0..2: v_xnor_b32
    mov_lit(&mut w, 1, 0xF0F0_0F0F);
    mov_lit(&mut w, 2, 0xFF00_00FF);
    w.push(vop2(0x1E, 4, 257, 2));
    store_v(&mut w, 4, 0);
    w.extend(vop3(0x11E, 4, 255, 257, 0, 0, 0, false, 0, 0));
    w.push(0x55AA_55AA);
    store_v(&mut w, 4, 1);
    mov_lit(&mut w, 4, 0x1234_5678);
    mov_lit(&mut w, 1, 0x0000_0080);
    mov_lit(&mut w, 2, 0x00FF_0000);
    w.extend([
        vop2(0x1E, 4, 0xF9, 2),
        sdwa_half_ext(
            1, 0, true, false, false, 5, false, false, false, 4, 2, false, 0,
        ),
    ]);
    store_v(&mut w, 4, 2);

    // 3..7: 16-bit integer compares
    mov_lit(&mut w, 1, 0x0000_8000);
    mov_lit(&mut w, 2, 0x0000_0001);
    store_cmp(&mut w, &[vopc(0x89, 257, 2)], 3);
    store_cmp(&mut w, &[vopc(0xA9, 257, 2)], 4);
    mov_lit(&mut w, 1, 0x0000_FFFF);
    mov_lit(&mut w, 2, 0xFFFE_0000);
    w.extend(vop3(0x08E, 6, 257, 258, 0, 0, 0, false, 0, 0b0010));
    w.extend([0xD501_0004, (6 << 18) | (129 << 9) | 128]);
    store_v(&mut w, 4, 5);
    mov_lit(&mut w, 1, 0x0000_0080);
    mov_lit(&mut w, 2, 0x0000_0001);
    store_cmp(
        &mut w,
        &[
            vopc(0x89, 0xF9, 2),
            sdwa_half_ext(
                1, 0, true, false, false, 0, false, false, false, 6, 0, false, 0,
            ),
        ],
        6,
    );
    mov_lit(&mut w, 1, 0x0000_8000);
    mov_lit(&mut w, 2, 0x0000_8001);
    w.extend([
        0xBE8C_047E,
        0x7E08_0280,
        vopc(0xBD, 257, 2),
        0x7E08_0287,
        0xBEFE_040C,
    ]);
    store_v(&mut w, 4, 7);

    // 8..25: 10 unary VOP1 f16 ops
    mov_lit(&mut w, 4, 0xDEAD_0000);
    mov_lit(&mut w, 1, 0x0000_4400);
    w.push(vop1(0x55, 4, 257));
    store_v(&mut w, 4, 8);
    mov_lit(&mut w, 1, 0x0000_8000);
    w.push(vop1(0x55, 4, 257));
    store_v(&mut w, 4, 9);
    mov_lit(&mut w, 1, 0x0000_BC00);
    w.push(vop1(0x55, 4, 257));
    store_v(&mut w, 4, 10);
    mov_lit(&mut w, 1, 0x0000_C400);
    w.extend(vop3(0x1D5, 4, 257, 0, 0, 1, 0, true, 0, 0));
    store_v(&mut w, 4, 11);

    mov_lit(&mut w, 4, 0xBEEF_0000);
    mov_lit(&mut w, 1, 0x0000_4800);
    w.push(vop1(0x57, 4, 257));
    store_v(&mut w, 4, 12);
    mov_lit(&mut w, 1, 0x0000_8000);
    w.push(vop1(0x57, 4, 257));
    store_v(&mut w, 4, 13);

    mov_lit(&mut w, 4, 0xCAFE_0000);
    mov_lit(&mut w, 1, 0x0000_4200);
    w.push(vop1(0x58, 4, 257));
    store_v(&mut w, 4, 14);
    mov_lit(&mut w, 1, 0x0000_FC00);
    w.push(vop1(0x58, 4, 257));
    store_v(&mut w, 4, 15);

    mov_lit(&mut w, 4, 0x1234_0000);
    mov_lit(&mut w, 1, 0x0000_BD00);
    w.push(vop1(0x5B, 4, 257));
    store_v(&mut w, 4, 16);
    mov_lit(&mut w, 1, 0x0000_B400);
    w.push(vop1(0x5C, 4, 257));
    store_v(&mut w, 4, 17);
    mov_lit(&mut w, 1, 0x0000_BF00);
    w.push(vop1(0x5D, 4, 257));
    store_v(&mut w, 4, 18);
    mov_lit(&mut w, 1, 0x0000_4100);
    w.push(vop1(0x5E, 4, 257));
    store_v(&mut w, 4, 19);
    mov_lit(&mut w, 1, 0x0000_B800);
    w.push(vop1(0x5E, 4, 257));
    store_v(&mut w, 4, 20);

    mov_lit(&mut w, 4, 0x5678_0000);
    mov_lit(&mut w, 1, 0x0000_8001);
    w.push(vop1(0x5F, 4, 257));
    store_v(&mut w, 4, 21);
    mov_lit(&mut w, 1, 0x0000_7C00);
    w.push(vop1(0x5F, 4, 257));
    store_v(&mut w, 4, 22);

    mov_lit(&mut w, 4, 0x9ABC_0000);
    mov_lit(&mut w, 1, 0x0000_3400);
    w.push(vop1(0x60, 4, 257));
    store_v(&mut w, 4, 23);
    mov_lit(&mut w, 1, 0x0000_3800);
    w.push(vop1(0x61, 4, 257));
    store_v(&mut w, 4, 24);

    mov_lit(&mut w, 4, 0xAAAA_BBBB);
    mov_lit(&mut w, 1, 0xB400_0000);
    w.extend([
        vop1(0x60, 4, 0xF9),
        sdwa_half_ext(
            1, 5, false, true, false, 6, false, false, false, 5, 2, false, 0,
        ),
    ]);
    store_v(&mut w, 4, 25);
    w.push(0xBF81_0000);

    let expected = [
        0xF00F_F00Fu32,
        0x5AA5_A55A,
        0x1234_0080,
        1,
        0,
        1,
        1,
        7,
        0xDEAD_4000,
        0xDEAD_8000,
        0xDEAD_7E00,
        0xDEAD_3C00,
        0xBEEF_4200,
        0xBEEF_FC00,
        0xCAFE_4800,
        0xCAFE_0000,
        0x1234_C000,
        0x1234_8000,
        0x1234_BC00,
        0x1234_4000,
        0x1234_8000,
        0x5678_3C00,
        0x5678_7E00,
        0x9ABC_3C00,
        0x9ABC_BC00,
        0x3C00_BBBB,
    ];
    let got = run_words("alu2_sweep4a", &w, &[], expected.len() as u64);
    assert_eq!(got, expected);
}

#[test]
fn alu2_half_live_matches_gpu_demo() {
    let mut w = Vec::new();
    let store_v = |w: &mut Vec<u32>, vreg: u32, idx: u32| {
        w.extend([0x7E0A_02FF, 4 * idx, 0xDC70_8000, (vreg << 8) | 5]);
    };

    // 0: Fresh v6 packed by v_add_f16 (.lo = 1.0 + 1.5 = 2.5) + v_mul_f16 (.hi = 2.0 * -3.0 = -6.0).
    mov_lit(&mut w, 1, 0x0000_3C00);
    mov_lit(&mut w, 2, 0x0000_3E00);
    w.push(vop2(0x32, 6, 257, 2));
    mov_lit(&mut w, 1, 0x4000_0000);
    mov_lit(&mut w, 2, 0xC200_0000);
    w.extend(vop3(0x135, 6, 257, 258, 0, 0, 0, false, 0, 0b1011));
    store_v(&mut w, 6, 0);

    // 1: Fresh v7 packed by v_fma_mixlo_f16 (.lo = -5.5) + v_fma_mixhi_f16 (.hi = -2.0).
    mov_lit(&mut w, 1, 2.0f32.to_bits());
    mov_lit(&mut w, 2, 0xC200_1234);
    mov_lit(&mut w, 3, 0.5f32.to_bits());
    w.extend(vop3p(0x021, 7, 257, 258, 259, 0, 0, 0b010, 0b010, false));
    mov_lit(&mut w, 1, (-1.5f32).to_bits());
    mov_lit(&mut w, 2, 0x0000_4000);
    mov_lit(&mut w, 3, 0x3C00_0000);
    w.extend(vop3p(0x022, 7, 257, 258, 259, 0, 0, 0b100, 0b110, false));
    store_v(&mut w, 7, 1);

    // 2: Fresh v8 packed by v_add_nc_u16 (.lo = 0x25 + 0x07, .hi = 0x10 + 0x22).
    mov_lit(&mut w, 1, 0x0010_0025);
    mov_lit(&mut w, 2, 0x0022_0007);
    w.extend(vop3(0x303, 8, 257, 258, 0, 0, 0, false, 0, 0b0000));
    w.extend(vop3(0x303, 8, 257, 258, 0, 0, 0, false, 0, 0b1011));
    store_v(&mut w, 8, 2);

    // 3: Fresh v9 packed by v_rcp_f16 (.lo = 1/2.0) + v_cvt_f16_u16 (.hi = f16(7)).
    mov_lit(&mut w, 1, 0x0007_4000);
    w.push(vop1(0x54, 9, 257));
    w.extend(vop3(0x1D0, 9, 257, 0, 0, 0, 0, false, 0, 0b1001));
    store_v(&mut w, 9, 3);

    // 4: Single-half .lo write (v10.hi never written) read by v_cvt_f32_f16.
    mov_lit(&mut w, 1, 0x0000_3C00);
    mov_lit(&mut w, 2, 0x0000_4000);
    w.push(vop2(0x32, 10, 257, 2));
    w.push(vop1(0x0B, 4, 256 + 10));
    store_v(&mut w, 4, 4);

    // 5: Single-half .hi write (v11.lo never written) read by v_cvt_f32_f16 opsel:[1,0,0,0].
    mov_lit(&mut w, 1, 0x0000_0005);
    w.extend(vop3(0x1D0, 11, 257, 0, 0, 0, 0, false, 0, 0b1000));
    w.extend(vop3(0x18B, 4, 256 + 11, 0, 0, 0, 0, false, 0, 0b0001));
    store_v(&mut w, 4, 5);

    // 6..7: Conditional Phi with one unwritten arm (s2 != 0 skips init), then join overwrites .lo + .hi.
    w.extend([
        0xBF06_8002, // s_cmp_eq_u32 s2, 0
        0xBF84_0002, // s_cbranch_scc0 +2
    ]);
    mov_lit(&mut w, 12, 0x4000_3C00);
    mov_lit(&mut w, 1, 0x0000_3C00);
    mov_lit(&mut w, 2, 0x0000_3E00);
    w.push(vop2(0x32, 12, 257, 2));
    w.push(vop1(0x0B, 4, 256 + 12));
    store_v(&mut w, 4, 6);
    mov_lit(&mut w, 1, 0x4000_0000);
    mov_lit(&mut w, 2, 0x4200_0000);
    w.extend(vop3(0x135, 12, 257, 258, 0, 0, 0, false, 0, 0b1011));
    store_v(&mut w, 12, 7);

    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("alu2 half_live");
    dump_module("alu2_half_live_demo", &module.words);

    let expected = [
        0xC600_4100,
        0xC000_C580,
        0x0032_002C,
        0x4700_3800,
        3.0f32.to_bits(),
        5.0f32.to_bits(),
        2.5f32.to_bits(),
        0x4600_4100,
    ];
    for branch_sel in [0u32, 1u32] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(&module.words, &[0x1000, 0, branch_sel, 0], &mut mem);
        let got: Vec<u32> = (0..expected.len())
            .map(|i| mem[&(0x1000 + 4 * i as u64)])
            .collect();
        assert_eq!(got, expected, "alu2 half_live branch_sel={branch_sel}");
    }
}

#[test]
fn fresh_vgpr_scalar_half_live_accepts_across_all_stages() {
    let pack_and_read = |vdst: u32, read_reg: u32| -> Vec<u32> {
        let mut w = Vec::new();
        // vdst.lo = v_add_f16(1.0h, 2.0h) = 3.0h (0x4200); .hi = v_mul_f16(2.0h, 2.0h) = 4.0h (0x4400)
        mov_lit(&mut w, 1, 0x0000_3C00);
        mov_lit(&mut w, 2, 0x0000_4000);
        w.push(vop2(0x32, vdst, 257, 2));
        mov_lit(&mut w, 1, 0x4000_0000);
        mov_lit(&mut w, 2, 0x4000_0000);
        w.extend(vop3(0x135, vdst, 257, 258, 0, 0, 0, false, 0, 0b1011));
        // read_reg.lo = v_add_f16(1.0h, 1.5h) = 2.5h; v5 = v_cvt_f32_f16(read_reg.lo) = 2.5f32
        mov_lit(&mut w, 1, 0x0000_3C00);
        mov_lit(&mut w, 2, 0x0000_3E00);
        w.push(vop2(0x32, read_reg, 257, 2));
        w.push(vop1(0x0B, 5, 256 + read_reg));
        w
    };

    // 1. Compute
    let mut cs_w = pack_and_read(4, 6);
    cs_w.extend([0x7E00_0280, 0xDC70_8000, 0x0000_0400]); // store v4 @ 0
    cs_w.extend([0x7E00_0284, 0xDC70_8000, 0x0000_0500]); // store v5 @ 4
    cs_w.push(0xBF81_0000);
    let cs_mod = emit_compute(&build(&cs_w, false), &no_io(), 2, [1, 1, 1]).expect("compute");
    dump_module("half_live_compute_all_stages", &cs_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&cs_mod.words, &[0x1000, 0], &mut mem);
    assert_eq!(mem[&0x1000], 0x4400_4200);
    assert_eq!(mem[&0x1004], 2.5f32.to_bits());

    // 2. Vertex
    let empty_root = RootBlock::layout(&[], false).expect("empty root");
    let mut vs_w = pack_and_read(4, 6);
    vs_w.extend([0xF800_08CF, 0x0505_0404, 0xBF81_0000]); // exp pos0 v4,v4,v5,v5 done
    let vs_mod = emit_vertex_root_with(
        &build(&vs_w, false),
        &no_io(),
        &empty_root,
        &[],
        VertexOptions::default(),
        &ParamWidths::default(),
    )
    .expect("vertex");
    dump_module("half_live_vertex_all_stages", &vs_mod.words);
    let mut vs_mem = std::collections::BTreeMap::new();
    let vs_out = eval_spirv_stage(&vs_mod.words, &[], &mut vs_mem, &[]);
    assert_eq!(vs_out[&(11, 0)][0], 0x4400_4200);
    assert_eq!(vs_out[&(11, 0)][2], 2.5f32.to_bits());

    // 3. Fragment
    let mut fs_w = pack_and_read(4, 6);
    fs_w.extend([0xF800_180F, 0x0505_0404, 0xBF81_0000]); // exp mrt0 v4,v4,v5,v5 done vm=1
    let fs_mod =
        emit_fragment_root_with(&build(&fs_w, false), &no_io(), &empty_root, &[], &ParamWidths::default())
            .expect("fragment");
    dump_module("half_live_fragment_all_stages", &fs_mod.words);
    let mut fs_mem = std::collections::BTreeMap::new();
    let fs_out = eval_spirv_stage(&fs_mod.words, &[], &mut fs_mem, &[]);
    assert_eq!(fs_out[&(30, 0)][0], 0x4400_4200);
    assert_eq!(fs_out[&(30, 0)][2], 2.5f32.to_bits());

    // 4. Mesh
    let mroot = RootBlock::layout(&[RootShape::Constants(1)], false).expect("mesh root");
    let mbind = [(0u8, SgprBinding::Constant { field: 0, dword: 0 })];
    let mut ms_w = vec![0xBEFC_0300, 0xBF90_0009]; // s_mov_b32 m0, s0 ; s_sendmsg 9
    ms_w.extend([0xD765_0000 | 7, (128 << 9) | 193]); // v_mbcnt_lo_u32_b32 v7, -1, 0
    ms_w.extend(pack_and_read(4, 6));
    ms_w.extend([0x7E10_0280, 0xF800_00C0 | 0xF, 0x0505_0404]); // v8=0; exp pos0 v4,v4,v5,v5
    ms_w.extend([0x7E12_02FF, 0x0020_0400]); // v9 = tri(0,1,2)
    ms_w.extend([0xF800_0941, 0x0000_0009, 0xBF81_0000]); // exp prim v9 done; s_endpgm
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 4,
        max_primitives: 2,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let ms_mod = emit_mesh_root_with(
        &build(&ms_w, false),
        &no_io(),
        &mroot,
        &mbind,
        shape,
        MeshOptions::default(),
        &ParamWidths::default(),
    )
    .expect("mesh");
    dump_module("half_live_mesh_all_stages", &ms_mod.words);
    let mut ms_mem = std::collections::BTreeMap::new();
    let ms_out = eval_spirv_stage_wave(&ms_mod.words, &[3 | (1 << 12)], 32, &mut ms_mem, &[]);
    assert_eq!(ms_out[&(11, 0)][0], 0x4400_4200);
    assert_eq!(ms_out[&(11, 0)][2], 2.5f32.to_bits());
}

#[test]
fn accumulator_fmac_and_pk_fmac_still_refuse_unwritten_old_dst() {
    // 1. Standalone unwritten v_fmac_f16 (excluded from program_keeps_old) must refuse!
    let mut fmac_w = Vec::new();
    mov_lit(&mut fmac_w, 1, 0x0000_3C00);
    mov_lit(&mut fmac_w, 2, 0x0000_4000);
    fmac_w.push(vop2(0x36, 4, 257, 2)); // v_fmac_f16 v4, v1, v2 (v4 unwritten!)
    fmac_w.extend([0x7E00_0280, 0xDC70_8000, 0x0000_0400, 0xBF81_0000]);
    let fmac_err = emit_compute(&build(&fmac_w, false), &no_io(), 2, [1, 1, 1])
        .expect_err("unwritten v_fmac_f16 must refuse");
    assert!(matches!(
        fmac_err,
        ShaderError::Unsupported {
            what: "old value is not defined",
            ..
        }
    ));

    // 2. Standalone unwritten v_pk_fmac_f16 (excluded from program_keeps_old) must refuse!
    let mut pk_w = Vec::new();
    mov_lit(&mut pk_w, 1, 0x3C00_3C00);
    mov_lit(&mut pk_w, 2, 0x4000_4000);
    pk_w.push(vop2(0x3C, 4, 257, 2)); // v_pk_fmac_f16 v4, v1, v2
    pk_w.extend([0x7E00_0280, 0xDC70_8000, 0x0000_0400, 0xBF81_0000]);
    let pk_err = emit_compute(&build(&pk_w, false), &no_io(), 2, [1, 1, 1])
        .expect_err("unwritten v_pk_fmac_f16 must refuse");
    assert!(matches!(
        pk_err,
        ShaderError::Unsupported {
            what: "old value is not defined",
            ..
        }
    ));

    // 3. Even when the opposite half (.hi) is overwritten afterwards, an accumulator
    //    (v_fmac_f16) reads its own accum half (v2.lo), so HalfLive never exempts it (#351)!
    let root = RootBlock::layout(&[], false).expect("empty root");
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    let mut frag_w = Vec::new();
    mov_lit(&mut frag_w, 0, 0x0000_3C00);
    mov_lit(&mut frag_w, 1, 0x0000_4000);
    frag_w.push(vop2(0x36, 2, 256, 1)); // v_fmac_f16 v2, v0, v1 (v2 < hardware_vgprs 4!)
    frag_w.extend(vop3(0x135, 2, 256, 257, 0, 0, 0, false, 0, 0b1000)); // overwrite v2.hi
    frag_w.extend([0xF800_180F, 0x0202_0202, 0xBF81_0000]);
    let frag_err = emit_fragment_root_with(&build(&frag_w, false), &no_io(), &root, &[], &widths)
        .expect_err("unwritten accumulator must still refuse #351");
    assert!(matches!(
        frag_err,
        ShaderError::Unsupported {
            what: "undefined input register",
            ..
        }
    ));
}

#[test]
fn half_faithful_does_not_falsely_certify_dead_kept_half() {
    let root = RootBlock::layout(&[], false).expect("empty root");
    let widths = ParamWidths::default();

    // WQM bracket writes v4.lo cleanly via v_add_f16 while leaving v4.hi unwritten (dead).
    // Reading ONLY v4.lo via v_cvt_f32_f16 certifies v4.lo (`LO`) for fi=1 DPP!
    let mut ok_w = vec![
        0xBE8C_047E, // s_mov_b32 s12, exec_lo
        0xBEFE_0A7E, // s_wqm_b32 exec_lo, exec_lo
    ];
    mov_lit(&mut ok_w, 1, 0x0000_3C00);
    mov_lit(&mut ok_w, 2, 0x0000_4000);
    ok_w.push(vop2(0x32, 4, 257, 2)); // v_add_f16 v4, v1, v2 (v4.lo = 3.0h, v4.hi unwritten)
    ok_w.push(vop1(0x0B, 5, 256 + 4)); // v_cvt_f32_f16 v5, v4.lo -> FULL faithful
    ok_w.extend([
        0x7E0A_02FA, // v_mov_b32_dpp v5, v5 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 5),
        0xBEFE_040C, // s_mov_b32 exec_lo, s12
        0xF800_180F,
        0x0505_0505,
        0xBF81_0000,
    ]);
    let ok_mod = emit_fragment_root_with(&build(&ok_w, false), &no_io(), &root, &[], &widths)
        .expect("dead-kept v4.hi should allow certified v4.lo fi=1 DPP");
    dump_module("half_faithful_dead_kept_half_ok", &ok_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let mut images = WaveImages::default();
    let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = vec![Vec::new(); 4];
    let out = eval_spirv_stage_wave_images_with(
        &ok_mod.words,
        &[],
        &mut mem,
        &lane_inputs,
        &mut images,
        FragmentSimConfig {
            helper_mask: 0b0010,
            ..FragmentSimConfig::default()
        },
    );
    assert_eq!(out[&(30, 0)][0], 3.0f32.to_bits());

    // Conversely, reading ALL 32 bits of v4 into fi=1 DPP keeps v4.hi live (OpUndef),
    // which must NOT be certified as faithful and must still refuse as `dpp helper lane`!
    let mut bad_w = vec![0xBE8C_047E, 0xBEFE_0A7E];
    mov_lit(&mut bad_w, 1, 0x0000_3C00);
    mov_lit(&mut bad_w, 2, 0x0000_4000);
    bad_w.push(vop2(0x32, 4, 257, 2));
    bad_w.extend([
        0x7E0A_02FA, // v_mov_b32_dpp v5, v4 quad_perm:[1,1,1,1] fi:1 (reads v4.lo + unwritten v4.hi!)
        dpp16_ext(0x55, 0xF, 0xF, false, true, 4),
        0xBEFE_040C,
        0xF800_180F,
        0x0505_0505,
        0xBF81_0000,
    ]);
    let bad_err = emit_fragment_root_with(&build(&bad_w, false), &no_io(), &root, &[], &widths)
        .expect_err("live uninitialized v4.hi into fi=1 DPP must refuse");
    assert!(matches!(
        bad_err,
        ShaderError::Unsupported {
            what: "dpp helper lane",
            ..
        }
    ));
}

#[test]
fn half_dpp_vop2_vop1_and_pk_fmac_match_rdna2() {
    const OUT: u64 = 0x1_0000_0000;
    let dpp16_mod = |ctrl: u16,
                     row_mask: u8,
                     bank_mask: u8,
                     bound_ctrl: bool,
                     fi: bool,
                     s0_neg: bool,
                     s0_abs: bool,
                     s1_neg: bool,
                     s1_abs: bool,
                     src: u8|
     -> u32 {
        dpp16_ext(ctrl, row_mask, bank_mask, bound_ctrl, fi, src)
            | (u32::from(s0_neg) << 20)
            | (u32::from(s0_abs) << 21)
            | (u32::from(s1_neg) << 22)
            | (u32::from(s1_abs) << 23)
    };
    let store_idx = |w: &mut Vec<u32>, vreg: u32, idx: u32| {
        w.extend([
            vop1(1, 15, 0xFF),
            4 * 64 * idx,
            vop2(0x25, 15, 256 + 4, 15),
            0xDC70_8000,
            (vreg << 8) | 15,
        ]);
    };

    // 1. Wave32 & Wave64 DPP16 + DPP8 across HalfOp VOP2, VOP1, fmac, pk_fmac, cvt.
    for wave64 in [false, true] {
        let wave = if wave64 { 64u32 } else { 32u32 };
        let save_exec = if wave64 { 0xBE8C_047E } else { 0xBE8C_037E };
        let restore_exec = if wave64 { 0xBEFE_040C } else { 0xBEFE_030C };
        let mut w = vec![
            0x3408_0082, // v_lshlrev_b32 v4, 2, v0
            // v1 = {hi: 0xDEAD, lo: f16(-(lane as f32))}, wait: encode via v_cvt_f16_f32 from v_cvt_f32_u32!
            vop1(0x06, 1, 256), // v1 = f32(lane)
            vop1(0x0A, 1, 256 + 1), // v1.lo = f16(lane)
            vop1(1, 3, 0xFF),
            0x0000_4000, // v3.lo = 2.0h
        ];
        // slot 0: v_add_f16_dpp v2, -|v1|, v3 row_shr:1 bound_ctrl:1 (v2 starts 0xCAFE_BEEF -> hi=0xCAFE preserved, OOB -> -0.0 + 2.0 = 2.0h = 0x4000)
        w.extend([
            vop1(1, 2, 0xFF),
            0xCAFE_BEEF,
            vop2(0x32, 2, 0xFA, 3),
            dpp16_mod(0x111, 0xF, 0xF, true, false, true, true, false, false, 1),
        ]);
        store_idx(&mut w, 2, 0);

        // slot 1: v_add_f16_dpp v2, -|v5|, v6 row_shr:1 bound_ctrl:1 where v6 = +0.0h -> OOB -|0.0| + 0.0 = +0.0, with v6=-0.0h -> -0.0 + -0.0 = -0.0 (0x8000)!
        w.extend([
            vop1(1, 5, 0xFF),
            0x1234_BC00, // -1.0h
            vop1(1, 6, 0xFF),
            0x0000_8000, // -0.0h
            vop1(1, 2, 0xFF),
            0xABCD_1111,
            vop2(0x32, 2, 0xFA, 6),
            dpp16_mod(0x111, 0xF, 0xF, true, false, true, true, false, false, 5),
        ]);
        store_idx(&mut w, 2, 1);

        // slot 2: v_subrev_f16_dpp v2, |v5|, -v3 quad_perm:[1,0,3,2] (|(-1.0h)| = 1.0h, -2.0h -> (-2.0h) - 1.0h = -3.0h = 0xC200)
        w.extend([
            vop1(1, 2, 0xFF),
            0x7777_0000,
            vop2(0x34, 2, 0xFA, 3),
            dpp16_mod(0x0B1, 0xF, 0xF, false, false, false, true, true, false, 5),
        ]);
        store_idx(&mut w, 2, 2);

        // slot 3: v_fmac_f16_dpp v2, v1, v3 row_shr:1 bound_ctrl:0 under narrowed EXEC (lanes 0..3)
        w.extend([
            vop1(1, 2, 0xFF),
            0x5555_3C00, // v2 = {hi: 0x5555, lo: 1.0h}
            save_exec,
            0x7DA8_0084, // v_cmpx_gt_u32 exec, 4, v0
            vop2(0x36, 2, 0xFA, 3),
            dpp16_ext(0x111, 0xF, 0xF, false, false, 1),
            restore_exec,
        ]);
        store_idx(&mut w, 2, 3);

        // slot 4: v_pk_fmac_f16_dpp v2, v7, v8 dpp8:[1,0,3,2,5,4,7,6] (both halves accumulate!)
        w.extend([
            vop1(1, 7, 0xFF),
            0x4000_3C00, // {2.0h, 1.0h}
            vop1(1, 8, 0xFF),
            0x4200_4000, // {3.0h, 2.0h}
            vop1(1, 2, 0xFF),
            0x3C00_3800, // {1.0h, 0.5h}
            vop2(0x3C, 2, 0xE9, 8),
            0xFAC6_8807, // wait: dpp8:[1,0,3,2,5,4,7,6] -> (6<<21)|(7<<18)|(4<<15)|(5<<12)|(2<<9)|(3<<6)|(0<<3)|1 = 0xD716_C1
        ]);
        // fix dpp8 sel for [1,0,3,2,5,4,7,6]:
        let dpp8_swap1 = (1 | (0 << 3) | (3 << 6) | (2 << 9) | (5 << 12) | (4 << 15) | (7 << 18) | (6 << 21)) << 8;
        *w.last_mut().unwrap() = dpp8_swap1 | 7;
        store_idx(&mut w, 2, 4);

        // slot 5: v_rcp_f16_dpp v2, v3 row_shr:1 bound_ctrl:1 (v3=2.0h -> 0.5h=0x3800, OOB -> +Inf=0x7C00)
        w.extend([
            vop1(1, 2, 0xFF),
            0x9999_0000,
            vop1(0x54, 2, 0xFA),
            dpp16_ext(0x111, 0xF, 0xF, true, false, 3),
        ]);
        store_idx(&mut w, 2, 5);

        // slot 6: v_sin_f16_dpp v2, v9 quad_perm:[3,2,1,0] (v9 = 0.25h = 0x3400 -> sin(pi/2)=1.0h=0x3C00)
        w.extend([
            vop1(1, 9, 0xFF),
            0x0000_3400,
            vop1(1, 2, 0xFF),
            0x2222_0000,
            vop1(0x60, 2, 0xFA),
            dpp16_ext(0x01B, 0xF, 0xF, false, false, 9),
        ]);
        store_idx(&mut w, 2, 6);

        // slot 7: v_cvt_i16_f16_dpp v2, -|v10| row_shr:1 bound_ctrl:1 (v10 = 7.0h = 0x4700 -> -7 = 0xFFF9, OOB -> 0)
        w.extend([
            vop1(1, 10, 0xFF),
            0x0000_4700,
            vop1(1, 2, 0xFF),
            0x3333_FFFF,
            vop1(0x53, 2, 0xFA),
            dpp16_mod(0x111, 0xF, 0xF, true, false, true, true, false, false, 10),
        ]);
        store_idx(&mut w, 2, 7);

        // slot 8: v_cvt_f16_u16_dpp v2, v0 row_shr:1 bound_ctrl:1 (OOB -> +0.0h, in-row -> f16(lane-1))
        w.extend([
            vop1(1, 2, 0xFF),
            0x4444_FFFF,
            vop1(0x50, 2, 0xFA),
            dpp16_ext(0x111, 0xF, 0xF, true, false, 0),
        ]);
        store_idx(&mut w, 2, 8);

        w.push(0xBF81_0000);
        let prog = build(&w, wave64);
        let module = emit_compute(&prog, &thread_id_io(&prog), 2, [wave, 1, 1]).expect("emit half dpp");
        dump_module(&format!("half_dpp_w{wave}"), &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[OUT as u32, (OUT >> 32) as u32], wave as usize, &mut mem);
        for lane in 0..wave {
            let in_row = lane & 15;
            let s = |slot: u32| mem[&(OUT + u64::from(4 * (64 * slot + lane)))];
            // 0: v_add_f16_dpp -|lane-1| + 2.0h
            let lo0 = if in_row == 0 {
                0x4000u32
            } else {
                f32_to_f16_bits_simple(-((lane - 1) as f32) + 2.0)
            };
            assert_eq!(s(0), 0xCAFE_0000 | lo0, "w{wave} s0 l{lane}");
            // 1: -|0.0| + (-0.0) = -0.0 (0x8000); -|-1.0| + (-0.0) = -1.0 (0xBC00)
            assert_eq!(
                s(1),
                0xABCD_0000 | if in_row == 0 { 0x8000 } else { 0xBC00 },
                "w{wave} s1 l{lane}"
            );
            // 2: -2.0h - |(-1.0h)| = -3.0h (0xC200)
            assert_eq!(s(2), 0x7777_C200, "w{wave} s2 l{lane}");
            // 3: v_fmac_f16_dpp under EXEC=lanes 0..3, bc:0 -> lane 1..3 get (lane-1)*2 + 1
            let lo3 = match lane {
                1 => 0x3C00, // 0*2 + 1 = 1.0
                2 => 0x4200, // 1*2 + 1 = 3.0
                3 => 0x4500, // 2*2 + 1 = 5.0
                _ => 0x3C00, // old_dst
            };
            assert_eq!(s(3), 0x5555_0000 | lo3, "w{wave} s3 l{lane}");
            // 4: v_pk_fmac_f16_dpp: lo=1*2+0.5=2.5 (0x4100), hi=2*3+1=7.0 (0x4700)
            assert_eq!(s(4), 0x4700_4100, "w{wave} s4 l{lane}");
            // 5: v_rcp_f16_dpp: OOB +Inf (0x7C00), else 0.5h (0x3800)
            assert_eq!(
                s(5),
                0x9999_0000 | if in_row == 0 { 0x7C00 } else { 0x3800 },
                "w{wave} s5 l{lane}"
            );
            // 6: v_sin_f16_dpp(0.25h) = 1.0h (0x3C00)
            assert_eq!(s(6), 0x2222_3C00, "w{wave} s6 l{lane}");
            // 7: v_cvt_i16_f16_dpp(-|7.0h|) = -7 (0xFFF9), OOB = 0
            assert_eq!(
                s(7),
                0x3333_0000 | if in_row == 0 { 0 } else { 0xFFF9 },
                "w{wave} s7 l{lane}"
            );
            // 8: v_cvt_f16_u16_dpp
            let lo8 = if in_row == 0 {
                0
            } else {
                f32_to_f16_bits_simple((lane - 1) as f32)
            };
            assert_eq!(s(8), 0x4444_0000 | lo8, "w{wave} s8 l{lane}");
        }
    }

    // 2. Fragment quad-local WQM: `v_fmac_f16_dpp` requires faithful `old_dst` even under `bound_ctrl:1`,
    //    when its output feeds a downstream `fi:1` DPP.
    let root = RootBlock::layout(&[], false).expect("empty root");
    let widths = ParamWidths::default();
    let mut bad_fmac = vec![
        vop1(1, 3, 0x80), // v3 = 0 under HelperOff (UNFAITHFUL on helper lanes!)
        0xBE8C_047E,      // s_mov_b32 s12, exec_lo
        0xBEFE_0A7E,      // s_wqm_b32 exec_lo, exec_lo
    ];
    mov_lit(&mut bad_fmac, 1, 0x0000_3C00);
    mov_lit(&mut bad_fmac, 2, 0x0000_4000);
    bad_fmac.extend([
        vop2(0x36, 3, 0xFA, 2), // v_fmac_f16_dpp v3, v1, v2 quad_perm:[1,1,1,1] bc:1 fi:1 (old_dst=v3 unfaithful!)
        dpp16_ext(0x055, 0xF, 0xF, true, true, 1),
        vop2(0x32, 5, 0xFA, 1), // v_add_f16_dpp v5, v3, v1 quad_perm:[1,1,1,1] fi:1 (reads v3!)
        dpp16_ext(0x055, 0xF, 0xF, false, true, 3),
        0xBEFE_040C,
        0xF800_180F,
        0x0505_0505,
        0xBF81_0000,
    ]);
    let err = emit_fragment_root_with(&build(&bad_fmac, false), &no_io(), &root, &[], &widths)
        .expect_err("v_fmac_f16_dpp with unfaithful old_dst feeding fi:1 DPP must refuse");
    assert!(matches!(err, ShaderError::Unsupported { what: "dpp helper lane", .. }));

    // Conversely, initializing v3 inside WQM makes v_fmac_f16_dpp faithful -> succeeds!
    let mut ok_fmac = vec![0xBE8C_047E, 0xBEFE_0A7E];
    mov_lit(&mut ok_fmac, 1, 0x0000_3C00);
    mov_lit(&mut ok_fmac, 2, 0x0000_4000);
    mov_lit(&mut ok_fmac, 3, 0x0000_3C00);
    ok_fmac.extend([
        vop2(0x36, 3, 0xFA, 2),
        dpp16_ext(0x055, 0xF, 0xF, true, true, 1),
        vop2(0x32, 5, 0xFA, 1),
        dpp16_ext(0x055, 0xF, 0xF, false, true, 3),
        0xBEFE_040C,
        0xF800_180F,
        0x0505_0505,
        0xBF81_0000,
    ]);
    emit_fragment_root_with(&build(&ok_fmac, false), &no_io(), &root, &[], &widths)
        .expect("v_fmac_f16_dpp with faithful old_dst inside WQM must succeed");
}

fn f32_to_f16_bits_simple(f: f32) -> u32 {
    if f == 0.0 {
        return if f.is_sign_negative() { 0x8000 } else { 0 };
    }
    let bits = f.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x3FF;
    sign | ((exp as u32) << 10) | mant
}

#[test]
fn half_mad_clamp_and_pk_mad_match_rdna2() {
    let mut w = Vec::new();
    // 0: v_mad_u16 clamp=1: 65535 * 65535 + 65535 -> 0xFFFF, with dirty upper halves on sources, preserves v4.hi=0xCAFE
    mov_lit(&mut w, 1, 0xDEAD_FFFF);
    mov_lit(&mut w, 2, 0xBEEF_FFFF);
    mov_lit(&mut w, 3, 0x1234_FFFF);
    mov_lit(&mut w, 4, 0xCAFE_0000);
    w.extend(vop3(0x340, 4, 257, 258, 259, 0, 0, true, 0, 0));
    store_v(&mut w, 4, 0);

    // 1: v_mad_u16 clamp=1 in-range: 100 * 200 + 50 -> 20050
    mov_lit(&mut w, 1, 100);
    mov_lit(&mut w, 2, 200);
    mov_lit(&mut w, 3, 50);
    mov_lit(&mut w, 4, 0xAAAA_0000);
    w.extend(vop3(0x340, 4, 257, 258, 259, 0, 0, true, 0, 0));
    store_v(&mut w, 4, 1);

    // 2: v_mad_i16 clamp=1 negative overflow: -32768 * 32767 + (-32768) -> -32768 (0x8000), opsel[0]=1 opsel[3]=1
    mov_lit(&mut w, 1, 0x8000_0001);
    mov_lit(&mut w, 2, 0x0000_7FFF);
    mov_lit(&mut w, 3, 0x0000_8000);
    mov_lit(&mut w, 4, 0x0000_BEEF);
    w.extend(vop3(0x35E, 4, 257, 258, 259, 0, 0, true, 0, 0b1001));
    store_v(&mut w, 4, 2);

    // 3: v_mad_i16 clamp=1 positive overflow: (-32768) * (-32768) + 32767 -> 32767 (0x7FFF)
    mov_lit(&mut w, 1, 0x0000_8000);
    mov_lit(&mut w, 2, 0x0000_8000);
    mov_lit(&mut w, 3, 0x0000_7FFF);
    mov_lit(&mut w, 4, 0x1111_0000);
    w.extend(vop3(0x35E, 4, 257, 258, 259, 0, 0, true, 0, 0));
    store_v(&mut w, 4, 3);

    // 4: v_mad_u32_u16 clamp=1: 65535 * 65535 + 0xFFFF_0000 -> 0xFFFF_FFFF (exact u64 clamp)
    mov_lit(&mut w, 1, 0xDEAD_FFFF);
    mov_lit(&mut w, 2, 0xFFFF_0000);
    mov_lit(&mut w, 3, 0xFFFF_0000);
    w.extend(vop3(0x373, 4, 257, 258, 259, 0, 0, true, 0, 0b0010));
    store_v(&mut w, 4, 4);

    // 5: v_mad_i32_i16 clamp=1 positive overflow: (-32768)*(-32768) + 0x7FFF_0000 -> i32::MAX (0x7FFF_FFFF)
    mov_lit(&mut w, 1, 0x0000_8000);
    mov_lit(&mut w, 2, 0x0000_8000);
    mov_lit(&mut w, 3, 0x7FFF_0000);
    w.extend(vop3(0x375, 4, 257, 258, 259, 0, 0, true, 0, 0));
    store_v(&mut w, 4, 5);

    // 6: v_mad_i32_i16 clamp=1 negative overflow: (-32768)*32767 + (-0x7FFF_0000) -> i32::MIN (0x8000_0000)
    mov_lit(&mut w, 1, 0x0000_8000);
    mov_lit(&mut w, 2, 0x0000_7FFF);
    mov_lit(&mut w, 3, (-0x7FFF_0000i32) as u32);
    w.extend(vop3(0x375, 4, 257, 258, 259, 0, 0, true, 0, 0));
    store_v(&mut w, 4, 6);

    // 7: v_pk_mad_i16 wrap (clamp=0): lo = 30000*2 + 10000 = 70000 -> 4464 (0x1170), hi = -200*300 + (-500) = -60500 -> 5036 (0x13AC)
    mov_lit(&mut w, 1, 0xFF38_7530); // {-200, 30000}
    mov_lit(&mut w, 2, 0x012C_0002); // {300, 2}
    mov_lit(&mut w, 3, 0xFE0C_2710); // {-500, 10000}
    w.extend(vop3p(0x000, 4, 257, 258, 259, 0, 0, 0b000, 0b111, false));
    store_v(&mut w, 4, 7);

    // 8: v_pk_mad_i16 clamp=1 with opsel/opsel_hi: lo = clamp_i16(-32768*32767 - 32768) = 0x8000, hi = clamp_i16(32767*32767 + 1) = 0x7FFF
    mov_lit(&mut w, 1, 0x7FFF_8000);
    mov_lit(&mut w, 2, 0x8000_7FFF);
    mov_lit(&mut w, 3, 0x0001_8000);
    w.extend(vop3p(0x000, 4, 257, 258, 259, 0, 0, 0b000, 0b101, true));
    store_v(&mut w, 4, 8);

    // 9: v_pk_mad_u16 wrap (clamp=0) and 10: clamp=1
    mov_lit(&mut w, 1, 0xFFFF_0100);
    mov_lit(&mut w, 2, 0x0002_0200);
    mov_lit(&mut w, 3, 0x0010_0005);
    w.extend(vop3p(0x009, 4, 257, 258, 259, 0, 0, 0b000, 0b111, false));
    store_v(&mut w, 4, 9);
    w.extend(vop3p(0x009, 4, 257, 258, 259, 0, 0, 0b000, 0b111, true));
    store_v(&mut w, 4, 10);

    w.push(0xBF81_0000);
    let got = run_words("half_mad_clamp_and_pk_mad", &w, &[], 11);
    assert_eq!(got[0], 0xCAFE_FFFF);
    assert_eq!(got[1], 0xAAAA_4E52); // 20050 = 0x4E52
    assert_eq!(got[2], 0x8000_BEEF);
    assert_eq!(got[3], 0x1111_7FFF);
    assert_eq!(got[4], 0xFFFF_FFFF);
    assert_eq!(got[5], 0x7FFF_FFFF);
    assert_eq!(got[6], 0x8000_0000);
    assert_eq!(got[7], 0x13AC_1170);
    assert_eq!(got[8], 0x7FFF_8000);
    // lo: (256 * 512 + 5) & 0xFFFF = 0x20005 & 0xFFFF = 5; hi: (65535*2 + 16) & 0xFFFF = 0x2000E & 0xFFFF = 14
    assert_eq!(got[9], 0x000E_0005);
    assert_eq!(got[10], 0xFFFF_FFFF);
}

#[test]
fn half_min3_max3_match_rdna2() {
    let mut w = Vec::new();
    // 0: v_min3_f16 with 1 NaN -> non-NaN min (-0.0 vs +0.0 -> -0.0 = 0x8000), preserves hi=0xCAFE
    mov_lit(&mut w, 1, 0x0000_7E00); // lo=NaN, hi=+0.0
    mov_lit(&mut w, 2, 0x0000_8000); // lo=-0.0
    mov_lit(&mut w, 3, 0x0000_0000); // lo=+0.0
    mov_lit(&mut w, 4, 0xCAFE_0000);
    w.extend(vop3(0x351, 4, 257, 258, 259, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 0);

    // 1: v_max3_f16 with 2 NaNs -> non-NaN operand (1.5h = 0x3E00), written to hi (opsel[3]=1)
    mov_lit(&mut w, 1, 0x7E00_3E00); // lo=1.5h
    mov_lit(&mut w, 2, 0x0000_7F00); // lo=sNaN
    mov_lit(&mut w, 3, 0x0000_FE00); // lo=-NaN
    mov_lit(&mut w, 4, 0x0000_BEEF);
    w.extend(vop3(0x354, 4, 257, 258, 259, 0, 0, false, 0, 0b1000));
    store_v(&mut w, 4, 1);

    // 2: v_min3_f16 all 3 NaNs -> canonical 0x7E00
    mov_lit(&mut w, 1, 0x7F00);
    mov_lit(&mut w, 2, 0xFE00);
    mov_lit(&mut w, 3, 0x7C01);
    mov_lit(&mut w, 4, 0x1111_0000);
    w.extend(vop3(0x351, 4, 257, 258, 259, 0, 0, false, 0, 0));
    store_v(&mut w, 4, 2);

    // 3: v_max3_f16 abs/neg/opsel/omod(*2)/clamp: max(|-0.25|, -0.5, 0.75_hi) = 0.75 -> *2=1.5 -> clamp 1.0 (0x3C00)
    mov_lit(&mut w, 1, 0x0000_B400); // -0.25h
    mov_lit(&mut w, 2, 0x0000_3800); // 0.5h (negated -> -0.5h)
    mov_lit(&mut w, 3, 0x3A00_0000); // hi=0.75h
    mov_lit(&mut w, 4, 0x2222_0000);
    w.extend(vop3(0x354, 4, 257, 258, 259, 0b001, 0b010, true, 1, 0b0100));
    store_v(&mut w, 4, 3);

    // 4..7: v_min3_i16, v_min3_u16, v_max3_i16, v_max3_u16
    mov_lit(&mut w, 1, 0xFFF0_0005); // lo=5, hi=-16 / 0xFFF0
    mov_lit(&mut w, 2, 0x000A_FFF6); // lo=-10 / 0xFFF6, hi=10
    mov_lit(&mut w, 3, 0x0014_0001); // lo=1, hi=20
    mov_lit(&mut w, 4, 0xAAAA_0000);
    w.extend(vop3(0x352, 4, 257, 258, 259, 0, 0, false, 0, 0)); // min3_i16(5, -10, 1) = -10 (0xFFF6)
    store_v(&mut w, 4, 4);
    w.extend(vop3(0x353, 4, 257, 258, 259, 0, 0, false, 0, 0)); // min3_u16(5, 0xFFF6, 1) = 1
    store_v(&mut w, 4, 5);
    w.extend(vop3(0x355, 4, 257, 258, 259, 0, 0, false, 0, 0b1001)); // max3_i16(-16, -10, 1) = 1 -> hi
    store_v(&mut w, 4, 6);
    w.extend(vop3(0x356, 4, 257, 258, 259, 0, 0, false, 0, 0b0001)); // max3_u16(0xFFF0, 0xFFF6, 1) = 0xFFF6 -> lo
    store_v(&mut w, 4, 7);

    w.push(0xBF81_0000);
    let got = run_words("half_min3_max3", &w, &[], 8);
    assert_eq!(got[0], 0xCAFE_8000);
    assert_eq!(got[1], 0x3E00_BEEF);
    assert_eq!(got[2], 0x1111_7E00);
    assert_eq!(got[3], 0x2222_3C00);
    assert_eq!(got[4], 0xAAAA_FFF6);
    assert_eq!(got[5], 0xAAAA_0001);
    assert_eq!(got[6], 0x0001_0001);
    assert_eq!(got[7], 0x0001_FFF6);

    // setreg FP_ROUND[3:2] = RTZ: v_min3_f16 with omod=0 passes, with omod=1 refuses as "fp round mode".
    let setreg_rtz = [0xBA80_0000 | 1 | (2 << 6) | ((2 - 1) << 11), 3]; // s_setreg_imm32_b32 hwreg(MODE, 2, 2), 3
    let mut pass_w = vec![setreg_rtz[0], setreg_rtz[1]];
    mov_lit(&mut pass_w, 1, 0x3C00);
    mov_lit(&mut pass_w, 2, 0x4000);
    mov_lit(&mut pass_w, 3, 0x4200);
    mov_lit(&mut pass_w, 4, 0);
    pass_w.extend(vop3(0x351, 4, 257, 258, 259, 0, 0, false, 0, 0));
    pass_w.push(0xBF81_0000);
    emit_compute(&build(&pass_w, false), &no_io(), 2, [1, 1, 1]).expect("min3 omod=0 under RTZ");

    let mut fail_w = vec![setreg_rtz[0], setreg_rtz[1]];
    mov_lit(&mut fail_w, 1, 0x3C00);
    mov_lit(&mut fail_w, 2, 0x4000);
    mov_lit(&mut fail_w, 3, 0x4200);
    mov_lit(&mut fail_w, 4, 0);
    fail_w.extend(vop3(0x354, 4, 257, 258, 259, 0, 0, false, 1, 0));
    fail_w.push(0xBF81_0000);
    assert_eq!(compute_refusal(&build(&fail_w, false), 0), "fp round mode");
}

#[test]
fn alu2_valu_mod_sweep_matches_gpu_demo() {
    // Verbatim mirror of `build_valu_mod_words` and `VALU_MOD_EXPECTED` in
    // `crates/gantry-host/src/bin/alu2.rs`.
    let vopc = |op: u32, src0: u32, vsrc1: u32| -> u32 {
        (0b0111_110 << 25) | (op << 17) | (vsrc1 << 9) | src0
    };
    #[allow(clippy::too_many_arguments)]
    let sdwa_ext = |src0: u32,
                    s0: bool,
                    src0_sel: u32,
                    src0_sext: bool,
                    src0_neg: bool,
                    src0_abs: bool,
                    src1_sel: u32,
                    src1_sext: bool,
                    src1_neg: bool,
                    src1_abs: bool,
                    dst_sel: u32,
                    dst_unused: u32,
                    clamp: bool,
                    omod: u32|
     -> u32 {
        src0 | (dst_sel << 8)
            | (dst_unused << 11)
            | ((clamp as u32) << 13)
            | (omod << 14)
            | (src0_sel << 16)
            | ((src0_sext as u32) << 19)
            | ((src0_neg as u32) << 20)
            | ((src0_abs as u32) << 21)
            | ((s0 as u32) << 23)
            | (src1_sel << 24)
            | ((src1_sext as u32) << 27)
            | ((src1_neg as u32) << 28)
            | ((src1_abs as u32) << 29)
    };
    let mut w = Vec::new();
    let store_v4 = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0x7E0A_02FF, 4 * idx, 0xDC70_8000, 0x0000_0405]);
    };
    let store_vcc = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
        store_v4(w, idx);
    };

    // 0..1: v_mad_u16 clamp & v_mad_i16 clamp
    mov_lit(&mut w, 1, 0xDEAD_FFFF);
    mov_lit(&mut w, 2, 0xBEEF_FFFF);
    mov_lit(&mut w, 3, 0x1234_FFFF);
    mov_lit(&mut w, 4, 0xCAFE_0000);
    w.extend(vop3(0x340, 4, 257, 258, 259, 0, 0, true, 0, 0));
    store_v4(&mut w, 0);
    mov_lit(&mut w, 1, 0x8000_0001);
    mov_lit(&mut w, 2, 0x0000_7FFF);
    mov_lit(&mut w, 3, 0x0000_8000);
    mov_lit(&mut w, 4, 0x0000_BEEF);
    w.extend(vop3(0x35E, 4, 257, 258, 259, 0, 0, true, 0, 0b1001));
    store_v4(&mut w, 1);

    // 2..3: v_mad_u32_u16 clamp & v_mad_i32_i16 clamp
    mov_lit(&mut w, 1, 0xDEAD_FFFF);
    mov_lit(&mut w, 2, 0xFFFF_0000);
    mov_lit(&mut w, 3, 0xFFFF_0000);
    w.extend(vop3(0x373, 4, 257, 258, 259, 0, 0, true, 0, 0b0010));
    store_v4(&mut w, 2);
    mov_lit(&mut w, 1, 0x0000_8000);
    mov_lit(&mut w, 2, 0x0000_7FFF);
    mov_lit(&mut w, 3, (-0x7FFF_0000i32) as u32);
    w.extend(vop3(0x375, 4, 257, 258, 259, 0, 0, true, 0, 0));
    store_v4(&mut w, 3);

    // 4..7: v_pk_mad_i16 (wrap + clamp) & v_pk_mad_u16 (wrap + clamp)
    mov_lit(&mut w, 1, 0xFF38_7530);
    mov_lit(&mut w, 2, 0x012C_0002);
    mov_lit(&mut w, 3, 0xFE0C_2710);
    w.extend(vop3p(0x000, 4, 257, 258, 259, 0, 0, 0b000, 0b111, false));
    store_v4(&mut w, 4);
    mov_lit(&mut w, 1, 0x7FFF_8000);
    mov_lit(&mut w, 2, 0x8000_7FFF);
    mov_lit(&mut w, 3, 0x0001_8000);
    w.extend(vop3p(0x000, 4, 257, 258, 259, 0, 0, 0b000, 0b101, true));
    store_v4(&mut w, 5);
    mov_lit(&mut w, 1, 0xFFFF_0100);
    mov_lit(&mut w, 2, 0x0002_0200);
    mov_lit(&mut w, 3, 0x0010_0005);
    w.extend(vop3p(0x009, 4, 257, 258, 259, 0, 0, 0b000, 0b111, false));
    store_v4(&mut w, 6);
    w.extend(vop3p(0x009, 4, 257, 258, 259, 0, 0, 0b000, 0b111, true));
    store_v4(&mut w, 7);

    // 8..11: v_min3_{f16,i16,u16} & v_max3_{f16,i16,u16}
    mov_lit(&mut w, 1, 0x0000_7E00);
    mov_lit(&mut w, 2, 0x0000_8000);
    mov_lit(&mut w, 3, 0x0000_0000);
    mov_lit(&mut w, 4, 0xCAFE_0000);
    w.extend(vop3(0x351, 4, 257, 258, 259, 0, 0, false, 0, 0));
    store_v4(&mut w, 8);
    mov_lit(&mut w, 1, 0x0000_B400);
    mov_lit(&mut w, 2, 0x0000_3800);
    mov_lit(&mut w, 3, 0x3A00_0000);
    mov_lit(&mut w, 4, 0x2222_0000);
    w.extend(vop3(0x354, 4, 257, 258, 259, 0b001, 0b010, true, 1, 0b0100));
    store_v4(&mut w, 9);
    mov_lit(&mut w, 1, 0xFFF0_0005);
    mov_lit(&mut w, 2, 0x000A_FFF6);
    mov_lit(&mut w, 3, 0x0014_0001);
    mov_lit(&mut w, 4, 0xAAAA_0000);
    w.extend(vop3(0x352, 4, 257, 258, 259, 0, 0, false, 0, 0));
    store_v4(&mut w, 10);
    w.extend(vop3(0x356, 4, 257, 258, 259, 0, 0, false, 0, 0b1001));
    store_v4(&mut w, 11);

    // 12..17: v_{add,sub,subrev}_co_ci_u32_sdwa + clamp + VCC readback
    mov_lit(&mut w, 1, 0xFFFF_FFFF);
    mov_lit(&mut w, 2, 0x0001_0002);
    mov_lit(&mut w, 3, 0);
    w.push(vopc(0xC5, 0x81, 3));
    mov_lit(&mut w, 4, 0xAABB_CCDD);
    w.extend([
        vop2(0x28, 4, 0xF9, 2),
        sdwa_ext(
            1, false, 6, false, false, false, 6, false, false, false, 1, 2, true, 0,
        ),
    ]);
    store_v4(&mut w, 12);
    store_vcc(&mut w, 13);

    mov_lit(&mut w, 1, 0x0000_0080);
    mov_lit(&mut w, 2, 0x0000_0001);
    w.extend([
        vop2(0x29, 4, 0xF9, 2),
        sdwa_ext(
            1, false, 0, true, false, false, 4, false, false, false, 4, 0, true, 0,
        ),
    ]);
    store_v4(&mut w, 14);
    store_vcc(&mut w, 15);

    mov_lit(&mut w, 1, 0x0000_0005);
    mov_lit(&mut w, 2, 0x0003_0000);
    mov_lit(&mut w, 4, 0xDEAD_BEEF);
    w.extend([
        vop2(0x2A, 4, 0xF9, 2),
        sdwa_ext(
            1, false, 0, false, false, false, 5, false, false, false, 5, 2, true, 0,
        ),
    ]);
    store_v4(&mut w, 16);
    store_vcc(&mut w, 17);

    // 18..20: VOP3 float compares with clamp=1
    mov_lit(&mut w, 1, 1.0f32.to_bits());
    mov_lit(&mut w, 2, 2.0f32.to_bits());
    w.extend(vop3(0x001, 106, 257, 258, 0, 0, 0, true, 0, 0));
    store_vcc(&mut w, 18);
    mov_lit(&mut w, 1, 0x7FC0_0000);
    w.extend(vop3(0x001, 106, 257, 258, 0, 0, 0, true, 0, 0));
    store_vcc(&mut w, 19);
    mov_lit(&mut w, 1, 0x4000_3E00);
    mov_lit(&mut w, 2, 0x3C00_3C00);
    w.extend(vop3(0x0CE, 106, 257, 258, 0, 0, 0, true, 0, 0));
    store_vcc(&mut w, 20);

    w.push(0xBF81_0000);

    let expected: [u32; 21] = [
        0xCAFE_FFFF,
        0x8000_BEEF,
        0xFFFF_FFFF,
        i32::MIN as u32,
        0x13AC_1170,
        0x7FFF_8000,
        0x000E_0005,
        0xFFFF_FFFF,
        0xCAFE_8000,
        0x2222_3C00,
        0xAAAA_FFF6,
        0xFFF6_FFF6,
        0xAABB_FFDD,
        1,
        0x0000_FF7E,
        0,
        0x0000_BEEF,
        1,
        1,
        0,
        1,
    ];
    let got = run_words("alu2_valu_mod_sweep", &w, &[], expected.len() as u64);
    assert_eq!(got, expected);
}

#[test]
fn pk_fmac_inline_float_const_uses_f16_lo_and_zero_hi() {
    let mut w = Vec::new();
    mov_lit(&mut w, 4, 0x4200_4000); // {3.0h, 2.0h}
    mov_lit(&mut w, 2, 0x4400_4500); // {4.0h, 5.0h}
    // v_pk_fmac_f16 v4, 1.0, v2 -> src0=242 expands to lo=0x3C00 (1.0h), hi=0x0000 (+0.0h)
    w.push(vop2(0x3C, 4, 242, 2));
    w.extend([0x7E0A_02FF, 0, 0xDC70_8000, 0x0000_0405]);
    w.push(0xBF81_0000);
    // lo: 1.0 * 5.0 + 2.0 = 7.0 (0x4700); hi: 0.0 * 4.0 + 3.0 = 3.0 (0x4200)
    assert_eq!(
        run_words("pk_fmac_inline_float_const", &w, &[], 1),
        [0x4200_4700]
    );
}
