//! Vector integer and media ALU additions: `v_xor3_b32`, `v_mul_hi_u32_u24`,
//! `v_mul_hi_i32_i24`, `v_sad_u8`, `v_sad_hi_u8`, `v_sad_u16`, `v_sad_u32`,
//! `v_msad_u8`, `v_qsad_pk_u16_u8`, `v_mqsad_pk_u16_u8`, `v_mqsad_u32_u8`,
//! `v_lerp_u8`, and `v_sat_pk_u8_i16`.
use super::*;

const OUT: u64 = 0x0000_0001_0000_6000;
const V: u32 = 256;
const S_ENDPGM: u32 = 0xBF81_0000;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32, clamp: u32) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | clamp << 15 | vdst,
        src2 << 18 | src1 << 9 | src0,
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

fn sad4(a: [u8; 4], b: [u8; 4], masked: bool) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&x, y)| {
            if masked && y == 0 {
                0
            } else {
                u32::from(x.abs_diff(y))
            }
        })
        .sum()
}

#[test]
fn xor3_mul_hi_24_lerp_u8_and_sat_pk_u8_i16_match_isa() {
    let mut w = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 3, 4)];
    // 0: v_xor3_b32 (VOP3 0x178)
    w.extend(vop3(0x178, 4, V + 1, V + 2, V + 3, 0));
    w.extend(store(4, 0));
    // 1: v_mul_hi_u32_u24 (VOP2 0x0c)
    w.push(vop2(0x0c, 5, 2, V + 1));
    w.extend(store(5, 1));
    // 2: v_mul_hi_i32_i24 (VOP2 0x0a)
    w.push(vop2(0x0a, 6, 2, V + 1));
    w.extend(store(6, 2));
    // 3: v_lerp_u8 (VOP3 0x14d)
    w.extend(vop3(0x14d, 7, V + 1, V + 2, V + 3, 0));
    w.extend(store(7, 3));
    // 4: v_sat_pk_u8_i16 (VOP1 0x62)
    w.push(vop1(0x62, 8, V + 1));
    w.extend(store(8, 4));
    w.push(S_ENDPGM);

    let cases: [(u32, u32, u32); 6] = [
        (0xFFFF_FFFF, 0xFFFF_FFFF, 0x0101_0101), // max 24-bit unsigned & -1 signed; lerp 255+255+1>>1=255
        (0xAAFF_FFFF, 0xBBFF_FFFF, 0x0000_0000), // upper 8 bits ignored by mul_hi_*24
        (0x0080_0000, 0x007F_FFFF, 0x0100_0100), // min i24 * max i24
        (0x0100_FFFF, 0x0000_0001, 0x0000_0001), // sat_pk: hi=256->255, lo=-1->0
        (0x0080_007F, 0x0001_0001, 0xFEFF_0001), // sat_pk: in-range [127, 128]
        (0x8000_7FFF, 0x0000_0000, 0x0001_0100), // sat_pk: hi=-32768->0, lo=32767->255
    ];
    for wave64 in [false, true] {
        let module = emit_w("media_basic", &w, wave64, 5);
        for (a, b, c) in cases {
            let got = run(&module, &[a, b, c], 5);
            let xor3 = a ^ b ^ c;
            let mul_hi_u24 =
                ((u64::from(a & 0x00FF_FFFF) * u64::from(b & 0x00FF_FFFF)) >> 32) as u32;
            let sa = ((a as i32) << 8) >> 8;
            let sb = ((b as i32) << 8) >> 8;
            let mul_hi_i24 = ((i64::from(sa) * i64::from(sb)) >> 32) as u32;
            let mut lerp = 0u32;
            for i in 0..4u32 {
                let ab = (a >> (8 * i)) & 0xFF;
                let bb = (b >> (8 * i)) & 0xFF;
                let rb = (c >> (8 * i)) & 1;
                lerp |= ((ab + bb + rb) >> 1) << (8 * i);
            }
            let s_lo = i32::from(a as i16).clamp(0, 255) as u32;
            let s_hi = i32::from((a >> 16) as i16).clamp(0, 255) as u32;
            let sat_pk = s_lo | (s_hi << 8);
            assert_eq!(
                got,
                [xor3, mul_hi_u24, mul_hi_i24, lerp, sat_pk],
                "wave64={wave64} a={a:#x} b={b:#x} c={c:#x}"
            );
        }
    }
}

#[test]
fn sad_u8_hi_u8_u16_u32_and_msad_u8_wrap_and_saturate() {
    let mut w = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 3, 4)];
    let ops = [
        (0x15a, 0), // v_sad_u8 wrap
        (0x15a, 1), // v_sad_u8 clamp
        (0x15b, 0), // v_sad_hi_u8 wrap
        (0x15b, 1), // v_sad_hi_u8 clamp
        (0x15c, 0), // v_sad_u16 wrap
        (0x15c, 1), // v_sad_u16 clamp
        (0x15d, 0), // v_sad_u32 wrap
        (0x15d, 1), // v_sad_u32 clamp
        (0x171, 0), // v_msad_u8 wrap
        (0x171, 1), // v_msad_u8 clamp
    ];
    for (slot, (op, clamp)) in (0..).zip(ops) {
        w.extend(vop3(op, 4, V + 1, V + 2, V + 3, clamp));
        w.extend(store(4, slot));
    }
    w.push(S_ENDPGM);

    let cases: [(u32, u32, u32); 4] = [
        (0xFF00_807F, 0x00FF_0080, 0xFFFF_FF00), // near u32::MAX + zero ref bytes for msad
        (0xFFFF_FFFF, 0x0000_0000, 100),         // max diff; msad masks all 4 zero ref bytes -> 0!
        (0x1234_5678, 0x1200_5600, 0xFFFF_0000), // high-shift sad_hi_u8 overflow
        (0x0000_0000, 0xFFFF_FFFF, 10),          // max u32 abs diff + 10 wraps vs saturates
    ];
    for wave64 in [false, true] {
        let module = emit_w("media_sad_32", &w, wave64, 5);
        for (a, b, c) in cases {
            let got = run(&module, &[a, b, c], 10);
            let s8 = sad4(a.to_le_bytes(), b.to_le_bytes(), false);
            let shi8 = s8 << 16;
            let s16 = u32::from((a as u16).abs_diff(b as u16))
                + u32::from(((a >> 16) as u16).abs_diff((b >> 16) as u16));
            let s32 = a.abs_diff(b);
            let ms8 = sad4(a.to_le_bytes(), b.to_le_bytes(), true);
            assert_eq!(
                got,
                [
                    c.wrapping_add(s8),
                    c.saturating_add(s8),
                    c.wrapping_add(shi8),
                    c.saturating_add(shi8),
                    c.wrapping_add(s16),
                    c.saturating_add(s16),
                    c.wrapping_add(s32),
                    c.saturating_add(s32),
                    c.wrapping_add(ms8),
                    c.saturating_add(ms8),
                ],
                "wave64={wave64} a={a:#x} b={b:#x} c={c:#x}"
            );
        }
    }
}

#[test]
fn qsad_mqsad_pk_u16_u8_and_mqsad_u32_u8_wrap_clamp_and_refusals() {
    // Push: s[0:1]=OUT, s[2:3]=src64, s4=ref32, s[5:6]=acc64 (and acc128 low half), s[7:8]=acc128 high half.
    let mut w = vec![
        vop1(1, 2, 2),
        vop1(1, 3, 3),
        vop1(1, 4, 4),
        vop1(1, 6, 5),
        vop1(1, 7, 6),
        vop1(1, 12, 5),
        vop1(1, 13, 6),
        vop1(1, 14, 7),
        vop1(1, 15, 8),
    ];
    // 0..1: v_qsad_pk_u16_u8 wrap, 2..3: clamp
    w.extend(vop3(0x172, 20, V + 2, V + 4, V + 6, 0));
    w.extend(store(20, 0));
    w.extend(store(21, 1));
    w.extend(vop3(0x172, 20, V + 2, V + 4, V + 6, 1));
    w.extend(store(20, 2));
    w.extend(store(21, 3));
    // 4..5: v_mqsad_pk_u16_u8 wrap, 6..7: clamp
    w.extend(vop3(0x173, 22, V + 2, V + 4, V + 6, 0));
    w.extend(store(22, 4));
    w.extend(store(23, 5));
    w.extend(vop3(0x173, 22, V + 2, V + 4, V + 6, 1));
    w.extend(store(22, 6));
    w.extend(store(23, 7));
    // 8..11: v_mqsad_u32_u8 wrap, 12..15: clamp
    w.extend(vop3(0x175, 24, V + 2, V + 4, V + 12, 0));
    for i in 0..4 {
        w.extend(store(24 + i, 8 + i));
    }
    w.extend(vop3(0x175, 24, V + 2, V + 4, V + 12, 1));
    for i in 0..4 {
        w.extend(store(24 + i, 12 + i));
    }
    w.push(S_ENDPGM);

    let src64: u64 = 0x00_FE_DC_BA_98_76_54_32;
    let ref32: u32 = 0x80_00_40_10; // byte 2 is 0 -> masked in mqsad!
    let acc128: [u32; 4] = [0xFFFF_FFE0, 0xFF00_FFF0, 0xFFFF_FF80, 100];
    let sb = src64.to_le_bytes();
    let rb = ref32.to_le_bytes();
    let q_sads: [u32; 4] =
        std::array::from_fn(|i| sad4([sb[i], sb[i + 1], sb[i + 2], sb[i + 3]], rb, false));
    let m_sads: [u32; 4] =
        std::array::from_fn(|i| sad4([sb[i], sb[i + 1], sb[i + 2], sb[i + 3]], rb, true));
    let acc16 = [
        acc128[0] & 0xFFFF,
        acc128[0] >> 16,
        acc128[1] & 0xFFFF,
        acc128[1] >> 16,
    ];
    let pack = |lanes: [u32; 4]| [lanes[0] | (lanes[1] << 16), lanes[2] | (lanes[3] << 16)];
    let q_wrap = pack(std::array::from_fn(|i| (acc16[i] + q_sads[i]) & 0xFFFF));
    let q_sat = pack(std::array::from_fn(|i| (acc16[i] + q_sads[i]).min(0xFFFF)));
    let m_wrap = pack(std::array::from_fn(|i| (acc16[i] + m_sads[i]) & 0xFFFF));
    let m_sat = pack(std::array::from_fn(|i| (acc16[i] + m_sads[i]).min(0xFFFF)));

    for wave64 in [false, true] {
        let module = emit_w("media_qsad", &w, wave64, 9);
        let got = run(
            &module,
            &[
                src64 as u32,
                (src64 >> 32) as u32,
                ref32,
                acc128[0],
                acc128[1],
                acc128[2],
                acc128[3],
            ],
            16,
        );
        assert_eq!(&got[0..2], &q_wrap);
        assert_eq!(&got[2..4], &q_sat);
        assert_eq!(&got[4..6], &m_wrap);
        assert_eq!(&got[6..8], &m_sat);
        for i in 0..4 {
            assert_eq!(got[8 + i], acc128[i].wrapping_add(m_sads[i]));
            assert_eq!(got[12 + i], acc128[i].saturating_add(m_sads[i]));
        }
    }

    // Modifier refusal by name on wide media op (`omod` set on v_qsad_pk_u16_u8).
    let mut bad = vec![vop1(1, 2, 2), vop1(1, 3, 3), vop1(1, 4, 4)];
    bad.extend([
        0xD400_0000 | 0x172 << 16 | 20,
        1 << 27 | (V + 2) << 18 | (V + 4) << 9 | (V + 2),
    ]);
    bad.extend(store(20, 0));
    bad.push(S_ENDPGM);
    assert_eq!(compute_refusal(&build(&bad, false), 5), "valu modifier");
}

#[test]
fn dpp_and_sdwa_work_on_mul_hi_24_and_sat_pk_u8_i16() {
    // SDWA byte-0 zero-extend on v_sat_pk_u8_i16 + DPP quad_perm on v_mul_hi_u32_u24.
    let w = [
        vop1(1, 1, 0xFF),
        0x00FF_FFFF,
        // v_mul_hi_u32_u24 v4, v1, v0 quad_perm:[1,0,3,2] (lane 0 gets lane 1's v1=0xFFFFFF * v0=0 => 0; lane 1 gets 0xFFFFFF * 1 => 0; use v2 = (v0+1)*0x00800000)
        0x3404_0080 + 23, // v_lshlrev_b32 v2, 23, v0 (lane 0: 0, lane 1: 0x0080_0000)
        vop2(0x0c, 4, 1, 0xFA),
        0xFF00_B102, // quad_perm:[1,0,3,2] src0=v2, src1=v1 -> lane 0 gets 0x800000*0xFFFFFF>>32 = 0x7FFF, lane 1 gets 0
        // v_sat_pk_u8_i16 v5, v2 with SDWA src0=WORD_1 (sel=5) -> lane 1 has 0x0080 (128) -> 128
        vop1(0x62, 5, 0xF9),
        5 << 16 | 6 << 8 | 2,
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        4 << 8 | 3,
        0xDC70_8010,
        5 << 8 | 3,
        S_ENDPGM,
    ];
    let program = build(&w, false);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [2, 1, 1]).expect("emit");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut mem,
    );
    assert_eq!((mem[&OUT], mem[&(OUT + 4)]), (0x7FFF, 0));
    assert_eq!((mem[&(OUT + 16)], mem[&(OUT + 20)]), (0, 128));
}
