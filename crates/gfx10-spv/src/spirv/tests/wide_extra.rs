//! New 64-bit vector and scalar ALU instructions: `v_ashrrev_i64`,
//! `v_mad_u64_u32`, `v_mad_i64_i32`, `s_bfe_u64`, `s_bfe_i64`,
//! `s_bitcmp0_b64`, `s_bitcmp1_b64`, `s_bcnt0_i32_b64`, `s_ff0_i32_b64`,
//! `s_bitreplicate_b64_b32`, and `s_quadmask_b64`.
use super::*;

const OUT: u64 = 0x0000_0001_0000_4000;
const V: u32 = 256;
const S_ENDPGM: u32 = 0xBF81_0000;

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | op << 16 | ssrc1 << 8 | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | vdst, src2 << 18 | src1 << 9 | src0]
}

const fn vop3b(
    op: u32,
    vdst: u32,
    sdst: u32,
    src0: u32,
    src1: u32,
    src2: u32,
    clamp: u32,
) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | clamp << 15 | sdst << 8 | vdst,
        src2 << 18 | src1 << 9 | src0,
    ]
}

fn store(data: u32, slot: u32) -> [u32; 3] {
    [vop1(1, 10, 0x80), 0xDC70_8000 | (4 * slot), data << 8 | 10]
}

fn store_sgpr(sgpr: u32, slot: u32) -> Vec<u32> {
    let mut w = vec![vop1(1, 11, sgpr)];
    w.extend(store(11, slot));
    w
}

fn store_scc(slot: u32) -> Vec<u32> {
    // s_cselect_b32 s15, 1, 0 -> store s15
    let mut w = vec![sop2(0x0a, 15, 0x81, 0x80)];
    w.extend(store_sgpr(15, slot));
    w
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
fn v_ashrrev_i64_shifts_and_preserves_sign_and_inactive_lanes() {
    // VOP3 0x301 (`v_ashrrev_i64`): v[4:5] = ashr(v[2:3], v1 & 63).
    let mut w = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 3, 4)];
    w.extend(vop3(0x301, 4, V + 1, V + 2, 0));
    w.extend(store(4, 0));
    w.extend(store(5, 1));
    w.push(S_ENDPGM);

    let vals: [i64; 4] = [0, 0x7FFF_FFFF_8000_0001, -1, i64::MIN];
    let shifts = [0u32, 1, 31, 32, 63, 64, 95];
    for wave64 in [false, true] {
        let module = emit_w("v_ashrrev_i64", &w, wave64, 5);
        for v in vals {
            for sh in shifts {
                let raw = v as u64;
                let got = run(&module, &[sh, raw as u32, (raw >> 32) as u32], 2);
                let out = u64::from(got[0]) | (u64::from(got[1]) << 32);
                let want = (v >> (sh & 63)) as u64;
                assert_eq!(out, want, "wave64={wave64} v={v:#x} sh={sh}");
            }
        }
    }

    // EXEC inactive lane preservation.
    let mut wave = vec![
        vop1(1, 2, 0x80),
        vop1(1, 3, 0xFF),
        0x8000_0000, // v[2:3] = i64::MIN
        vop1(1, 4, 0xFF),
        0x1111_1111,
        vop1(1, 5, 0xFF),
        0x2222_2222,
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    ];
    wave.extend(vop3(0x301, 4, 0x80 + 63, V + 2, 0)); // shift by 63 -> -1 on lane 0
    wave.extend([
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x3406_0083, // v_lshlrev_b32 v3, 3, v0 (8 * lane)
        0xDC70_8000,
        4 << 8 | 3,
        0xDC70_8004,
        5 << 8 | 3,
        S_ENDPGM,
    ]);
    let program = build(&wave, false);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [2, 1, 1]).expect("emit");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut mem,
    );
    assert_eq!((mem[&OUT], mem[&(OUT + 4)]), (u32::MAX, u32::MAX));
    assert_eq!(
        (mem[&(OUT + 8)], mem[&(OUT + 12)]),
        (0x1111_1111, 0x2222_2222)
    );
}

#[test]
fn v_mad_u64_u32_and_i64_i32_carry_clamp_and_null_sdst() {
    // s2 = a, s3 = b, s[4:5] = c.
    // v[4:5], vcc = v_mad_u64_u32(v1, v2, v[6:7]) wrap; v[8:9], s[12:13] = clamp.
    // v[12:13], vcc = v_mad_i64_i32 wrap; v[14:15], null = clamp.
    let mut w = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 6, 4), vop1(1, 7, 5)];
    w.extend(vop3b(0x176, 4, 106, V + 1, V + 2, V + 6, 0));
    // Materialise vcc via v_cndmask_b32 v16, 0, 1, vcc
    w.extend(vop3(0x101, 16, 0x80, 0x81, 106));
    w.extend(store(4, 0));
    w.extend(store(5, 1));
    w.extend(store(16, 2));

    w.extend(vop3b(0x176, 8, 12, V + 1, V + 2, V + 6, 1));
    w.extend(vop3(0x101, 17, 0x80, 0x81, 12));
    w.extend(store(8, 3));
    w.extend(store(9, 4));
    w.extend(store(17, 5));

    w.extend(vop3b(0x177, 12, 106, V + 1, V + 2, V + 6, 0));
    w.extend(vop3(0x101, 18, 0x80, 0x81, 106));
    w.extend(store(12, 6));
    w.extend(store(13, 7));
    w.extend(store(18, 8));

    // Carry discarded into NULL (125) with clamp=1.
    w.extend(vop3b(0x177, 14, 125, V + 1, V + 2, V + 6, 1));
    w.extend(store(14, 9));
    w.extend(store(15, 10));
    w.push(S_ENDPGM);

    let cases: [(u32, u32, u64); 6] = [
        (0xFFFF_FFFF, 0xFFFF_FFFF, 0),
        (0xFFFF_FFFF, 0xFFFF_FFFF, 0x0000_0002_0000_0000), // unsigned overflow
        (0x7FFF_FFFF, 0x7FFF_FFFF, 0x7FFF_FFFF_FFFF_FFFF), // signed positive overflow
        (0x8000_0000, 0x7FFF_FFFF, 0x8000_0000_0000_0000), // signed negative overflow
        (0xFFFF_FFFF, 0xFFFF_FFFE, 5),                     // (-1)*(-2)+5 = 7
        (0x8000_0000, 0x8000_0000, 0),                     // (-2^31)*(-2^31) = +2^62
    ];
    for wave64 in [false, true] {
        let module = emit_w("v_mad_64_32", &w, wave64, 6);
        for (a, b, c) in cases {
            let got = run(&module, &[a, b, c as u32, (c >> 32) as u32], 11);
            let u_prod = u64::from(a) * u64::from(b);
            let (u_wrap, u_carry) = u_prod.overflowing_add(c);
            let u_sat = if u_carry { u64::MAX } else { u_wrap };
            let i_prod = i64::from(a as i32) * i64::from(b as i32);
            let (i_wrap, i_ovf) = i_prod.overflowing_add(c as i64);
            let i_sat = if i_ovf {
                if i_prod < 0 { i64::MIN } else { i64::MAX }
            } else {
                i_wrap
            };
            assert_eq!(
                u64::from(got[0]) | (u64::from(got[1]) << 32),
                u_wrap,
                "u_wrap wave64={wave64}"
            );
            assert_eq!(got[2], u32::from(u_carry));
            assert_eq!(u64::from(got[3]) | (u64::from(got[4]) << 32), u_sat);
            assert_eq!(got[5], u32::from(u_carry));
            assert_eq!(u64::from(got[6]) | (u64::from(got[7]) << 32), i_wrap as u64);
            assert_eq!(got[8], u32::from(i_ovf));
            assert_eq!(u64::from(got[9]) | (u64::from(got[10]) << 32), i_sat as u64);
        }
    }
}

#[test]
fn s_bfe_u64_and_i64_edge_widths_and_scc() {
    // s[2:3] = src0, s4 = spec ((width << 16) | offset).
    let mut w = vec![sop2(0x29, 6, 2, 4)];
    w.extend(store_sgpr(6, 0));
    w.extend(store_sgpr(7, 1));
    w.extend(store_scc(2));
    w.push(sop2(0x2a, 8, 2, 4));
    w.extend(store_sgpr(8, 3));
    w.extend(store_sgpr(9, 4));
    w.extend(store_scc(5));
    // Literal S1 spec: offset=28, width=12 -> 0x000C_001C.
    w.extend([sop2(0x29, 10, 2, 0xFF), 0x000C_001C]);
    w.extend(store_sgpr(10, 6));
    w.extend(store_sgpr(11, 7));
    w.push(S_ENDPGM);

    let specs = [
        (0u32, 0u32), // width 0 -> 0, SCC=0
        (0, 64),      // full 64 bits
        (0, 100),     // width > 64 -> clamped to 64
        (28, 12),     // crosses bit 32
        (60, 16),     // offset + width > 64
        (63, 1),      // sign bit only
        (31, 1),      // bit 31 only
    ];
    let values = [0u64, 0x8000_0000_8000_0000, 0xDEAD_BEEF_CAFE_BABE];
    for wave64 in [false, true] {
        let module = emit_w("s_bfe_64", &w, wave64, 5);
        for val in values {
            for (off, width) in specs {
                let spec = (width << 16) | off;
                let got = run(&module, &[val as u32, (val >> 32) as u32, spec], 8);
                let u_want = if width == 0 {
                    0
                } else if off + width >= 64 {
                    val >> off
                } else {
                    (val >> off) & ((1u64 << width) - 1)
                };
                let i_want = if width == 0 {
                    0
                } else if off + width >= 64 {
                    ((val as i64) >> off) as u64
                } else {
                    (((val << (64 - off - width)) as i64) >> (64 - width)) as u64
                };
                assert_eq!(u64::from(got[0]) | (u64::from(got[1]) << 32), u_want);
                assert_eq!(got[2], u32::from(u_want != 0));
                assert_eq!(u64::from(got[3]) | (u64::from(got[4]) << 32), i_want);
                assert_eq!(got[5], u32::from(i_want != 0));
                assert_eq!(
                    u64::from(got[6]) | (u64::from(got[7]) << 32),
                    (val >> 28) & 0xFFF
                );
            }
        }
    }
}

#[test]
fn s_bitcmp0_and_1_b64_and_64bit_bitscans_replicate_quadmask() {
    // s[2:3] = 64-bit input, s4 = bit index / 32-bit input.
    let mut w = Vec::new();
    // 0: s_bitcmp0_b64 s[2:3], s4
    w.push(sopc(0x0e, 2, 4));
    w.extend(store_scc(0));
    // 1: s_bitcmp1_b64 s[2:3], s4
    w.push(sopc(0x0f, 2, 4));
    w.extend(store_scc(1));
    // 2-3: s_bcnt0_i32_b64 s6, s[2:3] + SCC
    w.push(sop1(0x0e, 6, 2));
    w.extend(store_sgpr(6, 2));
    w.extend(store_scc(3));
    // 4: s_ff0_i32_b64 s7, s[2:3]
    w.push(sop1(0x12, 7, 2));
    w.extend(store_sgpr(7, 4));
    // 5-6: s_bitreplicate_b64_b32 s[8:9], s4
    w.push(sop1(0x3b, 8, 4));
    w.extend(store_sgpr(8, 5));
    w.extend(store_sgpr(9, 6));
    // 7-9: s_quadmask_b64 s[10:11], s[2:3] + SCC
    w.push(sop1(0x2d, 10, 2));
    w.extend(store_sgpr(10, 7));
    w.extend(store_sgpr(11, 8));
    w.extend(store_scc(9));
    // 10: s_bitcmp1_b64 with literal S0 (zero-extended)
    w.extend([sopc(0x0f, 0xFF, 4), 0x8000_0001]);
    w.extend(store_scc(10));
    w.push(S_ENDPGM);

    let cases: [(u64, u32); 6] = [
        (0, 0),
        (u64::MAX, 63),
        (!1u64, 0),
        (!(1u64 << 31), 31),
        (!(1u64 << 32), 32),
        (0x8000_0010_0004_0001, 64), // bit 64 wraps to bit 0
    ];
    for wave64 in [false, true] {
        let module = emit_w("scalar_64_ops", &w, wave64, 5);
        for (val, idx) in cases {
            let got = run(&module, &[val as u32, (val >> 32) as u32, idx], 11);
            let bit = (val >> (idx & 63)) & 1;
            let bcnt0 = val.count_zeros();
            let ff0 = if val == u64::MAX {
                u32::MAX
            } else {
                (!val).trailing_zeros()
            };
            let mut rep = 0u64;
            for i in 0..32u32 {
                if (idx >> i) & 1 != 0 {
                    rep |= 0b11u64 << (2 * i);
                }
            }
            let mut qm = 0u32;
            for q in 0..16u32 {
                if ((val >> (4 * q)) & 0xF) != 0 {
                    qm |= 1 << q;
                }
            }
            let lit_bit = (0x8000_0001u64 >> (idx & 63)) & 1;
            assert_eq!(got[0], u32::from(bit == 0));
            assert_eq!(got[1], u32::from(bit == 1));
            assert_eq!(got[2], bcnt0);
            assert_eq!(got[3], u32::from(bcnt0 != 0));
            assert_eq!(got[4], ff0);
            assert_eq!(u64::from(got[5]) | (u64::from(got[6]) << 32), rep);
            assert_eq!(got[7], qm);
            assert_eq!(got[8], 0);
            assert_eq!(got[9], u32::from(qm != 0));
            assert_eq!(got[10], u32::from(lit_bit == 1));
        }
    }
}

#[test]
fn mask_source_bitcmp64_bcnt0_ff0_and_quadmask_in_wave64() {
    // Lane 0 and lane 4 set in VCC -> mask = 0x11.
    // v_cmp_eq_u32 vcc, 0, v0; v_cmp_eq_u32 s[4:5], 4, v0; s_or_b64 vcc, vcc, s[4:5]
    let mut w = vec![
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xD4C2_0004,
        0x0002_0084,             // VOP3 v_cmp_eq_u32 s[4:5], 4, v0
        sop2(0x11, 106, 106, 4), // s_or_b64 vcc, vcc, s[4:5]
        sop1(0x0e, 6, 106),      // s_bcnt0_i32_b64 s6, vcc (62 zeros)
        sop1(0x12, 7, 106),      // s_ff0_i32_b64 s7, vcc (bit 1)
        sop1(0x2d, 8, 106),      // s_quadmask_b64 s[8:9], vcc (quads 0 and 1 -> 0b11 = 3)
        sopc(0x0f, 106, 0x84),   // s_bitcmp1_b64 vcc, 4 -> SCC = 1
        sop2(0x0a, 10, 0x81, 0x80),
        sopc(0x0e, 106, 0x81), // s_bitcmp0_b64 vcc, 1 -> SCC = 1
        sop2(0x0a, 11, 0x81, 0x80),
    ];
    w.extend(store_sgpr(6, 0));
    w.extend(store_sgpr(7, 1));
    w.extend(store_sgpr(8, 2));
    w.extend(store_sgpr(10, 3));
    w.extend(store_sgpr(11, 4));
    w.push(S_ENDPGM);

    let program = build(&w, true);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [64, 1, 1]).expect("emit");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        64,
        &mut mem,
    );
    assert_eq!(mem[&OUT], 62, "bcnt0");
    assert_eq!(mem[&(OUT + 4)], 1, "ff0");
    assert_eq!(mem[&(OUT + 8)], 3, "quadmask");
    assert_eq!(mem[&(OUT + 12)], 1, "bitcmp1");
    assert_eq!(mem[&(OUT + 16)], 1, "bitcmp0");

    // A compare of 32 lanes writes the low half only: a count over 64 bits has no answer.
    let program = build(&w, false);
    let refused = emit_compute(&program, &thread_id_io(&program), 2, [32, 1, 1])
        .expect_err("the high half was never written");
    assert!(
        format!("{refused:?}").contains("unlaunched mask bits"),
        "{refused:?}"
    );
}

#[test]
fn bitcmp64_and_quadmask_of_an_integer_low_and_a_mask_high_dword_in_wave32() {
    // Only the ballot of the high dword needs a declaration here: nothing else in the program
    // asks for one. Lane 4 is set in s3, so bit 36 of the pair and bit 9 of its quads.
    for (bit, name) in [(0x0fu32, "bitcmp1"), (0x0e, "bitcmp0")] {
        let mut w = vec![
            0xD4C2_0003,
            0x0002_0084,             // v_cmp_eq_u32 s3, 4, v0
            sop1(0x03, 2, 0x80),     // s_mov_b32 s2, 0
            sopc(bit, 2, 0x80 + 36), // s_bitcmp{1,0}_b64 s[2:3], 36
            sop2(0x0a, 10, 0x81, 0x80),
        ];
        w.extend(store_sgpr(10, 0));
        w.push(S_ENDPGM);
        let program = build(&w, false);
        let module =
            emit_compute(&program, &thread_id_io(&program), 2, [32, 1, 1]).expect("emit bitcmp");
        let mut mem = std::collections::BTreeMap::new();
        let push = [OUT as u32, (OUT >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 32, &mut mem);
        assert_eq!(mem[&OUT], u32::from(name == "bitcmp1"), "{name}");
    }
    let mut w = vec![
        0xD4C2_0003,
        0x0002_0084,         // v_cmp_eq_u32 s3, 4, v0
        sop1(0x03, 2, 0x80), // s_mov_b32 s2, 0
        sop1(0x2d, 8, 2),    // s_quadmask_b64 s[8:9], s[2:3]
    ];
    w.extend(store_sgpr(8, 0));
    w.push(S_ENDPGM);
    let program = build(&w, false);
    let module =
        emit_compute(&program, &thread_id_io(&program), 2, [32, 1, 1]).expect("emit quadmask");
    let mut mem = std::collections::BTreeMap::new();
    let push = [OUT as u32, (OUT >> 32) as u32];
    eval_spirv_wave(&module.words, &push, 32, &mut mem);
    assert_eq!(mem[&OUT], 1 << 9, "quadmask");
}
