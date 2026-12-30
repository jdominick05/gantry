//! 32-bit scalar ALU additions: `s_pack_{ll,lh,hh}_b32_b16`,
//! `s_sext_i32_{i8,i16}`, `s_cmov_b32`, `s_cmov_b64`, `s_cmovk_i32`,
//! `s_absdiff_i32`, `s_bcnt0_i32_b32`, `s_ff0_i32_b32`, `s_flbit_i32`, and
//! `s_quadmask_b32`.
use super::*;

const OUT: u64 = 0x0000_0001_0000_5000;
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

const fn sopk(op: u32, sdst: u32, imm: i16) -> u32 {
    0xB000_0000 | op << 23 | sdst << 16 | (imm as u16 as u32)
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

fn store_sgpr(sgpr: u32, slot: u32) -> Vec<u32> {
    vec![
        vop1(1, 10, 0x80),
        vop1(1, 11, sgpr),
        0xDC70_8000 | (4 * slot),
        11 << 8 | 10,
    ]
}

fn store_scc(slot: u32) -> Vec<u32> {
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
fn s_pack_b16_and_s_sext_i32_match_isa() {
    let mut w = vec![
        sop2(0x32, 4, 2, 3), // s_pack_ll_b32_b16
        sop2(0x33, 5, 2, 3), // s_pack_lh_b32_b16
        sop2(0x34, 6, 2, 3), // s_pack_hh_b32_b16
        sop1(0x19, 7, 2),    // s_sext_i32_i8
        sop1(0x1a, 8, 2),    // s_sext_i32_i16
    ];
    for (slot, r) in (0..).zip(4..=8) {
        w.extend(store_sgpr(r, slot));
    }
    w.push(S_ENDPGM);

    for wave64 in [false, true] {
        let module = emit_w("s_pack_sext", &w, wave64, 4);
        for (a, b) in [
            (0x1234_5678u32, 0x9ABC_DEF0u32),
            (0x0000_8080, 0xFFFF_0001),
            (0xFFFF_7F7F, 0x0000_FFFF),
        ] {
            let got = run(&module, &[a, b], 5);
            assert_eq!(
                got,
                [
                    (a & 0xFFFF) | ((b & 0xFFFF) << 16),
                    (a & 0xFFFF) | (b & 0xFFFF_0000),
                    (a >> 16) | (b & 0xFFFF_0000),
                    i32::from(a as i8) as u32,
                    i32::from(a as i16) as u32,
                ]
            );
        }
    }
}

#[test]
fn s_cmov_b32_b64_and_s_cmovk_i32_preserve_when_scc_false_and_overwrite_when_true() {
    // s2 = cond (non-zero => SCC=1), s[4:5] = src64, s[6:7] = old64.
    let mut w = vec![
        sop1(0x04, 8, 6),       // s_mov_b64 s[8:9], s[6:7]
        sop1(0x03, 10, 6),      // s_mov_b32 s10, s6
        sop1(0x03, 11, 7),      // s_mov_b32 s11, s7
        sopc(0x07, 2, 0x80),    // s_cmp_lg_u32 s2, 0
        sop1(0x05, 10, 4),      // s_cmov_b32 s10, s4
        sop1(0x06, 8, 4),       // s_cmov_b64 s[8:9], s[4:5]
        sopk(0x02, 11, -12345), // s_cmovk_i32 s11, -12345
    ];
    w.extend(store_sgpr(10, 0));
    w.extend(store_sgpr(8, 1));
    w.extend(store_sgpr(9, 2));
    w.extend(store_sgpr(11, 3));
    w.push(S_ENDPGM);

    for wave64 in [false, true] {
        let module = emit_w("s_cmov", &w, wave64, 8);
        let args_f = [0, 0, 0xAAAA_BBBB, 0xCCCC_DDDD, 0x1111_2222, 0x3333_4444];
        let args_t = [1, 0, 0xAAAA_BBBB, 0xCCCC_DDDD, 0x1111_2222, 0x3333_4444];
        assert_eq!(
            run(&module, &args_f, 4),
            [0x1111_2222, 0x1111_2222, 0x3333_4444, 0x3333_4444]
        );
        assert_eq!(
            run(&module, &args_t, 4),
            [0xAAAA_BBBB, 0xAAAA_BBBB, 0xCCCC_DDDD, (-12345i32) as u32]
        );
    }

    // Wave-mask pair s_cmov_b64 on vcc: when SCC=1 replace vcc with exec (all active).
    let mw = [
        0x7D84_0080,          // v_cmp_eq_u32 vcc, 0, v0 (lane 0 only)
        sopc(0x07, 2, 0x80),  // s_cmp_lg_u32 s2, 0
        sop1(0x06, 106, 126), // s_cmov_b64 vcc, exec
        0xD400_0000 | 0x101 << 16 | 4,
        106 << 18 | 0x81 << 9 | 0x80, // v_cndmask_b32 v4, 0, 1, vcc
        0x3406_0082,                  // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000,
        4 << 8 | 3,
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let program = build(&mw, wave64);
        let module = emit_compute(&program, &thread_id_io(&program), 3, [2, 1, 1]).expect("emit");
        let mut mem_f = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, 0],
            2,
            &mut mem_f,
        );
        assert_eq!((mem_f[&OUT], mem_f[&(OUT + 4)]), (1, 0));
        let mut mem_t = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, 1],
            2,
            &mut mem_t,
        );
        assert_eq!((mem_t[&OUT], mem_t[&(OUT + 4)]), (1, 1));
    }
}

#[test]
fn s_absdiff_bcnt0_ff0_flbit_i32_and_quadmask_b32() {
    let mut w = vec![
        sop2(0x2c, 4, 2, 3), // s_absdiff_i32 s4, s2, s3 + SCC
    ];
    w.extend(store_sgpr(4, 0));
    w.extend(store_scc(1));
    w.push(sop1(0x0d, 5, 2)); // s_bcnt0_i32_b32 s5, s2 + SCC
    w.extend(store_sgpr(5, 2));
    w.extend(store_scc(3));
    w.push(sop1(0x11, 6, 2)); // s_ff0_i32_b32 s6, s2
    w.extend(store_sgpr(6, 4));
    w.push(sop1(0x17, 7, 2)); // s_flbit_i32 s7, s2
    w.extend(store_sgpr(7, 5));
    w.push(sop1(0x2c, 8, 2)); // s_quadmask_b32 s8, s2 + SCC
    w.extend(store_sgpr(8, 6));
    w.extend(store_scc(7));
    w.push(S_ENDPGM);

    let cases: [(u32, u32, u32, u32, u32, u32, u32); 7] = [
        // (s2, s3, absdiff, bcnt0, ff0, flbit_i32, quadmask)
        (0, 0, 0, 32, 0, u32::MAX, 0),
        (u32::MAX, u32::MAX, 0, 0, u32::MAX, u32::MAX, 0xFF),
        (0x8000_0000, 0, 0x8000_0000, 31, 0, 1, 0x80), // wrapping abs(i32::MIN) == i32::MIN
        (0x7FFF_FFFF, 0x8000_0000, 1, 1, 31, 1, 0xFF), // wrapping (MAX - MIN) = -1 -> abs = 1
        (1, 10, 9, 31, 1, 31, 0x01),
        (0xFFFF_FFFE, 0, 2, 1, 0, 31, 0xFF),
        (0x4000_0000, 0x1000_0000, 0x3000_0000, 31, 0, 1, 0x80),
    ];
    for wave64 in [false, true] {
        let module = emit_w("scalar_32_ops", &w, wave64, 4);
        for (a, b, absd, bcnt0, ff0, flbit, qm) in cases {
            let got = run(&module, &[a, b], 8);
            assert_eq!(
                got,
                [
                    absd,
                    u32::from(absd != 0),
                    bcnt0,
                    u32::from(bcnt0 != 0),
                    ff0,
                    flbit,
                    qm,
                    u32::from(qm != 0),
                ],
                "wave64={wave64} a={a:#x} b={b:#x}"
            );
        }
    }
}

#[test]
fn s_quadmask_b32_and_bitscans_on_wave32_mask_source_and_exec_dst() {
    // Lane 0 and lane 4 active in vcc_lo (mask = 0x11) -> quadmask_b32 = 0b11 = 3.
    let mut w = vec![
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xD4C2_0004,
        0x0002_0084,             // VOP3 v_cmp_eq_u32 s4, 4, v0
        sop2(0x10, 106, 106, 4), // s_or_b32 vcc_lo, vcc_lo, s4
        sop1(0x0d, 6, 106),      // s_bcnt0_i32_b32 s6, vcc_lo -> 30
        sop1(0x11, 7, 106),      // s_ff0_i32_b32 s7, vcc_lo -> 1
        sop1(0x17, 8, 106),      // s_flbit_i32 s8, vcc_lo (0x11 -> 27 leading 0s)
        sop1(0x2c, 9, 106),      // s_quadmask_b32 s9, vcc_lo -> 3
        // Write exec_lo with s_quadmask_b32 and check live SCC = (3 != 0) = 1.
        sop1(0x2c, 126, 106),
        sop2(0x0a, 12, 0x81, 0x80),
        sop1(0x03, 126, 0xC1), // restore exec_lo = -1
    ];
    w.extend(store_sgpr(6, 0));
    w.extend(store_sgpr(7, 1));
    w.extend(store_sgpr(8, 2));
    w.extend(store_sgpr(9, 3));
    w.extend(store_sgpr(12, 4));
    w.push(S_ENDPGM);

    let program = build(&w, false);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [32, 1, 1]).expect("emit");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    assert_eq!(mem[&OUT], 30);
    assert_eq!(mem[&(OUT + 4)], 1);
    assert_eq!(mem[&(OUT + 8)], 27);
    assert_eq!(mem[&(OUT + 12)], 3);
    assert_eq!(mem[&(OUT + 16)], 1);
}
