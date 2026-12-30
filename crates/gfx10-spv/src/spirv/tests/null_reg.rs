//! Architectural `NULL` register (SGPR code 125) as source (always reads 0)
//! and as discarded destination (value discarded while live `SCC` updates still
//! execute), in both wave32 and wave64.
use super::*;

const OUT: u64 = 0x0000_0001_0000_9000;
const V: u32 = 256;
const NULL: u32 = 125;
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

const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32, opsel: u32) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | opsel << 11 | vdst,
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
fn null_as_source_reads_zero_across_32_16_64_f64_dot_and_mask_ops() {
    let mut w = vec![
        vop1(1, 1, 2), // v1 = s2
        vop1(1, 2, 3), // v2 = s3
        vop1(1, 3, 4), // v3 = s4
        // 0: s_add_u32 s6, s2, null -> s2
        sop2(0x00, 6, 2, NULL),
    ];
    w.extend(store_sgpr(6, 0));
    // 1: v_add_f32 v4, null, v1 -> v1 (0.0 + v1)
    w.push(vop2(0x03, 4, 1, NULL));
    w.extend(store(4, 1));
    // 2: v_add_f16 (VOP3 0x132) with opsel=1 (high half of NULL == 0) + v1.lo
    w.push(vop1(1, 5, 0x80));
    w.extend(vop3(0x132, 5, NULL, V + 1, 0, 1));
    w.extend(store(5, 2));
    // 3..4: v_ashrrev_i64 v[6:7], 0, null -> 0
    w.extend(vop3(0x301, 6, 0x80, NULL, 0, 0));
    w.extend(store(6, 3));
    w.extend(store(7, 4));
    // 5: v_cmp_eq_u64 vcc, null, null -> true (1)
    w.extend(vop3(0xe2, 106, NULL, NULL, 0, 0));
    w.extend(vop3(0x101, 8, 0x80, 0x81, 106, 0));
    w.extend(store(8, 5));
    // 6: s_bcnt0_i32_b64 s7, null -> 64
    w.push(sop1(0x0e, 7, NULL));
    w.extend(store_sgpr(7, 6));
    // 7: s_bitcmp0_b64 null, 33 -> SCC = 1
    w.push(sopc(0x0e, NULL, 0x80 + 33));
    w.extend(store_scc(7));
    // 8..9: v_add_f64 v[12:13], null, 2.0 -> 2.0
    w.extend(vop3(0x164, 12, NULL, 0xF4, 0, 0));
    w.extend(store(12, 8));
    w.extend(store(13, 9));
    // 10: v_cndmask_b32 v14, v1, v2, null -> selects v1 (mask bit = 0)
    w.extend(vop3(0x101, 14, V + 1, V + 2, NULL, 0));
    w.extend(store(14, 10));
    // 11..14: v_mqsad_u32_u8 v[16:19], null, 0, null -> all zeros
    w.extend(vop3(0x175, 16, NULL, 0x80, NULL, 0));
    for i in 0..4 {
        w.extend(store(16 + i, 11 + i));
    }
    w.push(S_ENDPGM);

    for wave64 in [false, true] {
        let module = emit_w("null_as_src", &w, wave64, 5);
        let got = run(&module, &[0x3C00, 0xDEAD_BEEF, 0], 15);
        let f64_out = u64::from(got[8]) | (u64::from(got[9]) << 32);
        assert_eq!(got[0], 0x3C00);
        assert_eq!(got[1], 0x3C00);
        assert_eq!(got[2], 0x3C00);
        assert_eq!((got[3], got[4]), (0, 0));
        assert_eq!(got[5], 1);
        assert_eq!(got[6], 64);
        assert_eq!(got[7], 1);
        assert_eq!(f64_out, 2.0f64.to_bits());
        assert_eq!(got[10], 0x3C00);
        assert_eq!(&got[11..15], &[0, 0, 0, 0]);
    }
}

#[test]
fn null_as_destination_discards_data_while_preserving_live_scc() {
    let mut w = vec![vop1(1, 1, 2)];
    // 0: s_and_b32 null, s2, s3 -> SCC = (s2 & s3) != 0
    w.push(sop2(0x0e, NULL, 2, 3));
    w.extend(store_scc(0));
    // 1: s_add_u32 null, s2, s3 -> SCC = unsigned carry
    w.push(sop2(0x00, NULL, 2, 3));
    w.extend(store_scc(1));
    // 2: s_addk_i32 null, 1 -> 0 + 1 never overflows -> SCC = 0
    w.push(sopk(0x0f, NULL, 1));
    w.extend(store_scc(2));
    // 3: s_bfe_u64 null, s[2:3], 0x0008_0020 (extract bits [39:32]) -> SCC = ((s3 & 0xFF) != 0)
    w.extend([sop2(0x29, NULL, 2, 0xFF), 0x0008_0020]);
    w.extend(store_scc(3));
    // 4: s_quadmask_b64 null, s[2:3] -> SCC = ((s2 | s3) != 0)
    w.push(sop1(0x2d, NULL, 2));
    w.extend(store_scc(4));
    // 5: s_and_b64 null, s[2:3], s[2:3] -> SCC = ((s2 | s3) != 0)
    w.push(sop2(0x0f, NULL, 2, 2));
    w.extend(store_scc(5));
    // 6: s_not_b64 null, s[2:3] -> SCC = ((~s2 | ~s3) != 0)
    w.push(sop1(0x08, NULL, 2));
    w.extend(store_scc(6));
    // Discarded destinations without SCC side effects:
    w.push(sop1(0x05, NULL, 2)); // s_cmov_b32 null, s2
    w.push(sop1(0x06, NULL, 2)); // s_cmov_b64 null, s[2:3]
    w.push(sopk(0x02, NULL, 7)); // s_cmovk_i32 null, 7
    w.push(sop2(0x0a, NULL, 2, 3)); // s_cselect_b32 null, s2, s3
    w.push(sop2(0x0b, NULL, 2, 2)); // s_cselect_b64 null, s[2:3], s[2:3]
    w.push(sop1(0x1d, NULL, 0x80)); // s_bitset1_b32 null, 0
    w.extend(vop3(0xc2, NULL, V + 1, 0x80, 0, 0)); // v_cmp_eq_u32 null, v1, 0
    w.extend(vop3(0x21, NULL, 0x80, 0xF2, 0, 0)); // v_cmp_lt_f64 null, 0.0, 1.0
    w.extend(vop3(0xe2, NULL, NULL, NULL, 0, 0)); // v_cmp_eq_u64 null, null, null
    w.push(vop1(0x02, NULL, V + 1)); // v_readfirstlane_b32 null, v1
    // Verify execution reached end cleanly by storing a sentinel.
    w.extend([vop1(1, 9, 0xFF), 0x1234_5678]);
    w.extend(store(9, 7));
    w.push(S_ENDPGM);

    for wave64 in [false, true] {
        let module = emit_w("null_as_dst", &w, wave64, 4);
        assert_eq!(
            run(&module, &[0xFFFF_FFFF, 0x0000_0001], 8),
            [1, 1, 0, 1, 1, 1, 1, 0x1234_5678],
            "wave64={wave64} carry & nonzero"
        );
        assert_eq!(
            run(&module, &[0, 0], 8),
            [0, 0, 0, 0, 0, 0, 1, 0x1234_5678],
            "wave64={wave64} zeros"
        );
        assert_eq!(
            run(&module, &[u32::MAX, u32::MAX], 8),
            [1, 1, 0, 1, 1, 1, 0, 0x1234_5678],
            "wave64={wave64} all ones"
        );
    }
}
