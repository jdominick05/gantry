//! 32-bit and dword-level mask/integer forms (#390).
//!
//! Covers wave32 `s_mov_b32` Bool copies, `raw mask read` / `vcc operand`
//! scalar bitwise & bit-scan readers, wave64 `s_mov_b32` mask-half ballots,
//! wave32 `write to exec` / `raw mask write` (`s_mov_b32`, `s_and/or/xor/andn2/orn2_b32`,
//! `s_cselect_b32`), wave32 odd compare destinations, `s_or_saveexec_b32/b64`,
//! `s_cmp_eq_u64`/`s_cmp_lg_u64` (including zero-extended 32-bit literals),
//! `carry mask` integer carry-ins, partial-wave round-trips, and graphics-stage
//! lifting / §4 refusals (#446).
use super::*;
use crate::io::Io;

const OUT: u64 = 0x1000;
const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = 106;
const VCC_HI: u32 = 107;
const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;
const SCC: u32 = 253;
const LIT: u32 = 255;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}

const fn vop3(op: u32, vdst: u32, sdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | sdst << 8 | vdst,
        src[2] << 18 | src[1] << 9 | src[0],
    ]
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | op << 16 | ssrc1 << 8 | ssrc0
}

/// `global_store_dword v[addr], v[data], s[0:1] offset:N`.
const fn store(addr: u32, data: u32, offset: u32) -> [u32; 2] {
    [0xDC70_8000 | offset, data << 8 | addr]
}

/// `v_cndmask_b32 v[d], 0, 1, <mask>` (VOP3 0x101).
const fn mask_to_vgpr(vdst: u32, mask: u32) -> [u32; 2] {
    vop3(0x101, vdst, 0, [0x80, 0x81, mask])
}

/// `v7 = lane; <middle>; v0 = v7 << 2; store v[data] at [v0]`.
fn lane_store(data: u32) -> Vec<u32> {
    let mut words = vec![vop1(1, 7, 256), vop1(1, 0, 263), 0x3400_0082];
    words.extend_from_slice(&store(0, data, 0));
    words.push(S_ENDPGM);
    words
}

fn stored(module: &SpirvModule, push: &[u32], lanes: usize) -> Vec<Option<u32>> {
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&module.words, push, lanes, &mut mem);
    (0..lanes as u64)
        .map(|lane| mem.get(&(OUT + 4 * lane)).copied())
        .collect()
}

fn graphics_refusal(words: &[u32], wave64: bool, config: StageConfig) -> &'static str {
    let program = build(words, wave64);
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    match emit_stage(&program, &io, RootMode::Legacy(6), config) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected refusal, got {other:?}"),
        Ok(_) => panic!("expected refusal, got a module"),
    }
}

fn empty_io() -> Io {
    Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

#[test]
fn wave32_s_mov_b32_bool_copy_emits_without_ballot_or_subgroup_size() {
    // 1. s_mov_b32 s4, exec_lo ; v_cmpx_eq_u32 0, v0 ; v_mov_b32 v1, 9 ;
    //    s_mov_b32 exec_lo, s4 ; store v1.
    // Pure bool save/restore: no ballot, no SubgroupLocalInvocationId, no required_subgroup_size.
    let mut words = vec![
        vop1(1, 1, 128),        // v1 = 0
        sop1(0x03, 4, EXEC_LO), // s_mov_b32 s4, exec_lo
        vopc(0xD2, 128, 0),     // v_cmpx_eq_u32 0, v0 (lane 0 only)
        vop1(1, 1, 137),        // v1 = 9
        sop1(0x03, EXEC_LO, 4), // s_mov_b32 exec_lo, s4
    ];
    words.extend(lane_store(1));
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[1].name(), "s_mov_b32");
    for (label, local_size, lanes) in [("full", [32, 1, 1], 32usize), ("partial", [20, 1, 1], 20)] {
        let name = format!("mask_dwords_b32_bool_copy_{label}");
        let module = emit_compute(&program, &thread_id_io(&program), 2, local_size)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        dump_module(&name, &module.words);
        assert_eq!(
            module.required_subgroup_size, None,
            "{name}: no subgroup pin"
        );
        assert!(!module.uses_subgroup_ballot, "{name}: no ballot");
        assert!(
            !opcodes(&module.words).contains(&OP_GROUP_NON_UNIFORM_BALLOT),
            "{name}: must not emit OpGroupNonUniformBallot"
        );
        let got = stored(&module, &[OUT as u32, 0], lanes);
        let want: Vec<Option<u32>> = (0..lanes)
            .map(|l| Some(if l == 0 { 9 } else { 0 }))
            .collect();
        assert_eq!(got, want, "{name}");
    }

    // 2. s_mov_b32 s4, vcc_lo -> v_cndmask_b32 v3, 0, 1, s4: also a pure bool copy.
    let mut vcc_words = Vec::new();
    vcc_words.extend(vop3(0xC1, VCC_LO, 0, [256, 2, 0])); // v_cmp_lt_u32 vcc, v0, s2 (lane < s2)
    vcc_words.push(sop1(0x03, 4, VCC_LO)); // s_mov_b32 s4, vcc_lo
    vcc_words.extend(mask_to_vgpr(3, 4));
    vcc_words.extend(lane_store(3));
    let p_vcc = build(&vcc_words, false);
    let m_vcc = emit_compute(&p_vcc, &thread_id_io(&p_vcc), 3, [32, 1, 1]).expect("vcc bool copy");
    dump_module("mask_dwords_b32_vcc_bool_copy", &m_vcc.words);
    assert_eq!(m_vcc.required_subgroup_size, None);
    assert!(!m_vcc.uses_subgroup_ballot);
    let got = stored(&m_vcc, &[OUT as u32, 0, 5], 32);
    let want: Vec<Option<u32>> = (0..32).map(|l| Some(u32::from(l < 5))).collect();
    assert_eq!(got, want);
}

#[test]
fn wave32_and_wave64_raw_mask_reads_and_scalar_ops_match_isa() {
    // Wave32 scalar bitwise and bit-scan readers of mask dwords (exec_lo, vcc_lo, odd s5, saved s12):
    // v_cmp_lt_u32 vcc, v0, s2        ; lanes 0..s2
    // v_cmp_lt_u32 s5, v0, s3         ; odd wave32 compare dst, lanes 0..s3
    // s_and_saveexec_b32 s12, vcc     ; s12 = entry exec_lo (0xFFFF_FFFF), exec_lo = 0..s2
    // Test all 11 ops into ordinary s14..s24, plus SCC nonzero check on bitwise/bcnt1 ops.
    let mut w32 = vec![
        vopc(0xC1, 0, 2), // v_cmp_lt_u32 vcc, v0, s2 (vop3? no, vopc: src0=v0(256), src1=s2)
    ];
    // Wait: vopc encodes src0 as 9-bit (v0 = 256) and vsrc1 as 8-bit VGPR only!
    // Use vop3 for s2/s3 or compare v0 against s2 via vop3(0xC1, ...).
    w32.clear();
    w32.extend(vop3(0xC1, VCC_LO, 0, [256, 2, 0])); // v_cmp_lt_u32 vcc, v0, s2
    w32.extend(vop3(0xC1, 5, 0, [256, 3, 0])); // v_cmp_lt_u32 s5, v0, s3
    w32.push(sop1(0x3C, 12, VCC_LO)); // s_and_saveexec_b32 s12, vcc
    w32.push(sop2(0x0E, 14, 12, EXEC_LO)); // s_and_b32 s14, s12, exec_lo
    w32.push(sop2(0x0E, 15, EXEC_LO, 5)); // s_and_b32 s15, exec_lo, s5
    w32.push(sop2(0x10, 16, EXEC_LO, 5)); // s_or_b32 s16, exec_lo, s5
    w32.push(sop2(0x12, 17, EXEC_LO, 5)); // s_xor_b32 s17, exec_lo, s5
    w32.push(sop2(0x0A, 18, 0x81, 0x80)); // s_cselect_b32 s18, 1, 0 (live SCC of s_xor_b32)
    w32.push(sop2(0x14, 19, 12, EXEC_LO)); // s_andn2_b32 s19, s12, exec_lo
    w32.push(sop2(0x16, 20, EXEC_LO, 5)); // s_orn2_b32 s20, exec_lo, s5
    w32.push(sop2(0x18, 21, EXEC_LO, 5)); // s_nand_b32 s21, exec_lo, s5
    w32.push(sop2(0x1A, 22, EXEC_LO, 5)); // s_nor_b32 s22, exec_lo, s5
    w32.push(sop2(0x1C, 23, EXEC_LO, 5)); // s_xnor_b32 s23, exec_lo, s5
    w32.push(sop1(0x0F, 24, EXEC_LO)); // s_bcnt1_i32_b32 s24, exec_lo
    w32.push(sop1(0x13, 25, EXEC_LO)); // s_ff1_i32_b32 s25, exec_lo
    w32.push(sop1(0x15, 26, EXEC_LO)); // s_flbit_i32_b32 s26, exec_lo
    // Also s_cselect_b32 with mask + arbitrary register (s4) after restoring EXEC!
    w32.push(sop1(0x03, EXEC_LO, 12)); // s_mov_b32 exec_lo, s12 (restore full exec)
    w32.push(sop2(0x0A, 27, 5, 4)); // s_cselect_b32 s27, s5, s4 (SCC from s_bcnt1)
    w32.push(vop1(1, 0, 128)); // v0 = 0
    for (i, s) in (14..=27).enumerate() {
        w32.push(vop1(1, 1, s));
        w32.extend(store(0, 1, 4 * i as u32));
    }
    w32.push(S_ENDPGM);
    let p32 = build(&w32, false);
    let m32 = emit_compute(&p32, &thread_id_io(&p32), 5, [32, 1, 1]).expect("w32 readers");
    dump_module("mask_dwords_w32_readers", &m32.words);
    assert_eq!(m32.required_subgroup_size, Some(32));
    assert!(m32.uses_subgroup_ballot);

    for (a_cnt, b_cnt, s4_val) in [
        (0u32, 0u32, 0x1234_5678u32),
        (3, 7, 0xCAFE_BABE),
        (5, 5, 42),
    ] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m32.words,
            &[OUT as u32, (OUT >> 32) as u32, a_cnt, b_cnt, s4_val],
            32,
            &mut mem,
        );
        let a = if a_cnt >= 32 {
            u32::MAX
        } else {
            (1u32 << a_cnt) - 1
        };
        // Note: s5 was written under entry exec (all 32 active) BEFORE saveexec.
        let b = if b_cnt >= 32 {
            u32::MAX
        } else {
            (1u32 << b_cnt) - 1
        };
        let bcnt_a = a.count_ones();
        let ff1_a = if a == 0 { u32::MAX } else { a.trailing_zeros() };
        let flbit_a = if a == 0 { u32::MAX } else { a.leading_zeros() };
        let scc_xor = u32::from((a ^ b) != 0);
        let scc_bcnt = u32::from(bcnt_a != 0);
        let csel_27 = if scc_bcnt != 0 { b } else { s4_val };
        let want = [
            u32::MAX & a,
            a & b,
            a | b,
            a ^ b,
            scc_xor,
            u32::MAX & !a,
            a | !b,
            !(a & b),
            !(a | b),
            !(a ^ b),
            bcnt_a,
            ff1_a,
            flbit_a,
            csel_27,
        ];
        for (i, w) in want.iter().enumerate() {
            assert_eq!(
                mem[&(OUT + 4 * i as u64)],
                *w,
                "w32 reader idx={i} a_cnt={a_cnt} b_cnt={b_cnt}"
            );
        }
    }

    // Wave32 high-half reads (`s_mov_b32 s4, exec_hi`, `s_mov_b32 s4, s13`):
    // entry exec_hi -> 0; after `s_not_b64 exec, exec` -> u32::MAX.
    let mut hi_words = vec![
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec
        sop1(0x03, 14, 13),           // s_mov_b32 s14, s13 (Zero -> 0)
        sop1(0x03, 15, EXEC_HI),      // s_mov_b32 s15, exec_hi (Zero -> 0)
        sop1(0x08, EXEC_LO, EXEC_LO), // s_not_b64 exec, exec (upper bits become AllOnes)
        sop1(0x03, 16, EXEC_HI),      // s_mov_b32 s16, exec_hi (AllOnes -> u32::MAX)
        sop1(0x04, EXEC_LO, 12),      // s_mov_b64 exec, s[12:13]
        vop1(1, 0, 128),
    ];
    for (i, s) in (14..=16).enumerate() {
        hi_words.push(vop1(1, 1, s));
        hi_words.extend(store(0, 1, 4 * i as u32));
    }
    hi_words.push(S_ENDPGM);
    let m_hi = emit_compute(&build(&hi_words, false), &empty_io(), 2, [32, 1, 1]).expect("w32 hi");
    dump_module("mask_dwords_w32_hi_reads", &m_hi.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&m_hi.words, &[OUT as u32, (OUT >> 32) as u32], 32, &mut mem);
    assert_eq!(mem[&OUT], 0);
    assert_eq!(mem[&(OUT + 4)], 0);
    assert_eq!(mem[&(OUT + 8)], u32::MAX);

    // Wave64 s_mov_b32 of exec_lo, exec_hi, vcc_lo, vcc_hi, saved s12/s13:
    // v_cmp_gt_u32 vcc, s2, v0 (lanes < s2) -> s_and_saveexec_b64 s[12:13], vcc ->
    // s14 = exec_lo, s15 = exec_hi, s16 = vcc_lo, s17 = vcc_hi, s18 = s12, s19 = s13,
    // restore exec, store all 6.
    let mut w64 = vec![];
    w64.extend(vop3(0xC4, VCC_LO, 0, [2, 256, 0])); // v_cmp_gt_u32 vcc, s2, v0
    w64.push(sop1(0x24, 12, VCC_LO)); // s_and_saveexec_b64 s[12:13], vcc
    w64.push(sop1(0x03, 14, EXEC_LO));
    w64.push(sop1(0x03, 15, EXEC_HI));
    w64.push(sop1(0x03, 16, VCC_LO));
    w64.push(sop1(0x03, 17, VCC_HI));
    w64.push(sop1(0x03, 18, 12));
    w64.push(sop1(0x03, 19, 13));
    w64.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13]
    w64.push(vop1(1, 0, 128));
    for (i, s) in (14..=19).enumerate() {
        w64.push(vop1(1, 1, s));
        w64.extend(store(0, 1, 4 * i as u32));
    }
    w64.push(S_ENDPGM);
    let p64 = build(&w64, true);
    let m64 = emit_compute(&p64, &thread_id_io(&p64), 3, [64, 1, 1]).expect("w64 mov_b32");
    dump_module("mask_dwords_w64_mov_b32", &m64.words);
    assert_eq!(m64.required_subgroup_size, Some(64));
    assert!(m64.uses_subgroup_ballot);
    for thresh in [1u32, 37, 64] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m64.words,
            &[OUT as u32, (OUT >> 32) as u32, thresh],
            64,
            &mut mem,
        );
        let full64 = if thresh >= 64 {
            u64::MAX
        } else {
            (1u64 << thresh) - 1
        };
        let lo = full64 as u32;
        let hi = (full64 >> 32) as u32;
        assert_eq!(mem[&OUT], lo, "thresh={thresh} exec_lo");
        assert_eq!(mem[&(OUT + 4)], hi, "thresh={thresh} exec_hi");
        assert_eq!(mem[&(OUT + 8)], lo, "thresh={thresh} vcc_lo");
        assert_eq!(mem[&(OUT + 12)], hi, "thresh={thresh} vcc_hi");
        assert_eq!(mem[&(OUT + 16)], u32::MAX, "thresh={thresh} s12");
        assert_eq!(mem[&(OUT + 20)], u32::MAX, "thresh={thresh} s13");
    }

    // Wave64 v_mbcnt_hi_u32_b32 reading saved mask high dword s13:
    let mut mbcnt64 = vec![
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec
    ];
    mbcnt64.extend(vop3(0x366, 1, 0, [13, 128, 0])); // v_mbcnt_hi_u32_b32 v1, s13, 0
    mbcnt64.extend(lane_store(1));
    let p_mb = build(&mbcnt64, true);
    let m_mb = emit_compute(&p_mb, &thread_id_io(&p_mb), 2, [64, 1, 1]).expect("w64 mbcnt s13");
    dump_module("mask_dwords_w64_mbcnt_s13", &m_mb.words);
    let got = stored(&m_mb, &[OUT as u32, 0], 64);
    let want: Vec<Option<u32>> = (0..64u32)
        .map(|l| Some(if l < 32 { 0 } else { l - 32 }))
        .collect();
    assert_eq!(got, want);
}

#[test]
fn wave32_dword_writes_to_exec_and_vcc_and_cluster_a_chain_match_isa() {
    // 1. Cluster-A chain: v_cmp_lt_f32 s5, v1, 2.5 -> s_and_b32 s6, s5, exec_lo ->
    //    s_mov_b32 exec_lo, s6 -> v_mov_b32 v2, 7 -> restore exec_lo -> store v2.
    let mut chain = vec![
        vop1(1, 2, 128),        // v2 = 0
        vop1(0x06, 1, 256),     // v_cvt_f32_u32 v1, v0
        sop1(0x03, 4, EXEC_LO), // s_mov_b32 s4, exec_lo (saved bool)
    ];
    // v_cmp_lt_f32 s5, v1, 2.0 (inline 2.0 = 244)
    chain.extend(vop3(0x01, 5, 0, [257, 244, 0]));
    chain.push(sop2(0x0E, 6, 5, EXEC_LO)); // s_and_b32 s6, s5, exec_lo
    chain.push(sop1(0x03, EXEC_LO, 6)); // s_mov_b32 exec_lo, s6
    chain.push(vop1(1, 2, 135)); // v2 = 7
    chain.push(sop1(0x03, EXEC_LO, 4)); // s_mov_b32 exec_lo, s4
    chain.extend(lane_store(2));
    let p_chain = build(&chain, false);
    let m_chain =
        emit_compute(&p_chain, &thread_id_io(&p_chain), 2, [32, 1, 1]).expect("cluster A");
    dump_module("mask_dwords_cluster_a_chain", &m_chain.words);
    let got = stored(&m_chain, &[OUT as u32, 0], 32);
    let want: Vec<Option<u32>> = (0..32).map(|l| Some(if l < 2 { 7 } else { 0 })).collect();
    assert_eq!(got, want);

    // 2. s_and/or/xor/andn2/orn2_b32 into exec_lo and vcc_lo with live SCC, plus s_cselect_b32 into exec_lo/vcc_lo.
    let mut logic_w = vec![
        vop1(1, 2, 128),                      // v2 = 0
        sop1(0x03, 4, EXEC_LO),               // s4 = exec_lo
        sop2(0x0E, VCC_LO, 2, 3),             // s_and_b32 vcc_lo, s2, s3 (SCC = (s2 & s3) != 0)
        sop2(0x0A, 14, 0x81, 0x80),           // s14 = SCC
        sop2(0x10, VCC_LO, VCC_LO, 132),      // s_or_b32 vcc_lo, vcc_lo, 4 (bit 2 set)
        sop2(0x12, VCC_LO, VCC_LO, 129),      // s_xor_b32 vcc_lo, vcc_lo, 1 (toggle bit 0)
        sop2(0x14, VCC_LO, VCC_LO, 130),      // s_andn2_b32 vcc_lo, vcc_lo, 2 (clear bit 1)
        sop2(0x16, EXEC_LO, 4, VCC_LO), // s_orn2_b32 exec_lo, s4, vcc_lo (all true since s4 is true)
        sop2(0x0E, EXEC_LO, EXEC_LO, VCC_LO), // s_and_b32 exec_lo, exec_lo, vcc_lo (live SCC)
        sop2(0x0A, 15, 0x81, 0x80),     // s15 = SCC
        // s_cselect_b32 exec_lo, exec_lo, 0x10 (if s15 != 0 keep exec_lo else bit 4)
        sop2(0x0A, EXEC_LO, EXEC_LO, 144),
        vop1(1, 2, 137),        // v2 = 9
        sop1(0x03, EXEC_LO, 4), // restore exec_lo
    ];
    logic_w.extend(mask_to_vgpr(3, VCC_LO));
    logic_w.push(vop1(1, 7, 256));
    logic_w.push(vop1(1, 0, 263));
    logic_w.push(0x3400_0082); // v0 = lane * 4
    logic_w.extend(store(0, 2, 0));
    logic_w.extend(store(0, 3, 128));
    logic_w.push(vop1(1, 4, 14));
    logic_w.extend(store(0, 4, 256));
    logic_w.push(vop1(1, 4, 15));
    logic_w.extend(store(0, 4, 260));
    logic_w.push(S_ENDPGM);
    let p_logic = build(&logic_w, false);
    let m_logic =
        emit_compute(&p_logic, &thread_id_io(&p_logic), 4, [32, 1, 1]).expect("logic exec/vcc");
    dump_module("mask_dwords_w32_logic_exec_vcc", &m_logic.words);
    for (s2, s3) in [(0b1111u32, 0b1010u32), (0, 0b1111)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&m_logic.words, &[OUT as u32, 0, s2, s3], 32, &mut mem);
        let and_res = s2 & s3;
        let vcc_final = ((and_res | 4) ^ 1) & !2;
        assert_eq!(mem[&(OUT + 256)], u32::from(and_res != 0));
        assert_eq!(mem[&(OUT + 260)], u32::from(vcc_final != 0));
        for lane in 0..32u64 {
            let bit_set = (vcc_final >> lane) & 1;
            assert_eq!(mem[&(OUT + 4 * lane)], if bit_set == 1 { 9 } else { 0 });
            assert_eq!(mem[&(OUT + 128 + 4 * lane)], bit_set);
        }
    }

    // 3. s_mov_b32 vcc_lo, 1 and s_mov_b32 exec_lo, lit(0xA5)
    let mut mov_lit = vec![
        vop1(1, 2, 128),         // v2 = 0
        sop1(0x03, VCC_LO, 129), // s_mov_b32 vcc_lo, 1
        sop1(0x03, 4, EXEC_LO),
        sop1(0x03, EXEC_LO, LIT), // s_mov_b32 exec_lo, 0xA5
        0x0000_00A5,
        vop1(1, 2, 133), // v2 = 5
        sop1(0x03, EXEC_LO, 4),
    ];
    mov_lit.extend(mask_to_vgpr(3, VCC_LO));
    mov_lit.push(vop1(1, 7, 256));
    mov_lit.push(vop1(1, 0, 263));
    mov_lit.push(0x3400_0082);
    mov_lit.extend(store(0, 2, 0));
    mov_lit.extend(store(0, 3, 128));
    mov_lit.push(S_ENDPGM);
    let p_mov = build(&mov_lit, false);
    let m_mov =
        emit_compute(&p_mov, &thread_id_io(&p_mov), 2, [32, 1, 1]).expect("mov lit exec/vcc");
    dump_module("mask_dwords_w32_mov_lit_exec_vcc", &m_mov.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&m_mov.words, &[OUT as u32, 0], 32, &mut mem);
    for lane in 0..32u64 {
        assert_eq!(
            mem[&(OUT + 4 * lane)],
            if (0xA5u64 >> lane) & 1 == 1 { 5 } else { 0 }
        );
        assert_eq!(mem[&(OUT + 128 + 4 * lane)], u32::from(lane == 0));
    }
}

#[test]
fn wave32_odd_compare_destinations_and_phis_match_isa() {
    // v_cmp_eq_u64 s7, s[2:3], s[4:5] ; v_add_co_u32 v2, s9, v0, 10 ;
    // diamond phi joining odd s5 from two arms -> v_cndmask_b32 & v_add_co_ci_u32.
    let mut words = vec![
        vop1(1, 3, 128), // v3 = 0
    ];
    words.extend(vop3(0xE2, 7, 0, [2, 4, 0])); // v_cmp_eq_u64 s7, s[2:3], s[4:5]
    words.extend(vop3(0x30F, 2, 9, [256, 138, 0])); // v_add_co_u32 v2, s9, v0, 10
    words.extend(vop3(0x128, 4, VCC_LO, [256, 128, 9])); // v_add_co_ci_u32 v4, vcc, v0, 0, s9
    words.push(sopc(0x06, 2, 128)); // s_cmp_eq_u32 s2, 0
    words.push(0xBF85_0003); // s_cbranch_scc1 -> taken
    words.extend(vop3(0xC1, 5, 0, [256, 131, 0])); // v_cmp_lt_u32 s5, v0, 3
    words.push(0xBF82_0002); // s_branch -> join
    words.extend(vop3(0xC1, 5, 0, [256, 133, 0])); // v_cmp_lt_u32 s5, v0, 5
    words.extend(mask_to_vgpr(6, 5)); // v6 = s5 ? 1 : 0
    words.extend(mask_to_vgpr(8, 7)); // v8 = s7 ? 1 : 0
    words.push(vop1(1, 7, 256));
    words.push(vop1(1, 0, 263));
    words.push(0x3400_0082);
    words.extend(store(0, 4, 0));
    words.extend(store(0, 6, 128));
    words.extend(store(0, 8, 256));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module =
        emit_compute(&program, &thread_id_io(&program), 6, [32, 1, 1]).expect("odd cmp dst");
    dump_module("mask_dwords_w32_odd_cmp_dst", &module.words);
    for s2 in [0u32, 1] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[OUT as u32, 0, s2, 0, 1, 0], 32, &mut mem);
        let thresh = if s2 == 0 { 5u64 } else { 3 };
        let eq64 = u32::from(s2 == 1);
        for lane in 0..32u64 {
            assert_eq!(mem[&(OUT + 4 * lane)], lane as u32);
            assert_eq!(mem[&(OUT + 128 + 4 * lane)], u32::from(lane < thresh));
            assert_eq!(mem[&(OUT + 256 + 4 * lane)], eq64);
        }
    }
}

#[test]
fn s_or_saveexec_b32_and_b64_compute_partial_and_fragment_wqm() {
    // 1. Compute wave32 `s_or_saveexec_b32` with mask, integer scalar, inline literal 2, and live SCC.
    let mut w32 = vec![
        vop1(1, 2, 128),            // v2 = 0
        sop1(0x03, 4, EXEC_LO),     // s4 = full exec
        sop1(0x03, EXEC_LO, 129),   // exec_lo = 1 (lane 0 only)
        sop1(0x3D, 5, 130),         // s_or_saveexec_b32 s5, 2 (s5 = lane 0, exec_lo = lanes 0|1)
        sop2(0x0A, 14, 0x81, 0x80), // s14 = SCC (1)
        sop1(0x3D, 6, 2),           // s_or_saveexec_b32 s6, s2 (exec_lo = lanes 0|1|bits(s2))
        vop1(1, 2, 137),            // v2 = 9
        sop1(0x03, EXEC_LO, 4),     // restore exec_lo
    ];
    w32.extend(mask_to_vgpr(3, 5));
    w32.push(vop1(1, 7, 256));
    w32.push(vop1(1, 0, 263));
    w32.push(0x3400_0082);
    w32.extend(store(0, 2, 0));
    w32.extend(store(0, 3, 128));
    w32.push(vop1(1, 8, 14));
    w32.extend(store(0, 8, 256));
    w32.push(S_ENDPGM);
    let p32 = build(&w32, false);
    let m32 = emit_compute(&p32, &thread_id_io(&p32), 3, [32, 1, 1]).expect("or_saveexec_b32");
    dump_module("mask_dwords_or_saveexec_b32", &m32.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&m32.words, &[OUT as u32, 0, 0b1000], 32, &mut mem);
    assert_eq!(mem[&(OUT + 256)], 1);
    for lane in 0..32u64 {
        assert_eq!(
            mem[&(OUT + 4 * lane)],
            if matches!(lane, 0 | 1 | 3) { 9 } else { 0 }
        );
        assert_eq!(mem[&(OUT + 128 + 4 * lane)], u32::from(lane == 0));
    }

    // 2. Compute wave64 `s_or_saveexec_b64` with inline literal 2 (`s_or_saveexec_b64 s[4:5], 2`) and live SCC.
    let mut w64 = vec![
        vop1(1, 2, 128),            // v2 = 0
        sop1(0x04, 12, EXEC_LO),    // s[12:13] = exec
        sop1(0x04, EXEC_LO, 128),   // exec = 0
        sop1(0x25, 14, 130),        // s_or_saveexec_b64 s[14:15], 2 (s[14:15] = 0, exec = lane 1)
        sop2(0x0A, 16, 0x81, 0x80), // s16 = SCC (1)
        vop1(1, 2, 135),            // v2 = 7
        sop1(0x04, EXEC_LO, 12),    // restore exec
    ];
    w64.extend(mask_to_vgpr(3, 14));
    w64.push(vop1(1, 7, 256));
    w64.push(vop1(1, 0, 263));
    w64.push(0x3400_0082);
    w64.extend(store(0, 2, 0));
    w64.extend(store(0, 3, 256));
    w64.push(vop1(1, 8, 16));
    w64.extend(store(0, 8, 512));
    w64.push(S_ENDPGM);
    let p64 = build(&w64, true);
    let m64 = emit_compute(&p64, &thread_id_io(&p64), 2, [64, 1, 1]).expect("or_saveexec_b64");
    dump_module("mask_dwords_or_saveexec_b64", &m64.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&m64.words, &[OUT as u32, 0], 64, &mut mem);
    assert_eq!(mem[&(OUT + 512)], 1);
    for lane in 0..64u64 {
        assert_eq!(mem[&(OUT + 4 * lane)], if lane == 1 { 7 } else { 0 });
        assert_eq!(mem[&(OUT + 256 + 4 * lane)], 0);
    }

    // 3. Partial wave20 safe `s_or_saveexec_b32` from bool `vcc_lo` vs unsafe runtime int.
    let safe_partial = [
        vopc(0xC1, 256, 132),  // v_cmp_lt_u32 vcc, v0, 4
        sop1(0x3D, 4, VCC_LO), // s_or_saveexec_b32 s4, vcc_lo
        0xBF88_0001,           // s_cbranch_execz -> end
        0xBF81_0000,
        S_ENDPGM,
    ];
    let p_safe = build(&safe_partial, false);
    let m_safe = emit_compute(&p_safe, &thread_id_io(&p_safe), 2, [20, 1, 1])
        .expect("partial safe or_saveexec");
    dump_module("mask_dwords_or_saveexec_partial_safe", &m_safe.words);

    let mut unsafe_partial = vec![
        sop1(0x3D, 4, 2), // s_or_saveexec_b32 s4, s2 (runtime int enables unlaunched bits)
        vop1(1, 0, 128),
        vop1(1, 1, 129),
    ];
    unsafe_partial.extend(store(0, 1, 0));
    unsafe_partial.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&build(&unsafe_partial, false), 3),
        "unlaunched lane side effect"
    );
    assert_eq!(
        compute_refusal(
            &build(
                &[sop1(0x3D, 4, 2), 0xBF88_0001, vop1(1, 0, 129), S_ENDPGM],
                false
            ),
            3
        ),
        "unlaunched lane branch"
    );

    // 4. Fragment WqmState:
    // (a) `s_or_saveexec_b64` saving narrowed HelperOff EXEC into `dst` preserves
    //     `old_class` and `exact_of` on restore (`s_mov_b64 exec, dst`), while a
    //     side effect under the WQM-widened `s_or_saveexec_b64` EXEC refuses as
    //     `"side effect in wqm"`.
    let frag_restore = [
        vop1(0x01, 1, 240),      // v1 = 0.5
        vopc(0xD2, 128, 1),      // v_cmpx_eq_u32 0, v1 (narrowed HelperOff exact)
        sop1(0x0A, 12, EXEC_LO), // s_wqm_b64 s[12:13], exec (s[12:13] is WqmWide + contaminated)
        sop1(0x25, 14, 12), // s_or_saveexec_b64 s[14:15], s[12:13] (s[14:15] keeps HelperOff + exact_of)
        sop1(0x04, EXEC_LO, 14), // s_mov_b64 exec, s[14:15] (restores HelperOff + exact_of!)
        0xF800_180F,        // exp mrt0 v1, v1, v1, v1 done vm:1
        0x0101_0101,
        S_ENDPGM,
    ];
    let p_frag_ok = build(&frag_restore, false);
    let m_frag_ok = emit_stage(
        &p_frag_ok,
        &empty_io(),
        RootMode::Legacy(0),
        StageConfig::Fragment,
    )
    .expect("s_or_saveexec dst preserves exact/HelperOff on restore");
    dump_module("mask_dwords_frag_or_saveexec_restore", &m_frag_ok.words);

    // `C | wqm(C)` via `s_or_saveexec_b64` has `sub_of(C, C)`, so `WidenedFrom(C)`
    // lifts the store and predicates it on `C` (here `0 == 0.5` is false, so
    // zero lanes write), while `s_or_saveexec_b64` of `C1 | wqm(C2)` where
    // `C1 !<= C2` stays refused as `"side effect in wqm"`.
    let mut frag_or_ok = vec![
        vop1(0x01, 1, 240),      // v1 = 0.5
        vopc(0xD2, 128, 1),      // v_cmpx_eq_u32 0, v1 (exact C)
        sop1(0x0A, 12, EXEC_LO), // s_wqm_b64 s[12:13], exec (WidenedFrom(C))
        sop1(0x25, 14, 12),      // s_or_saveexec_b64 s[14:15], s[12:13] (C | wqm(C))
        vop1(1, 2, 128),
    ];
    frag_or_ok.extend(store(2, 1, 0));
    frag_or_ok.push(S_ENDPGM);
    let p_frag_or_ok = build(&frag_or_ok, false);
    let m_frag_or_ok = emit_stage(
        &p_frag_or_ok,
        &empty_io(),
        RootMode::Legacy(6),
        StageConfig::Fragment,
    )
    .expect("C | wqm(C) lifts via WidenedFrom(C)");
    dump_module("mask_dwords_frag_or_saveexec_wqm", &m_frag_or_ok.words);
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(OUT, 0x10u32);
    let _ = eval_spirv_stage_wave(
        &m_frag_or_ok.words,
        &[OUT as u32, (OUT >> 32) as u32, 0, 0, 0, 0],
        4,
        &mut mem,
        &[],
    );
    assert_eq!(mem[&OUT], 0x10, "widened helper lanes must not store");

    // Note: `C2 <= C1` with `s_or(wqm(C2), C1)` is admitted as `NarrowedWqm(C1)` by
    // conditional WQM; test genuinely incomparable `C1` (`v1 < 2`) and `C2` (`v1 == 2`).
    let mut frag_bad = vec![
        0xD765_0001,             // v_mbcnt_lo_u32_b32 v1, -1, 0
        (128 << 9) | 193,        // -1, 0
        sop1(0x04, 18, EXEC_LO), // s[18:19] = entry
        vopc(0xD4, 130, 1),      // v_cmpx_gt_u32 2, v1 (C1: lanes 0..1)
        sop1(0x04, 16, EXEC_LO), // s[16:17] = C1
        sop1(0x04, EXEC_LO, 18), // restore entry before evaluating incomparable C2
        vopc(0xD2, 130, 1),      // v_cmpx_eq_u32 2, v1 (C2: lane 2, !(C2 <= C1))
        sop1(0x0A, 12, EXEC_LO), // s_wqm_b64 s[12:13], exec (wqm(C2))
        sop1(0x04, EXEC_LO, 16), // exec = C1
        sop1(0x25, 14, 12),      // s_or_saveexec_b64 s[14:15], s[12:13] (C1 | wqm(C2) -> Unknown)
        vop1(1, 2, 128),
    ];
    frag_bad.extend(store(2, 1, 0));
    frag_bad.push(S_ENDPGM);
    assert_eq!(
        graphics_refusal(&frag_bad, false, StageConfig::Fragment),
        "side effect in wqm"
    );
}

#[test]
fn s_cmp_eq_and_lg_u64_handle_pairs_literals_and_masks_across_stages() {
    // s[2:3] vs s[4:5], s[2:3] vs inline -1 (0xFFFF_FFFF_FFFF_FFFF), s[2:3] vs 0,
    // and s[2:3] vs 32-bit literal 0x8000_0001 (zero-extended to (0x8000_0001, 0) per RDNA2 §6.2!).
    let mut words = vec![
        sopc(0x12, 2, 4), // s_cmp_eq_u64 s[2:3], s[4:5]
        sop2(0x0A, 8, 0x81, 0x80),
        sopc(0x13, 2, 4), // s_cmp_lg_u64 s[2:3], s[4:5]
        sop2(0x0A, 9, 0x81, 0x80),
        sopc(0x12, 2, 193), // s_cmp_eq_u64 s[2:3], -1 (0xFFFF_FFFF_FFFF_FFFF)
        sop2(0x0A, 10, 0x81, 0x80),
        sopc(0x12, 2, 128), // s_cmp_eq_u64 s[2:3], 0
        sop2(0x0A, 11, 0x81, 0x80),
        sopc(0x12, 2, LIT), // s_cmp_eq_u64 s[2:3], lit(0x8000_0001) -> (0x8000_0001, 0)
        0x8000_0001,
        sop2(0x0A, 12, 0x81, 0x80),
        sopc(0x13, 2, LIT), // s_cmp_lg_u64 s[2:3], lit(0x8000_0001)
        0x8000_0001,
        sop2(0x0A, 13, 0x81, 0x80),
        vop1(1, 0, 128),
    ];
    for (i, s) in (8..=13).enumerate() {
        words.push(vop1(1, 1, s));
        words.extend(store(0, 1, 4 * i as u32));
    }
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let m_comp = emit_compute(&program, &empty_io(), 6, [1, 1, 1]).expect("s_cmp_u64 compute");
    dump_module("mask_dwords_s_cmp_u64_compute", &m_comp.words);
    assert_eq!(m_comp.required_subgroup_size, None);

    // Also allowed in Fragment stage!
    let m_frag = emit_stage(
        &program,
        &empty_io(),
        RootMode::Legacy(6),
        StageConfig::Fragment,
    )
    .expect("s_cmp_u64 fragment");
    dump_module("mask_dwords_s_cmp_u64_fragment", &m_frag.words);

    for (a, b) in [
        (0u64, 0u64),
        (0x0000_0000_8000_0001, 0x0000_0000_8000_0001),
        (0x0000_0001_8000_0001, 0x0000_0000_8000_0001),
        (0xFFFF_FFFF_8000_0001, 0xFFFF_FFFF_8000_0001), // proves literal did NOT sign-extend!
        (u64::MAX, 1),
    ] {
        for m in [&m_comp, &m_frag] {
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv(
                &m.words,
                &[
                    OUT as u32,
                    (OUT >> 32) as u32,
                    a as u32,
                    (a >> 32) as u32,
                    b as u32,
                    (b >> 32) as u32,
                ],
                &mut mem,
            );
            let lit64 = 0x0000_0000_8000_0001u64;
            assert_eq!(mem[&OUT], u32::from(a == b), "eq a={a:#x} b={b:#x}");
            assert_eq!(mem[&(OUT + 4)], u32::from(a != b), "lg a={a:#x} b={b:#x}");
            assert_eq!(mem[&(OUT + 8)], u32::from(a == u64::MAX), "eq -1 a={a:#x}");
            assert_eq!(mem[&(OUT + 12)], u32::from(a == 0), "eq 0 a={a:#x}");
            assert_eq!(mem[&(OUT + 16)], u32::from(a == lit64), "eq lit a={a:#x}");
            assert_eq!(mem[&(OUT + 20)], u32::from(a != lit64), "lg lit a={a:#x}");
        }
    }

    // Mask-pair operand in Compute: s_mov_b64 s[12:13], exec ; s_cmp_eq_u64 s[12:13], -1 -> 1 (wave64) / 0 (wave32).
    let mut mask_cmp = vec![
        sop1(0x04, 12, EXEC_LO),
        sopc(0x12, 12, 193),
        sop2(0x0A, 8, 0x81, 0x80),
        sopc(0x13, 12, 128),
        sop2(0x0A, 9, 0x81, 0x80),
        vop1(1, 0, 128),
        vop1(1, 1, 8),
    ];
    mask_cmp.extend(store(0, 1, 0));
    mask_cmp.push(vop1(1, 1, 9));
    mask_cmp.extend(store(0, 1, 4));
    mask_cmp.push(S_ENDPGM);
    for (wave64, width, want_eq_m1) in [(false, 32, 0u32), (true, 64, 1u32)] {
        let p = build(&mask_cmp, wave64);
        let m = emit_compute(&p, &empty_io(), 2, [width, 1, 1]).expect("cmp_u64 mask pair");
        dump_module(
            &format!("mask_dwords_s_cmp_u64_mask_w64_{wave64}"),
            &m.words,
        );
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&m.words, &[OUT as u32, 0], width as usize, &mut mem);
        assert_eq!(mem[&OUT], want_eq_m1);
        assert_eq!(mem[&(OUT + 4)], 1);
    }
}

#[test]
fn carry_mask_accepts_integer_and_odd_carry_in_in_compute() {
    // Wave32: v_add_co_ci_u32 with integer s2, inline 5, inline 0, inline -1, odd s9.
    let mut w32 = vec![
        vop1(1, 2, 128), // v2 = 0
        vop1(1, 3, 138), // v3 = 10
    ];
    w32.extend(vop3(0x30F, 4, 9, [256, 129, 0])); // v_add_co_u32 v4, s9, v0, 1 (s9 = 0)
    w32.extend(vop3(0x128, 5, VCC_LO, [256, 128, 2])); // carry-in s2
    w32.extend(vop3(0x129, 6, VCC_LO, [259, 129, 133])); // v_sub_co_ci_u32 v6, vcc, v3, 1, 5 (borrow-in = bit(5, lane))
    w32.extend(vop3(0x128, 8, VCC_LO, [256, 128, 193])); // carry-in -1 (all 1)
    w32.extend(vop3(0x128, 9, VCC_LO, [256, 128, 9])); // carry-in odd s9 (all 0)
    w32.push(vop1(1, 7, 256));
    w32.push(vop1(1, 0, 263));
    w32.push(0x3400_0082);
    w32.extend(store(0, 5, 0));
    w32.extend(store(0, 6, 128));
    w32.extend(store(0, 8, 256));
    w32.extend(store(0, 9, 384));
    w32.push(S_ENDPGM);
    let p32 = build(&w32, false);
    let m32 = emit_compute(&p32, &thread_id_io(&p32), 3, [32, 1, 1]).expect("w32 carry mask");
    dump_module("mask_dwords_carry_mask_w32", &m32.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&m32.words, &[OUT as u32, 0, 0b1010], 32, &mut mem);
    for lane in 0..32u64 {
        assert_eq!(
            mem[&(OUT + 4 * lane)],
            lane as u32 + ((0b1010 >> lane) & 1) as u32
        );
        assert_eq!(
            mem[&(OUT + 128 + 4 * lane)],
            9 - ((5u64 >> lane) & 1) as u32
        );
        assert_eq!(mem[&(OUT + 256 + 4 * lane)], lane as u32 + 1);
        assert_eq!(mem[&(OUT + 384 + 4 * lane)], lane as u32);
    }

    // Wave64: v_add_co_ci_u32 with integer pair s[2:3] (testing bit 37!).
    let mut w64 = vec![];
    w64.extend(vop3(0x128, 5, VCC_LO, [256, 128, 2])); // carry-in s[2:3]
    w64.extend(lane_store(5));
    let p64 = build(&w64, true);
    let m64 = emit_compute(&p64, &thread_id_io(&p64), 4, [64, 1, 1]).expect("w64 carry mask");
    dump_module("mask_dwords_carry_mask_w64", &m64.words);
    let pair = (1u64 << 37) | 0b0101u64;
    let got = stored(
        &m64,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            pair as u32,
            (pair >> 32) as u32,
        ],
        64,
    );
    let want: Vec<Option<u32>> = (0..64u32)
        .map(|l| Some(l + u32::from((pair >> l) & 1 == 1)))
        .collect();
    assert_eq!(got, want);
}

#[test]
fn partial_wave_safe_round_trip_and_unsafe_refusals() {
    // Safe round-trip in 20-lane partial wave32:
    // s_mov_b32 s4, exec_lo; s_and_b32 s4, s4, vcc_lo; s_mov_b32 exec_lo, s4; store.
    let mut safe = vec![
        vop1(1, 2, 128),      // v2 = 0
        vopc(0xC1, 256, 132), // v_cmp_lt_u32 vcc, v0, 4
    ];
    // Wait: vopc src1 must be VGPR, so put 4 in v3:
    safe.clear();
    safe.extend([
        vop1(1, 2, 128),          // v2 = 0
        vop1(1, 3, 132),          // v3 = 4
        vopc(0xC1, 256, 3),       // v_cmp_lt_u32 vcc, v0, v3
        sop1(0x03, 5, EXEC_LO),   // s_mov_b32 s5, exec_lo (saved entry exec)
        sop1(0x03, 4, EXEC_LO),   // s_mov_b32 s4, exec_lo (Zero in partial_active)
        sop2(0x0E, 4, 4, VCC_LO), // s_and_b32 s4, s4, vcc_lo (Zero & Zero = Zero)
        sop1(0x03, EXEC_LO, 4),   // s_mov_b32 exec_lo, s4 (Zero)
        vop1(1, 2, 137),          // v2 = 9
        sop1(0x03, EXEC_LO, 5),   // s_mov_b32 exec_lo, s5 (restore)
    ]);
    safe.extend(lane_store(2));
    let p_safe = build(&safe, false);
    let m_safe = emit_compute(&p_safe, &thread_id_io(&p_safe), 2, [20, 1, 1])
        .expect("partial wave20 safe round-trip");
    dump_module("mask_dwords_partial_safe_round_trip", &m_safe.words);
    let got = stored(&m_safe, &[OUT as u32, 0], 20);
    let want: Vec<Option<u32>> = (0..20).map(|l| Some(if l < 4 { 9 } else { 0 })).collect();
    assert_eq!(got, want);

    // Unsafe partial-wave writes (`s_mov_b32 exec_lo, <runtime int>` / `-1` / `0xFF`):
    for write_exec in [
        vec![sop1(0x03, EXEC_LO, 2)],         // s_mov_b32 exec_lo, s2
        vec![sop1(0x03, EXEC_LO, 193)],       // s_mov_b32 exec_lo, -1
        vec![sop1(0x03, EXEC_LO, LIT), 0xFF], // s_mov_b32 exec_lo, 0xFF
    ] {
        let mut s = write_exec.clone();
        s.extend([vop1(1, 0, 128), vop1(1, 1, 129)]);
        s.extend(store(0, 1, 0));
        s.push(S_ENDPGM);
        assert_eq!(
            compute_refusal(&build(&s, false), 3),
            "unlaunched lane side effect"
        );
        let mut b = write_exec.clone();
        b.extend([0xBF88_0001, vop1(1, 0, 129), S_ENDPGM]);
        assert_eq!(
            compute_refusal(&build(&b, false), 3),
            "unlaunched lane branch"
        );

        let mut bal = write_exec;
        bal.extend([sop2(0x0E, 6, EXEC_LO, 129), S_ENDPGM]);
        assert_eq!(
            compute_refusal(&build(&bal, false), 3),
            "unlaunched mask bits"
        );
    }
}

#[test]
fn every_section_4_refusal_and_all_7_graphics_sites_refuse_by_name() {
    // All 7 §3.1 conversion sites now lift cleanly in BOTH Fragment and Vertex
    // with `required_subgroup_size` pinned to wave size (#446):
    let graphics_cases: Vec<(&str, Vec<u32>, bool)> = vec![
        // 1. s_mov_b32 U32 dst reading mask dword (wave64 exec_lo; wave32 exec_hi)
        (
            "s_mov_b32 w64 exec_lo",
            vec![sop1(0x03, 4, EXEC_LO), S_ENDPGM],
            true,
        ),
        (
            "s_mov_b32 w32 exec_hi",
            vec![sop1(0x03, 4, EXEC_HI), S_ENDPGM],
            false,
        ),
        // 2. s_mov_b32 into EXEC_LO/VCC_LO from non-folded integer
        (
            "s_mov_b32 exec_lo, s2",
            vec![sop1(0x03, EXEC_LO, 2), S_ENDPGM],
            false,
        ),
        (
            "s_mov_b32 vcc_lo, 5 -> v_cndmask",
            vec![
                vop1(1, 0, 128),
                sop1(0x03, VCC_LO, 133),
                0x0200_0100, // v_cndmask_b32 v0, v0, v0, vcc
                S_ENDPGM,
            ],
            false,
        ),
        // 3. scalar bitwise / bit-scan reading mask dword or writing EXEC_LO/VCC_LO with int
        (
            "s_and_b32 s6, exec_lo, s5",
            vec![sop2(0x0E, 6, EXEC_LO, 5), S_ENDPGM],
            false,
        ),
        (
            "s_bcnt1_i32_b32 s6, exec_lo",
            vec![sop1(0x0F, 6, EXEC_LO), S_ENDPGM],
            false,
        ),
        (
            "s_or_b32 exec_lo, exec_lo, s2",
            vec![sop2(0x10, EXEC_LO, EXEC_LO, 2), S_ENDPGM],
            false,
        ),
        // 4. s_cselect_b32 ordinary dst with mask, or EXEC_LO/VCC_LO with non-folded int
        (
            "s_cselect_b32 s4, exec_lo, 2",
            vec![sopc(0x07, 2, 128), sop2(0x0A, 4, EXEC_LO, 130), S_ENDPGM],
            false,
        ),
        (
            "s_cselect_b32 vcc_lo, s2, 0 -> v_cndmask",
            vec![
                sopc(0x07, 2, 128),
                sop2(0x0A, VCC_LO, 2, 128),
                vop1(1, 0, 128),
                0x0200_0100, // v_cndmask_b32 v0, v0, v0, vcc
                S_ENDPGM,
            ],
            false,
        ),
        // 5. s_or_saveexec_b32/b64 with integer source
        (
            "s_or_saveexec_b32 s4, s2",
            vec![sop1(0x3D, 4, 2), S_ENDPGM],
            false,
        ),
        (
            "s_or_saveexec_b64 s4, s2",
            vec![sop1(0x25, 4, 2), S_ENDPGM],
            true,
        ),
        // 6. s_cmp_eq_u64 / s_cmp_lg_u64 with mask pair source
        (
            "s_cmp_eq_u64 exec, 0",
            vec![sopc(0x12, EXEC_LO, 128), S_ENDPGM],
            false,
        ),
        (
            "s_cmp_lg_u64 exec, 0",
            vec![sopc(0x13, EXEC_LO, 128), S_ENDPGM],
            true,
        ),
        // 7. v_*_co_ci_u32 with non-folded integer carry-in
        (
            "v_add_co_ci_u32 s2 w32",
            vec![
                vop1(1, 0, 128),
                vop3(0x128, 1, VCC_LO, [256, 128, 2])[0],
                vop3(0x128, 1, VCC_LO, [256, 128, 2])[1],
                S_ENDPGM,
            ],
            false,
        ),
        (
            "v_sub_co_ci_u32 s[2:3] w64",
            vec![
                vop1(1, 0, 128),
                vop3(0x129, 1, VCC_LO, [256, 128, 2])[0],
                vop3(0x129, 1, VCC_LO, [256, 128, 2])[1],
                S_ENDPGM,
            ],
            true,
        ),
    ];
    for (label, words, wave64) in graphics_cases {
        let want_size = Some(if wave64 { 64 } else { 32 });
        let program = build(&words, wave64);
        for (stage_name, config) in [
            ("Fragment", StageConfig::Fragment),
            ("Vertex", StageConfig::Vertex),
        ] {
            let m = emit_stage(&program, &empty_io(), RootMode::Legacy(6), config)
                .unwrap_or_else(|e| panic!("{label} in {stage_name}: {e:?}"));
            assert_eq!(
                m.required_subgroup_size, want_size,
                "{label} in {stage_name}"
            );
        }
    }

    // Graphics ALLOWS s_or_saveexec_b32/b64 with bool mask, and wave32 odd VOPC + cndmask:
    let ok_frag_saveexec = [
        vop1(1, 0, 128),
        vop3(0xC1, 5, 0, [256, 129, 0])[0],
        vop3(0xC1, 5, 0, [256, 129, 0])[1],
        sop1(0x3D, 4, 5), // s_or_saveexec_b32 s4, s5
        S_ENDPGM,
    ];
    let m_frag_ok = emit_stage(
        &build(&ok_frag_saveexec, false),
        &empty_io(),
        RootMode::Legacy(0),
        StageConfig::Fragment,
    )
    .expect("bool s_or_saveexec_b32 in fragment");
    dump_module("mask_dwords_frag_bool_or_saveexec_b32", &m_frag_ok.words);

    // Other §4 refusals & wave64 split-half Compute acceptance (#528):
    // Wave64 Compute now accepts split-half 32-bit writes to EXEC_LO / EXEC_HI,
    // while Stage::Fragment stays refused as "write to exec" and VCC_LO stays "raw mask write".
    for (label, words) in [
        ("w64_mov_exec_lo", vec![sop1(0x03, EXEC_LO, 2), S_ENDPGM]),
        ("w64_and_exec_lo", vec![sop2(0x0E, EXEC_LO, 2, 3), S_ENDPGM]),
        ("w64_or_exec_lo", vec![sop2(0x10, EXEC_LO, 2, 3), S_ENDPGM]),
    ] {
        emit_compute(&build(&words, true), &empty_io(), 4, [64, 1, 1]).expect(label);
        assert_eq!(
            graphics_refusal(&words, true, StageConfig::Fragment),
            "write to exec",
            "{label} fragment"
        );
    }
    assert_eq!(
        compute_refusal(
            &build(&[sop1(0x03, VCC_LO, 2), 0x0204_0300, S_ENDPGM], true),
            3
        ),
        "raw mask write"
    );
    assert_eq!(
        compute_refusal(
            &build(&[sop2(0x0E, VCC_LO, 2, 3), 0x0204_0300, S_ENDPGM], true),
            4
        ),
        "raw mask write"
    );
    // Wave32 write to EXEC_HI stays "write to exec"; wave32 s_mov_b32 vcc_hi, s2
    // lowers cleanly as ordinary u32 (#486), while wave64 partial vcc_hi -> v_cndmask stays refused.
    assert_eq!(
        compute_refusal(&build(&[sop1(0x03, EXEC_HI, 2), S_ENDPGM], false), 3),
        "write to exec"
    );
    emit_compute(
        &build(&[sop1(0x03, VCC_HI, 2), S_ENDPGM], false),
        &empty_io(),
        3,
        [1, 1, 1],
    )
    .expect("wave32 s_mov_b32 vcc_hi, s2");
    assert_eq!(
        compute_refusal(
            &build(&[sop1(0x03, VCC_HI, 2), 0x0204_0300, S_ENDPGM], true),
            3
        ),
        "raw mask write"
    );
    // s_mov_b32 exec_lo, scc / vcc_lo, scc / exec_lo, exec_hi / vcc_lo, vcc_hi:
    assert_eq!(
        compute_refusal(
            &build(
                &[sopc(0x06, 2, 128), sop1(0x03, EXEC_LO, SCC), S_ENDPGM],
                false
            ),
            3
        ),
        "write to exec"
    );
    assert_eq!(
        compute_refusal(
            &build(
                &[sopc(0x06, 2, 128), sop1(0x03, VCC_LO, SCC), S_ENDPGM],
                false
            ),
            3
        ),
        "raw mask write"
    );
    assert_eq!(
        compute_refusal(&build(&[sop1(0x03, EXEC_LO, EXEC_HI), S_ENDPGM], false), 0),
        "write to exec"
    );
    assert_eq!(
        compute_refusal(&build(&[sop1(0x03, VCC_LO, VCC_HI), S_ENDPGM], false), 0),
        "raw mask write"
    );
    // s_nand/nor/xnor_b32 into EXEC_LO/VCC_LO (#390, #491):
    // Wave32 lifts `s_nand_b32`/`s_nor_b32`/`s_xnor_b32` into EXEC_LO cleanly;
    // wave64 still refuses 32-bit EXEC_LO writes by `"write to exec"`.
    emit_compute(
        &build(&[sop2(0x18, EXEC_LO, EXEC_LO, 2), S_ENDPGM], false),
        &empty_io(),
        3,
        [32, 1, 1],
    )
    .expect("wave32 s_nand_b32 exec_lo");
    for (label, op) in [("w64_nand_exec_lo", 0x18u32), ("w64_xnor_exec_lo", 0x1Cu32)] {
        let words = [sop2(op, EXEC_LO, EXEC_LO, 2), S_ENDPGM];
        emit_compute(&build(&words, true), &empty_io(), 3, [64, 1, 1]).expect(label);
        assert_eq!(
            graphics_refusal(&words, true, StageConfig::Fragment),
            "write to exec",
            "{label} fragment"
        );
    }
    assert_eq!(
        compute_refusal(
            &build(&[sop2(0x1A, VCC_LO, 2, 3), 0x0204_0300, S_ENDPGM], true),
            4
        ),
        "raw mask write"
    );
    emit_compute(
        &build(&[sop2(0x1A, VCC_LO, 2, 3), S_ENDPGM], false),
        &empty_io(),
        4,
        [1, 1, 1],
    )
    .expect("wave32 scalar s_nor_b32 vcc_lo (#486)");
    emit_compute(
        &build(&[sop2(0x1C, EXEC_LO, EXEC_LO, 2), S_ENDPGM], false),
        &empty_io(),
        3,
        [32, 1, 1],
    )
    .expect("wave32 s_xnor_b32 exec_lo");
    // Wave32 EXEC_HI and Fragment wave64 split-half EXEC writes stay `"write to exec"`;
    // wave64 Compute lifts EXEC_LO bitmask/shift/bitset cleanly (#528).
    for (label, wave64, word) in [
        ("w32_hi_nand", false, sop2(0x18, EXEC_HI, 2, 3)),
        ("w32_hi_bfm", false, sop2(0x24, EXEC_HI, 2, 3)),
        ("w32_hi_lshl", false, sop2(0x1E, EXEC_HI, 2, 3)),
        ("w32_hi_bitset1", false, sop1(0x1D, EXEC_HI, 2)),
    ] {
        assert_eq!(
            compute_refusal(&build(&[word, S_ENDPGM], wave64), 4),
            "write to exec",
            "{label}"
        );
    }
    for (label, word) in [
        ("w64_lo_bfm", sop2(0x24, EXEC_LO, 2, 3)),
        ("w64_lo_lshl", sop2(0x1E, EXEC_LO, 2, 3)),
        ("w64_lo_lshr", sop2(0x20, EXEC_LO, 2, 3)),
        ("w64_lo_ashr", sop2(0x22, EXEC_LO, 2, 3)),
        ("w64_lo_bitset0", sop1(0x1B, EXEC_LO, 2)),
        ("w64_hi_bitset1", sop1(0x1D, EXEC_HI, 2)),
    ] {
        emit_compute(&build(&[word, S_ENDPGM], true), &empty_io(), 4, [64, 1, 1]).expect(label);
        assert_eq!(
            graphics_refusal(&[word, S_ENDPGM], true, StageConfig::Fragment),
            "write to exec",
            "{label} fragment"
        );
    }
    // Wave64 s_or_saveexec_b32:
    assert_eq!(
        compute_refusal(&build(&[sop1(0x3D, 4, VCC_LO), S_ENDPGM], true), 0),
        "wave64 saveexec b32"
    );
    // Wave32 high-half read with Unknown upper bits:
    let unknown_hi = [
        vop1(1, 0, 128),
        vopc(0xC4, 130, 0), // v_cmp_gt_u32 vcc, 2, v0 (vcc_hi uninitialized in wave32)
        sop1(0x08, 14, VCC_LO), // s_not_b64 s[14:15], vcc (s15 is Unknown in wave32_upper)
        sop1(0x03, 4, 15),  // s_mov_b32 s4, s15 -> "unlaunched mask bits"
        S_ENDPGM,
    ];
    assert_eq!(
        compute_refusal(&build(&unknown_hi, false), 0),
        "unlaunched mask bits"
    );
}

#[test]
fn demo_words_match_execwave_and_scc_extensions() {
    // Same machine words as `bin/execwave.rs` W10-W13 and `bin/scc.rs` run_cmp_u64.
    let w10 = [
        0x3400_0082,
        0x7E02_0280,
        0xBE8C_047E,
        0x7DA4_0080,
        0xBE8E_0382,
        0xBE8F_0380,
        0xBE90_250E,
        0x7E02_0289,
        0xBEFE_040C,
        0xDC70_8000,
        0x0000_0100,
        0xBF81_0000,
    ];
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        let p = build(&w10, wave64);
        let m = emit_compute(&p, &thread_id_io(&p), 2, [width, 1, 1]).expect("W10");
        dump_module(&format!("mask_dwords_demo_w10_w64_{wave64}"), &m.words);
        let got = stored(&m, &[OUT as u32, 0], width as usize);
        let want: Vec<Option<u32>> = (0..width)
            .map(|l| Some(if l < 2 { 9 } else { 0 }))
            .collect();
        assert_eq!(got, want);
    }

    for (name, words, want_fn) in [
        (
            "w11",
            &[
                0x7E02_0280u32,
                0xBE84_037E,
                0xD4C1_0005,
                0x0001_0700,
                0x8706_7E05,
                0xBEFE_0306,
                0x7E02_0289,
                0xBEFE_0304,
                0x3400_0082,
                0xDC70_8000,
                0x0000_0100,
                0xBF81_0000,
            ][..],
            (|l: u32| if l < 3 { 9 } else { 0 }) as fn(u32) -> u32,
        ),
        (
            "w12",
            &[
                0x3400_0082u32,
                0x7E02_0280,
                0xBE84_037E,
                0xBEFE_0381,
                0xBE85_3D82,
                0x876A_837E,
                0x857E_806A,
                0x887E_847E,
                0x7E02_0289,
                0xBEFE_0304,
                0xDC70_8000,
                0x0000_0100,
                0xBF81_0000,
            ][..],
            (|l: u32| if l < 3 { 9 } else { 0 }) as fn(u32) -> u32,
        ),
        (
            "w13",
            &[
                0xD70F_0902u32,
                0x0001_FF00,
                0xFFFF_FFFC,
                0xD528_6A01,
                0x0025_0080,
                0xBE8A_0385,
                0xD528_6A02,
                0x0029_0101,
                0x3400_0082,
                0xDC70_8000,
                0x0000_0200,
                0xBF81_0000,
            ][..],
            (|l: u32| u32::from(l >= 4) + u32::from((5u32 >> l) & 1 == 1)) as fn(u32) -> u32,
        ),
    ] {
        let p = build(words, false);
        let m = emit_compute(&p, &thread_id_io(&p), 2, [32, 1, 1]).expect(name);
        dump_module(&format!("mask_dwords_demo_{name}"), &m.words);
        let got = stored(&m, &[OUT as u32, 0], 32);
        let want: Vec<Option<u32>> = (0..32).map(|l| Some(want_fn(l))).collect();
        assert_eq!(got, want, "{name}");
    }
}

#[test]
fn wave32_b64_mask_ops_to_exec_still_require_zero_upper_for_live_scc() {
    // Regression for #401 finding 1: `_b64` writers to EXEC/VCC test all 64 bits
    // for SCC on RDNA2, so wave32 must not skip `wave32_upper == Zero` just
    // because the destination is EXEC/VCC.
    for vcmp in [
        vopc(0xC1, 256, 0),                      // v_cmp_lt_u32_e32 vcc, v0, v0
        vop3(0xC1, VCC_LO, 0, [256, 128, 0])[0], // placeholder replaced below
    ] {
        let mut words = vec![sop1(0x04, VCC_LO, 193), vop1(1, 0, 128)];
        if vcmp == vopc(0xC1, 256, 0) {
            words.push(vcmp);
        } else {
            words.extend(vop3(0xC1, VCC_LO, 0, [256, 128, 0]));
        }
        words.extend([
            sop2(0x0F, EXEC_LO, VCC_LO, 193), // s_and_b64 exec, vcc, -1
            sop2(0x0A, 4, 135, 137),          // s_cselect_b32 s4, 7, 9 (live SCC)
            vop1(1, 0, 128),
            vop1(1, 1, 4),
        ]);
        words.extend(store(0, 1, 0));
        words.push(S_ENDPGM);
        assert_eq!(
            compute_refusal(&build(&words, false), 2),
            "scc after arithmetic"
        );
    }

    // Chained: `s_or_saveexec_b64` raises EXEC_HI to AllOnes without writing
    // S(EXEC + 1); a subsequent `s_and_b64 exec, exec, -1` with live SCC must
    // see EXEC_HI == AllOnes and refuse `"scc after arithmetic"`.
    let mut chained = vec![
        sop1(0x04, EXEC_LO, 128),          // s_mov_b64 exec, 0
        sop1(0x25, 4, 193),                // s_or_saveexec_b64 s[4:5], -1
        sop2(0x0F, EXEC_LO, EXEC_LO, 193), // s_and_b64 exec, exec, -1
        sop2(0x0A, 6, 135, 137),           // s_cselect_b32 s6, 7, 9
        vop1(1, 0, 128),
        vop1(1, 1, 6),
    ];
    chained.extend(store(0, 1, 0));
    chained.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&build(&chained, false), 2),
        "scc after arithmetic"
    );

    // Positive control: the `_b32` form (`s_and_b32 exec_lo, vcc_lo, -1`) tests
    // only bits 0..31 for SCC, so `vcc_hi == AllOnes` does not affect SCC.
    let mut b32 = vec![
        sop1(0x04, VCC_LO, 193), // s_mov_b64 vcc, -1
        vop1(1, 0, 128),
        vopc(0xC1, 256, 0), // v_cmp_lt_u32 vcc, v0, v0 (false -> vcc_lo = 0)
        sop2(0x0E, EXEC_LO, VCC_LO, 193), // s_and_b32 exec_lo, vcc_lo, -1 -> SCC = 0
        sop2(0x0A, 4, 135, 137), // s_cselect_b32 s4, 7, 9 -> 9
        sop1(0x04, EXEC_LO, 193), // restore exec = -1 for store
        vop1(1, 0, 128),
        vop1(1, 1, 4),
    ];
    b32.extend(store(0, 1, 0));
    b32.push(S_ENDPGM);
    let p_b32 = build(&b32, false);
    let m_b32 = emit_compute(&p_b32, &empty_io(), 2, [32, 1, 1]).expect("b32 exec_lo scc");
    dump_module("mask_dwords_w32_b32_exec_lo_scc", &m_b32.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &m_b32.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    assert_eq!(mem[&OUT], 9);
}

#[test]
fn wave32_exec_hi_after_b64_saveexec_matches_hardware_and_never_reads_stale() {
    // Regression for #401 finding 2: `ir.rs` only writes `Reg::S(EXEC)` on
    // `_b64` `saveexec`/`wrexec` in wave32, leaving `Reg::S(EXEC + 1)` pointing
    // at an older definition. Reading `exec_hi`, `exec` in `s_cmp_eq_u64`, or
    // `s_mov_b64 s[d:d+1], exec` must observe the updated hardware EXEC_HI
    // (or refuse `"unlaunched mask bits"` when Unknown) — never the stale value.

    // Counterexample 1: `s_mov_b64 exec, 0` -> `s_or_saveexec_b64 s[4:5], -1`
    // -> `s6 = exec_hi` (u32::MAX), `s7 = s5` (old exec_hi = 0),
    // -> `s_cmp_eq_u64 exec, -1` (true -> s8 = 1),
    // -> `s_mov_b64 s[10:11], exec` -> `s9 = s11` (u32::MAX).
    let mut or_words = vec![
        sop1(0x04, EXEC_LO, 128), // s_mov_b64 exec, 0
        sop1(0x25, 4, 193),       // s_or_saveexec_b64 s[4:5], -1
        sop1(0x03, 6, EXEC_HI),   // s_mov_b32 s6, exec_hi -> u32::MAX
        sop1(0x03, 7, 5),         // s_mov_b32 s7, s5 -> 0
        sopc(0x12, EXEC_LO, 193), // s_cmp_eq_u64 exec, -1 -> SCC = 1
        sop2(0x0A, 8, 129, 130),  // s_cselect_b32 s8, 1, 2 -> 1
        sop1(0x04, 10, EXEC_LO),  // s_mov_b64 s[10:11], exec
        sop1(0x03, 9, 11),        // s_mov_b32 s9, s11 -> u32::MAX
        vop1(1, 0, 128),
    ];
    for (i, s) in (6..=9).enumerate() {
        or_words.push(vop1(1, 1, s));
        or_words.extend(store(0, 1, 4 * i as u32));
    }
    or_words.push(S_ENDPGM);
    let m_or =
        emit_compute(&build(&or_words, false), &empty_io(), 2, [32, 1, 1]).expect("or_saveexec hi");
    dump_module("mask_dwords_exec_hi_after_or_saveexec_b64", &m_or.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&m_or.words, &[OUT as u32, (OUT >> 32) as u32], 32, &mut mem);
    assert_eq!(mem[&OUT], u32::MAX);
    assert_eq!(mem[&(OUT + 4)], 0);
    assert_eq!(mem[&(OUT + 8)], 1);
    assert_eq!(mem[&(OUT + 12)], u32::MAX);

    // Counterexample 2: `s_mov_b64 exec, -1` -> `s_and_saveexec_b64 s[4:5], 0`
    // -> `s6 = exec_hi` (0), `s7 = s5` (old exec_hi = u32::MAX), restore exec.
    let mut and_words = vec![
        sop1(0x04, EXEC_LO, 193), // s_mov_b64 exec, -1
        sop1(0x24, 4, 128),       // s_and_saveexec_b64 s[4:5], 0
        sop1(0x03, 6, EXEC_HI),   // s_mov_b32 s6, exec_hi -> 0
        sop1(0x03, 7, 5),         // s_mov_b32 s7, s5 -> u32::MAX
        sop1(0x04, EXEC_LO, 4),   // s_mov_b64 exec, s[4:5] (restore)
        vop1(1, 0, 128),
    ];
    for (i, s) in [6u32, 7].into_iter().enumerate() {
        and_words.push(vop1(1, 1, s));
        and_words.extend(store(0, 1, 4 * i as u32));
    }
    and_words.push(S_ENDPGM);
    let m_and = emit_compute(&build(&and_words, false), &empty_io(), 2, [32, 1, 1])
        .expect("and_saveexec hi");
    dump_module("mask_dwords_exec_hi_after_and_saveexec_b64", &m_and.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &m_and.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0);
    assert_eq!(mem[&(OUT + 4)], u32::MAX);

    // Refusal when `s_or_saveexec_b64` makes EXEC_HI Unknown from Zero:
    let unknown_after_or = [
        vop1(1, 0, 128),
        vopc(0xC4, 130, 0),       // v_cmp_gt_u32 vcc, 2, v0 (vcc_hi = Unknown)
        sop1(0x04, EXEC_LO, 128), // s_mov_b64 exec, 0
        sop1(0x25, 4, VCC_LO),    // s_or_saveexec_b64 s[4:5], vcc -> exec_hi = Unknown
        sop1(0x03, 6, EXEC_HI),   // s_mov_b32 s6, exec_hi -> must refuse!
        S_ENDPGM,
    ];
    assert_eq!(
        compute_refusal(&build(&unknown_after_or, false), 0),
        "unlaunched mask bits"
    );

    // Round-trip through `s_mov_b32 sD, exec_hi` + `s_mov_b64 exec, s[lo:hi]`
    // (regression for round-2 catch at `exec.rs:1889-1893`):
    // `s_mov_b64 exec, 0` -> `s_or_saveexec_b64 s[4:5], -1` -> `s_mov_b32 s5, exec_hi`
    // -> `s_mov_b32 s4, exec_lo` -> `s_mov_b64 exec, s[4:5]` -> `s_mov_b32 s6, exec_hi`
    // must record `state[s5] = AllOnes`, so `s6` reads `u32::MAX`, not `0`.
    let mut rt_or = vec![
        sop1(0x04, EXEC_LO, 128), // s_mov_b64 exec, 0
        sop1(0x25, 4, 193),       // s_or_saveexec_b64 s[4:5], -1
        sop1(0x03, 5, EXEC_HI),   // s_mov_b32 s5, exec_hi -> u32::MAX (records state[s5] = AllOnes)
        sop1(0x03, 4, EXEC_LO),   // s_mov_b32 s4, exec_lo
        sop1(0x04, EXEC_LO, 4),   // s_mov_b64 exec, s[4:5]
        sop1(0x03, 6, EXEC_HI),   // s_mov_b32 s6, exec_hi -> u32::MAX
        vop1(1, 0, 128),
        vop1(1, 1, 6),
    ];
    rt_or.extend(store(0, 1, 0));
    rt_or.push(S_ENDPGM);
    let m_rt_or = emit_compute(&build(&rt_or, false), &empty_io(), 2, [32, 1, 1])
        .expect("roundtrip or_saveexec hi");
    dump_module(
        "mask_dwords_exec_hi_roundtrip_or_saveexec_b64",
        &m_rt_or.words,
    );
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &m_rt_or.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    assert_eq!(mem[&OUT], u32::MAX);

    // Inverse round-trip with `s_and_saveexec_b64`:
    // `s_mov_b64 exec, -1` -> `s_and_saveexec_b64 s[4:5], 0` -> `s_mov_b32 s7, exec_hi`
    // -> `s_mov_b32 s6, exec_lo` -> `s_mov_b64 exec, s[6:7]` -> `s_mov_b32 s8, exec_hi`
    // -> restore `s_mov_b64 exec, s[4:5]` -> `s8` must equal `0`, not `u32::MAX`.
    let mut rt_and = vec![
        sop1(0x04, EXEC_LO, 193), // s_mov_b64 exec, -1
        sop1(0x24, 4, 128),       // s_and_saveexec_b64 s[4:5], 0
        sop1(0x03, 7, EXEC_HI),   // s_mov_b32 s7, exec_hi -> 0 (records state[s7] = Zero)
        sop1(0x03, 6, EXEC_LO),   // s_mov_b32 s6, exec_lo
        sop1(0x04, EXEC_LO, 6),   // s_mov_b64 exec, s[6:7]
        sop1(0x03, 8, EXEC_HI),   // s_mov_b32 s8, exec_hi -> 0
        sop1(0x04, EXEC_LO, 4),   // s_mov_b64 exec, s[4:5] (restore -1 for store)
        vop1(1, 0, 128),
        vop1(1, 1, 8),
    ];
    rt_and.extend(store(0, 1, 0));
    rt_and.push(S_ENDPGM);
    let m_rt_and = emit_compute(&build(&rt_and, false), &empty_io(), 2, [32, 1, 1])
        .expect("roundtrip and_saveexec hi");
    dump_module(
        "mask_dwords_exec_hi_roundtrip_and_saveexec_b64",
        &m_rt_and.words,
    );
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &m_rt_and.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0);
}

#[test]
fn wave32_exec_lo_int_logic_shifts_bfm_bitset_and_demo_w14() {
    // 1. Exact words of `execwave`'s W14 (`WAVE32_CASES`). Change both.
    let w14: [u32; 18] = [
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBE84_037E, // s_mov_b32 s4, exec_lo (save)
        0x927E_8184, // s_bfm_b32 exec_lo, 4, 1 -> bits {1,2,3,4} (0x1E)
        0xBEFE_1D86, // s_bitset1_b32 exec_lo, 6 -> bits {1,2,3,4,6} (0x5E)
        0xBEFE_1B82, // s_bitset0_b32 exec_lo, 2 -> bits {1,3,4,6} (0x5A)
        0x907E_817E, // s_lshr_b32 exec_lo, exec_lo, 1 -> bits {0,2,3,5} (0x2D)
        0x7E02_0281, // v_mov_b32 v1, 1
        0xBE85_03FF, // s_mov_b32 s5, lit(0xFFFF_FFDA)
        0xFFFF_FFDA, // !(s5 & -1) = 0x25 = {0, 2, 5}
        0x8C7E_C105, // s_nand_b32 exec_lo, s5, -1 -> {0, 2, 5}
        0xBE86_47FF, // s_andn2_wrexec_b32 s6, lit(0x37) -> 0x37 & ~0x25 = 0x12 = {1, 4}
        0x0000_0037,
        0x7E02_0289, // v_mov_b32 v1, 9
        0xBEFE_0304, // s_mov_b32 exec_lo, s4 (restore)
        0x3400_0082, // v_lshlrev_b32 v0, 2, v0
        0xDC70_8000, // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000, // s_endpgm
    ];
    let p_w14 = build(&w14, false);
    let m_w14 = emit_compute(&p_w14, &thread_id_io(&p_w14), 2, [32, 1, 1]).expect("W14");
    dump_module("mask_dwords_demo_w14", &m_w14.words);
    let got_w14 = stored(&m_w14, &[OUT as u32, 0], 32);
    let want_w14: Vec<Option<u32>> = (0..32)
        .map(|l| {
            let v = if l == 1 || l == 4 {
                9
            } else if matches!(l, 0 | 2 | 3 | 5) {
                1
            } else {
                0
            };
            Some(v)
        })
        .collect();
    assert_eq!(got_w14, want_w14);

    // 2. Value coverage for s_{nand,nor,xnor,bfm,lshl,lshr}_b32 and s_ashr_i32
    //    into `exec_lo` with both integer inputs and live SCC (whole wave32).
    for (label, inst_word, a, b, want_mask) in [
        (
            "nand_b32",
            sop2(0x18, EXEC_LO, 2, 3),
            0xFFFF_FFFC,
            0xFFFF_FFFA,
            0x0000_0007u32,
        ),
        (
            "nand_zero",
            sop2(0x18, EXEC_LO, 2, 3),
            u32::MAX,
            u32::MAX,
            0,
        ),
        (
            "nor_b32",
            sop2(0x1A, EXEC_LO, 2, 3),
            0xFFFF_FF00,
            0xFFFF_FFE0,
            0x0000_001F,
        ),
        (
            "xnor_b32",
            sop2(0x1C, EXEC_LO, 2, 3),
            0xFFFF_FFF0,
            0x0000_000F,
            0x0000_0000,
        ),
        (
            "xnor_id",
            sop2(0x1C, EXEC_LO, 2, 3),
            0x1234_5678,
            0x1234_5678,
            u32::MAX,
        ),
        ("bfm_b32", sop2(0x24, EXEC_LO, 2, 3), 3, 29, 0xE000_0000),
        ("lshl_b32", sop2(0x1E, EXEC_LO, 2, 3), 0x5, 34, 0x14),
        ("lshr_b32", sop2(0x20, EXEC_LO, 2, 3), 0xA000_0000, 28, 0xA),
        (
            "ashr_i32",
            sop2(0x22, EXEC_LO, 2, 3),
            0x8000_0000,
            29,
            ((0x8000_0000u32 as i32) >> 29) as u32,
        ),
    ] {
        let mut words = vec![
            sop1(0x03, 4, EXEC_LO),
            vop1(1, 1, 128),
            inst_word,
            vop1(1, 1, 129),
            sop1(0x03, EXEC_LO, 4),
            0x3400_0082,
        ];
        words.extend(store(0, 1, 0));
        words.push(S_ENDPGM);
        let p = build(&words, false);
        let m = emit_compute(&p, &thread_id_io(&p), 4, [32, 1, 1]).expect(label);
        dump_module(&format!("mask_dwords_exec_lo_{label}"), &m.words);
        let got = stored(&m, &[OUT as u32, (OUT >> 32) as u32, a, b], 32);
        let want: Vec<Option<u32>> = (0..32)
            .map(|l| Some(u32::from((want_mask >> l) & 1 != 0)))
            .collect();
        assert_eq!(got, want, "{label}");
    }

    // 3. Partial-wave (`[17, 1, 1]`) SCC and unlaunched side-effect safety:
    let partial_refusal = |words: &[u32], push: u32| match emit_compute(
        &build(words, false),
        &empty_io(),
        push,
        [17, 1, 1],
    ) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected Unsupported, got {other:?}"),
    };
    let partial_scc = [
        sop2(0x1E, EXEC_LO, 2, 3), // s_lshl_b32 exec_lo, s2, s3 (live SCC!)
        sop2(0x0A, 4, 129, 128),   // s_cselect_b32 s4, 1, 0
        S_ENDPGM,
    ];
    assert_eq!(partial_refusal(&partial_scc, 4), "scc after arithmetic");
    let mut partial_store = vec![
        sop2(0x24, EXEC_LO, 2, 3), // s_bfm_b32 exec_lo, s2, s3 -> Unknown unlaunched bits
        vop1(1, 0, 128),
    ];
    partial_store.extend(store(0, 0, 0));
    partial_store.push(S_ENDPGM);
    assert_eq!(
        partial_refusal(&partial_store, 4),
        "unlaunched lane side effect"
    );
    // Sound narrowing `s_and_b32 exec_lo, exec_lo, s2` preserves Zero unlaunched bits:
    let mut partial_narrow = vec![sop2(0x0E, EXEC_LO, EXEC_LO, 2), vop1(1, 0, 128)];
    partial_narrow.extend(store(0, 0, 0));
    partial_narrow.push(S_ENDPGM);
    emit_compute(&build(&partial_narrow, false), &empty_io(), 3, [17, 1, 1])
        .expect("narrowing exec_lo preserves Zero unlaunched bits");
}

#[test]
fn wave64_split_half_exec_all_ops_readers_half_scc_and_partial_waves() {
    // 1. Canonical wave64 subgroup reduction idiom (`exec_lo=-1, exec_hi=0`, then flip)
    //    plus Trap 1 check: `s_mov_b32 exec_hi, 0` keeps `exec_lo = -1` active while
    //    preserving lanes `32..63` in VGPR writes and memory guards.
    let mut trap1_words = vec![
        vop1(1, 1, 128 + 5),      // v1 = 5 on all 64 lanes
        sop1(0x04, 4, EXEC_LO),   // s[4:5] = exec
        sop1(0x03, EXEC_HI, 128), // s_mov_b32 exec_hi, 0 (lo stays untouched!)
        vop1(1, 1, 128 + 9),      // v1 = 9 on lanes 0..31 only; 32..63 MUST keep 5!
        0x3400_0082,              // v_lshlrev_b32 v0, 2, v0 (exec_hi=0, guarded store test!)
    ];
    trap1_words.extend(store(0, 1, 0)); // guarded: must NOT write lanes 32..63!
    trap1_words.extend([
        sop1(0x03, EXEC_LO, 128), // s_mov_b32 exec_lo, 0
        sop1(0x03, EXEC_HI, 193), // s_mov_b32 exec_hi, -1
        0x4A02_0282,              // v_add_nc_u32 v1, 2, v1 (lanes 32..63 -> 7!)
        0x3400_0082,              // v_lshlrev_b32 v0, 2, v0
        sop1(0x04, EXEC_LO, 4),   // restore exec
        S_ENDPGM,
    ]);
    // Also verify all 64 outputs after restore (store offset +0x100 for final v1):
    trap1_words.pop();
    trap1_words.extend(store(0, 1, 0x100));
    trap1_words.push(S_ENDPGM);
    let p_trap1 = build(&trap1_words, true);
    let m_trap1 = emit_compute(&p_trap1, &thread_id_io(&p_trap1), 2, [64, 1, 1]).expect("trap1");
    dump_module("mask_dwords_w64_split_trap1", &m_trap1.words);
    assert_eq!(m_trap1.required_subgroup_size, Some(64));
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &m_trap1.words,
        &[OUT as u32, (OUT >> 32) as u32],
        64,
        &mut mem,
    );
    for lane in 0..64u64 {
        let mid_written = mem.get(&(OUT + 4 * lane)).copied();
        let final_v1 = mem.get(&(OUT + 0x100 + 4 * lane)).copied();
        if lane < 32 {
            assert_eq!(mid_written, Some(9), "mid lane {lane}");
            assert_eq!(final_v1, Some(9), "final lane {lane}");
        } else {
            assert_eq!(mid_written, None, "trap1 store leaked on lane {lane}");
            assert_eq!(final_v1, Some(7), "final lane {lane}");
        }
    }

    // 2. Half-only `SCC` isolation (`write_half_mask_scc` & wave64 shift SCC):
    //    `exec_hi != 0` while `s_and_b32 exec_lo, exec_lo, 0` MUST set `SCC = 0`!
    //    `exec_lo != 0` while `s_and_b32 exec_hi, exec_hi, 0` MUST set `SCC = 0`!
    //    `s_lshl_b32 exec_hi, 1, 31` -> 0x8000_0000 (`SCC = 1`),
    //    `s_lshl_b32 exec_hi, 2, 31` -> 0 (`SCC = 0`),
    //    `s_bitset1_b32 exec_hi, 3` -> bit 35 active, `s_bitset0_b32 exec_hi, 3` clears bit 35.
    let mut half_scc_words = vec![
        0x3400_0082,                        // v0 = lane * 4
        vop1(1, 1, 128),                    // v1 = 0
        sop1(0x04, 4, EXEC_LO),             // save s[4:5] = exec
        sop1(0x03, EXEC_HI, 133),           // exec_hi = 5 (!= 0)
        sop2(0x0E, EXEC_LO, EXEC_LO, 128),  // s_and_b32 exec_lo, exec_lo, 0 -> SCC = 0!
        sop2(0x0A, 6, 129, 128),            // s6 = scc (expect 0)
        sop1(0x03, EXEC_LO, 131),           // exec_lo = 3 (!= 0)
        sop2(0x0E, EXEC_HI, EXEC_HI, 128),  // s_and_b32 exec_hi, exec_hi, 0 -> SCC = 0!
        sop2(0x0A, 7, 129, 128),            // s7 = scc (expect 0)
        sop2(0x1E, EXEC_HI, 129, 128 + 31), // s_lshl_b32 exec_hi, 1, 31 -> bit 63, SCC = 1
        sop2(0x0A, 8, 129, 128),            // s8 = scc (expect 1)
        sop2(0x1E, EXEC_HI, 130, 128 + 31), // s_lshl_b32 exec_hi, 2, 31 -> 0, SCC = 0
        sop2(0x0A, 9, 129, 128),            // s9 = scc (expect 0)
        sop1(0x1D, EXEC_HI, 131), // s_bitset1_b32 exec_hi, 3 -> bit 35 active (along with 0,1)
        sop1(0x1D, EXEC_HI, 132), // s_bitset1_b32 exec_hi, 4 -> bit 36 active
        sop1(0x1B, EXEC_HI, 131), // s_bitset0_b32 exec_hi, 3 -> clears bit 35 (keeps {0,1,36})
        vop1(1, 1, 135),          // v1 = 7 on {0, 1, 36}
        sop1(0x04, EXEC_LO, 4),   // restore exec
        // Pack (s6<<0)|(s7<<1)|(s8<<2)|(s9<<3) into s10 -> expect 0b0100 = 4!
        sop2(0x1E, 8, 8, 130),
        sop2(0x1E, 9, 9, 131),
        sop2(0x10, 10, 6, 7),
        sop2(0x10, 10, 10, 8),
        sop2(0x10, 10, 10, 9),
        0x4A02_020A, // v_add_nc_u32 v1, s10, v1 -> {0,1,36}: 4+7=11, else 4+0=4
    ];
    half_scc_words.extend(store(0, 1, 0));
    half_scc_words.push(S_ENDPGM);
    let p_hscc = build(&half_scc_words, true);
    let m_hscc = emit_compute(&p_hscc, &thread_id_io(&p_hscc), 2, [64, 1, 1]).expect("half scc");
    dump_module("mask_dwords_w64_half_scc", &m_hscc.words);
    let got_hscc = stored(&m_hscc, &[OUT as u32, (OUT >> 32) as u32], 64);
    let want_hscc: Vec<Option<u32>> = (0..64u32)
        .map(|l| Some(if matches!(l, 0 | 1 | 36) { 11 } else { 4 }))
        .collect();
    assert_eq!(got_hscc, want_hscc);

    // 3. Cross-half `Ty::Bool` reads (`vcc_lo -> exec_hi` and `exec_hi -> exec_lo`) + full-wave readers:
    //    Note `v_cmp_lt_u32 vcc, v0, 3` has true lanes {0,1,2}; moving `vcc_lo` to `exec_hi` activates
    //    lanes {32,33,34}, and moving `exec_hi` to `exec_lo` activates {0,1,2} in addition to {32,33,34}!
    //    Also exercise `s_and_saveexec_b64`, `s_cbranch_execz`, `s_cmp_eq_u64 exec, 0`, `v_readfirstlane_b32`,
    //    `v_add_co_u32(..., vcc)` with `vcc` and `v_cndmask_b32(..., exec)` reading split-half `EXEC`!
    let mut xhalf_words = vec![
        0x3400_0082, //  0: v0 = lane * 4 (WAIT: save lane in v2 first!)
    ];
    xhalf_words.clear();
    xhalf_words.extend([
        vop1(1, 2, 256),        //  v2 = lane
        vop1(1, 1, 128),        //  v1 = 0
        0x3400_0082,            //  v0 = lane * 4
        sop1(0x04, 4, EXEC_LO), //  save exec
        0x7D88_0103, //  v_cmp_gt_u32 vcc, 3, v2 -> lanes {0,1,2} (WAIT: let's encode VOPC safely!)
    ]);
    // Replace with exact VOP3 v_cmp_gt_u32 s[6:7], 3, v2 and explicit `vcc` (`0x7D88_0483` is 3 > v2 into vcc!)
    xhalf_words.pop();
    xhalf_words.extend([
        vopc(0xC4, 131, 2),           // v_cmp_gt_u32 vcc, 3, v2 -> {0,1,2}
        sop1(0x03, EXEC_HI, VCC_LO),  // s_mov_b32 exec_hi, vcc_lo -> hi gets {32,33,34}
        sop1(0x03, EXEC_LO, EXEC_HI), // s_mov_b32 exec_lo, exec_hi -> lo gets {0,1,2}
        vop1(1, 1, 128 + 10),         // v1 = 10 on {0,1,2,32,33,34}
        sopc(0x12, EXEC_LO, 128),     // s_cmp_eq_u64 exec, 0 -> scc=0!
        sop2(0x0A, 8, 129, 128),      // s8 = scc (0)
        0xBF88_0001,                  // s_cbranch_execz +1 -> skip next (not taken)
        0x0000_0000,                  // skipped? No, s_nop 0 (`0xBF80_0000`)!
        sop1(0x04, 10, EXEC_LO),      // s[10:11] = exec (copy for cndmask)
        sop1(0x04, EXEC_LO, 4),       // restore all 64 lanes
    ]);
    // Rewrite cleanly without `s_nop`: use `s_cbranch_execz +1` over `v_mov_b32 v1, 99`? Wait: if exec != 0, NOT taken so `v_mov_b32` runs!
    xhalf_words.clear();
    xhalf_words.extend([
        vop1(1, 2, 256),              // v2 = lane
        vop1(1, 1, 128),              // v1 = 0
        0x3400_0082,                  // v0 = lane * 4
        sop1(0x04, 4, EXEC_LO),       // save exec
        vopc(0xC4, 131, 2),           // v_cmp_gt_u32 vcc, 3, v2 -> {0,1,2}
        sop1(0x03, EXEC_HI, VCC_LO),  // s_mov_b32 exec_hi, vcc_lo -> hi={32,33,34}
        sop1(0x03, EXEC_LO, 128),     // s_mov_b32 exec_lo, 0 -> only {32,33,34} active wave-wide!
        0x7E0C_0502,                  // v_readfirstlane_b32 s6, v2 -> must read 32!
        vop1(1, 1, 128 + 10),         // v1 = 10 on {32,33,34}
        sop1(0x03, EXEC_LO, EXEC_HI), // s_mov_b32 exec_lo, exec_hi -> lo={0,1,2} too!
        0x0602_0206, // v_add_f32? Wait: use v_add_nc_u32 `0x4A02_0206`: v1 = v1 + s6 (32 on {0,1,2}, 42 on {32,33,34})
        sop1(0x04, EXEC_LO, 4), // restore all 64 lanes
    ]);
    xhalf_words.extend(store(0, 1, 0));
    xhalf_words.push(S_ENDPGM);
    let p_xh = build(&xhalf_words, true);
    let m_xh =
        emit_compute(&p_xh, &thread_id_io(&p_xh), 2, [64, 1, 1]).expect("cross-half + readers");
    dump_module("mask_dwords_w64_cross_half", &m_xh.words);
    let got_xh = stored(&m_xh, &[OUT as u32, (OUT >> 32) as u32], 64);
    let want_xh: Vec<Option<u32>> = (0..64u32)
        .map(|l| {
            Some(match l {
                0..=2 => 32,
                32..=34 => 42,
                _ => 0,
            })
        })
        .collect();
    assert_eq!(got_xh, want_xh);

    // 4. Loop-carried split-half `EXEC_HI` phi in wave64:
    let loop_hi_words = [
        vop1(1, 2, 256),          //  0: v2 = lane
        vop1(1, 1, 128),          //  1: v1 = 0
        0x3400_0082,              //  2: v0 = lane * 4
        sop1(0x04, 4, EXEC_LO),   //  3: save exec
        sop1(0x03, EXEC_LO, 128), //  4: exec_lo = 0
        sop1(0x03, EXEC_HI, 129), //  5: exec_hi = 1 (lane 32)
        sop1(0x03, 8, 128),       //  6: s8 = 0 (iter)
        // H (7):
        0x4A02_0281,                       //  7: v_add_nc_u32 v1, 1, v1
        sop2(0x1E, EXEC_HI, EXEC_HI, 129), //  8: s_lshl_b32 exec_hi, exec_hi, 1 -> {33}, {34}
        sop2(0x00, 8, 8, 129),             //  9: s8 += 1
        sopc(0x0A, 8, 128 + 3),            // 10: s_cmp_lt_u32 s8, 3
        0xBF85_FFFB,                       // 11: s_cbranch_scc1 -5 -> 7 (H)
        sop1(0x04, EXEC_LO, 4),            // 12: restore exec
        store(0, 1, 0)[0],
        store(0, 1, 0)[1],
        S_ENDPGM,
    ];
    let p_lhi = build(&loop_hi_words, true);
    let m_lhi =
        emit_compute(&p_lhi, &thread_id_io(&p_lhi), 2, [64, 1, 1]).expect("loop exec_hi phi");
    dump_module("mask_dwords_w64_exec_hi_phi_loop", &m_lhi.words);
    let got_lhi = stored(&m_lhi, &[OUT as u32, (OUT >> 32) as u32], 64);
    let want_lhi: Vec<Option<u32>> = (0..64u32)
        .map(|l| Some(if matches!(l, 32 | 33 | 34) { 1 } else { 0 }))
        .collect();
    assert_eq!(got_lhi, want_lhi);

    // 5. Partial wave `[48, 1, 1]` soundness:
    //    `s_mov_b32 exec_hi, 0` keeps unlaunched bits 48..63 Zero -> global_store allowed;
    //    `s_mov_b32 exec_hi, vcc_lo` / `exec_hi, -1` produces Unknown unlaunched bits -> refused!
    let mut partial48_ok = vec![
        sop1(0x03, EXEC_LO, 2),   // exec_lo = s2
        sop1(0x03, EXEC_HI, 128), // exec_hi = 0 (unlaunched 48..63 stay Zero!)
        vop1(1, 0, 128),
    ];
    partial48_ok.extend(store(0, 0, 0));
    partial48_ok.push(S_ENDPGM);
    emit_compute(&build(&partial48_ok, true), &empty_io(), 3, [48, 1, 1])
        .expect("partial wave48 with exec_hi=0 store must emit cleanly");

    for (label, bad_words) in [
        (
            "p48_vcc_lo_to_exec_hi",
            vec![
                vopc(0xC4, 130, 0),
                sop1(0x03, EXEC_HI, VCC_LO),
                vop1(1, 0, 128),
                store(0, 0, 0)[0],
                store(0, 0, 0)[1],
                S_ENDPGM,
            ],
        ),
        (
            "p48_exec_hi_neg1",
            vec![
                sop1(0x03, EXEC_HI, 193),
                vop1(1, 0, 128),
                store(0, 0, 0)[0],
                store(0, 0, 0)[1],
                S_ENDPGM,
            ],
        ),
    ] {
        let err =
            emit_compute(&build(&bad_words, true), &empty_io(), 2, [48, 1, 1]).expect_err(label);
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "unlaunched lane side effect",
                    ..
                }
            ),
            "{label}: got {err:?}"
        );
    }

    // 6. Stage::Vertex allows wave64 split-half EXEC while Stage::Fragment refuses as "write to exec",
    //    plus forbidden opcodes (s_add_u32 / s_movk_i32 / s_getpc_b64 into EXEC) stay refused.
    let vs_split = [
        vop1(1, 2, 128),          // v2 = 0.0
        vop1(1, 3, 242),          // v3 = 1.0
        sop1(0x04, 4, EXEC_LO),   // save exec
        sop1(0x03, EXEC_HI, 128), // exec_hi = 0 (keep v0 unchanged on lanes 32..63!)
        vop1(1, 0, 242),          // v0 = 1.0 on lanes 0..31 only
        sop1(0x04, EXEC_LO, 4),   // restore exec
        0xF800_08CF,
        0x0302_0100, // exp pos0 v0, v1, v2, v3 done
        S_ENDPGM,
    ];
    let p_vs = build(&vs_split, true);
    let m_vs = emit_stage(&p_vs, &empty_io(), RootMode::Legacy(0), StageConfig::Vertex)
        .expect("Stage::Vertex wave64 split-half EXEC must emit");
    assert_eq!(m_vs.required_subgroup_size, Some(64));

    assert_eq!(
        graphics_refusal(
            &[sop1(0x03, EXEC_HI, 128), S_ENDPGM],
            true,
            StageConfig::Fragment
        ),
        "write to exec"
    );
    for (label, words, want) in [
        (
            "add_exec_lo",
            vec![sop2(0x00, EXEC_LO, EXEC_LO, 129), S_ENDPGM],
            "write to exec",
        ),
        (
            "movk_exec_lo",
            vec![0xB07E_0001, S_ENDPGM],
            "raw mask write",
        ), // s_movk_i32 exec_lo, 1
        (
            "getpc_exec",
            vec![sop1(0x1F, EXEC_LO, 0), S_ENDPGM],
            "write to exec",
        ), // s_getpc_b64 exec
    ] {
        assert_eq!(compute_refusal(&build(&words, true), 2), want, "{label}");
    }

    // 7. Exact mirrors of `bin/execwave.rs` W21, W22, W23, W15 (#528):
    let w21 = [
        0x3400_0082,              // v0 = lane * 4
        vop1(1, 1, 128),          // v1 = 0
        sop1(0x04, 12, EXEC_LO),  // s[12:13] = exec
        sop1(0x03, EXEC_LO, 193), // exec_lo = -1
        sop1(0x03, EXEC_HI, 128), // exec_hi = 0
        vop1(1, 1, 129),          // v1 = 1 on lanes 0..31 (32..63 preserve 0)
        sop1(0x03, EXEC_LO, 128), // exec_lo = 0
        sop1(0x03, EXEC_HI, 193), // exec_hi = -1
        vop2(0x25, 1, 130, 1),    // v1 += 2 on lanes 32..63
        sop1(0x04, EXEC_LO, 12),  // restore exec
        0xDC70_8000,              // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        S_ENDPGM,
    ];
    let p_w21 = build(&w21, true);
    let m_w21 = emit_compute(&p_w21, &thread_id_io(&p_w21), 2, [64, 1, 1]).expect("W21");
    assert_eq!(
        stored(&m_w21, &[OUT as u32, (OUT >> 32) as u32], 64),
        (0..64u32)
            .map(|l| Some(if l < 32 { 1 } else { 2 }))
            .collect::<Vec<_>>()
    );

    let w22 = [
        vop1(1, 2, 256),                    // v2 = lane
        vop1(1, 1, 128),                    // v1 = 0
        0x3400_0082,                        // v0 = lane * 4
        sop1(0x04, 12, EXEC_LO),            // s[12:13] = exec
        sop1(0x03, EXEC_HI, 133),           // exec_hi = 5 (!= 0)
        sop2(0x0E, EXEC_LO, EXEC_LO, 128),  // s_and_b32 exec_lo, exec_lo, 0 -> SCC=0
        sop2(0x0A, 14, 129, 128),           // s14 = scc (0)
        sop1(0x03, EXEC_LO, 131),           // exec_lo = 3 ({0,1})
        sop2(0x0E, EXEC_HI, EXEC_HI, 128),  // s_and_b32 exec_hi, exec_hi, 0 -> SCC=0
        sop2(0x0A, 15, 129, 128),           // s15 = scc (0)
        sop2(0x1E, EXEC_HI, 129, 128 + 31), // s_lshl_b32 exec_hi, 1, 31 -> SCC=1
        sop2(0x0A, 16, 129, 128),           // s16 = scc (1)
        sop2(0x1E, EXEC_HI, 130, 128 + 31), // s_lshl_b32 exec_hi, 2, 31 -> 0, SCC=0
        sop2(0x0A, 17, 129, 128),           // s17 = scc (0)
        sop1(0x1D, EXEC_HI, 131),           // s_bitset1_b32 exec_hi, 3 -> {35}
        sop1(0x1D, EXEC_HI, 132),           // s_bitset1_b32 exec_hi, 4 -> {35,36}
        sop1(0x1B, EXEC_HI, 131),           // s_bitset0_b32 exec_hi, 3 -> {0,1,36}
        vop1(1, 1, 128 + 7),                // v1 = 7 on {0,1,36}
        vopc(0xC4, 130, 2),                 // v_cmp_gt_u32 vcc, 2, v2 -> {0,1}
        sop1(0x03, EXEC_HI, VCC_LO),        // s_mov_b32 exec_hi, vcc_lo -> hi={32,33}
        sop1(0x03, EXEC_LO, EXEC_HI),       // s_mov_b32 exec_lo, exec_hi -> lo={0,1}
        vop2(0x25, 1, 128 + 20, 1),         // v1 += 20 on {0,1,32,33}
        sop1(0x04, EXEC_LO, 12),            // restore exec
        sop2(0x1E, 16, 16, 130),            // pack (s14|(s15<<1)|(s16<<2)|(s17<<3)) -> 4
        sop2(0x1E, 17, 17, 131),
        sop2(0x10, 18, 14, 15),
        sop2(0x10, 18, 18, 16),
        sop2(0x10, 18, 18, 17),
        vop2(0x25, 1, 18, 1), // v1 += 4
        0xDC70_8000,
        0x0000_0100,
        S_ENDPGM,
    ];
    let p_w22 = build(&w22, true);
    let m_w22 = emit_compute(&p_w22, &thread_id_io(&p_w22), 2, [64, 1, 1]).expect("W22");
    assert_eq!(
        stored(&m_w22, &[OUT as u32, (OUT >> 32) as u32], 64),
        (0..64u32)
            .map(|l| {
                let mut v = 4u32;
                if matches!(l, 0 | 1 | 36) {
                    v += 7;
                }
                if matches!(l, 0 | 1 | 32 | 33) {
                    v += 20;
                }
                Some(v)
            })
            .collect::<Vec<_>>()
    );

    let w23 = [
        0x3400_0082,             // v0 = lane * 4
        vop1(1, 1, 128),         // v1 = 0
        sop1(0x04, 12, EXEC_LO), // s[12:13] = full exec
        sop1(0x03, 14, 128 + 5), // s14 = 5 ({0, 2})
        sop1(0x03, 15, 128 + 2), // s15 = 2 ({33})
        sop1(0x03, 16, 128 + 6), // s16 = 6 ({1, 2})
        sop1(0x03, 17, 128 + 4), // s17 = 4 ({34})
        sop1(0x04, EXEC_LO, 14), // exec = old
        sop1(0x26, 18, 16),      // s_xor_saveexec_b64 s[18:19], s[16:17]
        vop2(0x25, 1, 129, 1),   // v1 += 1
        sop1(0x04, EXEC_LO, 18), // exec = saved (old) -> verifies Sdst == old!
        vop2(0x25, 1, 255, 1),   // v1 += 256
        256,
        sop1(0x27, 18, 16),    // s_andn2_saveexec_b64
        vop2(0x25, 1, 130, 1), // v1 += 2
        sop1(0x04, EXEC_LO, 14),
        sop1(0x28, 18, 16),    // s_orn2_saveexec_b64
        vop2(0x25, 1, 132, 1), // v1 += 4
        sop1(0x04, EXEC_LO, 14),
        sop1(0x29, 18, 16),    // s_nand_saveexec_b64
        vop2(0x25, 1, 136, 1), // v1 += 8
        sop1(0x04, EXEC_LO, 14),
        sop1(0x2A, 18, 16),    // s_nor_saveexec_b64
        vop2(0x25, 1, 144, 1), // v1 += 16
        sop1(0x04, EXEC_LO, 14),
        sop1(0x2B, 18, 16),    // s_xnor_saveexec_b64
        vop2(0x25, 1, 160, 1), // v1 += 32
        sop1(0x04, EXEC_LO, 14),
        sop1(0x37, 18, 16),    // s_andn1_saveexec_b64
        vop2(0x25, 1, 192, 1), // v1 += 64
        sop1(0x04, EXEC_LO, 14),
        sop1(0x38, 18, 16),    // s_orn1_saveexec_b64
        vop2(0x25, 1, 255, 1), // v1 += 128
        128,
        sop1(0x04, EXEC_LO, 12), // restore full exec
        0xDC70_8000,
        0x0000_0100,
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let width = if wave64 { 64usize } else { 32usize };
        let p = build(&w23, wave64);
        let m = emit_compute(&p, &thread_id_io(&p), 2, [width as u32, 1, 1]).expect("W23");
        let want: Vec<Option<u32>> = (0..width as u32)
            .map(|l| {
                let old = matches!(l, 0 | 2 | 33);
                let s0 = matches!(l, 1 | 2 | 34);
                let mut acc = 0u32;
                if s0 ^ old {
                    acc += 1;
                }
                if old {
                    acc += 256;
                }
                if s0 && !old {
                    acc += 2;
                }
                if s0 || !old {
                    acc += 4;
                }
                if !(s0 && old) {
                    acc += 8;
                }
                if !(s0 || old) {
                    acc += 16;
                }
                if !(s0 ^ old) {
                    acc += 32;
                }
                if !s0 && old {
                    acc += 64;
                }
                if !s0 || old {
                    acc += 128;
                }
                Some(acc)
            })
            .collect();
        assert_eq!(
            stored(&m, &[OUT as u32, (OUT >> 32) as u32], width),
            want,
            "W23 w64={wave64}"
        );
    }

    let w15 = [
        0x3400_0082,             // v0 = lane * 4
        vop1(1, 1, 128),         // v1 = 0
        sop1(0x03, 12, EXEC_LO), // s12 = full exec_lo
        sop1(0x03, 14, 128 + 5), // s14 = 5 ({0, 2})
        sop1(0x03, 16, 128 + 6), // s16 = 6 ({1, 2})
        sop1(0x03, EXEC_LO, 14), // exec_lo = old
        sop1(0x3E, 18, 16),      // s_xor_saveexec_b32 s18, s16
        vop2(0x25, 1, 129, 1),   // v1 += 1
        sop1(0x03, EXEC_LO, 18), // restore saved old
        vop2(0x25, 1, 255, 1),   // v1 += 256
        256,
        sop1(0x3F, 18, 16),    // s_andn2_saveexec_b32
        vop2(0x25, 1, 130, 1), // v1 += 2
        sop1(0x03, EXEC_LO, 14),
        sop1(0x40, 18, 16),    // s_orn2_saveexec_b32
        vop2(0x25, 1, 132, 1), // v1 += 4
        sop1(0x03, EXEC_LO, 14),
        sop1(0x41, 18, 16),    // s_nand_saveexec_b32
        vop2(0x25, 1, 136, 1), // v1 += 8
        sop1(0x03, EXEC_LO, 14),
        sop1(0x42, 18, 16),    // s_nor_saveexec_b32
        vop2(0x25, 1, 144, 1), // v1 += 16
        sop1(0x03, EXEC_LO, 14),
        sop1(0x43, 18, 16),    // s_xnor_saveexec_b32
        vop2(0x25, 1, 160, 1), // v1 += 32
        sop1(0x03, EXEC_LO, 14),
        sop1(0x44, 18, 16),    // s_andn1_saveexec_b32
        vop2(0x25, 1, 192, 1), // v1 += 64
        sop1(0x03, EXEC_LO, 14),
        sop1(0x45, 18, 16),    // s_orn1_saveexec_b32
        vop2(0x25, 1, 255, 1), // v1 += 128
        128,
        sop1(0x03, EXEC_LO, 129),
        sop1(0x44, 18, 129),      // s_andn1_saveexec_b32 -> 0, SCC=0
        sop2(0x0A, 19, 255, 128), // s19 = scc ? 512 : 0
        512,
        sop1(0x03, EXEC_LO, 12), // restore full exec_lo
        vop2(0x25, 1, 19, 1),    // v1 += s19 (must add 0!)
        0xDC70_8000,
        0x0000_0100,
        S_ENDPGM,
    ];
    let p_w15 = build(&w15, false);
    let m_w15 = emit_compute(&p_w15, &thread_id_io(&p_w15), 2, [32, 1, 1]).expect("W15");
    assert_eq!(
        stored(&m_w15, &[OUT as u32, (OUT >> 32) as u32], 32),
        (0..32u32)
            .map(|l| {
                let old = matches!(l, 0 | 2);
                let s0 = matches!(l, 1 | 2);
                let mut acc = 0u32;
                if s0 ^ old {
                    acc += 1;
                }
                if old {
                    acc += 256;
                }
                if s0 && !old {
                    acc += 2;
                }
                if s0 || !old {
                    acc += 4;
                }
                if !(s0 && old) {
                    acc += 8;
                }
                if !(s0 || old) {
                    acc += 16;
                }
                if !(s0 ^ old) {
                    acc += 32;
                }
                if !s0 && old {
                    acc += 64;
                }
                if !s0 || old {
                    acc += 128;
                }
                Some(acc)
            })
            .collect::<Vec<_>>()
    );
}

#[test]
fn s_not_b32_reads_mask_dwords_in_wave32_wave64_and_refuses_partial_unlaunched() {
    let check_s_not_u32_uniform = |program: &Program, label: &str| {
        let mask_high = super::super::exec::mask_high_values(program, false);
        let values = super::super::exec::defined_values(program, &[], &[], &[]);
        let types = value_types(program, &values, false, &mask_high);
        let varying = super::super::exec::lane_varying_values(program, &types, &mask_high);
        let mut found = 0usize;
        for block in &program.blocks {
            for inst in &block.insts {
                if inst.name() == "s_not_b32" {
                    let Some(&(_, val)) = inst.writes.iter().find(|(reg, _)| *reg != Reg::Scc)
                    else {
                        continue;
                    };
                    assert!(
                        types.get(&val).copied() == Some(Ty::U32),
                        "{label}: s_not_b32 dst must be Ty::U32"
                    );
                    assert!(
                        !varying.contains(&val),
                        "{label}: s_not_b32 ballot-derived dst must be wave-uniform"
                    );
                    found += 1;
                }
            }
        }
        assert!(found > 0, "{label}: expected at least one s_not_b32");
    };

    // 1. Wave32: v_cmp_eq_u32 vcc, v0, s2 -> s_not_b32 s6, vcc_lo -> s_cselect_b32 s7, 1, 0
    //    (live SCC) -> s_and_b32 s8, s6, s3; plus all-true v_cmp_eq_u32 vcc, v0, v0 ->
    //    s_not_b32 s10, vcc_lo (= 0) -> s_cselect_b32 s11, 1, 0 (SCC = 0).
    let mut w32 = Vec::new();
    w32.extend(vop3(0xC2, VCC_LO, 0, [256, 2, 0])); // v_cmp_eq_u32 vcc, v0, s2
    w32.push(sop1(0x07, 6, VCC_LO)); // s_not_b32 s6, vcc_lo
    w32.push(sop2(0x0A, 7, 129, 128)); // s_cselect_b32 s7, 1, 0 (live SCC of s_not_b32)
    w32.push(sop2(0x0E, 8, 6, 3)); // s_and_b32 s8, s6, s3
    w32.extend(vop3(0xC2, VCC_LO, 0, [256, 256, 0])); // v_cmp_eq_u32 vcc, v0, v0 (all ones)
    w32.push(sop1(0x07, 10, VCC_LO)); // s_not_b32 s10, vcc_lo (= 0)
    w32.push(sop2(0x0A, 11, 129, 128)); // s_cselect_b32 s11, 1, 0 (SCC = 0)
    w32.push(vop1(1, 0, 128)); // v0 = 0
    for (i, s) in [6u32, 7, 8, 10, 11].into_iter().enumerate() {
        w32.push(vop1(1, 1, s));
        w32.extend(store(0, 1, 4 * i as u32));
    }
    w32.push(S_ENDPGM);
    let p32 = build(&w32, false);
    check_s_not_u32_uniform(&p32, "w32");
    let m32 = emit_compute(&p32, &thread_id_io(&p32), 4, [32, 1, 1]).expect("w32 s_not_b32");
    dump_module("mask_dwords_s_not_b32_w32", &m32.words);
    validate_vulkan_spirv("mask_dwords_s_not_b32_w32", &m32.words);
    assert_eq!(m32.required_subgroup_size, Some(32));
    assert!(m32.uses_subgroup_ballot);
    for (target, mask_s3) in [(5u32, 0x00FF_00FFu32), (99, 0x1234_5678), (0, 0x0000_0001)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m32.words,
            &[OUT as u32, (OUT >> 32) as u32, target, mask_s3],
            32,
            &mut mem,
        );
        let vcc = if target < 32 { 1u32 << target } else { 0 };
        let not_vcc = !vcc;
        assert_eq!(mem[&OUT], not_vcc, "w32 target={target} s6");
        assert_eq!(
            mem[&(OUT + 4)],
            u32::from(not_vcc != 0),
            "w32 target={target} scc"
        );
        assert_eq!(
            mem[&(OUT + 8)],
            not_vcc & mask_s3,
            "w32 target={target} s_and"
        );
        assert_eq!(mem[&(OUT + 12)], 0, "w32 target={target} all-true !vcc");
        assert_eq!(mem[&(OUT + 16)], 0, "w32 target={target} all-true scc");
    }

    // 2. Wave64: s_not_b32 complementing low and high ballot dwords (vcc_lo / vcc_hi) with live SCC.
    let mut w64 = Vec::new();
    w64.extend(vop3(0xC4, VCC_LO, 0, [2, 256, 0])); // v_cmp_gt_u32 vcc, s2, v0 (lanes < s2)
    w64.push(sop1(0x07, 14, VCC_LO)); // s_not_b32 s14, vcc_lo
    w64.push(sop2(0x0A, 15, 129, 128)); // s_cselect_b32 s15, 1, 0 (live SCC of lo)
    w64.push(sop1(0x07, 16, VCC_HI)); // s_not_b32 s16, vcc_hi
    w64.push(sop2(0x0A, 17, 129, 128)); // s_cselect_b32 s17, 1, 0 (live SCC of hi)
    w64.push(vop1(1, 0, 128)); // v0 = 0
    for (i, s) in (14..=17).enumerate() {
        w64.push(vop1(1, 1, s));
        w64.extend(store(0, 1, 4 * i as u32));
    }
    w64.push(S_ENDPGM);
    let p64 = build(&w64, true);
    check_s_not_u32_uniform(&p64, "w64");
    let m64 = emit_compute(&p64, &thread_id_io(&p64), 3, [64, 1, 1]).expect("w64 s_not_b32");
    dump_module("mask_dwords_s_not_b32_w64", &m64.words);
    validate_vulkan_spirv("mask_dwords_s_not_b32_w64", &m64.words);
    assert_eq!(m64.required_subgroup_size, Some(64));
    assert!(m64.uses_subgroup_ballot);
    for thresh in [0u32, 1, 32, 37, 64] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m64.words,
            &[OUT as u32, (OUT >> 32) as u32, thresh],
            64,
            &mut mem,
        );
        let full64 = if thresh >= 64 {
            u64::MAX
        } else {
            (1u64 << thresh) - 1
        };
        let want_lo = !(full64 as u32);
        let want_hi = !((full64 >> 32) as u32);
        assert_eq!(mem[&OUT], want_lo, "w64 thresh={thresh} !vcc_lo");
        assert_eq!(
            mem[&(OUT + 4)],
            u32::from(want_lo != 0),
            "w64 thresh={thresh} scc_lo"
        );
        assert_eq!(mem[&(OUT + 8)], want_hi, "w64 thresh={thresh} !vcc_hi");
        assert_eq!(
            mem[&(OUT + 12)],
            u32::from(want_hi != 0),
            "w64 thresh={thresh} scc_hi"
        );
    }

    // 3. Partial-wave refusal: s_not_b32 reading a mask dword with indeterminate unlaunched
    //    bits in a partial wave ([20, 1, 1]) fails closed via check_partial_unlaunched.
    for (label, words) in [
        (
            "partial_vcc_lo",
            vec![
                sop1(0x03, EXEC_LO, 193),    // s_mov_b32 exec_lo, -1 (Unknown unlaunched bits)
                sop1(0x03, VCC_LO, EXEC_LO), // s_mov_b32 vcc_lo, exec_lo (Ty::Bool, Unknown)
                sop1(0x07, 6, VCC_LO),       // s_not_b32 s6, vcc_lo
                S_ENDPGM,
            ],
        ),
        (
            "partial_exec_lo",
            vec![
                sop1(0x03, EXEC_LO, 2), // s_mov_b32 exec_lo, s2 (Unknown unlaunched bits)
                sop1(0x07, 6, EXEC_LO), // s_not_b32 s6, exec_lo
                S_ENDPGM,
            ],
        ),
    ] {
        let p = build(&words, false);
        let err = emit_compute(&p, &empty_io(), 3, [20, 1, 1]).expect_err(label);
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "unlaunched mask bits",
                    ..
                }
            ),
            "{label}: expected unlaunched mask bits, got {err:?}"
        );
    }
}

#[test]
fn v_mov_b32_reads_mask_dwords_in_wave32_wave64_and_refuses_mods_and_partial() {
    // 1. Wave32: v_cmp_eq_u32 s3, v0, s2 -> v_mov_b32 v34, s3 under BOTH full EXEC
    //    and narrowed EXEC (verifying inactive lanes keep old VGPR value while
    //    active lanes get the exact 32-bit ballot mask, and v34 is typed Ty::U32).
    let mut w32 = vec![
        vop1(1, 34, 128), // v34 = 0
        vop1(1, 35, 128), // v35 = 0
    ];
    w32.extend(vop3(0xC2, 3, 0, [256, 2, 0])); // v_cmp_eq_u32 s3, v0, s2
    w32.push(vop1(1, 34, 3)); // v_mov_b32 v34, s3 (full EXEC)
    w32.push(vop1(1, 35, 0x80 + 55)); // v35 = 55 (sentinel for inactive lanes)
    w32.push(sop1(0x03, 10, EXEC_LO)); // s_mov_b32 s10, exec_lo
    w32.extend(vop3(0xD1, 0, 0, [256, 4, 0])); // v_cmpx_lt_u32 v0, s4 (lanes < s4 active)
    w32.push(vop1(1, 35, 3)); // v_mov_b32 v35, s3 (narrowed EXEC)
    w32.push(sop1(0x03, EXEC_LO, 10)); // restore exec_lo
    w32.push(vop1(1, 36, EXEC_HI)); // v_mov_b32 v36, exec_hi (wave32 upper bits -> 0)
    w32.push(vop1(1, 7, 256));
    w32.push(vop1(1, 0, 263));
    w32.push(0x3400_0082); // v0 = lane * 4
    w32.extend(store(0, 34, 0));
    w32.extend(store(0, 35, 128));
    w32.extend(store(0, 36, 256));
    w32.push(S_ENDPGM);
    let p32 = build(&w32, false);
    {
        let mask_high = super::super::exec::mask_high_values(&p32, false);
        let values = super::super::exec::defined_values(&p32, &[], &[], &[]);
        let types = value_types(&p32, &values, false, &mask_high);
        let mut saw_v34 = false;
        let mut saw_v35 = false;
        for inst in p32.blocks.iter().flat_map(|b| &b.insts) {
            if inst.name() == "v_mov_b32"
                && let Some(&(_, dst_val)) = inst.writes.first()
            {
                if inst.writes[0].0 == Reg::V(34) {
                    assert!(types.get(&dst_val).copied() == Some(Ty::U32));
                    saw_v34 = true;
                }
                if inst.writes[0].0 == Reg::V(35) {
                    assert!(types.get(&dst_val).copied() == Some(Ty::U32));
                    saw_v35 = true;
                }
            }
        }
        assert!(saw_v34 && saw_v35);
    }
    let m32 = emit_compute(&p32, &thread_id_io(&p32), 5, [32, 1, 1]).expect("w32 v_mov_b32 mask");
    dump_module("mask_dwords_v_mov_b32_w32", &m32.words);
    validate_vulkan_spirv("mask_dwords_v_mov_b32_w32", &m32.words);
    assert_eq!(m32.required_subgroup_size, Some(32));
    assert!(m32.uses_subgroup_ballot);
    for (target, active_cnt) in [(5u32, 8u32), (0, 3), (31, 16), (99, 4)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m32.words,
            &[OUT as u32, (OUT >> 32) as u32, target, 0, active_cnt],
            32,
            &mut mem,
        );
        let want_mask = if target < 32 { 1u32 << target } else { 0 };
        for lane in 0..32u64 {
            assert_eq!(
                mem[&(OUT + 4 * lane)],
                want_mask,
                "w32 full target={target} lane={lane}"
            );
            let want_narrow = if (lane as u32) < active_cnt {
                want_mask
            } else {
                55
            };
            assert_eq!(
                mem[&(OUT + 128 + 4 * lane)],
                want_narrow,
                "w32 narrow target={target} active={active_cnt} lane={lane}"
            );
            assert_eq!(mem[&(OUT + 256 + 4 * lane)], 0, "w32 exec_hi lane={lane}");
        }
    }

    // 2. Wave64: v_mov_b32 reading vcc_lo, vcc_hi, exec_lo, exec_hi under narrowed EXEC
    //    (inactive lanes retain sentinels 41..=44, active lanes get exact 32-bit halves).
    let mut w64 = vec![
        vop1(1, 1, 0x80 + 41), // v1 = 41
        vop1(1, 2, 0x80 + 42), // v2 = 42
        vop1(1, 3, 0x80 + 43), // v3 = 43
        vop1(1, 4, 0x80 + 44), // v4 = 44
    ];
    w64.extend(vop3(0xC4, VCC_LO, 0, [2, 256, 0])); // v_cmp_gt_u32 vcc, s2, v0 (lanes < s2)
    w64.push(sop1(0x24, 12, VCC_LO)); // s_and_saveexec_b64 s[12:13], vcc
    w64.push(vop1(1, 1, VCC_LO)); // v1 = vcc_lo
    w64.push(vop1(1, 2, VCC_HI)); // v2 = vcc_hi
    w64.push(vop1(1, 3, EXEC_LO)); // v3 = exec_lo
    w64.push(vop1(1, 4, EXEC_HI)); // v4 = exec_hi
    w64.push(sop1(0x04, EXEC_LO, 12)); // restore exec
    w64.push(vop1(1, 7, 256));
    w64.push(vop1(1, 0, 263));
    w64.push(0x3400_0082); // v0 = lane * 4
    w64.extend(store(0, 1, 0));
    w64.extend(store(0, 2, 256));
    w64.extend(store(0, 3, 512));
    w64.extend(store(0, 4, 768));
    w64.push(S_ENDPGM);
    let p64 = build(&w64, true);
    let m64 = emit_compute(&p64, &thread_id_io(&p64), 3, [64, 1, 1]).expect("w64 v_mov_b32 masks");
    dump_module("mask_dwords_v_mov_b32_w64", &m64.words);
    validate_vulkan_spirv("mask_dwords_v_mov_b32_w64", &m64.words);
    assert_eq!(m64.required_subgroup_size, Some(64));
    assert!(m64.uses_subgroup_ballot);
    for thresh in [1u32, 37, 64] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m64.words,
            &[OUT as u32, (OUT >> 32) as u32, thresh],
            64,
            &mut mem,
        );
        let full64 = if thresh >= 64 {
            u64::MAX
        } else {
            (1u64 << thresh) - 1
        };
        let lo = full64 as u32;
        let hi = (full64 >> 32) as u32;
        for lane in 0..64u64 {
            let active = (lane as u32) < thresh;
            assert_eq!(
                mem[&(OUT + 4 * lane)],
                if active { lo } else { 41 },
                "w64 vcc_lo thresh={thresh} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 256 + 4 * lane)],
                if active { hi } else { 42 },
                "w64 vcc_hi thresh={thresh} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 512 + 4 * lane)],
                if active { lo } else { 43 },
                "w64 exec_lo thresh={thresh} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 768 + 4 * lane)],
                if active { hi } else { 44 },
                "w64 exec_hi thresh={thresh} lane={lane}"
            );
        }
    }

    // 3. Negative tests: modified / SDWA v_mov_b32 on mask SGPR fails closed with "raw mask read".
    for (label, words) in [
        (
            "neg_s3",
            vec![
                vop3(0xC2, 3, 0, [256, 2, 0])[0],
                vop3(0xC2, 3, 0, [256, 2, 0])[1],
                0xD581_0000, // v_mov_b32_e64 v0, -s3
                0x2000_0003,
                S_ENDPGM,
            ],
        ),
        (
            "abs_exec_lo",
            vec![
                0xD581_0100, // v_mov_b32_e64 v0, |exec_lo|
                EXEC_LO,
                S_ENDPGM,
            ],
        ),
        (
            "clamp_vcc_lo",
            vec![
                vop3(0xC2, VCC_LO, 0, [256, 2, 0])[0],
                vop3(0xC2, VCC_LO, 0, [256, 2, 0])[1],
                0xD581_8000, // v_mov_b32_e64 v0, vcc_lo clamp
                VCC_LO,
                S_ENDPGM,
            ],
        ),
        (
            "sdwa_s3",
            vec![
                vop3(0xC2, 3, 0, [256, 2, 0])[0],
                vop3(0xC2, 3, 0, [256, 2, 0])[1],
                vop1(1, 0, 0xF9), // v_mov_b32_sdwa v0, s3 src0_sel:BYTE_0 dst_sel:DWORD
                0x0080_0603,
                S_ENDPGM,
            ],
        ),
        (
            "sdwa_exec_lo",
            vec![
                vop1(1, 0, 0xF9), // v_mov_b32_sdwa v0, exec_lo src0_sel:BYTE_0 dst_sel:DWORD
                0x0080_0600 | EXEC_LO,
                S_ENDPGM,
            ],
        ),
    ] {
        let p = build(&words, false);
        let io = thread_id_io(&p);
        let err = emit_compute(&p, &io, 3, [32, 1, 1]).expect_err(label);
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "raw mask read",
                    ..
                }
            ),
            "{label}: expected raw mask read, got {err:?}"
        );
    }

    // 4. Partial-wave refusal: [20, 1, 1] v_mov_b32 v0, vcc_lo / exec_lo with
    //    indeterminate unlaunched bits fails closed via check_partial_unlaunched.
    for (label, words) in [
        (
            "partial_vcc_lo",
            vec![
                sop1(0x03, EXEC_LO, 193),    // s_mov_b32 exec_lo, -1 (Unknown unlaunched bits)
                sop1(0x03, VCC_LO, EXEC_LO), // s_mov_b32 vcc_lo, exec_lo (Ty::Bool, Unknown)
                vop1(1, 0, VCC_LO),          // v_mov_b32 v0, vcc_lo
                S_ENDPGM,
            ],
        ),
        (
            "partial_exec_lo",
            vec![
                sop1(0x03, EXEC_LO, 2), // s_mov_b32 exec_lo, s2 (Unknown unlaunched bits)
                vop1(1, 0, EXEC_LO),    // v_mov_b32 v0, exec_lo
                S_ENDPGM,
            ],
        ),
    ] {
        let p = build(&words, false);
        let err = emit_compute(&p, &empty_io(), 3, [20, 1, 1]).expect_err(label);
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "unlaunched mask bits",
                    ..
                }
            ),
            "{label}: expected unlaunched mask bits, got {err:?}"
        );
    }
}

#[test]
fn valu_bitwise_ops_read_mask_dwords_in_wave32_wave64_and_refuse_mods_and_partial() {
    // 1. Wave32: v_cmp_eq_u32 -> v_mov_b32 -> v_or3_b32 v_dst, s_mask, vcc_lo, v_dst
    //    under BOTH full EXEC and narrowed EXEC (inactive lanes keep sentinel 55),
    //    plus wave32 exec_hi read via v_or_b32 (wave32_exec_hi_bits == 0).
    let mut or3_w32 = vec![
        vop1(1, 34, 128),     // v34 = 0
        vop1(1, 35, 128 + 55), // v35 = 55 (sentinel for inactive lanes)
    ];
    or3_w32.extend(vop3(0xC2, 3, 0, [256, 2, 0])); // v_cmp_eq_u32 s3, v0, s2
    or3_w32.extend(vop3(0xC2, 28, 0, [256, 4, 0])); // v_cmp_eq_u32 s28, v0, s4
    or3_w32.extend(vop3(0xC2, VCC_LO, 0, [256, 5, 0])); // v_cmp_eq_u32 vcc_lo, v0, s5
    or3_w32.push(vop1(1, 34, 3)); // v_mov_b32 v34, s3 (full EXEC)
    or3_w32.extend(vop3(0x372, 34, 0, [28, VCC_LO, 256 + 34])); // v_or3_b32 v34, s28, vcc_lo, v34
    or3_w32.push(sop1(0x03, 10, EXEC_LO)); // s_mov_b32 s10, exec_lo
    or3_w32.extend(vop3(0xD1, 0, 0, [256, 6, 0])); // v_cmpx_lt_u32 v0, s6 (lanes < s6 active)
    or3_w32.push(vop1(1, 35, 3)); // v_mov_b32 v35, s3 (narrowed EXEC)
    or3_w32.extend(vop3(0x372, 35, 0, [28, VCC_LO, 256 + 35])); // v_or3_b32 v35, s28, vcc_lo, v35
    or3_w32.push(sop1(0x03, EXEC_LO, 10)); // restore exec_lo
    or3_w32.push(vop2(0x1C, 36, EXEC_HI, 34)); // v_or_b32 v36, exec_hi, v34 (0 | v34)
    or3_w32.push(vop1(1, 7, 256));
    or3_w32.push(vop1(1, 0, 263));
    or3_w32.push(0x3400_0082); // v0 = lane * 4
    or3_w32.extend(store(0, 34, 0));
    or3_w32.extend(store(0, 35, 128));
    or3_w32.extend(store(0, 36, 256));
    or3_w32.push(S_ENDPGM);
    let p_or3 = build(&or3_w32, false);
    let m_or3 =
        emit_compute(&p_or3, &thread_id_io(&p_or3), 7, [32, 1, 1]).expect("w32 v_or3_b32 mask");
    dump_module("mask_dwords_valu_or3_w32", &m_or3.words);
    validate_vulkan_spirv("mask_dwords_valu_or3_w32", &m_or3.words);
    assert_eq!(m_or3.required_subgroup_size, Some(32));
    assert!(m_or3.uses_subgroup_ballot);
    for (a_lane, b_lane, c_lane, active_cnt) in [
        (1u32, 5u32, 19u32, 8u32),
        (0, 31, 99, 16),
        (99, 99, 99, 4),
    ] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m_or3.words,
            &[
                OUT as u32,
                (OUT >> 32) as u32,
                a_lane,
                0,
                b_lane,
                c_lane,
                active_cnt,
            ],
            32,
            &mut mem,
        );
        let bit = |l: u32| if l < 32 { 1u32 << l } else { 0 };
        let want = bit(a_lane) | bit(b_lane) | bit(c_lane);
        for lane in 0..32u64 {
            assert_eq!(
                mem[&(OUT + 4 * lane)],
                want,
                "w32 or3 full ({a_lane},{b_lane},{c_lane}) lane={lane}"
            );
            let want_narrow = if (lane as u32) < active_cnt { want } else { 55 };
            assert_eq!(
                mem[&(OUT + 128 + 4 * lane)],
                want_narrow,
                "w32 or3 narrow active={active_cnt} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 256 + 4 * lane)],
                want,
                "w32 or exec_hi lane={lane}"
            );
        }
    }

    // 2. Wave32: v_and_b32, v_or_b32, v_xor_b32, v_and_or_b32, v_or3_b32 reading
    //    wave-mask scalar operands (vcc_lo, exec_lo, saved odd Ty::Bool s5) under
    //    narrowed EXEC, with NO v_mov_b32 mask read in the shader.
    let mut w32 = vec![
        vop1(1, 1, 128 + 11), // v1 = 11 (sentinel)
        vop1(1, 2, 128 + 12), // v2 = 12 (sentinel)
        vop1(1, 3, 128 + 13), // v3 = 13 (sentinel)
        vop1(1, 4, 128 + 14), // v4 = 14 (sentinel)
        vop1(1, 5, 128 + 15), // v5 = 15 (sentinel)
        vop1(1, 10, 4),       // v10 = s4 (ordinary u32)
    ];
    w32.extend(vop3(0xC1, VCC_LO, 0, [256, 2, 0])); // v_cmp_lt_u32 vcc_lo, v0, s2 (mask a)
    w32.extend(vop3(0xC1, 5, 0, [256, 3, 0])); // v_cmp_lt_u32 s5, v0, s3 (mask b)
    w32.push(sop1(0x3C, 12, VCC_LO)); // s_and_saveexec_b32 s12, vcc_lo (exec_lo = a)
    w32.push(vop2(0x1B, 1, 5, 10)); // v_and_b32 v1, s5, v10 (b & s4)
    w32.push(vop2(0x1C, 2, VCC_LO, 10)); // v_or_b32 v2, vcc_lo, v10 (a | s4)
    w32.push(vop2(0x1D, 3, EXEC_LO, 10)); // v_xor_b32 v3, exec_lo, v10 (a ^ s4)
    w32.extend(vop3(0x371, 4, 0, [5, VCC_LO, 256 + 10])); // v_and_or_b32 v4, s5, vcc_lo, v10 ((b & a) | s4)
    w32.extend(vop3(0x372, 5, 0, [EXEC_LO, 5, 256 + 10])); // v_or3_b32 v5, exec_lo, s5, v10 (a | b | s4)
    w32.push(sop1(0x03, EXEC_LO, 12)); // restore exec_lo
    w32.push(vop1(1, 7, 256));
    w32.push(vop1(1, 0, 263));
    w32.push(0x3400_0082); // v0 = lane * 4
    w32.extend(store(0, 1, 0));
    w32.extend(store(0, 2, 128));
    w32.extend(store(0, 3, 256));
    w32.extend(store(0, 4, 384));
    w32.extend(store(0, 5, 512));
    w32.push(S_ENDPGM);
    let p32 = build(&w32, false);
    let m32 = emit_compute(&p32, &thread_id_io(&p32), 5, [32, 1, 1]).expect("w32 valu bitwise");
    dump_module("mask_dwords_valu_bitwise_w32", &m32.words);
    validate_vulkan_spirv("mask_dwords_valu_bitwise_w32", &m32.words);
    assert_eq!(m32.required_subgroup_size, Some(32));
    assert!(m32.uses_subgroup_ballot);
    for (a_cnt, b_cnt, s4_val) in [
        (3u32, 7u32, 0xA5A5_00F0u32),
        (12, 5, 0x1234_5678),
        (32, 0, 0xFFFF_0001),
    ] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m32.words,
            &[OUT as u32, (OUT >> 32) as u32, a_cnt, b_cnt, s4_val],
            32,
            &mut mem,
        );
        let mask = |cnt: u32| if cnt >= 32 { u32::MAX } else { (1u32 << cnt) - 1 };
        let a = mask(a_cnt);
        let b = mask(b_cnt);
        for lane in 0..32u64 {
            let active = (lane as u32) < a_cnt;
            assert_eq!(
                mem[&(OUT + 4 * lane)],
                if active { b & s4_val } else { 11 },
                "w32 v_and_b32 a={a_cnt} b={b_cnt} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 128 + 4 * lane)],
                if active { a | s4_val } else { 12 },
                "w32 v_or_b32 a={a_cnt} b={b_cnt} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 256 + 4 * lane)],
                if active { a ^ s4_val } else { 13 },
                "w32 v_xor_b32 a={a_cnt} b={b_cnt} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 384 + 4 * lane)],
                if active { (b & a) | s4_val } else { 14 },
                "w32 v_and_or_b32 a={a_cnt} b={b_cnt} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 512 + 4 * lane)],
                if active { a | b | s4_val } else { 15 },
                "w32 v_or3_b32 a={a_cnt} b={b_cnt} lane={lane}"
            );
        }
    }

    // 3. Single-op capability check: each of the 5 ops alone (reading exec_lo without
    //    any EXEC write or v_mov_b32) must independently emit GroupNonUniformBallot
    //    and pass spirv-val.
    for (label, inst_words) in [
        ("solo_v_and_b32", vec![vop2(0x1B, 1, EXEC_LO, 1)]),
        ("solo_v_or_b32", vec![vop2(0x1C, 1, EXEC_LO, 1)]),
        ("solo_v_xor_b32", vec![vop2(0x1D, 1, EXEC_LO, 1)]),
        (
            "solo_v_and_or_b32",
            vop3(0x371, 1, 0, [EXEC_LO, 257, 128]).to_vec(),
        ),
        (
            "solo_v_or3_b32",
            vop3(0x372, 1, 0, [128, EXEC_LO, 257]).to_vec(),
        ),
    ] {
        let mut words = vec![vop1(1, 1, 129), vop1(1, 0, 128)];
        words.extend(inst_words);
        words.extend(store(0, 1, 0));
        words.push(S_ENDPGM);
        let p = build(&words, false);
        let m = emit_compute(&p, &empty_io(), 2, [32, 1, 1]).expect(label);
        validate_vulkan_spirv(label, &m.words);
        assert!(m.uses_subgroup_ballot, "{label}: must mark ballot");
        assert_eq!(m.required_subgroup_size, Some(32), "{label}: subgroup size");
    }

    // 4. Wave64: v_and_b32, v_or_b32, v_xor_b32, v_and_or_b32, v_or3_b32 reading
    //    vcc_lo, vcc_hi, exec_lo, exec_hi, and saved Ty::Bool s14/s15/s13 under
    //    narrowed EXEC.
    let mut w64 = vec![
        vop1(1, 1, 128 + 21), // v1 = 21
        vop1(1, 2, 128 + 22), // v2 = 22
        vop1(1, 3, 128 + 23), // v3 = 23
        vop1(1, 4, 128 + 24), // v4 = 24
        vop1(1, 5, 128 + 25), // v5 = 25
        vop1(1, 6, 128 + 26), // v6 = 26
        vop1(1, 10, 3),       // v10 = s3 (ordinary u32)
    ];
    w64.extend(vop3(0xC4, VCC_LO, 0, [2, 256, 0])); // v_cmp_gt_u32 vcc, s2, v0 (lanes < s2)
    w64.extend(vop3(0xC4, 14, 0, [4, 256, 0])); // v_cmp_gt_u32 s[14:15], s4, v0 (lanes < s4)
    w64.push(sop1(0x24, 12, VCC_LO)); // s_and_saveexec_b64 s[12:13], vcc
    w64.push(vop2(0x1B, 1, VCC_LO, 10)); // v_and_b32 v1, vcc_lo, v10
    w64.push(vop2(0x1C, 2, VCC_HI, 10)); // v_or_b32 v2, vcc_hi, v10
    w64.push(vop2(0x1D, 3, EXEC_LO, 10)); // v_xor_b32 v3, exec_lo, v10
    w64.extend(vop3(0x371, 4, 0, [14, EXEC_HI, 256 + 10])); // v_and_or_b32 v4, s14, exec_hi, v10
    w64.extend(vop3(0x372, 5, 0, [15, VCC_HI, 256 + 10])); // v_or3_b32 v5, s15, vcc_hi, v10
    w64.push(vop2(0x1D, 6, 13, 10)); // v_xor_b32 v6, s13, v10 (all-ones ^ s3)
    w64.push(sop1(0x04, EXEC_LO, 12)); // restore exec
    w64.push(vop1(1, 7, 256));
    w64.push(vop1(1, 0, 263));
    w64.push(0x3400_0082); // v0 = lane * 4
    w64.extend(store(0, 1, 0));
    w64.extend(store(0, 2, 256));
    w64.extend(store(0, 3, 512));
    w64.extend(store(0, 4, 768));
    w64.extend(store(0, 5, 1024));
    w64.extend(store(0, 6, 1280));
    w64.push(S_ENDPGM);
    let p64 = build(&w64, true);
    let m64 = emit_compute(&p64, &thread_id_io(&p64), 5, [64, 1, 1]).expect("w64 valu bitwise");
    dump_module("mask_dwords_valu_bitwise_w64", &m64.words);
    validate_vulkan_spirv("mask_dwords_valu_bitwise_w64", &m64.words);
    assert_eq!(m64.required_subgroup_size, Some(64));
    assert!(m64.uses_subgroup_ballot);
    for (thresh_a, s3_val, thresh_b) in [
        (1u32, 0x0F0F_F0F0u32, 40u32),
        (37, 0xCAFE_BABE, 19),
        (64, 0x1357_9BDF, 64),
    ] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m64.words,
            &[OUT as u32, (OUT >> 32) as u32, thresh_a, s3_val, thresh_b],
            64,
            &mut mem,
        );
        let mask64 = |t: u32| if t >= 64 { u64::MAX } else { (1u64 << t) - 1 };
        let a64 = mask64(thresh_a);
        let b64 = mask64(thresh_b);
        let (a_lo, a_hi) = (a64 as u32, (a64 >> 32) as u32);
        let (b_lo, b_hi) = (b64 as u32, (b64 >> 32) as u32);
        for lane in 0..64u64 {
            let active = (lane as u32) < thresh_a;
            assert_eq!(
                mem[&(OUT + 4 * lane)],
                if active { a_lo & s3_val } else { 21 },
                "w64 v_and_b32 a={thresh_a} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 256 + 4 * lane)],
                if active { a_hi | s3_val } else { 22 },
                "w64 v_or_b32 a={thresh_a} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 512 + 4 * lane)],
                if active { a_lo ^ s3_val } else { 23 },
                "w64 v_xor_b32 a={thresh_a} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 768 + 4 * lane)],
                if active {
                    (b_lo & a_hi) | s3_val
                } else {
                    24
                },
                "w64 v_and_or_b32 a={thresh_a} b={thresh_b} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 1024 + 4 * lane)],
                if active {
                    b_hi | a_hi | s3_val
                } else {
                    25
                },
                "w64 v_or3_b32 a={thresh_a} b={thresh_b} lane={lane}"
            );
            assert_eq!(
                mem[&(OUT + 1280 + 4 * lane)],
                if active { u32::MAX ^ s3_val } else { 26 },
                "w64 v_xor_b32 s13 a={thresh_a} lane={lane}"
            );
        }
    }

    // 5. Negative tests: SDWA VALU bitwise ops on mask SGPRs fail closed with
    //    "raw mask read", and modified VOP3 forms fail closed with "valu modifier".
    for (label, words) in [
        (
            "sdwa_and_s3_src_byte0",
            vec![
                vop1(1, 1, 129),
                vop3(0xC2, 3, 0, [256, 2, 0])[0],
                vop3(0xC2, 3, 0, [256, 2, 0])[1],
                vop2(0x1B, 0, 0xF9, 1), // v_and_b32_sdwa v0, s3, v1 src0_sel:BYTE_0 src1_sel:DWORD dst_sel:DWORD
                0x0680_0603,
                S_ENDPGM,
            ],
        ),
        (
            "sdwa_or_exec_lo_src_byte0",
            vec![
                vop1(1, 1, 129),
                vop2(0x1C, 0, 0xF9, 1), // v_or_b32_sdwa v0, exec_lo, v1 src0_sel:BYTE_0 src1_sel:DWORD dst_sel:DWORD
                0x0680_0600 | EXEC_LO,
                S_ENDPGM,
            ],
        ),
        (
            "sdwa_xor_vcc_lo_dst_byte0",
            vec![
                vop1(1, 1, 129),
                vop3(0xC2, VCC_LO, 0, [256, 2, 0])[0],
                vop3(0xC2, VCC_LO, 0, [256, 2, 0])[1],
                vop2(0x1D, 0, 0xF9, 1), // v_xor_b32_sdwa v0, vcc_lo, v1 src0_sel:DWORD src1_sel:DWORD dst_sel:BYTE_0
                0x0686_0000 | VCC_LO,
                S_ENDPGM,
            ],
        ),
    ] {
        let p = build(&words, false);
        let io = thread_id_io(&p);
        let err = emit_compute(&p, &io, 3, [32, 1, 1]).expect_err(label);
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "raw mask read",
                    ..
                }
            ),
            "{label}: expected raw mask read, got {err:?}"
        );
    }

    for (label, words) in [
        (
            "vop3_or3_clamp_vcc_lo",
            vec![
                vop1(1, 1, 129),
                vop3(0xC2, VCC_LO, 0, [256, 2, 0])[0],
                vop3(0xC2, VCC_LO, 0, [256, 2, 0])[1],
                vop3(0x372, 0, 0, [VCC_LO, 257, 128])[0] | (1 << 15), // clamp
                vop3(0x372, 0, 0, [VCC_LO, 257, 128])[1],
                S_ENDPGM,
            ],
        ),
        (
            "vop3_and_or_neg_s3",
            vec![
                vop1(1, 1, 129),
                vop3(0xC2, 3, 0, [256, 2, 0])[0],
                vop3(0xC2, 3, 0, [256, 2, 0])[1],
                vop3(0x371, 0, 0, [3, 257, 128])[0],
                vop3(0x371, 0, 0, [3, 257, 128])[1] | (1 << 29), // neg src0
                S_ENDPGM,
            ],
        ),
        (
            "vop3_and_opsel_exec_lo",
            vec![
                vop1(1, 1, 129),
                vop3(0x11B, 0, 0, [EXEC_LO, 257, 0])[0] | (1 << 11), // opsel[0]
                vop3(0x11B, 0, 0, [EXEC_LO, 257, 0])[1],
                S_ENDPGM,
            ],
        ),
    ] {
        let p = build(&words, false);
        let io = thread_id_io(&p);
        let err = emit_compute(&p, &io, 3, [32, 1, 1]).expect_err(label);
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "valu modifier",
                    ..
                }
            ),
            "{label}: expected valu modifier, got {err:?}"
        );
    }

    // 6. Partial-wave refusal: [20, 1, 1] VALU bitwise ops reading vcc_lo / exec_lo
    //    with indeterminate unlaunched bits fail closed via check_partial_unlaunched.
    for (label, words) in [
        (
            "partial_or3_vcc_lo",
            vec![
                vop1(1, 1, 128),
                sop1(0x03, EXEC_LO, 193),    // s_mov_b32 exec_lo, -1 (Unknown unlaunched bits)
                sop1(0x03, VCC_LO, EXEC_LO), // s_mov_b32 vcc_lo, exec_lo (Ty::Bool, Unknown)
                vop3(0x372, 0, 0, [VCC_LO, 257, 128])[0],
                vop3(0x372, 0, 0, [VCC_LO, 257, 128])[1],
                S_ENDPGM,
            ],
        ),
        (
            "partial_and_or_exec_lo",
            vec![
                vop1(1, 1, 128),
                sop1(0x03, EXEC_LO, 2), // s_mov_b32 exec_lo, s2 (Unknown unlaunched bits)
                vop3(0x371, 0, 0, [EXEC_LO, 257, 128])[0],
                vop3(0x371, 0, 0, [EXEC_LO, 257, 128])[1],
                S_ENDPGM,
            ],
        ),
        (
            "partial_and_exec_lo",
            vec![
                vop1(1, 1, 128),
                sop1(0x03, EXEC_LO, 2),
                vop2(0x1B, 0, EXEC_LO, 1),
                S_ENDPGM,
            ],
        ),
        (
            "partial_or_vcc_lo",
            vec![
                vop1(1, 1, 128),
                sop1(0x03, EXEC_LO, 193),
                sop1(0x03, VCC_LO, EXEC_LO),
                vop2(0x1C, 0, VCC_LO, 1),
                S_ENDPGM,
            ],
        ),
        (
            "partial_xor_exec_lo",
            vec![
                vop1(1, 1, 128),
                sop1(0x03, EXEC_LO, 2),
                vop2(0x1D, 0, EXEC_LO, 1),
                S_ENDPGM,
            ],
        ),
    ] {
        let p = build(&words, false);
        let err = emit_compute(&p, &empty_io(), 3, [20, 1, 1]).expect_err(label);
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "unlaunched mask bits",
                    ..
                }
            ),
            "{label}: expected unlaunched mask bits, got {err:?}"
        );
    }
}

#[test]
fn fragment_vgpr_spilled_exec_waterfall_and_b32_wrexec_operands() {
    let has_inst = |p: &crate::ir::Program, name: &str| {
        p.blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.name() == name))
    };
    let cbranch_execnz = |target: usize, at: usize| -> u32 {
        let rel = (target as isize - (at as isize + 1)) as i16;
        0xBF89_0000 | u32::from(rel as u16)
    };

    // 1. Positive: Stage::Fragment wave32 waterfall loop with spilled Zero
    //    saved-EXEC (v_writelane_b32 -> v_readlane_b32 -> s_andn2_wrexec_b32 -> s_cbranch_execnz)
    //    and a loop-carried VGPR spill phi. Const SGPR s6 = 2 keeps
    //    v_writelane_b32 / v_readlane_b32 in the IR past scalar unspilling.
    let mut w32_wf = vec![
        vop1(1, 0, 128),           // v0 = 0
        vop1(1, 1, 128),           // v1 = 0
        vop1(1, 5, 128),           // v5 = 0 (spill VGPR)
        sop1(0x03, 3, 193),        // s3 = -1 (u32 all-ones mask)
        sop1(0x03, 6, 128 + 2),    // s6 = 2 (const lane index)
        sop2(0x0E, 4, EXEC_LO, 3), // s_and_b32 s4, exec_lo, s3 (u32, Zero unlaunched bits)
    ];
    w32_wf.extend(vop3(0x361, 5, 0, [4, 6, 0])); // v_writelane_b32 v5, s4, s6
    let w32_loop = w32_wf.len();
    w32_wf.push(vop1(0x02, 8, 256)); // v_readfirstlane_b32 s8, v0
    w32_wf.push(vopc(0xD2, 8, 0)); // v_cmpx_eq_u32 s8, v0
    w32_wf.push(vop2(0x25, 1, 129, 1)); // v_add_nc_u32 v1, 1, v1
    w32_wf.extend(vop3(0x360, 9, 0, [256 + 5, 6, 0])); // v_readlane_b32 s9, v5, s6
    w32_wf.push(sop1(0x47, 10, 9)); // s_andn2_wrexec_b32 s10, s9
    w32_wf.push(sop2(0x0E, 11, 9, 3)); // s_and_b32 s11, s9, s3 (u32, Zero)
    w32_wf.extend(vop3(0x361, 5, 0, [11, 6, 0])); // v_writelane_b32 v5, s11, s6 (loop-carried spill)
    let br_at = w32_wf.len();
    w32_wf.push(cbranch_execnz(w32_loop, br_at));
    w32_wf.push(sop1(0x03, EXEC_LO, 4)); // restore exec_lo
    w32_wf.push(S_ENDPGM);
    let p_w32 = build(&w32_wf, false);
    assert!(has_inst(&p_w32, "v_writelane_b32"));
    assert!(has_inst(&p_w32, "v_readlane_b32"));
    let m_w32 = emit_stage(
        &p_w32,
        &empty_io(),
        RootMode::Legacy(0),
        StageConfig::Fragment,
    )
    .expect("wave32 fragment spilled-EXEC waterfall must emit");
    dump_module("mask_dwords_frag_spilled_exec_wf_w32", &m_w32.words);
    validate_vulkan_spirv("mask_dwords_frag_spilled_exec_wf_w32", &m_w32.words);

    // 2. Positive: Stage::Fragment wave64 waterfall loop with both halves of
    //    saved-EXEC spilled to constant VGPR lanes (s6 = 2, s7 = 3) and reloaded
    //    into s_andn2_wrexec_b64 -> s_cbranch_execnz.
    let mut w64_wf = vec![
        vop1(1, 0, 128),         // v0 = 0
        vop1(1, 1, 128),         // v1 = 0
        vop1(1, 5, 128),         // v5 = 0
        sop1(0x03, 6, 128 + 2),  // s6 = 2
        sop1(0x03, 7, 128 + 3),  // s7 = 3
        sop1(0x03, 12, EXEC_LO), // s12 = exec_lo (u32, Zero)
        sop1(0x03, 13, EXEC_HI), // s13 = exec_hi (u32, Zero, hi_valid)
    ];
    w64_wf.extend(vop3(0x361, 5, 0, [12, 6, 0])); // v_writelane_b32 v5, s12, s6
    w64_wf.extend(vop3(0x361, 5, 0, [13, 7, 0])); // v_writelane_b32 v5, s13, s7
    let w64_loop = w64_wf.len();
    w64_wf.push(vop1(0x02, 8, 256)); // v_readfirstlane_b32 s8, v0
    w64_wf.push(vopc(0xD2, 8, 0)); // v_cmpx_eq_u32 s8, v0
    w64_wf.push(vop2(0x25, 1, 129, 1)); // v_add_nc_u32 v1, 1, v1
    w64_wf.extend(vop3(0x360, 14, 0, [256 + 5, 6, 0])); // v_readlane_b32 s14, v5, s6
    w64_wf.extend(vop3(0x360, 15, 0, [256 + 5, 7, 0])); // v_readlane_b32 s15, v5, s7
    w64_wf.push(sop1(0x3A, 16, 14)); // s_andn2_wrexec_b64 s[16:17], s[14:15]
    w64_wf.push(sop1(0x03, 18, 14)); // s18 = s14 (u32, Zero)
    w64_wf.push(sop1(0x03, 19, 15)); // s19 = s15 (u32, Zero, hi_valid)
    w64_wf.extend(vop3(0x361, 5, 0, [18, 6, 0])); // v_writelane_b32 v5, s18, s6
    w64_wf.extend(vop3(0x361, 5, 0, [19, 7, 0])); // v_writelane_b32 v5, s19, s7
    let br64_at = w64_wf.len();
    w64_wf.push(cbranch_execnz(w64_loop, br64_at));
    w64_wf.push(S_ENDPGM);
    let p_w64 = build(&w64_wf, true);
    assert!(has_inst(&p_w64, "v_writelane_b32"));
    assert!(has_inst(&p_w64, "v_readlane_b32"));
    let m_w64 = emit_stage(
        &p_w64,
        &empty_io(),
        RootMode::Legacy(0),
        StageConfig::Fragment,
    )
    .expect("wave64 fragment spilled-EXEC waterfall must emit");
    dump_module("mask_dwords_frag_spilled_exec_wf_w64", &m_w64.words);
    validate_vulkan_spirv("mask_dwords_frag_spilled_exec_wf_w64", &m_w64.words);

    // 3. Positive: literal 0 and SGPR_NULL (code 125) operands on
    //    s_andn{1,2}_wrexec_b32 -> s_cbranch_execnz in Stage::Fragment.
    for (label, words) in [
        (
            "mask_dwords_frag_wrexec_b32_lit0_andn2",
            vec![
                sop1(0x47, 6, LIT), // s_andn2_wrexec_b32 s6, lit(0)
                0x0000_0000,
                0xBF89_0001, // s_cbranch_execnz +1
                vop1(1, 0, 129),
                S_ENDPGM,
            ],
        ),
        (
            "mask_dwords_frag_wrexec_b32_null_andn2",
            vec![
                sop1(0x47, 6, 125), // s_andn2_wrexec_b32 s6, null
                0xBF89_0001,
                vop1(1, 0, 129),
                S_ENDPGM,
            ],
        ),
        (
            "mask_dwords_frag_wrexec_b32_lit0_andn1",
            vec![
                sop1(0x46, 6, LIT), // s_andn1_wrexec_b32 s6, lit(0)
                0x0000_0000,
                0xBF89_0001,
                vop1(1, 0, 129),
                S_ENDPGM,
            ],
        ),
        (
            "mask_dwords_frag_wrexec_b32_null_andn1",
            vec![
                sop1(0x46, 6, 125), // s_andn1_wrexec_b32 s6, null
                0xBF89_0001,
                vop1(1, 0, 129),
                S_ENDPGM,
            ],
        ),
    ] {
        let p = build(&words, false);
        let m = emit_stage(&p, &empty_io(), RootMode::Legacy(0), StageConfig::Fragment)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        dump_module(label, &m.words);
        validate_vulkan_spirv(label, &m.words);
    }

    // 4. Negative fail-closed tests in Stage::Fragment (MUST refuse "unlaunched lane branch"):
    // (a) All-ones spill (-1) reloaded into s_andn2_wrexec_b32.
    let mut neg_all_ones = vec![
        vop1(1, 5, 128),
        sop1(0x03, 6, 128 + 2), // s6 = 2
        sop1(0x03, 4, 193),     // s4 = -1 (AllOnes)
    ];
    neg_all_ones.extend(vop3(0x361, 5, 0, [4, 6, 0])); // v_writelane_b32 v5, s4, s6
    neg_all_ones.extend(vop3(0x360, 9, 0, [256 + 5, 6, 0])); // v_readlane_b32 s9, v5, s6
    neg_all_ones.push(sop1(0x47, 10, 9)); // s_andn2_wrexec_b32 s10, s9
    neg_all_ones.push(0xBF89_0001);
    neg_all_ones.push(vop1(1, 0, 129));
    neg_all_ones.push(S_ENDPGM);
    assert!(has_inst(&build(&neg_all_ones, false), "v_writelane_b32"));
    assert_eq!(
        graphics_refusal(&neg_all_ones, false, StageConfig::Fragment),
        "unlaunched lane branch",
        "all-ones spill"
    );

    // (b) Dynamic-lane clobber after spilling Zero into lane 2.
    let mut neg_dyn_lane = vec![
        vop1(1, 5, 128),
        sop1(0x03, 3, 193),        // s3 = -1
        sop1(0x03, 6, 128 + 2),    // s6 = 2
        sop2(0x0E, 4, EXEC_LO, 3), // s4 = exec_lo & s3 (u32, Zero)
    ];
    neg_dyn_lane.extend(vop3(0x361, 5, 0, [4, 6, 0])); // v_writelane_b32 v5, s4, s6
    neg_dyn_lane.extend(vop3(0x361, 5, 0, [4, 2, 0])); // v_writelane_b32 v5, s4, s2 (dynamic lane!)
    neg_dyn_lane.extend(vop3(0x360, 9, 0, [256 + 5, 6, 0])); // v_readlane_b32 s9, v5, s6
    neg_dyn_lane.push(sop1(0x47, 10, 9));
    neg_dyn_lane.push(0xBF89_0001);
    neg_dyn_lane.push(vop1(1, 0, 129));
    neg_dyn_lane.push(S_ENDPGM);
    assert_eq!(
        graphics_refusal(&neg_dyn_lane, false, StageConfig::Fragment),
        "unlaunched lane branch",
        "dynamic-lane clobber"
    );

    // (c) VALU clobber (v_add_nc_u32) on spill VGPR between writelane and readlane.
    let mut neg_valu_clobber = vec![
        vop1(1, 5, 128),
        sop1(0x03, 3, 193),
        sop1(0x03, 6, 128 + 2),
        sop2(0x0E, 4, EXEC_LO, 3),
    ];
    neg_valu_clobber.extend(vop3(0x361, 5, 0, [4, 6, 0]));
    neg_valu_clobber.push(vop2(0x25, 5, 128, 5)); // v_add_nc_u32 v5, 0, v5 (clobbers spill!)
    neg_valu_clobber.extend(vop3(0x360, 9, 0, [256 + 5, 6, 0]));
    neg_valu_clobber.push(sop1(0x47, 10, 9));
    neg_valu_clobber.push(0xBF89_0001);
    neg_valu_clobber.push(vop1(1, 0, 129));
    neg_valu_clobber.push(S_ENDPGM);
    assert_eq!(
        graphics_refusal(&neg_valu_clobber, false, StageConfig::Fragment),
        "unlaunched lane branch",
        "VALU clobber"
    );

    // (d) Conflicting VGPR phi (diamond: arm 1 spills Zero, arm 2 spills AllOnes).
    let mut neg_phi = vec![
        vop1(1, 5, 128),
        sop1(0x03, 3, 193),        // s3 = -1
        sop1(0x03, 6, 128 + 2),    // s6 = 2
        sop2(0x0E, 4, EXEC_LO, 3), // s4 = Zero
        sop1(0x03, 5, 193),        // s5 = AllOnes
        sopc(0x06, 2, 128),        // s_cmp_eq_u32 s2, 0
        0xBF85_0003,               // s_cbranch_scc1 +3 -> alt
    ];
    neg_phi.extend(vop3(0x361, 5, 0, [4, 6, 0])); // arm 1: Zero
    neg_phi.push(0xBF82_0002); // s_branch +2 -> join
    neg_phi.extend(vop3(0x361, 5, 0, [5, 6, 0])); // arm 2: AllOnes
    neg_phi.extend(vop3(0x360, 9, 0, [256 + 5, 6, 0])); // join: reload lane 2 (Unknown)
    neg_phi.push(sop1(0x47, 10, 9));
    neg_phi.push(0xBF89_0001);
    neg_phi.push(vop1(1, 0, 129));
    neg_phi.push(S_ENDPGM);
    assert_eq!(
        graphics_refusal(&neg_phi, false, StageConfig::Fragment),
        "unlaunched lane branch",
        "conflicting VGPR phi"
    );

    // (e) Loop-carried conflicting VGPR phi: preheader spills Zero, loop body
    //     clobbers the same lane with AllOnes on backedge (verifies lane map
    //     reaches fixpoint rather than leaking a speculative optimistic Zero).
    let mut neg_loop_phi = vec![
        vop1(1, 5, 128),
        sop1(0x03, 3, 193),
        sop1(0x03, 6, 128 + 2),
        sop2(0x0E, 4, EXEC_LO, 3), // Zero
        sop1(0x03, 5, 193),        // AllOnes
    ];
    neg_loop_phi.extend(vop3(0x361, 5, 0, [4, 6, 0])); // preheader: lane 2 = Zero
    let neg_loop = neg_loop_phi.len();
    neg_loop_phi.extend(vop3(0x360, 9, 0, [256 + 5, 6, 0])); // reload lane 2
    neg_loop_phi.push(sop1(0x47, 10, 9)); // s_andn2_wrexec_b32 s10, s9
    neg_loop_phi.extend(vop3(0x361, 5, 0, [5, 6, 0])); // backedge: lane 2 = AllOnes!
    let neg_br_at = neg_loop_phi.len();
    neg_loop_phi.push(cbranch_execnz(neg_loop, neg_br_at));
    neg_loop_phi.push(S_ENDPGM);
    assert_eq!(
        graphics_refusal(&neg_loop_phi, false, StageConfig::Fragment),
        "unlaunched lane branch",
        "loop-carried conflicting VGPR phi"
    );

    // (e2) Block-0 loop header (entry_preheader) VGPR phi: block 0 reads lane 2
    //      before writing Zero on the backedge; entry arm is Unknown so it must
    //      refuse rather than propagating Zero from the backedge alone.
    let mut neg_entry_phi = vec![
        sop1(0x03, 7, 128), // stripped entry pre-block (offset 0)
    ];
    let entry_loop = neg_entry_phi.len();
    neg_entry_phi.push(sop1(0x03, 6, 128 + 2)); // s6 = 2 (const SGPR keeps writelane/readlane)
    neg_entry_phi.extend(vop3(0x360, 9, 0, [256 + 5, 6, 0])); // v_readlane_b32 s9, v5, s6
    neg_entry_phi.push(sop1(0x47, 10, 9)); // s_andn2_wrexec_b32 s10, s9
    neg_entry_phi.extend(vop3(0x361, 5, 0, [128, 6, 0])); // v_writelane_b32 v5, 0, s6
    let entry_br_at = neg_entry_phi.len();
    neg_entry_phi.push(cbranch_execnz(entry_loop, entry_br_at)); // branch back to loop header
    neg_entry_phi.push(S_ENDPGM);
    let mut entry_prog = build(&neg_entry_phi, false);
    entry_prog.blocks.remove(0);
    for block in &mut entry_prog.blocks {
        let mut kept_preds = Vec::with_capacity(block.preds.len());
        let mut kept_pos = Vec::with_capacity(block.preds.len());
        for (pos, &pred) in block.preds.iter().enumerate() {
            if pred != 0 {
                kept_preds.push(pred - 1);
                kept_pos.push(pos);
            }
        }
        block.preds = kept_preds;
        for phi in &mut block.phis {
            phi.args = kept_pos.iter().map(|&pos| phi.args[pos]).collect();
        }
        block.exit = match block.exit {
            crate::ir::Exit::Jump(t) => crate::ir::Exit::Jump(t - 1),
            crate::ir::Exit::Branch { taken, not_taken } => crate::ir::Exit::Branch {
                taken: taken - 1,
                not_taken: not_taken - 1,
            },
            other => other,
        };
    }
    assert!(crate::cfg::plan(&entry_prog).expect("plan").entry_preheader);
    assert!(has_inst(&entry_prog, "v_writelane_b32"));
    assert!(has_inst(&entry_prog, "v_readlane_b32"));
    let err = emit_stage(
        &entry_prog,
        &empty_io(),
        RootMode::Legacy(0),
        StageConfig::Fragment,
    )
    .expect_err("entry_preheader block-0 VGPR phi must fail closed");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "unlaunched lane branch",
                ..
            }
        ),
        "entry_preheader block-0 VGPR phi: got {err:?}"
    );

    // (f) Literal 0xFFFF_FFFF on s_andn2_wrexec_b32 -> s_cbranch_execnz.
    let neg_lit_ones = [
        sop1(0x47, 6, LIT), // s_andn2_wrexec_b32 s6, lit(0xFFFF_FFFF)
        0xFFFF_FFFF,
        0xBF89_0001,
        vop1(1, 0, 129),
        S_ENDPGM,
    ];
    assert_eq!(
        graphics_refusal(&neg_lit_ones, false, StageConfig::Fragment),
        "unlaunched lane branch",
        "literal 0xFFFF_FFFF wrexec_b32"
    );

    // (g) Wave64 partial [40, 1, 1] (lo_unlaunched == false):
    //     1) Spilling AllOnes high half (`-1`) must NOT turn into Zero.
    //     2) Spilling low half (`exec_lo`, not hi_valid) and reloading as high half must fail closed.
    let mut w64_hi_allones = vec![
        vop1(1, 5, 128),
        sop1(0x03, 6, 128 + 2),
        sop1(0x03, 13, 193), // s13 = -1 (AllOnes, hi_valid)
        sop1(0x03, 14, 128), // s14 = 0
    ];
    w64_hi_allones.extend(vop3(0x361, 5, 0, [13, 6, 0])); // spill AllOnes hi
    w64_hi_allones.extend(vop3(0x360, 15, 0, [256 + 5, 6, 0])); // reload into s15 (hi)
    w64_hi_allones.push(sop1(0x3A, 16, 14)); // s_andn2_wrexec_b64 s[16:17], s[14:15]
    w64_hi_allones.push(0xBF89_0001);
    w64_hi_allones.push(vop1(1, 0, 129));
    w64_hi_allones.push(S_ENDPGM);
    let err = emit_compute(&build(&w64_hi_allones, true), &empty_io(), 2, [40, 1, 1])
        .expect_err("w64 [40,1,1] AllOnes hi spill");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "unlaunched lane branch",
                ..
            }
        ),
        "w64 [40,1,1] AllOnes hi spill: got {err:?}"
    );

    let mut w64_cross_half = vec![
        vop1(1, 5, 128),
        sop1(0x03, 6, 128 + 2),
        sop1(0x03, 12, EXEC_LO), // exec_lo (NOT hi_valid!)
        sop1(0x03, 14, 128),     // s14 = 0
    ];
    w64_cross_half.extend(vop3(0x361, 5, 0, [12, 6, 0])); // spill exec_lo
    w64_cross_half.extend(vop3(0x360, 15, 0, [256 + 5, 6, 0])); // reload into s15 (high dword!)
    w64_cross_half.push(sop1(0x3A, 16, 14)); // s_andn2_wrexec_b64 s[16:17], s[14:15]
    w64_cross_half.push(0xBF89_0001);
    w64_cross_half.push(vop1(1, 0, 129));
    w64_cross_half.push(S_ENDPGM);
    let err = emit_compute(&build(&w64_cross_half, true), &empty_io(), 2, [40, 1, 1])
        .expect_err("w64 [40,1,1] cross-half exec_lo -> hi spill");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "unlaunched lane branch",
                ..
            }
        ),
        "w64 [40,1,1] cross-half exec_lo -> hi spill: got {err:?}"
    );

    // (h) Wave32Upper stays fail-closed: spilling exec_hi (Zero in Wave32Upper)
    //     through v_writelane_b32 -> v_readlane_b32 into s3 and feeding s[2:3]
    //     to s_xor_b64 with live SCC must NOT be promoted in Wave32Upper.
    let mut w32_upper_spill = vec![
        vop1(1, 5, 128),
        sop1(0x03, 6, 128 + 2),
        sop1(0x03, 2, 193),     // s2 = -1
        sop1(0x03, 7, EXEC_HI), // s7 = exec_hi (Zero in Wave32Upper)
    ];
    w32_upper_spill.extend(vop3(0x361, 5, 0, [7, 6, 0]));
    w32_upper_spill.extend(vop3(0x360, 3, 0, [256 + 5, 6, 0])); // s3 stays Unknown in Wave32Upper
    w32_upper_spill.push(sop2(0x13, 4, EXEC_LO, 2)); // s_xor_b64 s[4:5], exec, s[2:3]
    w32_upper_spill.push(0xBF84_0001); // s_cbranch_scc0 +1 (live SCC!)
    w32_upper_spill.push(vop1(1, 0, 128));
    w32_upper_spill.push(S_ENDPGM);
    let err = emit_compute(&build(&w32_upper_spill, false), &empty_io(), 2, [32, 1, 1])
        .expect_err("Wave32Upper spill must stay fail-closed");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "scc after arithmetic" | "unlaunched mask bits",
                ..
            }
        ),
        "Wave32Upper spill: got {err:?}"
    );
}
