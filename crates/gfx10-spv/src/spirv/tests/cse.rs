//! Dominator-tree CSE, undecorated `OpCopyObject` elision, round-trip
//! `OpBitcast` cancellation, dominance-safe `OpBitcast(phi)`/`OpBitReverse(const)`
//! hoisting, and outlined `smem_load_x4` tests: SPIR-V validation plus
//! interpreter behavioral equivalence across branches, divergent `EXEC` masks,
//! special float bits, null addresses, and wait-guarded coherent loads.

use super::*;
use crate::spirv::cse::DISABLE_CSE;
use crate::spirv::cse::eliminate_common_subexprs;
use std::collections::BTreeMap;

const OUT: u64 = 0x0000_0001_0000_4000;
const IN_BUF: u64 = 0x0000_0002_0000_1000;
const OUT_BUF: u64 = 0x0000_0002_0000_2000;
const S_ENDPGM: u32 = 0xBF81_0000;
const OP_TYPE_INT: u32 = 21;
const OP_BIT_REVERSE: u32 = 204;
const OP_ATOMIC_LOAD_OP: u32 = 227;

struct CseDisableGuard;

impl CseDisableGuard {
    fn disable() -> Self {
        DISABLE_CSE.set(true);
        Self
    }
}

impl Drop for CseDisableGuard {
    fn drop(&mut self) {
        DISABLE_CSE.set(false);
    }
}

fn emit_before_after(emit: impl Fn() -> SpirvModule) -> (SpirvModule, SpirvModule) {
    let after = emit();
    let second = emit();
    assert_eq!(after.words, second.words, "emission must be deterministic");
    let before = {
        let _guard = CseDisableGuard::disable();
        emit()
    };
    (before, after)
}

fn inst_count(words: &[u32]) -> usize {
    instructions(words).len()
}

fn count_op(words: &[u32], opcode: u32) -> usize {
    instructions(words)
        .iter()
        .filter(|(op, _)| *op == opcode)
        .count()
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const fn s_branch(rel: i32) -> u32 {
    0xBF82_0000 | ((rel as u32) & 0xFFFF)
}

const fn s_cbranch_scc0(rel: i32) -> u32 {
    0xBF84_0000 | ((rel as u32) & 0xFFFF)
}

const fn s_cbranch_scc1(rel: i32) -> u32 {
    0xBF85_0000 | ((rel as u32) & 0xFFFF)
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn s_load_dwordx4(sdst: u32, sbase: u32, offset: u32, glc: bool) -> [u32; 2] {
    [
        0xF408_0000 | ((glc as u32) << 16) | ((sdst & 0x7F) << 6) | ((sbase >> 1) & 0x3F),
        0xFA00_0000 | (offset & 0x1F_FFFF),
    ]
}

const fn s_buffer_load_dword(sdst: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        0xF420_0000 | ((sdst & 0x7F) << 6) | ((sbase >> 1) & 0x3F),
        0xFA00_0000 | (offset & 0x1F_FFFF),
    ]
}

const fn buffer_load_dword(
    vdst: u32,
    vaddr: u32,
    srsrc: u32,
    offen: bool,
    offset: u16,
) -> [u32; 2] {
    [
        0xE030_0000 | ((offen as u32) << 12) | ((offset as u32) & 0xFFF),
        (0x7D << 24) | ((srsrc >> 2) << 16) | (vdst << 8) | vaddr,
    ]
}

const fn buffer_store_dword(
    vdata: u32,
    vaddr: u32,
    srsrc: u32,
    offen: bool,
    offset: u16,
) -> [u32; 2] {
    [
        0xE070_0000 | ((offen as u32) << 12) | ((offset as u32) & 0xFFF),
        (0x7D << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr,
    ]
}

const fn global_store(vaddr: u32, vdata: u32, saddr: u32, offset: u32) -> [u32; 2] {
    [
        0xDC70_8000 | (offset & 0xFFF),
        ((saddr & 0x7F) << 16) | ((vdata & 0xFF) << 8) | (vaddr & 0xFF),
    ]
}

fn synthetic_module(insts: &[(u32, &[u32])], bound: u32) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, bound, 0];
    for &(op, operands) in insts {
        words.push(((operands.len() as u32 + 1) << 16) | op);
        words.extend_from_slice(operands);
    }
    words
}

/// Position (instruction index) of the instruction defining `id`, if present.
fn inst_pos_of_def(insts: &[(u32, &[u32])], opcode: u32, id: u32) -> Option<usize> {
    insts
        .iter()
        .position(|(op, ops)| *op == opcode && ops.get(1) == Some(&id))
}

#[test]
fn synthetic_dominator_cse_copy_elision_and_hoisting() {
    // Types: 1=void, 2=u32, 3=f32, 4=bool, 5=fn(void)->void,
    //        6=const u32(1), 7=const u32(2), 8=const bool(true), 9=const u32(0x1234_5678)
    // Function 10:
    //   b0 (20):
    //     30 = IAdd(u32, 6, 7)
    //     31 = IAdd(u32, 7, 6)          -- commuted duplicate -> eliminated -> 30
    //     32 = IAdd(u32, 6, 7) [Decorate NoContraction] -- decorated -> KEPT
    //     33 = Bitcast(f32, 30)
    //     34 = Bitcast(u32, 33)         -- round-trip u32->f32->u32 -> eliminated -> 30
    //     35 = CopyObject(u32, 34)      -- undecorated -> elided -> 30
    //     36 = CopyObject(u32, 30) [Decorate NoContraction] -- decorated -> KEPT
    //     37 = BitReverse(u32, 9)       -- single-use const BitReverse -> NOT hoisted
    //     BranchConditional 8 -> b1(21), b2(22)
    //   b1 (21):
    //     40 = IAdd(u32, 30, 6)         -- sibling THEN
    //     41 = Bitcast(f32, 30)         -- dominated by 33 in b0 -> eliminated -> 33
    //     43 = BitReverse(u32, 6)       -- repeated const BitReverse -> hoisted to b0
    //     Branch b3(23)
    //   b2 (22):
    //     42 = IAdd(u32, 30, 6)         -- sibling ELSE (b1 does NOT dominate b2 -> KEPT)
    //     44 = BitReverse(u32, 6)       -- duplicate of hoisted 43 -> eliminated -> 43
    //     Branch b3(23)
    //   b3 (23):
    //     50 = Phi(u32, (40, 21), (42, 22))
    //     51 = IAdd(u32, 35, 50)        -- operand 35 rewritten to 30
    //     BranchConditional 8 -> b4(24), b5(25)
    //   b4 (24):
    //     52 = Bitcast(f32, 50)         -- repeated Bitcast(phi) -> hoisted to b3 after phi
    //     Branch b6(26)
    //   b5 (25):
    //     53 = Bitcast(f32, 50)         -- duplicate of hoisted 52 -> eliminated -> 52
    //     Branch b6(26)
    //   b6 (26):
    //     54 = Phi(f32, (52, 24), (53, 25)) -- both rewritten to 52
    //     Return
    let raw = synthetic_module(
        &[
            (OP_DECORATE, &[32, 0]),
            (OP_DECORATE, &[36, 0]),
            (OP_TYPE_VOID, &[1]),
            (OP_TYPE_INT, &[2, 32, 0]),
            (OP_TYPE_FLOAT, &[3, 32]),
            (OP_TYPE_BOOL, &[4]),
            (OP_TYPE_FUNCTION, &[5, 1]),
            (OP_CONSTANT, &[2, 6, 1]),
            (OP_CONSTANT, &[2, 7, 2]),
            (OP_CONSTANT_TRUE, &[4, 8]),
            (OP_CONSTANT, &[2, 9, 0x1234_5678]),
            (OP_FUNCTION, &[1, 10, 0, 5]),
            (OP_LABEL, &[20]),
            (OP_IADD, &[2, 30, 6, 7]),
            (OP_IADD, &[2, 31, 7, 6]),
            (OP_IADD, &[2, 32, 6, 7]),
            (OP_BITCAST, &[3, 33, 30]),
            (OP_BITCAST, &[2, 34, 33]),
            (OP_COPY_OBJECT, &[2, 35, 34]),
            (OP_COPY_OBJECT, &[2, 36, 30]),
            (OP_BIT_REVERSE, &[2, 37, 9]),
            (OP_SELECTION_MERGE, &[23, 0]),
            (OP_BRANCH_CONDITIONAL, &[8, 21, 22]),
            (OP_LABEL, &[21]),
            (OP_IADD, &[2, 40, 30, 6]),
            (OP_BITCAST, &[3, 41, 30]),
            (OP_BIT_REVERSE, &[2, 43, 6]),
            (OP_BRANCH, &[23]),
            (OP_LABEL, &[22]),
            (OP_IADD, &[2, 42, 30, 6]),
            (OP_BIT_REVERSE, &[2, 44, 6]),
            (OP_BRANCH, &[23]),
            (OP_LABEL, &[23]),
            (OP_PHI, &[2, 50, 40, 21, 42, 22]),
            (OP_IADD, &[2, 51, 35, 50]),
            (OP_SELECTION_MERGE, &[26, 0]),
            (OP_BRANCH_CONDITIONAL, &[8, 24, 25]),
            (OP_LABEL, &[24]),
            (OP_BITCAST, &[3, 52, 50]),
            (OP_BRANCH, &[26]),
            (OP_LABEL, &[25]),
            (OP_BITCAST, &[3, 53, 50]),
            (OP_BRANCH, &[26]),
            (OP_LABEL, &[26]),
            (OP_PHI, &[3, 54, 52, 24, 53, 25]),
            (OP_RETURN, &[]),
            (OP_FUNCTION_END, &[]),
        ],
        64,
    );

    let optimized = eliminate_common_subexprs(raw.clone());
    assert_eq!(
        inst_count(&optimized),
        inst_count(&raw) - 6,
        "eliminates commuted add (31), round-trip bitcast (34), undecorated copy (35), \
         dominated bitcast (41), duplicate hoisted BitReverse (44), and duplicate hoisted Bitcast (53)"
    );

    let opt_insts = instructions(&optimized);
    // Decorated ids 32 and 36 remain intact.
    assert!(defined_by(&opt_insts, OP_IADD, 32).is_some());
    assert!(defined_by(&opt_insts, OP_COPY_OBJECT, 36).is_some());
    // Undecorated CopyObject 35 is elided and its user 51 reads 30 directly.
    assert!(defined_by(&opt_insts, OP_COPY_OBJECT, 35).is_none());
    let add51 = defined_by(&opt_insts, OP_IADD, 51).expect("51 kept");
    assert_eq!(add51[2], 30, "51 rewritten directly to 30");
    // Sibling blocks keep separate OpIAdd results (40 in b1, 42 in b2).
    assert!(defined_by(&opt_insts, OP_IADD, 40).is_some());
    assert!(defined_by(&opt_insts, OP_IADD, 42).is_some());
    // Dominated duplicate bitcast 41 and round-trip 34 are gone; original 33 remains.
    assert!(defined_by(&opt_insts, OP_BITCAST, 33).is_some());
    assert!(defined_by(&opt_insts, OP_BITCAST, 41).is_none());
    assert!(defined_by(&opt_insts, OP_BITCAST, 34).is_none());
    // Repeated BitReverse(const 6) hoisted into b0 (before b1 label), 44 eliminated.
    let b0_pos = opt_insts
        .iter()
        .position(|(op, ops)| *op == OP_LABEL && ops[0] == 20)
        .expect("b0");
    let b1_pos = opt_insts
        .iter()
        .position(|(op, ops)| *op == OP_LABEL && ops[0] == 21)
        .expect("b1");
    let br43_pos = inst_pos_of_def(&opt_insts, OP_BIT_REVERSE, 43).expect("43 kept");
    assert!(
        b0_pos < br43_pos && br43_pos < b1_pos,
        "43 hoisted into entry block b0"
    );
    assert!(defined_by(&opt_insts, OP_BIT_REVERSE, 44).is_none());
    // Repeated Bitcast(phi 50) hoisted into b3 right after phi 50, 53 eliminated.
    let phi50_pos = inst_pos_of_def(&opt_insts, OP_PHI, 50).expect("50 kept");
    let b4_pos = opt_insts
        .iter()
        .position(|(op, ops)| *op == OP_LABEL && ops[0] == 24)
        .expect("b4");
    let bc52_pos = inst_pos_of_def(&opt_insts, OP_BITCAST, 52).expect("52 kept");
    assert!(
        phi50_pos < bc52_pos && bc52_pos < b4_pos,
        "52 hoisted into b3 right after phi 50"
    );
    assert!(defined_by(&opt_insts, OP_BITCAST, 53).is_none());
    let phi54 = defined_by(&opt_insts, OP_PHI, 54).expect("54 kept");
    assert_eq!(phi54[2], 52);
    assert_eq!(phi54[4], 52);
    // Single-use BitReverse(const 9) stays in b0 right after 36 (not hoisted before 30).
    let add30_pos = inst_pos_of_def(&opt_insts, OP_IADD, 30).expect("30 kept");
    let br37_pos = inst_pos_of_def(&opt_insts, OP_BIT_REVERSE, 37).expect("37 kept");
    assert!(br37_pos > add30_pos, "single-use 37 is not hoisted");
}

#[test]
fn repeated_s_buffer_load_and_branch_reduces_instructions_and_matches_behavior() {
    // Push layout (8 dwords):
    //   s[0:1] = OUT base address
    //   s2     = branch selector (0 -> run extra dominated loads; non-zero -> skip)
    //   s3     = unused pad
    //   s[4:7] = V# descriptor for IN_BUF
    let mut words = Vec::new();
    words.extend(s_buffer_load_dword(8, 4, 0));
    words.extend(s_buffer_load_dword(9, 4, 4));
    words.extend(s_buffer_load_dword(10, 4, 8));
    words.extend(s_buffer_load_dword(11, 4, 12));
    words.push(sop2(0x00, 12, 8, 9)); // s12 = s8 + s9
    words.push(sop2(0x00, 12, 12, 10)); // s12 += s10
    words.push(sop2(0x00, 12, 12, 11)); // s12 += s11
    words.push(sopc(0x00, 2, 0x80)); // s_cmp_eq_u32 s2, 0
    let br_idx = words.len();
    words.push(0);
    // Dominated branch reuses the same V# s[4:7].
    words.extend(s_buffer_load_dword(13, 4, 16));
    words.extend(s_buffer_load_dword(14, 4, 20));
    words.push(sop2(0x00, 12, 12, 13));
    words.push(sop2(0x00, 12, 12, 14));
    let merge_idx = words.len();
    words[br_idx] = s_cbranch_scc0((merge_idx - br_idx - 1) as i32);
    words.push(vop1(0x01, 0, 0x80)); // v0 = 0
    words.push(vop1(0x01, 1, 12)); // v1 = s12
    words.extend(global_store(0, 1, 0, 0));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let (before, after) =
        emit_before_after(|| emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit"));

    validate_vulkan_spirv("cse_s_buffer_load_after", &after.words);
    assert!(
        inst_count(&after.words) + 40 < inst_count(&before.words),
        "expected substantial instruction reduction from shared V# decode: before={} after={}",
        inst_count(&before.words),
        inst_count(&after.words)
    );

    let init_mem = || -> BTreeMap<u64, u32> {
        BTreeMap::from([
            (IN_BUF, 10),
            (IN_BUF + 4, 20),
            (IN_BUF + 8, 30),
            (IN_BUF + 12, 40),
            (IN_BUF + 16, 50),
            (IN_BUF + 20, 60),
        ])
    };

    for (flag, stride, records, expected) in [
        (0u32, 0u32, 24u32, 10 + 20 + 30 + 40 + 50 + 60),
        (1u32, 0u32, 24u32, 10 + 20 + 30 + 40),
        (0u32, 0u32, 16u32, 10 + 20 + 30 + 40),
        (0u32, 8u32, 3u32, 10 + 20 + 30 + 40 + 50 + 60),
    ] {
        let push = [
            OUT as u32,
            (OUT >> 32) as u32,
            flag,
            0,
            IN_BUF as u32,
            ((IN_BUF >> 32) as u32) | (stride << 16),
            records,
            0,
        ];
        let mut mem_before = init_mem();
        let mut mem_after = init_mem();
        eval_spirv(&before.words, &push, &mut mem_before);
        eval_spirv(&after.words, &push, &mut mem_after);
        assert_eq!(
            mem_after, mem_before,
            "flag={flag} stride={stride} records={records}"
        );
        assert_eq!(
            mem_after[&OUT], expected,
            "flag={flag} stride={stride} records={records}"
        );
    }
}

#[test]
fn repeated_mubuf_load_store_reduces_instructions_and_preserves_oob() {
    let mut words = vec![vop1(0x01, 0, 0x80)]; // v0 = 0
    for i in 0..4u16 {
        let off = i * 4;
        words.extend(buffer_load_dword(1 + u32::from(i), 0, 4, true, off));
    }
    for i in 0..4u16 {
        let off = i * 4;
        words.extend(buffer_store_dword(1 + u32::from(i), 0, 8, true, off));
    }
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let (before, after) =
        emit_before_after(|| emit_compute(&program, &no_io(), 12, [1, 1, 1]).expect("emit"));

    validate_vulkan_spirv("cse_mubuf_after", &after.words);
    assert!(
        inst_count(&after.words) + 40 < inst_count(&before.words),
        "expected repeated MUBUF V# base/stride/offset decodes to be eliminated: before={} after={}",
        inst_count(&before.words),
        inst_count(&after.words)
    );

    let push = [
        0,
        0,
        0,
        0,
        IN_BUF as u32,
        (IN_BUF >> 32) as u32,
        8,
        0,
        OUT_BUF as u32,
        (OUT_BUF >> 32) as u32,
        12,
        0,
    ];
    let init_mem = || -> BTreeMap<u64, u32> {
        BTreeMap::from([
            (IN_BUF, 0x1111_2222),
            (IN_BUF + 4, 0x3333_4444),
            (IN_BUF + 8, 0x5555_6666),
            (IN_BUF + 12, 0x7777_8888),
            (OUT_BUF + 12, 0xDEAD_BEEF),
        ])
    };
    let mut mem_before = init_mem();
    let mut mem_after = init_mem();
    eval_spirv(&before.words, &push, &mut mem_before);
    eval_spirv(&after.words, &push, &mut mem_after);
    assert_eq!(mem_after, mem_before);
    assert_eq!(mem_after[&OUT_BUF], 0x1111_2222);
    assert_eq!(mem_after[&(OUT_BUF + 4)], 0x3333_4444);
    assert_eq!(mem_after[&(OUT_BUF + 8)], 0);
    assert_eq!(
        mem_after[&(OUT_BUF + 12)],
        0xDEAD_BEEF,
        "OOB store must remain dropped"
    );
}

#[test]
fn dominated_bitcast_and_special_float_bits_are_preserved() {
    let mut words = vec![
        vop1(0x01, 0, 0x80),       // v0 = 0
        vop2(0x25, 1, 2, 0),       // v1 = s2 + v0 (Ty::U32)
        vop2(0x03, 2, 256 + 1, 1), // v2 = f32(v1) + f32(v1)
        vop2(0x1C, 3, 0x80, 1),    // v3 = 0 | v1
        sopc(0x00, 3, 0x80),       // s_cmp_eq_u32 s3, 0
    ];
    let br_idx = words.len();
    words.push(0);
    words.push(vop2(0x03, 4, 256 + 1, 2)); // v4 = f32(v1) + v2 (reuses dominated bitcast)
    words.extend(global_store(0, 4, 0, 4));
    let merge_idx = words.len();
    words[br_idx] = s_cbranch_scc0((merge_idx - br_idx - 1) as i32);
    words.extend(global_store(0, 3, 0, 0));
    words.extend(global_store(0, 2, 0, 8));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let (before, after) =
        emit_before_after(|| emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit"));

    validate_vulkan_spirv("cse_dominated_bitcast_after", &after.words);
    assert!(
        inst_count(&after.words) < inst_count(&before.words),
        "expected instruction count drop: before={} after={}",
        inst_count(&before.words),
        inst_count(&after.words)
    );
    assert_eq!(
        {
            let insts = instructions(&after.words);
            let f32_ty = type_32(&insts, 22);
            insts
                .iter()
                .filter(|(op, ops)| *op == OP_BITCAST && ops[0] == f32_ty)
                .count()
        },
        1,
        "dominance-safe bitcast_cache + CSE emit a single u32->f32 OpBitcast across dominating/dominated blocks"
    );

    for bits in [
        0x0000_0000u32,
        0x8000_0000,
        0x0000_0001,
        0x7FC1_2345,
        1.5f32.to_bits(),
    ] {
        let push = [OUT as u32, (OUT >> 32) as u32, bits, 0, 0];
        let mut mem_before = BTreeMap::new();
        let mut mem_after = BTreeMap::new();
        eval_spirv(&before.words, &push, &mut mem_before);
        eval_spirv(&after.words, &push, &mut mem_after);
        assert_eq!(mem_after, mem_before, "bits={bits:#010x}");
        assert_eq!(mem_after[&OUT], bits);
    }
}

#[test]
fn divergent_diamond_and_repeated_phi_bitcast_and_bitrev_match_semantics() {
    // Push layout (5 dwords):
    //   s[0:1] = OUT base address
    //   s2     = selector (0 -> then, non-zero -> else)
    //   s3     = selector2 (0 -> left, non-zero -> right)
    //   s4     = input payload
    //
    // First diamond computes v2 = (s4 + 0) in then, (s4 + 1) in else, merging
    // into a phi, then both branches of the second diamond bitcast that phi to
    // f32 and compute s_brev_b32 of the same constant 0x1234_5678.
    let mut words = vec![
        vop1(0x01, 0, 0x80), // v0 = 0
        sopc(0x00, 2, 0x80), // s_cmp_eq_u32 s2, 0
    ];
    let b1 = words.len();
    words.push(0);
    // THEN: v2 = s4 + v0 (Ty::U32); s5 = s_brev_b32 0x1234_5678
    words.push(vop2(0x25, 2, 4, 0));
    words.push(sop1(0x0B, 5, 0xFF)); // s_brev_b32 s5, lit
    words.push(0x1234_5678);
    let j1 = words.len();
    words.push(0);
    // ELSE: v2 = s4 + 1 (Ty::U32); s5 = s_brev_b32 0x1234_5678
    let else1 = words.len();
    words.push(vop2(0x25, 2, 0x81, 0)); // v2 = 1 + v0
    words.push(vop2(0x25, 2, 4, 2)); // v2 = s4 + v2
    words.push(sop1(0x0B, 5, 0xFF)); // s_brev_b32 s5, lit
    words.push(0x1234_5678);
    let merge1 = words.len();
    words[b1] = s_cbranch_scc0((else1 - b1 - 1) as i32);
    words[j1] = s_branch((merge1 - j1 - 1) as i32);

    // Second diamond: both arms coerce phi v2 to f32 and add 1.0.
    words.push(sopc(0x00, 3, 0x80)); // s_cmp_eq_u32 s3, 0
    let b2 = words.len();
    words.push(0);
    // LEFT
    words.push(vop2(0x03, 3, 0xF2, 2)); // v3 = 1.0 + f32(v2)
    let j2 = words.len();
    words.push(0);
    // RIGHT
    let right = words.len();
    words.push(vop2(0x03, 3, 0xF3, 2)); // v3 = -1.0 + f32(v2)
    let merge2 = words.len();
    words[b2] = s_cbranch_scc0((right - b2 - 1) as i32);
    words[j2] = s_branch((merge2 - j2 - 1) as i32);

    words.push(vop1(0x01, 4, 5)); // v4 = s5
    words.extend(global_store(0, 3, 0, 0));
    words.extend(global_store(0, 4, 0, 4));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let (before, after) =
        emit_before_after(|| emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit"));

    validate_vulkan_spirv("cse_diamond_hoist_after", &after.words);
    assert!(
        count_op(&after.words, OP_BIT_REVERSE) <= 1,
        "repeated OpBitReverse(const) must be hoisted and deduplicated: got {}",
        count_op(&after.words, OP_BIT_REVERSE)
    );
    assert!(
        count_op(&after.words, OP_BITCAST) <= count_op(&before.words, OP_BITCAST),
        "OpBitcast count must not grow: before={} after={}",
        count_op(&before.words, OP_BITCAST),
        count_op(&after.words, OP_BITCAST)
    );

    for (s2, s3, payload) in [
        (0u32, 0u32, 1.5f32.to_bits()),
        (0, 1, 2.5f32.to_bits()),
        (1, 0, 0x3F80_0000),
        (1, 1, 0x8000_0000),
    ] {
        let push = [OUT as u32, (OUT >> 32) as u32, s2, s3, payload];
        let mut mem_before = BTreeMap::new();
        let mut mem_after = BTreeMap::new();
        eval_spirv(&before.words, &push, &mut mem_before);
        eval_spirv(&after.words, &push, &mut mem_after);
        assert_eq!(
            mem_after, mem_before,
            "s2={s2} s3={s3} payload={payload:#x}"
        );
        assert_eq!(mem_after[&(OUT + 4)], 0x1234_5678u32.reverse_bits());
    }
}

#[test]
fn exec_masked_divergent_control_flow_stays_exact_under_cse() {
    // Take W5 (narrowing diamond under s_and_saveexec_b64) and compare before vs after CSE.
    let (_, words) = EXECWAVE_CASES[4];
    let program = build(words, true);
    let tid = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|(_, v)| *v)
        .expect("v0 input");
    let io = Io {
        inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let (before, after) =
        emit_before_after(|| emit_compute(&program, &io, 2, [64, 1, 1]).expect("emit"));
    validate_vulkan_spirv("cse_exec_w5_after", &after.words);

    let push = [OUT as u32, (OUT >> 32) as u32];
    let mut mem_before = BTreeMap::from([(OUT, 0xDEAD), (OUT + 4, 0xBEEF), (OUT + 8, 0xCAFE)]);
    let mut mem_after = mem_before.clone();
    eval_spirv_wave(&before.words, &push, 64, &mut mem_before);
    eval_spirv_wave(&after.words, &push, 64, &mut mem_after);
    assert_eq!(mem_after, mem_before);
    assert_eq!(mem_after[&OUT], 9);
    assert_eq!(mem_after[&(OUT + 8)], 0xCAFE);
}

#[test]
fn smem_load_x4_helper_is_outlined_guarded_and_matches_inline_values() {
    // Push layout (4 dwords): s[0:1] = IN_BUF, s[2:3] = OUT
    let mut words = Vec::new();
    words.extend(s_load_dwordx4(8, 0, 8, false)); // s[8:11] = *(s[0:1] + 8)
    words.extend(s_load_dwordx4(12, 0, 24, false)); // s[12:15] = *(s[0:1] + 24)
    words.push(vop1(0x01, 0, 0x80)); // v0 = 0
    for (i, sgpr) in (8u32..16).enumerate() {
        words.push(vop1(0x01, 1, sgpr));
        words.extend(global_store(0, 1, 2, (i as u32) * 4));
    }
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let m1 = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let m2 = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    assert_eq!(
        m1.words, m2.words,
        "smem_load_x4 emission must be deterministic"
    );
    validate_vulkan_spirv("smem_load_x4_outlined", &m1.words);

    let insts = instructions(&m1.words);
    // Must contain one v4uint OpLoad Aligned 4 inside the helper and 2 calls in main.
    let v4_loads = insts
        .iter()
        .filter(|(op, ops)| *op == OP_LOAD && ops.len() == 5 && ops[3] == 2 && ops[4] == 4)
        .count();
    assert_eq!(
        v4_loads, 1,
        "two s_load_dwordx4 share one v4uint OpLoad Aligned 4 helper"
    );
    assert_eq!(
        function_calls(&insts).len(),
        2,
        "two s_load_dwordx4 issue two calls to smem_load_x4"
    );

    // Non-null base returns exact 4+4 dwords.
    let mem_init = BTreeMap::from([
        (IN_BUF + 8, 0x1111_0001),
        (IN_BUF + 12, 0x1111_0002),
        (IN_BUF + 16, 0x1111_0003),
        (IN_BUF + 20, 0x1111_0004),
        (IN_BUF + 24, 0x2222_0005),
        (IN_BUF + 28, 0x2222_0006),
        (IN_BUF + 32, 0x2222_0007),
        (IN_BUF + 36, 0x2222_0008),
    ]);
    let mut mem = mem_init.clone();
    let push = [
        IN_BUF as u32,
        (IN_BUF >> 32) as u32,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    eval_spirv(&m1.words, &push, &mut mem);
    let expected = [
        0x1111_0001,
        0x1111_0002,
        0x1111_0003,
        0x1111_0004,
        0x2222_0005,
        0x2222_0006,
        0x2222_0007,
        0x2222_0008,
    ];
    for (i, exp) in expected.into_iter().enumerate() {
        assert_eq!(mem[&(OUT + 4 * i as u64)], exp, "dword {i}");
    }

    // Null address (base == 0, offset == 0) must return [0, 0, 0, 0] without reading memory[0..16].
    let mut null_words = Vec::new();
    null_words.extend(s_load_dwordx4(8, 0, 0, false));
    null_words.push(vop1(0x01, 0, 0x80));
    for (i, sgpr) in (8u32..12).enumerate() {
        null_words.push(vop1(0x01, 1, sgpr));
        null_words.extend(global_store(0, 1, 2, (i as u32) * 4));
    }
    null_words.push(S_ENDPGM);
    let null_mod = emit_compute(&build(&null_words, false), &no_io(), 4, [1, 1, 1]).expect("emit");
    validate_vulkan_spirv("smem_load_x4_null", &null_mod.words);
    let mut null_mem = BTreeMap::from([
        (0u64, 0xDEAD_BEEF),
        (4, 0xDEAD_BEEF),
        (8, 0xDEAD_BEEF),
        (12, 0xDEAD_BEEF),
    ]);
    eval_spirv(
        &null_mod.words,
        &[0, 0, OUT as u32, (OUT >> 32) as u32],
        &mut null_mem,
    );
    for i in 0..4u64 {
        assert_eq!(
            null_mem[&(OUT + 4 * i)],
            0,
            "null address dword {i} must be 0"
        );
    }
}

#[test]
fn wait_load_smem_dwordx4_keeps_atomic_load_never_v4uint_non_atomic() {
    // Wait loop polling s_load_dwordx4 s[4:7], s[0:1], 0 glc until s4 != 0.
    let mut words = vec![sop1(0x03, 4, 0x80)]; // 0: s4 = 0
    words.extend(s_load_dwordx4(4, 0, 0, true)); // 1..=2: s_load_dwordx4 s[4:7], s[0:1], 0 glc
    words.extend([
        sopc(0x06, 4, 0x80), // 3: s_cmp_eq_u32 s4, 0
        s_cbranch_scc1(-4),  // 4: loop back to word 1
        vop1(0x01, 0, 0x80), // 5: v0 = 0
        vop1(0x01, 1, 4),    // 6: v1 = s4
    ]);
    words.extend(global_store(0, 1, 0, 16));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 2, [32, 1, 1]).expect("emit");
    validate_vulkan_spirv("smem_wait_load_x4", &module.words);

    let insts = instructions(&module.words);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_ATOMIC_LOAD_OP)
            .count(),
        4,
        "wait-loop s_load_dwordx4 must emit 4 OpAtomicLoads"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, ops)| *op == OP_LOAD && ops.len() == 5)
            .count(),
        0,
        "wait-loop s_load_dwordx4 must NEVER be demoted to non-atomic OpLoad v4uint"
    );
    assert!(
        function_calls(&insts).is_empty(),
        "wait-loop s_load_dwordx4 must not call non-atomic smem_load_x4"
    );
}
