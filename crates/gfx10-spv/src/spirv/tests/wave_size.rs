//! Semantic equivalence and emitted-size tests for wave optimizations:
//! 1. Folding `bit_of_ballot(ballot(p))` -> `p` (wave32/wave64, EXEC masks,
//!    and Fragment helper-lane `!HelperInvocation` exclusion).
//! 2. Lowering `ballot_any` via `OpGroupNonUniformAny` (`GroupNonUniformVote`).
//! 3. Outlining `v_readfirstlane_b32` above threshold across divergent EXEC
//!    masks and Fragment helper-lane modes.

use super::*;
use crate::io::{Input, Io};
use std::collections::BTreeMap;

const OUT: u64 = 0x0000_0001_0000_B000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;
const V: u32 = 256;
const S_ENDPGM: u32 = 0xBF81_0000;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn v_readfirstlane(sdst: u32, vsrc: u32) -> u32 {
    0x7E00_0400 | (sdst << 17) | (V + vsrc)
}

const fn exp_inst(
    target: u32,
    en: u32,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    done: bool,
    vm: bool,
) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((vm as u32) << 12) | ((done as u32) << 11) | (target << 4) | en;
    let w1 = (v3 << 24) | (v2 << 16) | (v1 << 8) | v0;
    [w0, w1]
}

fn count_op(words: &[u32], opcode: u32) -> usize {
    instructions(words)
        .iter()
        .filter(|(op, _)| *op == opcode)
        .count()
}

/// Count un-folded lane bit-tests `OpBitwiseAnd(word, lane_bit_mask)` where
/// `lane_bit_mask` is the hoisted `1u32 << (lane_id & 31)`.
fn count_lane_bit_tests(words: &[u32]) -> usize {
    let insts = instructions(words);
    let Some(lane_var) = subgroup_lane_variable(&insts) else {
        return 0;
    };
    let lane_ids: Vec<u32> = insts
        .iter()
        .filter_map(|&(op, ops)| (op == OP_LOAD && ops[2] == lane_var).then(|| ops[1]))
        .collect();
    let lane_lows: Vec<u32> = insts
        .iter()
        .filter_map(|&(op, ops)| {
            (op == OP_BITWISE_AND && lane_ids.contains(&ops[2])).then(|| ops[1])
        })
        .collect();
    let masks: Vec<u32> = insts
        .iter()
        .filter_map(|&(op, ops)| {
            (op == OP_SHIFT_LEFT_LOGICAL && lane_lows.contains(&ops[3])).then(|| ops[1])
        })
        .collect();
    insts
        .iter()
        .filter(|&&(op, ops)| op == OP_BITWISE_AND && masks.contains(&ops[3]))
        .count()
}

fn has_cap(words: &[u32], cap: u32) -> bool {
    instructions(words)
        .iter()
        .any(|(op, args)| *op == OP_CAPABILITY && args.first() == Some(&cap))
}

fn emit_compute_wave(words: &[u32], wave64: bool, push_dwords: u32) -> SpirvModule {
    let lanes = if wave64 { 64 } else { 32 };
    let program = build(words, wave64);
    let m1 = emit_compute(
        &program,
        &thread_id_io(&program),
        push_dwords,
        [lanes, 1, 1],
    )
    .expect("emit compute");
    let m2 = emit_compute(
        &program,
        &thread_id_io(&program),
        push_dwords,
        [lanes, 1, 1],
    )
    .expect("emit compute deterministically");
    assert_eq!(m1.words, m2.words, "emission must be deterministic");
    m1
}

fn emit_fragment_wave(
    words: &[u32],
    wave64: bool,
    push_dwords: u32,
    policy: HelperLanePolicy,
) -> SpirvModule {
    let program = build(words, wave64);
    let inputs = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| (v, Input::Position(0)))
        .into_iter()
        .collect();
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root =
        RootBlock::layout(&[RootShape::Constants(push_dwords.max(1))], true).expect("frag root");
    let bindings: Vec<(u8, SgprBinding)> = (0..push_dwords)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let m1 = emit_fragment_root_with_options(
        &program,
        &io,
        &root,
        &bindings,
        &ParamWidths::default(),
        EmitOptions::default().with_helper_lane_policy(policy),
    )
    .expect("emit fragment");
    let m2 = emit_fragment_root_with_options(
        &program,
        &io,
        &root,
        &bindings,
        &ParamWidths::default(),
        EmitOptions::default().with_helper_lane_policy(policy),
    )
    .expect("emit fragment deterministically");
    assert_eq!(
        m1.words, m2.words,
        "fragment emission must be deterministic"
    );
    m1
}

fn eval_wave_with_len(words: &[u32], push: &[u32], lanes: usize, mem: &mut BTreeMap<u64, u32>) {
    let _ = eval_spirv_stage_wave(words, push, lanes, mem, &[]);
}

/// Test `bit_of_ballot(ballot(p))` -> `p` across wave32 and wave64 with mixed
/// EXEC masks (`0xAAAA_AAAA`, single active lane, all active, empty, divergent
/// if/else). `s[2:3]` supplies the integer EXEC mask; `s[4:5]` supplies the
/// integer predicate mask `p`.
#[test]
fn ballot_round_trip_folds_and_matches_reference_wave32_and_wave64() {
    // s_mov_b64 exec, s[2:3]             ; initial EXEC mask
    // v_mov_b32 v1, 99                   ; sentinel old value in v1
    // v_cmp_ne_u32 vcc, 0, s4            ; placeholder overwritten below
    // s_and_b64 s[6:7], exec, s[4:5]     ; mixed (mask & int) -> ballot U32 pair s[6:7]
    // s_mov_b64 exec, s[6:7]             ; int_pair_bit(s[6:7]) MUST fold to ballot's pred!
    // v_mov_b32 v1, 7                    ; writes 7 iff (exec & p) bit for lane is 1
    // s_mov_b64 exec, -1                 ; restore all lanes to store all v1 values
    // v_lshlrev_b32 v2, 2, v0            ; byte offset = lane * 4
    // global_store_dword v2, v1, s[0:1]
    // s_endpgm
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let words = [
            vop1(0x01, 1, 128 + 63),   // v_mov_b32 v1, 63 (sentinel on all lanes)
            sop1(0x04, EXEC_LO, 2),    // s_mov_b64 exec, s[2:3]
            sop2(0x0F, 6, EXEC_LO, 4), // s_and_b64 s[6:7], exec, s[4:5] (ballot -> U32)
            sop1(0x04, EXEC_LO, 6),    // s_mov_b64 exec, s[6:7] (bit_of_ballot -> folds!)
            vop1(0x01, 1, 128 + 7),    // v_mov_b32 v1, 7
            sop1(0x04, EXEC_LO, 193),  // s_mov_b64 exec, -1
            0x3404_0082,               // v_lshlrev_b32 v2, 2, v0
            0xDC70_8000,               // global_store_dword v2, v1, s[0:1]
            (1 << 8) | 2,
            S_ENDPGM,
        ];
        // Use `s_mov_b32 exec_lo, s2` in wave32 (where upper 32 bits are irrelevant)
        // and `s_mov_b64 exec, s[2:3]` in wave64 (full 64-bit wave mask).
        let module = if wave64 {
            emit_compute_wave(&words, true, 6)
        } else {
            let words32 = [
                vop1(0x01, 1, 128 + 63),   // v_mov_b32 v1, 63 (sentinel on all lanes)
                sop1(0x03, EXEC_LO, 2),    // s_mov_b32 exec_lo, s2
                sop2(0x0F, 6, EXEC_LO, 4), // s_and_b64 s[6:7], exec, s[4:5] (ballot -> U32)
                sop1(0x04, EXEC_LO, 6),    // s_mov_b64 exec, s[6:7] (bit_of_ballot -> folds!)
                vop1(0x01, 1, 128 + 7),    // v_mov_b32 v1, 7
                sop1(0x04, EXEC_LO, 193),  // s_mov_b64 exec, -1
                0x3404_0082,               // v_lshlrev_b32 v2, 2, v0
                0xDC70_8000,               // global_store_dword v2, v1, s[0:1]
                (1 << 8) | 2,
                S_ENDPGM,
            ];
            emit_compute_wave(&words32, false, 6)
        };
        validate_vulkan_spirv(
            if wave64 {
                "ballot_fold_w64"
            } else {
                "ballot_fold_w32"
            },
            &module.words,
        );
        // In wave32, `s_mov_b32 exec_lo, s2` emits 1 lane bit-test and
        // `s_and_b64` reading `s[4:5]` emits 1 lane bit-test; the round-trip
        // `s_mov_b64 exec, s[6:7]` folds directly to the ballot predicate (0).
        // In wave64, `s_mov_b64 exec, s[2:3]` emits 1 lane bit-test, `s_and_b64`
        // emits 1 lane bit-test, and `s_mov_b64 exec, s[6:7]` folds to 0.
        let bit_tests = count_lane_bit_tests(&module.words);
        assert_eq!(
            bit_tests, 2,
            "wave64={wave64}: s_mov_b64 exec, s[6:7] must fold directly to ballot predicate"
        );

        let masks: Vec<(u64, u64)> = if wave64 {
            vec![
                (0xAAAA_AAAA_AAAA_AAAA, 0xFFFF_FFFF_FFFF_FFFF),
                (0xAAAA_AAAA_AAAA_AAAA, 0x0F0F_0F0F_F0F0_F0F0),
                (1u64 << 0, 1u64 << 0),
                (1u64 << 31, 1u64 << 31),
                (1u64 << 33, 1u64 << 33),
                (1u64 << 63, 1u64 << 63),
                (1u64 << 5, 1u64 << 63), // disjoint -> none active
                (u64::MAX, u64::MAX),
                (0, u64::MAX),
            ]
        } else {
            vec![
                (0xAAAA_AAAA, 0xFFFF_FFFF),
                (0xAAAA_AAAA, 0x0F0F_F0F0),
                (1, 1),
                (1 << 31, 1 << 31),
                (1 << 5, 1 << 17), // disjoint
                (u32::MAX as u64, u32::MAX as u64),
                (0, u32::MAX as u64),
            ]
        };

        for (exec_mask, pred_mask) in masks {
            let push = [
                OUT as u32,
                (OUT >> 32) as u32,
                exec_mask as u32,
                (exec_mask >> 32) as u32,
                pred_mask as u32,
                (pred_mask >> 32) as u32,
            ];
            let mut mem = BTreeMap::new();
            eval_wave_with_len(&module.words, &push, lanes, &mut mem);
            for lane in 0..lanes {
                let expected = if ((exec_mask & pred_mask) >> lane) & 1 != 0 {
                    7
                } else {
                    63
                };
                assert_eq!(
                    mem.get(&(OUT + (lane as u64) * 4)).copied(),
                    Some(expected),
                    "wave64={wave64} exec={exec_mask:#x} pred={pred_mask:#x} lane={lane}"
                );
            }
        }
    }
}

/// Test `bit_of_ballot(ballot(p))` inside divergent `if`/`else` branches for
/// both wave32 and wave64.
#[test]
fn ballot_round_trip_in_divergent_branch_matches_reference() {
    let words = [
        vop1(0x01, 1, 128 + 22),   // 0: v_mov_b32 v1, 22 (default for inactive lanes)
        sop2(0x0F, 6, EXEC_LO, 2), // 1: s_and_b64 s[6:7], exec, s[2:3] (ballot U32 pair)
        sop1(0x24, 8, 6),          // 2: s_and_saveexec_b64 s[8:9], s[6:7] (folds!)
        0xBF88_0001,               // 3: s_cbranch_execz +1 -> word 5 (s_mov_b64 exec, s[8:9])
        vop1(0x01, 1, 128 + 11),   // 4: v_mov_b32 v1, 11 (only on active lanes)
        sop1(0x04, EXEC_LO, 8),    // 5: s_mov_b64 exec, s[8:9] (restore all lanes)
        0x3404_0082,               // 6: v_lshlrev_b32 v2, 2, v0
        0xDC70_8000,               // 7: global_store_dword v2, v1, s[0:1]
        (1 << 8) | 2,
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let module = emit_compute_wave(&words, wave64, 4);
        validate_vulkan_spirv("ballot_fold_divergent", &module.words);
        assert!(has_cap(&module.words, CAPABILITY_GROUP_NON_UNIFORM_VOTE));
        assert!(module.uses_subgroup_vote);
        for pred_mask in [0u64, 0xAAAA_AAAA_AAAA_AAAA, 1u64 << 31, u64::MAX] {
            let mut mem = BTreeMap::new();
            let push = [
                OUT as u32,
                (OUT >> 32) as u32,
                pred_mask as u32,
                (pred_mask >> 32) as u32,
            ];
            eval_wave_with_len(&module.words, &push, lanes, &mut mem);
            for lane in 0..lanes {
                let expected = if ((pred_mask >> lane) & 1) != 0 {
                    11
                } else {
                    22
                };
                assert_eq!(
                    mem.get(&(OUT + (lane as u64) * 4)).copied(),
                    Some(expected),
                    "wave64={wave64} pred={pred_mask:#x} lane={lane}"
                );
            }
        }
    }
}

/// Critical helper-lane check for `bit_of_ballot(ballot_data_mask(p))` in
/// Fragment shaders: when a helper lane has `p = true`, `ballot_data_mask`
/// excludes helpers via `!HelperInvocation`, so the folded result on that
/// helper lane MUST be `false` (NOT raw `p = true`).
#[test]
fn fragment_ballot_round_trip_excludes_helper_lanes() {
    let mut words_u32 = vec![
        vop1(0x01, 0, 128),           // 0: v_mov_b32 v0, 0
        sop1(0x04, 10, EXEC_LO),      // 4: s_mov_b64 s[10:11], exec (save entry EXEC)
        sop1(0x03, 3, 128),           // 8: s_mov_b32 s3, 0 (wave32 upper half provably 0)
        sop1(0x0A, EXEC_LO, EXEC_LO), // 12: s_wqm_b64 exec, exec (helpers active!)
        sop2(0x0F, 4, EXEC_LO, 2), // 16: s_and_b64 s[4:5], exec, s[2:3] (ballot_data_mask -> U32)
        sop2(0x00, 9, 4, 128),     // 20: s_add_u32 s9, s4, 0 (forces s[4:5] to U32!)
        sop1(0x04, EXEC_LO, 4), // 24: s_mov_b64 exec, s[4:5] (fold MUST preserve !HelperInvocation!)
        vop1(0x01, 1, 128 + 1), // 28: v_mov_b32 v1, 1
        sop1(0x04, EXEC_LO, 10), // 32: s_mov_b64 exec, s[10:11] (restore entry EXEC)
        sop1(0x10, 8, 4),       // 32: s_bcnt1_i32_b64 s8, s[4:5]
        vop1(0x01, 2, 8),       // 36: v_mov_b32 v2, s8
        vop1(0x01, 3, 9),       // 40: v_mov_b32 v3, s9
    ];
    words_u32.extend_from_slice(&exp_inst(0, 0xF, 2, 3, 2, 2, true, true));
    words_u32.push(S_ENDPGM);

    let module = emit_fragment_wave(&words_u32, false, 4, HelperLanePolicy::Approximate);
    validate_vulkan_spirv("frag_ballot_fold_helper", &module.words);
    // `s_mov_b64 exec, s[4:5]` folded cleanly (only the bit-test for `s[2:3]` remains).
    assert_eq!(count_lane_bit_tests(&module.words), 1);

    // Quad with lanes 0, 2 covered and lanes 1, 3 helpers (`helper_mask = 0b1010`),
    // `exclude_helpers_from_ballot_shuffle = false`, and `s[2:3] = 0b1111` (all true).
    // Only lanes 0 and 2 must remain set after `!HelperInvocation` masking -> count = 2.
    let out = eval_spirv_stage_wave_with(
        &module.words,
        &[0, 0, 0b1111, 0],
        4,
        &mut BTreeMap::new(),
        &[],
        FragmentSimConfig {
            helper_mask: 0b1010,
            exclude_helpers_from_ballot_shuffle: false,
        },
    );
    assert_eq!(
        out[&(30, 0)][0],
        2,
        "folded fragment ballot must exclude helper lanes"
    );
    assert_eq!(
        out[&(30, 0)][1],
        0b0101,
        "raw ballot bits must have only covered lanes 0 and 2 set"
    );
}

/// Wave64 cross-half `int_half_bit` MUST NOT fold: copying `EXEC_LO` bits
/// into `EXEC_HI` shifts lanes `32..63` to read bits `0..31` (NOT their own
/// lane bit).
#[test]
fn wave64_cross_half_int_half_bit_does_not_fold() {
    let words = [
        sop1(0x03, EXEC_LO, 2),       // s_mov_b32 exec_lo, s2
        sop1(0x03, EXEC_HI, EXEC_LO), // s_mov_b32 exec_hi, exec_lo (cross-half!)
        vop1(0x01, 1, 128 + 0),       // v_mov_b32 v1, 0
        vop1(0x01, 1, 128 + 9),       // v_mov_b32 v1, 9 (under copied EXEC_HI)
        sop1(0x04, EXEC_LO, 193),     // s_mov_b64 exec, -1
        0x3404_0082,                  // v_lshlrev_b32 v2, 2, v0
        0xDC70_8000,                  // global_store_dword v2, v1, s[0:1]
        (1 << 8) | 2,
        S_ENDPGM,
    ];
    let module = emit_compute_wave(&words, true, 4);
    validate_vulkan_spirv("wave64_cross_half", &module.words);
    // Cross-half `int_half_bit` MUST keep its lane bit-test (`word & lane_bit_mask`).
    assert!(
        count_lane_bit_tests(&module.words) >= 1,
        "wave64 cross-half int_half_bit must not fold"
    );
}

/// `ballot_any` lowered via `OpGroupNonUniformAny`: test all-false, single
/// active lane (0, 31, 63), ONLY-inactive-lane-has-predicate-true (must return
/// `false`!), and `v_mbcnt` alone (must NOT emit `GroupNonUniformVote`).
#[test]
fn ballot_any_uses_group_non_uniform_vote_and_respects_exec_mask() {
    // s_mov_b64 exec, s[2:3]       ; active lanes
    // v_cmp_eq_u32 vcc, v0, s4     ; predicate p (true only on lane == s4)
    // s_and_b64 exec, exec, vcc    ; EXEC = exec & p
    // s_cbranch_execz +2 -> skip
    // s_mov_b32 s5, 1
    // s_branch +1
    // s_mov_b32 s5, 0
    // s_mov_b64 exec, -1
    // v_mov_b32 v1, s5
    // global_store_dword v2, v1, s[0:1]
    let words = [
        sop1(0x04, EXEC_LO, 2),               // 0: s_mov_b64 exec, s[2:3]
        vopc(0xC2, 4, 0),                     // 1: v_cmp_eq_u32 vcc, s4, v0
        sop2(0x0F, EXEC_LO, EXEC_LO, VCC_LO), // 2: s_and_b64 exec, exec, vcc
        0xBF88_0002,                          // 3: s_cbranch_execz +2 -> word 6
        sop1(0x03, 5, 128 + 1),               // 4: s_mov_b32 s5, 1
        0xBF82_0001,                          // 5: s_branch +1 -> word 7
        sop1(0x03, 5, 128),                   // 6: s_mov_b32 s5, 0
        sop1(0x04, EXEC_LO, 193),             // 7: s_mov_b64 exec, -1
        vop1(0x01, 1, 5),                     // 8: v_mov_b32 v1, s5
        vop1(0x01, 2, 128),                   // 9: v_mov_b32 v2, 0
        0xDC70_8000,                          // 10: global_store_dword v2, v1, s[0:1]
        (1 << 8) | 2,
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let module = emit_compute_wave(&words, wave64, 5);
        validate_vulkan_spirv("ballot_any_vote", &module.words);
        assert!(has_cap(&module.words, CAPABILITY_GROUP_NON_UNIFORM_VOTE));
        assert!(module.uses_subgroup_vote);
        assert_eq!(count_op(&module.words, OP_GROUP_NON_UNIFORM_ANY), 1);

        let cases: Vec<(u64, u32, u32)> = if wave64 {
            vec![
                (0, 0, 0),              // all EXEC inactive -> false
                (u64::MAX, 99, 0),      // all predicates false -> false
                (u64::MAX, 0, 1),       // lane 0 true -> true
                (u64::MAX, 31, 1),      // lane 31 true -> true
                (u64::MAX, 63, 1),      // lane 63 true -> true
                (!(1u64 << 63), 63, 0), // ONLY inactive lane 63 has p=true -> MUST be false!
                (!(1u64 << 5), 5, 0),   // ONLY inactive lane 5 has p=true -> MUST be false!
                (1u64 << 63, 63, 1),    // ONLY active lane 63 has p=true -> true
            ]
        } else {
            vec![
                (0, 0, 0),                // all EXEC inactive -> false
                (u32::MAX as u64, 99, 0), // all predicates false -> false
                (u32::MAX as u64, 0, 1),  // lane 0 true -> true
                (u32::MAX as u64, 31, 1), // lane 31 true -> true
                (!(1u64 << 31), 31, 0),   // ONLY inactive lane 31 has p=true -> MUST be false!
                (!(1u64 << 5), 5, 0),     // ONLY inactive lane 5 has p=true -> MUST be false!
                (1u64 << 31, 31, 1),      // ONLY active lane 31 has p=true -> true
            ]
        };

        for (exec_mask, target_lane, expected) in cases {
            let push = [
                OUT as u32,
                (OUT >> 32) as u32,
                exec_mask as u32,
                (exec_mask >> 32) as u32,
                target_lane,
            ];
            let mut mem = BTreeMap::new();
            eval_wave_with_len(&module.words, &push, lanes, &mut mem);
            assert_eq!(
                mem.get(&OUT).copied(),
                Some(expected),
                "wave64={wave64} exec={exec_mask:#x} target={target_lane}"
            );
        }
    }

    // `v_mbcnt` alone uses BALLOT (no zero test), so it MUST NOT emit VOTE.
    let mbcnt_only = [
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, exec_lo, 0
        0x0001_007E,
        S_ENDPGM,
    ];
    let mbcnt_prog = build(&mbcnt_only, false);
    let m = emit_compute(&mbcnt_prog, &no_io(), 0, [32, 1, 1]).expect("emit mbcnt");
    validate_vulkan_spirv("mbcnt_no_vote", &m.words);
    assert!(!m.uses_subgroup_vote);
    assert!(!has_cap(&m.words, CAPABILITY_GROUP_NON_UNIFORM_VOTE));
    assert_eq!(count_op(&m.words, OP_GROUP_NON_UNIFORM_ANY), 0);
}

/// Fragment `ballot_any` when ONLY a helper lane has `p = true` MUST return
/// `false` (via `!HelperInvocation` masking before `OpGroupNonUniformAny`).
#[test]
fn fragment_ballot_any_helper_only_true_returns_false() {
    let mut words = vec![
        vop1(0x01, 0, 128),           // v_mov_b32 v0, 0
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vopc(0xC2, 2, 0),             // v_cmp_eq_u32 vcc, s2, v0 (true on lane 0!)
        sop1(0x04, 4, VCC_LO),        // s_mov_b64 s[4:5], vcc
        sopc(0x13, 4, 128),           // s_cmp_lg_u64 s[4:5], 0 -> SCC (uses ballot_data_zero_test!)
        sop2(0x0A, 6, 129, 128),      // s_cselect_b32 s6, 1, 0
        vop1(0x01, 1, 6),             // v_mov_b32 v1, s6
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    words.push(S_ENDPGM);

    let module = emit_fragment_wave(&words, false, 4, HelperLanePolicy::Approximate);
    validate_vulkan_spirv("frag_ballot_any_helper", &module.words);
    assert!(has_cap(&module.words, CAPABILITY_GROUP_NON_UNIFORM_VOTE));
    assert!(module.uses_subgroup_vote);
    assert_eq!(count_op(&module.words, OP_GROUP_NON_UNIFORM_ANY), 1);

    // Wait: v0 is Position(0) = 0 on all lanes, so use s_cmp_lg_u64 on s[2:3]
    // directly as a bitmask via v_cmp_eq_u32 against lane id or helper-only exec.
    // Let's test both: lane 0 covered (helper_mask = 0b1110) -> true (1),
    // and lane 0 helper (helper_mask = 0b1111) -> false (0)!
    let out_covered = eval_spirv_stage_wave_with(
        &module.words,
        &[0, 0, 0, 0],
        4,
        &mut BTreeMap::new(),
        &[],
        FragmentSimConfig {
            helper_mask: 0b1110,
            exclude_helpers_from_ballot_shuffle: false,
        },
    );
    assert_eq!(out_covered[&(30, 0)][0], 1, "covered lane true -> 1");

    let out_all_helpers = eval_spirv_stage_wave_with(
        &module.words,
        &[0, 0, 0, 0],
        4,
        &mut BTreeMap::new(),
        &[],
        FragmentSimConfig {
            helper_mask: 0b1111,
            exclude_helpers_from_ballot_shuffle: false,
        },
    );
    assert_eq!(
        out_all_helpers[&(30, 0)][0],
        0,
        "only helper lanes true -> MUST be 0"
    );
}

/// Verify outlining threshold and exact active-lane semantics for
/// `v_readfirstlane_b32` across wave32 and wave64 (including lowest active lane
/// = 0, 5, 31, 33, 63, and `EXEC == 0` -> lane 0).
#[test]
fn readfirstlane_outlines_above_threshold_and_matches_reference() {
    let make_rfl_shader = |calls: usize| -> Vec<u32> {
        let mut w = vec![
            vop2(0x25, 1, 128 + 10, 0), // v_add_nc_u32 v1, 10, v0 (lane + 10)
            vop2(0x25, 2, 128 + 20, 0), // v_add_nc_u32 v2, 20, v0 (lane + 20)
            vop2(0x25, 3, 128 + 30, 0), // v_add_nc_u32 v3, 30, v0 (lane + 30)
            vop2(0x25, 4, 128 + 40, 0), // v_add_nc_u32 v4, 40, v0 (lane + 40)
            sop1(0x04, EXEC_LO, 2),     // s_mov_b64 exec, s[2:3]
        ];
        for i in 0..calls {
            let sdst = 6 + (i as u32);
            let vsrc = 1 + (i as u32 % 4);
            w.push(v_readfirstlane(sdst, vsrc));
        }
        w.push(sop1(0x04, EXEC_LO, 193)); // s_mov_b64 exec, -1
        for i in 0..calls {
            let sdst = 6 + (i as u32);
            let off = (i as u32) * 4;
            w.push(vop1(0x01, 5, sdst));
            w.push(vop1(0x01, 6, 128 + off));
            w.push(0xDC70_8000); // global_store_dword v6, v5, s[0:1]
            w.push((5 << 8) | 6);
        }
        w.push(S_ENDPGM);
        w
    };

    // Helper: count `OpFunctionCall`s targeting a function that emits
    // `OpGroupNonUniformBroadcast`.
    let rfl_calls = |words: &[u32]| -> usize {
        let insts = instructions(words);
        let mut rfl_fns = std::collections::HashSet::new();
        let mut cur_fn = None;
        for (op, a) in &insts {
            match *op {
                OP_FUNCTION => cur_fn = Some(a[1]),
                OP_FUNCTION_END => cur_fn = None,
                OP_GROUP_NON_UNIFORM_BROADCAST => {
                    if let Some(f) = cur_fn {
                        rfl_fns.insert(f);
                    }
                }
                _ => {}
            }
        }
        insts
            .iter()
            .filter(|(op, a)| *op == OP_FUNCTION_CALL && rfl_fns.contains(&a[2]))
            .count()
    };

    // Below threshold (2 calls): must stay inline (0 calls to rfl helper).
    let two = emit_compute_wave(&make_rfl_shader(2), false, 4);
    validate_vulkan_spirv("rfl_below_threshold", &two.words);
    assert_eq!(rfl_calls(&two.words), 0);
    assert_eq!(count_op(&two.words, OP_GROUP_NON_UNIFORM_BROADCAST), 2);

    // At/above threshold (4 calls): outlined into 1 reusable helper function!
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let four = emit_compute_wave(&make_rfl_shader(4), wave64, 4);
        validate_vulkan_spirv(
            if wave64 {
                "rfl_outlined_w64"
            } else {
                "rfl_outlined_w32"
            },
            &four.words,
        );
        assert!(has_cap(&four.words, CAPABILITY_GROUP_NON_UNIFORM_VOTE));
        assert!(four.uses_subgroup_vote);
        assert_eq!(rfl_calls(&four.words), 4);
        assert_eq!(count_op(&four.words, OP_GROUP_NON_UNIFORM_BROADCAST), 1);

        let masks: Vec<(u64, u32)> = if wave64 {
            vec![
                (u64::MAX, 0),
                (1u64 << 0, 0),
                (!((1u64 << 5) - 1), 5),
                (1u64 << 31, 31),
                (!((1u64 << 33) - 1), 33),
                (1u64 << 63, 63),
                (0, 0), // EXEC == 0 -> selects lane 0
            ]
        } else {
            vec![
                (u32::MAX as u64, 0),
                (1, 0),
                (!((1u64 << 5) - 1) & 0xFFFF_FFFF, 5),
                (1u64 << 31, 31),
                (0, 0), // EXEC == 0 -> selects lane 0
            ]
        };

        for (exec_mask, first_lane) in masks {
            let push = [
                OUT as u32,
                (OUT >> 32) as u32,
                exec_mask as u32,
                (exec_mask >> 32) as u32,
            ];
            let mut mem = BTreeMap::new();
            eval_wave_with_len(&four.words, &push, lanes, &mut mem);
            for i in 0..4u32 {
                let expected = (i + 1) * 10 + first_lane;
                assert_eq!(
                    mem.get(&(OUT + u64::from(i * 4))).copied(),
                    Some(expected),
                    "wave64={wave64} exec={exec_mask:#x} call={i}"
                );
            }
        }
    }
}

/// Repeated Fragment `QuadSafeWqm` `v_readfirstlane_b32` calls (>= 2) outline
/// cleanly into a single helper function and validate with `spirv-val`.
#[test]
fn fragment_quad_safe_readfirstlane_outlines_at_two_sites() {
    let mut words = vec![
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (WqmWide)
        vop1(0x01, 1, 128 + 11),      // v_mov_b32 v1, 11
        vop1(0x01, 2, 128 + 22),      // v_mov_b32 v2, 22
        v_readfirstlane(4, 1),        // site 1 (QuadSafeWqm)
        v_readfirstlane(5, 2),        // site 2 (QuadSafeWqm)
        vop1(0x01, 3, 4),             // v_mov_b32 v3, s4
        vop1(0x01, 4, 5),             // v_mov_b32 v4, s5
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 3, 4, 3, 4, true, true));
    words.push(S_ENDPGM);

    let module = emit_fragment_wave(&words, false, 0, HelperLanePolicy::Strict);
    validate_vulkan_spirv("frag_rfl_quad_outlined", &module.words);
    assert_eq!(
        count_op(&module.words, OP_FUNCTION),
        2,
        "1 outlined QuadSafeWqm helper + main"
    );
    assert_eq!(count_op(&module.words, OP_FUNCTION_CALL), 2);
    assert_eq!(count_op(&module.words, OP_GROUP_NON_UNIFORM_BROADCAST), 1);
    assert!(has_cap(&module.words, CAPABILITY_GROUP_NON_UNIFORM_VOTE));
    assert!(module.uses_subgroup_vote);

    let out = eval_spirv_stage_wave_with(
        &module.words,
        &[0],
        4,
        &mut BTreeMap::new(),
        &[],
        FragmentSimConfig {
            helper_mask: 0b1110,
            exclude_helpers_from_ballot_shuffle: false,
        },
    );
    assert_eq!(out[&(30, 0)][0], 11);
    assert_eq!(out[&(30, 0)][1], 22);
}
