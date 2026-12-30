//! Guard proofs and mask forms at their edges: range proofs that must not
//! rest on a constant the operand never receives, the high dword of a mask
//! pair, and 64-bit mask logic with a `NULL` destination.
use super::*;
use crate::spirv::{HelperLanePolicy, emit_compute_with_options};

const OUT: u64 = 0x1000;
const S_ENDPGM: u32 = 0xBF81_0000;
const V: u32 = 256;
const OP_FUNCTION_CALL: u32 = 57;
const OP_SELECT: u32 = 169;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop3(op: u32, vdst: u32, src: [u32; 3], clamp: u32) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | clamp << 15 | vdst,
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

/// `global_store_dword v10, v<data>, s[0:1] offset:4*slot` with `v10 = 0`.
fn store(data: u32, slot: u32) -> [u32; 3] {
    [vop1(1, 10, 0x80), 0xDC70_8000 | (4 * slot), data << 8 | 10]
}

/// `v1 = s<sdata>` in every lane, stored at `OUT + 4 * lane`.
fn scalar_lane_store(sdata: u32) -> Vec<u32> {
    let mut words = vec![vop1(1, 1, sdata)];
    words.extend(lane_store(1));
    words
}

/// `v7 = v0; v0 = v7 << 2; store v<data> at [v0]`.
fn lane_store(data: u32) -> Vec<u32> {
    vec![
        vop1(1, 7, V),
        vop1(1, 0, V + 7),
        0x3400_0082,
        0xDC70_8000,
        data << 8,
        S_ENDPGM,
    ]
}

/// The dword each lane of one full wave stored, `args` pushed after the
/// output address.
fn run_wave(name: &str, words: &[u32], wave64: bool, args: &[u32]) -> Vec<Option<u32>> {
    let lanes = if wave64 { 64 } else { 32 };
    let program = build(words, wave64);
    let push_dwords = 2 + args.len() as u32;
    let module = emit_compute(
        &program,
        &thread_id_io(&program),
        push_dwords,
        [lanes, 1, 1],
    )
    .unwrap_or_else(|error| panic!("{name} (wave64={wave64}): {error:?}"));
    super::validate_vulkan_spirv(&format!("{name}_{lanes}"), &module.words);
    let mut push = vec![OUT as u32, (OUT >> 32) as u32];
    push.extend_from_slice(args);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&module.words, &push, lanes as usize, &mut mem);
    (0..u64::from(lanes))
        .map(|lane| mem.get(&(OUT + 4 * lane)).copied())
        .collect()
}

fn every_lane(value: u32, wave64: bool) -> Vec<Option<u32>> {
    vec![Some(value); if wave64 { 64 } else { 32 }]
}

fn count_op(words: &[u32], opcode: u32) -> usize {
    instructions(words)
        .into_iter()
        .filter(|&(op, _)| op == opcode)
        .count()
}

/// One arm writes `s[20:21]`, the other leaves the registers the launch never
/// wrote; `tail` then reads them.
fn half_written(arm: &[u32], tail: &[u32]) -> Vec<u32> {
    let mut words = vec![
        sopc(0x06, 2, 0x80),            // s_cmp_eq_u32 s2, 0
        0xBF85_0000 | arm.len() as u32, // s_cbranch_scc1 over the arm
    ];
    words.extend_from_slice(arm);
    words.extend_from_slice(tail);
    words.push(S_ENDPGM);
    words
}

#[test]
fn a_register_written_in_one_arm_only_keeps_its_root_guards() {
    // v_sqrt_f32 / v_rsq_f32 / v_log_f32 of s20: 0 in one arm, whatever the
    // register held in the other.
    for op in [0x33u32, 0x2e, 0x27] {
        let mut tail = vec![vop1(op, 4, 20)];
        tail.extend(store(4, 0));
        let words = half_written(&[sop1(0x03, 20, 0x80)], &tail);
        let program = build(&words, false);
        let module = emit_compute(&program, &no_io(), 3, [1, 1, 1]).expect("emit");
        super::validate_vulkan_spirv(&format!("half_written_f32_{op}"), &module.words);
        assert_eq!(
            count_op(&module.words, OP_FUNCTION_CALL),
            1,
            "op={op:#x}: an unproven operand takes the guard"
        );
    }

    // v_sqrt_f64 / v_rsq_f64 of s[20:21], built to look like 1.0 when the
    // unwritten register counts as zero.
    for op in [0x34u32, 0x31] {
        let arm = [sop1(0x03, 20, 0x80), sop1(0x03, 21, 0x80)];
        let mut tail = vec![sop2(0x10, 21, 21, 255), 0x3FF0_0000]; // s_or_b32
        tail.push(vop1(op, 4, 20));
        tail.extend(store(4, 0));
        tail.extend(store(5, 1));
        let words = half_written(&arm, &tail);
        let program = build(&words, false);
        let module = emit_compute(&program, &no_io(), 3, [1, 1, 1]).expect("emit");
        super::validate_vulkan_spirv(&format!("half_written_f64_{op}"), &module.words);
        assert!(
            count_op(&module.words, OP_SELECT) > 0,
            "op={op:#x}: an unproven operand takes the guard"
        );
    }
}

#[test]
fn a_lane_read_of_a_fragment_constant_keeps_its_root_guard() {
    // Lane 0 may be a helper lane, where `v_mov_b32 v1, 1.0` did not run.
    let calls = |name: &str, operand: u32| {
        let mut words = vec![vop1(1, 1, 0xF2)]; // v_mov_b32 v1, 1.0
        words.extend(vop3(0x360, 8, [V + 1, 0x80, 0], 0)); // v_readlane_b32 s8, v1, 0
        words.push(sop2(0x0E, 126, 126, 2)); // s_and_b32 exec_lo, exec_lo, s2
        words.push(vop1(0x33, 4, operand)); // v_sqrt_f32 v4, <operand>
        words.extend(store(4, 0));
        words.push(S_ENDPGM);
        let program = build(&words, false);
        let module = emit_stage(
            &program,
            &no_io(),
            RootMode::Legacy(3),
            StageConfig::Fragment,
        )
        .expect("emit");
        super::validate_vulkan_spirv(name, &module.words);
        count_op(&module.words, OP_FUNCTION_CALL)
    };
    // Against the same program with an operand that is in range: one guard.
    assert_eq!(
        calls("fragment_lane_read_root", 8),
        calls("fragment_constant_root", 0xF6) + 1
    );
}

#[test]
fn a_bit_test_of_vcc_reads_its_high_dword_after_the_low_one_becomes_an_integer() {
    let tail = |bit: u32| {
        let mut words = vec![
            sop1(0x03, 106, 0x80),       // s_mov_b32 vcc_lo, 0
            sopc(0x0F, 106, 0x80 + bit), // s_bitcmp1_b64 vcc, bit
            sop2(0x0A, 8, 0x81, 0x80),   // s_cselect_b32 s8, 1, 0
        ];
        words.extend(scalar_lane_store(8));
        words
    };
    // wave32: `s_mov_b64 vcc, exec` leaves the high dword zero.
    let mut words = vec![sop1(0x04, 106, 126)];
    words.extend(tail(36));
    assert_eq!(
        run_wave("vcc_mixed_exec", &words, false, &[]),
        every_lane(0, false)
    );
    // wave64: the high dword holds lanes 32..63, and only lane 4 compared true.
    let mut words = vec![0x7D84_0084]; // v_cmp_eq_u32 vcc, 4, v0
    words.extend(tail(36));
    assert_eq!(
        run_wave("vcc_mixed_compare", &words, true, &[]),
        every_lane(0, true)
    );
    // wave32: a mask moved into `vcc_hi` alone is a whole mask, so bit 36 of
    // the pair is lane 4.
    for (bit, want) in [(36u32, 1u32), (35, 0)] {
        let mut lone = vop3(0xC2, 3, [0x84, V, 0], 0).to_vec(); // v_cmp_eq_u32 s3, 4, v0
        lone.push(sop1(0x03, 107, 3)); // s_mov_b32 vcc_hi, s3
        let mut words = lone.clone();
        words.extend(tail(bit));
        assert_eq!(
            run_wave("vcc_mixed_hi_compare", &words, false, &[]),
            every_lane(want, false),
            "bit={bit}"
        );
        // The same with `vcc_lo` still a mask, of which no lane is set.
        let mut words = vec![0x7D84_00A8]; // v_cmp_eq_u32 vcc, 40, v0
        words.extend(lone);
        words.extend([sopc(0x0F, 106, 0x80 + bit), sop2(0x0A, 8, 0x81, 0x80)]);
        words.extend(scalar_lane_store(8));
        assert_eq!(
            run_wave("vcc_mask_hi_compare", &words, false, &[]),
            every_lane(want, false),
            "bit={bit}"
        );
    }
}

#[test]
fn a_lone_mask_in_the_high_dword_of_an_integer_pair_is_its_lane_bits() {
    let is_zero = || {
        let mut words = vec![
            sopc(0x12, 2, 0x80),       // s_cmp_eq_u64 s[2:3], 0
            sop2(0x0A, 8, 0x81, 0x80), // s_cselect_b32 s8, 1, 0
        ];
        words.extend(scalar_lane_store(8));
        words
    };
    // wave32: s3 = lane 4's bit, so the pair is not zero.
    let mut words = vop3(0xC2, 3, [0x84, V, 0], 0).to_vec(); // v_cmp_eq_u32 s3, 4, v0
    words.extend(is_zero());
    assert_eq!(
        run_wave("lone_hi_mask_32", &words, false, &[0]),
        every_lane(0, false)
    );
    // wave64: s3 = vcc_lo, lanes 0..31 of the compare.
    let mut words = vec![0x7D84_0084, sop1(0x03, 3, 106)];
    words.extend(is_zero());
    assert_eq!(
        run_wave("lone_hi_mask_64", &words, true, &[0]),
        every_lane(0, true)
    );
}

#[test]
fn mask_logic_into_null_still_writes_scc() {
    let scc = |mut words: Vec<u32>| {
        words.push(sop2(0x0A, 8, 0x81, 0x80)); // s_cselect_b32 s8, 1, 0
        words.extend(scalar_lane_store(8));
        words
    };
    let and_null = sop2(0x0F, 125, 106, 126); // s_and_b64 null, vcc, exec
    for wave64 in [false, true] {
        // Lane 4 alone compares true, then no lane does.
        let words = scc(vec![0x7D84_0084, and_null]);
        assert_eq!(
            run_wave("and_null_set", &words, wave64, &[]),
            every_lane(1, wave64)
        );
        let words = scc(vec![0x7D84_00C0, and_null]); // v_cmp_eq_u32 vcc, 64, v0
        assert_eq!(
            run_wave("and_null_clear", &words, wave64, &[]),
            every_lane(0, wave64)
        );
    }
    // wave32: the complement of `vcc = exec` has all 32 high bits set, so SCC
    // is set although no launched lane's bit is.
    let words = scc(vec![sop1(0x04, 106, 126), sop1(0x08, 125, 106)]);
    assert_eq!(
        run_wave("not_null", &words, false, &[]),
        every_lane(1, false)
    );
}

#[test]
fn a_whole_quad_of_a_mask_high_dword_declares_the_lane_id() {
    for source in [3u32, 127] {
        let mut words = vec![
            sop1(0x04, 2, 126),      // s_mov_b64 s[2:3], exec
            sop1(0x09, 106, source), // s_wqm_b32 vcc_lo, s3 / exec_hi
        ];
        words.extend(vop3(0x101, 1, [0x80, 0x81, 106], 0)); // v_cndmask_b32 v1, 0, 1, vcc
        words.extend(lane_store(1));
        assert_eq!(
            run_wave("wqm_high_dword", &words, false, &[]),
            every_lane(0, false),
            "source={source}"
        );
    }
}

#[test]
fn a_clamped_double_is_never_negative_zero() {
    // v_add_f64 clamp of -0.0 + -0.0.
    let mut words = vec![vop1(1, 2, 2), vop1(1, 3, 3)];
    words.extend(vop3(0x164, 4, [V + 2, V + 2, 0], 1));
    words.extend(store(4, 0));
    words.extend(store(5, 1));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    super::validate_vulkan_spirv("clamp_f64_negative_zero", &module.words);
    for (x, want) in [(-0.0f64, 0.0f64), (-3.0, 0.0), (0.25, 0.5), (3.0, 1.0)] {
        let bits = x.to_bits();
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[
                OUT as u32,
                (OUT >> 32) as u32,
                bits as u32,
                (bits >> 32) as u32,
            ],
            &mut mem,
        );
        let got = u64::from(mem[&OUT]) | u64::from(mem[&(OUT + 4)]) << 32;
        assert_eq!(got, want.to_bits(), "x={x}");
    }
}

#[test]
fn a_mask_on_its_own_in_the_high_register_is_not_the_upper_lanes() {
    let lane_4 = || vop3(0xC2, 3, [0x84, V, 0], 0); // v_cmp_eq_u32 s3, 4, v0
    let no_lane = || vop3(0xC2, 2, [0xA8, V, 0], 0); // v_cmp_eq_u32 s2, 40, v0
    // Under `Approximate` the upper dword of a mask reads as zero; `s3` is not that.
    for (name, op) in [
        ("s_mov_b64", sop1(0x04, 4, 2)),
        ("s_not_b64", sop1(0x08, 4, 2)),
        ("s_wqm_b64", sop1(0x0A, 4, 2)),
        ("s_and_b64", sop2(0x0F, 4, 2, 193)),
        ("s_or_b64", sop2(0x11, 4, 2, 126)),
        ("s_xor_b64", sop2(0x13, 4, 2, 126)),
    ] {
        // `s3` from each kind of 32-bit write: a compare, a copy of a mask and of `EXEC`,
        // logic on masks, a `saveexec` and a plain integer.
        for (writer, high) in [
            ("v_cmp", lane_4().to_vec()),
            ("s_mov_b32 vcc_lo", vec![0x7D84_0084, sop1(0x03, 3, 106)]),
            ("s_mov_b32 exec_lo", vec![sop1(0x03, 3, 126)]),
            ("s_and_b32", vec![0x7D84_0084, sop2(0x0E, 3, 106, 126)]),
            ("s_or_saveexec_b32", vec![sop1(0x3D, 3, 126)]),
            ("s_mov_b32 5", vec![sop1(0x03, 3, 0x85)]),
        ] {
            let mut words = no_lane().to_vec();
            words.extend(high);
            words.push(op);
            words.extend(scalar_lane_store(5));
            let program = build(&words, false);
            for policy in [HelperLanePolicy::Strict, HelperLanePolicy::Approximate] {
                let result = emit_compute_with_options(
                    &program,
                    &thread_id_io(&program),
                    2,
                    [32, 1, 1],
                    0,
                    EmitOptions::default().with_helper_lane_policy(policy),
                );
                assert!(
                    result.is_err(),
                    "{name} of s3 from {writer} under {policy:?} gave a module"
                );
            }
        }
    }
    // Comparing the pair with zero takes `s3` as its lane bits.
    let mut words = no_lane().to_vec();
    words.extend(lane_4());
    words.push(sopc(0x12, 2, 0x80)); // s_cmp_eq_u64 s[2:3], 0
    words.push(sop2(0x0A, 8, 0x81, 0x80)); // s_cselect_b32 s8, 1, 0
    words.extend(scalar_lane_store(8));
    assert_eq!(
        run_approximate("lone_hi_compare_zero", &words),
        every_lane(0, false)
    );
    // A `saveexec` into `vcc_hi` alone leaves all lanes there, and a read gives them back.
    let mut words = vec![sop1(0x3D, 107, 126)]; // s_or_saveexec_b32 vcc_hi, exec_lo
    words.extend(scalar_lane_store(107));
    assert_eq!(
        run_approximate("lone_vcc_hi_read", &words),
        every_lane(u32::MAX, false)
    );
    assert_eq!(
        run_wave("lone_vcc_hi_read", &words, false, &[]),
        every_lane(u32::MAX, false)
    );
}

/// [`run_wave`] for a wave32 program under `Approximate`.
fn run_approximate(name: &str, words: &[u32]) -> Vec<Option<u32>> {
    let program = build(words, false);
    let module = emit_compute_with_options(
        &program,
        &thread_id_io(&program),
        2,
        [32, 1, 1],
        0,
        EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Approximate),
    )
    .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    super::validate_vulkan_spirv(&format!("{name}_approximate"), &module.words);
    let push = [OUT as u32, (OUT >> 32) as u32];
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&module.words, &push, 32, &mut mem);
    (0..32u64)
        .map(|lane| mem.get(&(OUT + 4 * lane)).copied())
        .collect()
}

#[test]
fn a_maximum_that_may_be_infinite_proves_no_root() {
    // v_max_f32 v3, 1.0, v1 with and without the clamp, then v_rsq_f32 v4, v3.
    for (clamp, calls) in [(0u32, 1usize), (1, 0)] {
        let mut words = vec![vop1(1, 1, 2)]; // v_mov_b32 v1, s2
        words.extend(vop3(0x110, 3, [0xF2, V + 1, 0], clamp));
        words.push(vop1(0x2e, 4, V + 3));
        words.extend(store(4, 0));
        words.push(S_ENDPGM);
        let program = build(&words, false);
        let module = emit_compute(&program, &no_io(), 3, [1, 1, 1]).expect("emit");
        super::validate_vulkan_spirv(&format!("max_root_{clamp}"), &module.words);
        assert_eq!(
            count_op(&module.words, OP_FUNCTION_CALL),
            calls,
            "clamp={clamp}"
        );
    }
}

/// The forms `docs/architecture.md` lists as refused.
#[test]
fn the_listed_null_destination_forms_are_refused() {
    let v_cmp = 0x7D84_0084; // v_cmp_eq_u32 vcc, 4, v0
    let read_scc = sop2(0x0A, 8, 0x81, 0x80); // s_cselect_b32 s8, 1, 0
    for (name, op, lanes, wave64) in [
        ("s_xor_b64", sop2(0x13, 125, 106, 126), 32, false),
        ("s_nand_b64", sop2(0x19, 125, 106, 126), 32, false),
        ("s_nor_b64", sop2(0x1B, 125, 106, 126), 32, false),
        ("s_xnor_b64", sop2(0x1D, 125, 106, 126), 32, false),
        ("s_xor_b64 partial", sop2(0x13, 125, 106, 126), 40, true),
        ("s_wqm_b32 partial", sop1(0x09, 125, 106), 16, false),
    ] {
        let mut words = vec![v_cmp, op, read_scc];
        words.extend(scalar_lane_store(8));
        let program = build(&words, wave64);
        let result = emit_compute(&program, &thread_id_io(&program), 2, [lanes, 1, 1]);
        let error = result.expect_err(name);
        assert!(
            format!("{error:?}").contains("scc after arithmetic"),
            "{name}: {error:?}"
        );
    }
}

/// The refusal of `words` under `Approximate`, in a wave32 group of 32.
fn approximate_refusal(words: &[u32], push_dwords: u32) -> Option<&'static str> {
    let program = build(words, false);
    let policy = EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Approximate);
    match emit_compute_with_options(
        &program,
        &thread_id_io(&program),
        push_dwords,
        [32, 1, 1],
        0,
        policy,
    ) {
        Err(ShaderError::Unsupported { what, .. }) => Some(what),
        Err(other) => panic!("expected a refusal or a module, got {other:?}"),
        Ok(module) => {
            // Tests run at the same time, and the label names the file.
            static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let next = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            super::validate_vulkan_spirv(&format!("approximate_refusal_{next}"), &module.words);
            None
        }
    }
}

fn with_store(mut words: Vec<u32>, register: u32) -> Vec<u32> {
    words.extend(scalar_lane_store(register));
    words
}

#[test]
fn a_conditional_move_keeps_the_high_register_it_does_not_replace() {
    // `SCC` is 0, so `s_cmov_b64 s[2:3], exec` leaves `s3` as it was.
    for high in [
        vop3(0xC2, 3, [0x84, V, 0], 0).to_vec(), // v_cmp_eq_u32 s3, 4, v0
        vec![sop1(0x03, 3, 0x85)],               // s_mov_b32 s3, 5
    ] {
        let mut words = vop3(0xC2, 2, [0xA8, V, 0], 0).to_vec();
        words.extend(high);
        words.push(sopc(0x06, 0x80, 0x81)); // s_cmp_eq_u32 0, 1
        words.push(sop1(0x06, 2, 126)); // s_cmov_b64 s[2:3], exec
        assert_eq!(
            approximate_refusal(&with_store(words, 3), 2),
            Some("raw mask read")
        );
    }
}

#[test]
fn a_lone_mask_that_reaches_a_join_with_a_pair_is_not_the_upper_lanes() {
    // One arm copies `EXEC` into `s[2:3]`, the other writes `s2` and `s3` each on its own.
    let mut arm = vec![sop1(0x04, 2, 126)]; // s_mov_b64 s[2:3], exec
    let mut other = vop3(0xC2, 2, [0xA8, V, 0], 0).to_vec();
    other.extend(vop3(0xC2, 3, [0x84, V, 0], 0));
    arm.push(0xBF82_0000 | other.len() as u32); // s_branch over the other arm
    let mut head = vec![
        sopc(0x06, 4, 0x80),           // s_cmp_eq_u32 s4, 0
        0xBF85_0000 | arm.len() as u32, // s_cbranch_scc1 to the other arm
    ];
    head.extend(arm);
    head.extend(other);
    for (name, tail, read) in [
        ("copy", vec![sop1(0x04, 6, 2)], 7),
        ("upper", vec![], 3),
        ("compare", vec![sopc(0x12, 2, 0x80), sop2(0x0A, 8, 0x81, 0x80)], 8),
        ("bit", vec![sopc(0x0F, 2, 0xA4), sop2(0x0A, 8, 0x81, 0x80)], 8),
    ] {
        let mut words = head.clone();
        words.extend(tail);
        assert!(
            approximate_refusal(&with_store(words, read), 5).is_some(),
            "{name} gave a module"
        );
    }
}

#[test]
fn an_integer_in_the_high_register_of_a_mask_pair_is_refused_unless_it_is_zero() {
    let low = || vop3(0xC2, 2, [0xA8, V, 0], 0).to_vec(); // v_cmp_eq_u32 s2, 40, v0
    let copy = sop1(0x04, 4, 2); // s_mov_b64 s[4:5], s[2:3]
    // `s3` as the launch bound it: a user data dword, beside the mask.
    let mut words = low();
    words.push(copy);
    assert_eq!(
        approximate_refusal(&with_store(words, 5), 4),
        Some("raw mask read")
    );
    // Two integers into a mask operation: `s3 | 0` is 5, which the mask result drops.
    let words = vec![
        sop1(0x03, 2, 0x81),   // s_mov_b32 s2, 1
        sop1(0x03, 3, 0x85),   // s_mov_b32 s3, 5
        sop2(0x11, 4, 2, 126), // s_or_b64 s[4:5], s[2:3], exec
    ];
    assert_eq!(
        approximate_refusal(&with_store(words, 5), 2),
        Some("raw mask read")
    );
    // Zero, a register the launch never wrote and the upper half of a pair are taken.
    for (name, high) in [
        ("zero", vec![sop1(0x03, 3, 0x80)]),
        ("unwritten", vec![]),
        ("pair", vec![sop1(0x04, 2, 126)]), // s_mov_b64 s[2:3], exec
    ] {
        let mut words = low();
        words.extend(high);
        words.push(copy);
        assert_eq!(
            approximate_refusal(&with_store(words, 4), 2),
            None,
            "{name}"
        );
    }
}

#[test]
fn a_bit_scan_takes_a_mask_on_its_own_in_vcc_hi() {
    let mut words = vop3(0xC2, 106, [0xA8, V, 0], 0).to_vec(); // v_cmp_eq_u32 vcc_lo, 40, v0
    words.push(sop1(0x3D, 107, 126)); // s_or_saveexec_b32 vcc_hi, exec_lo
    words.push(sopc(0x0F, 106, 0xA4)); // s_bitcmp1_b64 vcc, 36
    words.push(sop2(0x0A, 8, 0x81, 0x80)); // s_cselect_b32 s8, 1, 0
    words.extend(scalar_lane_store(8));
    assert_eq!(
        run_approximate("lone_vcc_hi_scan", &words),
        every_lane(1, false)
    );
    assert_eq!(
        run_wave("lone_vcc_hi_scan", &words, false, &[]),
        every_lane(1, false)
    );
}

#[test]
fn a_dead_instruction_with_a_refused_form_is_still_refused() {
    let dead = |name: &str, words: Vec<u32>| {
        let mut words = words;
        words.push(S_ENDPGM);
        let program = build(&words, false);
        assert!(
            emit_compute(&program, &no_io(), 2, [1, 1, 1]).is_err(),
            "{name} gave a module"
        );
    };
    // v_fmac_legacy_f32 v5, v1, v2 with `v5` never written.
    dead(
        "fmac_legacy",
        vec![vop1(1, 1, 0x80), vop1(1, 2, 0x80), 0x06 << 25 | 5 << 17 | 2 << 9 | (V + 1)],
    );
    // s_cmov_b64 s[2:3], 1.0 and s_cmov_b64 s[2:3], scc.
    for (name, source) in [("cmov_float", 0xF2), ("cmov_scc", 253)] {
        dead(
            name,
            vec![
                sop1(0x04, 2, 0x80),       // s_mov_b64 s[2:3], 0
                sopc(0x06, 0x80, 0x80),    // s_cmp_eq_u32 0, 0
                sop1(0x06, 2, source),
            ],
        );
    }
}

/// `words` in a wave32 group of 32 under `Approximate`, with the push dword `s4`.
fn run_branch(name: &str, words: &[u32], s4: u32) -> Vec<Option<u32>> {
    let program = build(words, false);
    let module = emit_compute_with_options(
        &program,
        &thread_id_io(&program),
        5,
        [32, 1, 1],
        0,
        EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Approximate),
    )
    .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    super::validate_vulkan_spirv(name, &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let push = [OUT as u32, (OUT >> 32) as u32, 0, 0, s4];
    eval_spirv_wave(&module.words, &push, 32, &mut mem);
    (0..32).map(|lane| mem.get(&(OUT + 4 * lane)).copied()).collect()
}

/// `if s4 != 0 { taken } else { other }`, then `tail` and a store of `register` by each lane.
fn either_arm(taken: &[u32], other: &[u32], tail: &[u32], register: u32) -> Vec<u32> {
    let mut words = vec![
        sopc(0x06, 4, 0x80),                  // s_cmp_eq_u32 s4, 0
        0xBF85_0000 | (taken.len() as u32 + 1), // s_cbranch_scc1 to the other arm
    ];
    words.extend_from_slice(taken);
    words.push(0xBF82_0000 | other.len() as u32); // s_branch over it
    words.extend_from_slice(other);
    words.extend_from_slice(tail);
    with_store(words, register)
}

#[test]
fn a_pair_high_that_is_an_integer_in_one_arm_is_read_as_the_integer() {
    // One arm copies `EXEC` into `s[2:3]`; the other writes -16 there and then a mask to `s2`,
    // so that `s3` is all ones on that way.
    let taken = [sop1(0x04, 2, 126)]; // s_mov_b64 s[2:3], exec
    let mut other = vec![sop1(0x04, 2, 0xD0)]; // s_mov_b64 s[2:3], -16
    other.extend(vop3(0xC2, 2, [0xA8, V, 0], 0)); // v_cmp_eq_u32 s2, 40, v0
    let compare = [
        sopc(0x12, 2, 0x80),       // s_cmp_eq_u64 s[2:3], 0
        sop2(0x0A, 8, 0x81, 0x80), // s_cselect_b32 s8, 1, 0
    ];
    let words = either_arm(&taken, &other, &compare, 8);
    assert_eq!(run_branch("mixed_high_compare", &words, 0), every_lane(0, false));
}

#[test]
fn a_vcc_hi_that_is_the_upper_half_of_a_pair_joins_as_the_upper_half() {
    let taken = [sop1(0x04, 106, 126)]; // s_mov_b64 vcc, exec
    let other = [sop1(0x03, 107, 0x85)]; // s_mov_b32 vcc_hi, 5
    let words = either_arm(&taken, &other, &[], 107);
    // A wave32 group has no upper lanes.
    assert_eq!(run_branch("vcc_hi_join", &words, 1), every_lane(0, false));
    assert_eq!(run_branch("vcc_hi_join", &words, 0), every_lane(5, false));
}

#[test]
fn an_integer_pair_write_is_not_a_mask_for_its_high_register() {
    // `s_or_b64 s[6:7], s[4:5], exec`: `s5` is the upper word of an integer that the launch
    // bound, shifted or copied, which the mask result would drop.
    let use_as_mask = sop2(0x11, 6, 4, 126);
    for (name, write) in [
        ("s_mov_b64", sop1(0x04, 4, 2)),        // s_mov_b64 s[4:5], s[2:3]
        ("s_lshl_b64", sop2(0x1F, 4, 2, 0x84)), // s_lshl_b64 s[4:5], s[2:3], 4
    ] {
        let words = vec![write, use_as_mask];
        assert_eq!(
            approximate_refusal(&with_store(words, 7), 4),
            Some("raw mask read"),
            "{name}"
        );
    }
    // A constant pair whose upper half is 0.
    for (name, source) in [("zero", 0x80), ("five", 0x85)] {
        let words = vec![sop1(0x04, 4, source), use_as_mask];
        assert_eq!(
            approximate_refusal(&with_store(words, 7), 2),
            None,
            "{name}"
        );
    }
}
