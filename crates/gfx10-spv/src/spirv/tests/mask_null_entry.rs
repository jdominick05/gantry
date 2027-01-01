//! Mask and `NULL` forms whose destination must not decide what else the
//! module needs, and the entry `EXEC` of a Fragment shader, which is off in
//! helper lanes.
use super::*;

const OUT: u64 = 0x0000_0001_0000_A000;
const NULL: u32 = 125;
const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;
const V: u32 = 256;
const S_ENDPGM: u32 = 0xBF81_0000;
const S_MOV_B64_S12_EXEC: u32 = 0xBE8C_047E;
const S_MOV_B64_EXEC_S12: u32 = 0xBEFE_040C;
const S_WQM_B64_EXEC_EXEC: u32 = 0xBEFE_0A7E;
const OP_CAPABILITY: u32 = 17;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION_CALL: u32 = 57;
const OP_BITWISE_AND: u32 = 199;
const OP_GROUP_NON_UNIFORM_ANY: u32 = 335;
const CAPABILITY_GROUP_NON_UNIFORM: u32 = 61;
const CAPABILITY_GROUP_NON_UNIFORM_VOTE: u32 = 62;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

/// `v_lshlrev_b32 v3, 2, v0` and a global store of `v11` at that offset.
const STORE_V11_PER_LANE: [u32; 3] = [0x3406_0082, 0xDC70_8000, 11 << 8 | 3];

fn count(words: &[u32], opcode: u32) -> usize {
    instructions(words)
        .iter()
        .filter(|(op, _)| *op == opcode)
        .count()
}

#[test]
fn s_not_b64_to_null_with_a_live_scc_declares_the_ballot_it_emits() {
    let mut w = vec![
        0x7D88_0002,               // v_cmp_gt_u32 vcc, s2, v0
        sop1(0x08, NULL, 106),     // s_not_b64 null, vcc
        sop2(0x0a, 3, 0x81, 0x82), // s_cselect_b32 s3, 1, 2
        vop1(1, 11, 3),            // v_mov_b32 v11, s3
    ];
    w.extend(STORE_V11_PER_LANE);
    w.push(S_ENDPGM);

    let program = build(&w, true);
    let module = emit_compute(&program, &thread_id_io(&program), 3, [64, 1, 1]).expect("emit");
    let capabilities: Vec<u32> = instructions(&module.words)
        .iter()
        .filter(|(op, _)| *op == OP_CAPABILITY)
        .map(|(_, operands)| operands[0])
        .collect();
    assert_ne!(count(&module.words, OP_GROUP_NON_UNIFORM_ANY), 0);
    assert!(capabilities.contains(&CAPABILITY_GROUP_NON_UNIFORM));
    assert!(capabilities.contains(&CAPABILITY_GROUP_NON_UNIFORM_VOTE));
    validate_vulkan_spirv("s_not_b64_null", &module.words);
    // Every lane set: nothing is left after the `not`, so `SCC` is 0.
    for (set_lanes, selected) in [(64, 2), (1, 1)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, set_lanes],
            64,
            &mut mem,
        );
        assert_eq!(mem[&OUT], selected, "{set_lanes} lanes set");
    }
}

fn fragment(label: &str, words: &[u32]) -> SpirvModule {
    let program = build(words, false);
    let module = emit_stage(
        &program,
        &no_io(),
        RootMode::Legacy(2),
        StageConfig::Fragment,
    )
    .unwrap_or_else(|e| panic!("{label}: {e:?}"));
    validate_vulkan_spirv(label, &module.words);
    module
}

/// `def` under the entry `EXEC`, then `uses` under `s_wqm_b64 exec, exec` and
/// an export of `v4..v7`. With `whole_quads` false `EXEC` is never touched.
fn under_whole_quads(def: &[u32], uses: &[u32], whole_quads: bool) -> Vec<u32> {
    let mut w = vec![vop1(1, 1, 0), vop1(1, 2, 1)]; // v1 = s0, v2 = s1
    w.extend(def);
    if whole_quads {
        w.extend([S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC]);
    }
    w.extend(uses);
    if whole_quads {
        w.push(S_MOV_B64_EXEC_S12);
    }
    w.extend([0xF800_080F, 0x0706_0504, S_ENDPGM]); // exp mrt0 v4..v7 done
    w
}

#[test]
fn a_fragment_root_of_an_entry_exec_value_stays_guarded_for_helper_lanes() {
    // v_max_f32 v3, 1.0, v1 clamp: 1.0 in every lane that ran it, and helper
    // lanes did not.
    let def = [0xD400_0000 | 0x110 << 16 | 1 << 15 | 3, (V + 1) << 9 | 242];
    let uses = [
        vop1(0x33, 4, V + 3), // v_sqrt_f32 v4, v3
        vop1(0x2e, 5, V + 3), // v_rsq_f32 v5, v3
        vop1(0x27, 6, V + 3), // v_log_f32 v6, v3
        vop1(1, 7, V + 3),
    ];
    let narrowed = fragment("root_guard_f32", &under_whole_quads(&def, &uses, true));
    assert_eq!(count(&narrowed.words, OP_FUNCTION_CALL), 3);
    // With `EXEC` untouched every lane writes every register.
    let plain = fragment("root_plain_f32", &under_whole_quads(&def, &uses, false));
    assert_eq!(count(&plain.words, OP_FUNCTION_CALL), 0);
}

#[test]
fn a_fragment_f64_root_of_an_entry_exec_value_stays_guarded_for_helper_lanes() {
    // v_cvt_f64_u32 v[8:9], v1: never negative in a lane that ran it.
    let def = [vop1(0x16, 8, V + 1)];
    let uses = [vop1(0x34, 4, V + 8), vop1(1, 6, V + 4), vop1(1, 7, V + 5)]; // v_sqrt_f64 v[4:5], v[8:9]
    // The guard masks the sign off with this `u64` before it compares.
    let magnitude_tests = |words: &[u32]| {
        let insts = instructions(words);
        let Some(mask) = insts
            .iter()
            .find(|(op, a)| *op == OP_CONSTANT && a[2..] == [u32::MAX, 0x7FFF_FFFF])
            .map(|(_, a)| a[1])
        else {
            return 0;
        };
        insts
            .iter()
            .filter(|(op, a)| *op == OP_BITWISE_AND && a[2..].contains(&mask))
            .count()
    };
    let narrowed = fragment("root_guard_f64", &under_whole_quads(&def, &uses, true));
    let plain = fragment("root_plain_f64", &under_whole_quads(&def, &uses, false));
    assert_ne!(magnitude_tests(&narrowed.words), 0);
    assert_eq!(magnitude_tests(&plain.words), 0);
}

#[test]
fn s_mov_to_null_drops_an_exec_dword_and_a_root_pointer() {
    let mut w = vec![
        sop1(0x03, NULL, EXEC_LO), // s_mov_b32 null, exec_lo
        sop1(0x03, NULL, EXEC_HI), // s_mov_b32 null, exec_hi
        vop1(1, 11, 0x87),         // v_mov_b32 v11, 7
    ];
    w.extend(STORE_V11_PER_LANE);
    w.push(S_ENDPGM);
    for wave64 in [false, true] {
        let program = build(&w, wave64);
        let module = emit_compute(&program, &thread_id_io(&program), 2, [2, 1, 1])
            .unwrap_or_else(|e| panic!("wave64={wave64}: {e:?}"));
        validate_vulkan_spirv("s_mov_null_exec", &module.words);
    }

    let root = RootBlock::layout(&[RootShape::Table(2)], false).expect("root layout");
    for (name, mov) in [
        ("s_mov_b32", sop1(0x03, NULL, 0)),
        ("s_mov_b64", sop1(0x04, NULL, 0)),
        ("s_cmov_b32", sop1(0x05, NULL, 0)),
        ("s_cmov_b64", sop1(0x06, NULL, 0)),
    ] {
        let program = build(&[mov, S_ENDPGM], false);
        let bindings = [(0, SgprBinding::TablePtr32 { field: 0, range: 0 })];
        let module = emit_compute_root(&program, &no_io(), &root, &bindings, [1, 1, 1], 0)
            .unwrap_or_else(|e| panic!("{name} null, pointer: {e:?}"));
        validate_vulkan_spirv("s_mov_null_pointer", &module.words);
    }
}

#[test]
fn s_cmov_keeps_unlaunched_lanes_known_like_the_select_it_is() {
    let bcnt1_b64 = |src: u32| sop1(0x10, 12, src);
    let bcnt1_b32 = |src: u32| sop1(0x0f, 12, src);
    // With `s2` zero and non-zero, the bits counted in the three lanes.
    let cases: [(&str, &[bool], [u32; 2], [u32; 2]); 5] = [
        (
            "vcc_exec",
            &[true],
            [sop1(0x06, 106, EXEC_LO), bcnt1_b64(106)],
            [1, 3],
        ),
        (
            "pair_exec",
            &[true],
            [sop1(0x06, 8, EXEC_LO), bcnt1_b64(8)],
            [1, 3],
        ),
        (
            "pair_of_a_constant",
            &[true],
            [sop1(0x06, 10, 8), bcnt1_b64(10)],
            [0, 1],
        ),
        (
            "exec_lo_vcc",
            &[false, true],
            [sop1(0x05, EXEC_LO, 106), bcnt1_b64(EXEC_LO)],
            [3, 1],
        ),
        (
            "vcc_lo_exec",
            &[false],
            [sop1(0x05, 106, EXEC_LO), bcnt1_b32(106)],
            [1, 3],
        ),
    ];
    for (name, widths, body, counts) in cases {
        for &wave64 in widths {
            let mut w = vec![
                0x7D84_0080,                           // v_cmp_eq_u32 vcc, 0, v0
                sop1(0x04, 8, 106),                    // s_mov_b64 s[8:9], vcc
                sop1(0x04, 10, 0x80),                  // s_mov_b64 s[10:11], 0
                0xBF00_0000 | 7 << 16 | 0x80 << 8 | 2, // s_cmp_lg_u32 s2, 0
            ];
            w.extend(body);
            w.push(vop1(1, 11, 12)); // v_mov_b32 v11, s12
            w.extend(STORE_V11_PER_LANE);
            w.push(S_ENDPGM);
            let program = build(&w, wave64);
            let module = emit_compute(&program, &thread_id_io(&program), 3, [3, 1, 1])
                .unwrap_or_else(|e| panic!("{name} wave64={wave64}: {e:?}"));
            validate_vulkan_spirv(&format!("s_cmov_{name}"), &module.words);
            for (cond, expected) in [0, 1].into_iter().zip(counts) {
                let mut mem = std::collections::BTreeMap::new();
                eval_spirv_wave(
                    &module.words,
                    &[OUT as u32, (OUT >> 32) as u32, cond],
                    3,
                    &mut mem,
                );
                assert_eq!(mem[&OUT], expected, "{name} wave64={wave64} s2={cond}");
            }
        }
    }
}

/// `v_mov_b32 v2, 0` under the entry `EXEC` leaves the helper lanes of a
/// Fragment shader with what `v2` held, so a lane read of it under whole quads
/// is not the constant: `v_cndmask_b32` picks each lane's bit of `s8` at run
/// time, as for any other scalar.
#[test]
fn a_lane_read_does_not_fold_a_constant_the_helper_lanes_may_not_hold() {
    const OP_BITWISE_AND: u32 = 199;
    let lane_read = [vop1(1, 2, 0x80), 0xD760_0008, 0x80 << 9 | (V + 2)]; // v_readlane_b32 s8, v2, 0
    let first_lane = [vop1(1, 2, 0x80), 0x7E10_0502]; // v_readfirstlane_b32 s8, v2
    // v2 = 0 spilled into lane 0 by v_writelane_b32 under any `EXEC`.
    let spill = [
        0xD761_0002,
        0x80 << 9 | 0x80,
        0xD760_0008,
        0x80 << 9 | (V + 2),
    ];
    let known = [sop1(0x03, 8, 0x80)];
    let unknown = [sop1(0x03, 8, 1)];
    // v_cndmask_b32_e64 v4, v1, v2, s8, and the rest of what the export reads.
    let select = [
        0xD501_0004,
        8 << 18 | (V + 2) << 9 | (V + 1),
        vop1(1, 5, 0x80),
        vop1(1, 6, 0x80),
        vop1(1, 7, 0x80),
    ];
    let tests = |name: &str, def: &[u32], whole_quads: bool| {
        let module = fragment(name, &under_whole_quads(def, &select, whole_quads));
        let insts = instructions(&module.words);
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
    };
    let folded = tests("lane_fold_known", &known, true);
    let dynamic = tests("lane_fold_unknown", &unknown, true);
    assert_ne!(folded, dynamic, "the probe sees the constant");
    assert_eq!(tests("lane_fold_readlane", &lane_read, true), dynamic);
    assert_eq!(tests("lane_fold_readfirstlane", &first_lane, true), dynamic);
    // A written lane holds its value whether or not the lane was launched, and
    // a shader that never touches `EXEC` runs every instruction in every lane.
    assert_eq!(tests("lane_fold_spill", &spill, true), folded);
    assert_eq!(
        tests("lane_fold_no_exec", &lane_read, false),
        tests("lane_fold_no_exec_known", &known, false)
    );
}
